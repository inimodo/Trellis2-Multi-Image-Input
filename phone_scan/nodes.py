"""Phone Scan nodes: handheld photos -> Pixal3D multi-view conditioning -> photo-real texture projection."""
import copy
import logging

import torch
import torch.nn.functional as F
from typing_extensions import override

import comfy.model_management
import comfy.utils
from comfy_api.latest import ComfyExtension, IO, Types, UI

from . import align, conditioning, tone, views as V

Views = IO.Custom("PHONE_VIEWS")
CATEGORY = "3d/phone scan"
AZIMUTHS = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}
WHERE = {"left": "Walk to YOUR RIGHT around the object until you see its side: for a figure facing you, that is its own left side.",
         "back": "The side facing away from the front photo.",
         "right": "Walk to YOUR LEFT around the object from the front photo: for a figure facing you, its own right side."}


def _need(module, name):
    try:
        return getattr(__import__(f"comfy_extras.{module}", fromlist=[name]), name)
    except (ImportError, AttributeError) as e:
        raise RuntimeError(f"Phone Scan needs a newer ComfyUI (0.46 or later): {module}.{name} is missing. Update ComfyUI.") from e


def _to_out(x):
    return x.to(comfy.model_management.intermediate_device())


def _mesh_on_gpu(mesh):
    get_item, prepare = _need("nodes_save_3d", "get_mesh_batch_item"), _need("nodes_mesh_postprocess", "_prepare_gpu_mesh_processing")
    vertices, faces, colors, *_ = get_item(mesh, 0)
    if faces.numel() == 0:
        raise ValueError("Phone Scan: the mesh is empty. Try another seed for the structure stage.")
    dev = comfy.model_management.get_torch_device()
    prepare(dev, int(faces.shape[0]) * 512 + (1 << 30))
    # glTF vertex colours are linear, photos are sRGB
    if colors is not None:
        colors = colors[:, :3].to(dev).float().clamp(0, 1).pow(1 / 2.2)
        colors = torch.cat([colors, torch.ones_like(colors[:, :1])], 1)
    return vertices.to(dev).float(), faces.to(dev).long(), colors


class PhonePhotosToViews(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        photo = lambda n: IO.Image.Input(n, optional=n != "front", tooltip=WHERE.get(n, "The most important photo: the best-lit, sharpest one. The model is posed to it."))
        angle = lambda n: IO.Float.Input(f"{n}_angle", default=AZIMUTHS[n], min=-360, max=360, step=1, advanced=True,
                                         tooltip=f"Roughly how far around the object the {n} photo was taken, counted from the front photo while walking "
                                                 "to your right. Within 25 degrees is enough. For 3 photos in a triangle use 120 and 240.")
        return IO.Schema(
            node_id="PhonePhotosToViews",
            display_name="Phone Photos to Views",
            category=CATEGORY,
            description="Cuts the object out of 1-4 handheld photos and brings them to one scale and one camera rig. Bypass the Load Image nodes you do not need.",
            inputs=[
                IO.BackgroundRemoval.Input("bg_removal_model"),
                *[photo(n) for n in V.SLOTS],
                IO.Float.Input("focal_length_35mm", default=28.0, min=10, max=200, step=0.5,
                               tooltip="35mm-equivalent focal length of the phone camera, shown in the photo's info. iPhone 1x camera: 28 up to iPhone X/XR (26-29), "
                                       "26 from iPhone 11, 24 from 14 Pro. 2x lens: 52-56. Use uncropped photos: cropping changes it."),
                IO.Float.Input("camera_height_deg", default=15.0, min=-80, max=80, step=1,
                               tooltip="How far the phone looked down on the object: 0 = level with it, 15 = slightly above, 45 = steep. "
                                       "Only used with a single photo or with solve_cameras off."),
                IO.Int.Input("photo_size", default=2048, min=1024, max=4096, step=256, advanced=True,
                             tooltip="Resolution the photos are kept at for the texture. The 3D model itself always sees 1024."),
                IO.Int.Input("matting_resolution", default=1024, min=256, max=4096, step=32, advanced=True,
                             tooltip="Size the background removal model was trained at: 1024 for BiRefNet, 2048 for BiRefNet_HR."),
                *[angle(n) for n in V.SLOTS[1:]],
                IO.Boolean.Input("solve_cameras", default=True, optional=True,
                                 tooltip="Works out the camera height and distance of every photo from the outlines. Off: camera_height_deg and equal distances."),
            ],
            outputs=[Views.Output(display_name="views"), IO.Image.Output(display_name="preview"), IO.String.Output(display_name="report")],
        )

    @classmethod
    def execute(cls, bg_removal_model, front, focal_length_35mm, camera_height_deg, photo_size, matting_resolution,
                left_angle, back_angle, right_angle, left=None, back=None, right=None, solve_cameras=True):
        angles = {"front": 0.0, "left": left_angle, "back": back_angle, "right": right_angle}
        photos = []
        for name, image in (("front", front), ("left", left), ("back", back), ("right", right)):
            if image is None:
                continue
            image = image[:1, ..., :3]
            mask = bg_removal_model.encode_image(image, image_size=matting_resolution)[0]
            photos.append((name, angles[name], camera_height_deg, image[0].cpu().float(), mask.cpu().float()))
        bundle = V.prepare(photos, focal_length_35mm, photo_size, solve_cameras)
        for w in bundle["warnings"]:
            logging.warning(f"Phone Scan: {w}; retake it with some space around the object for a better result.")
        small = F.interpolate((bundle["images"] * bundle["masks"][..., None]).movedim(-1, 1), size=(768, 768), mode="area").movedim(1, -1)
        report = "\n".join([bundle["report"], *bundle["warnings"]]).strip() or "Cameras set by hand."
        logging.info("Phone Scan: " + report)
        return IO.NodeOutput(bundle, _to_out(small), report, ui=UI.PreviewText(report))


class PhoneViewsConditioning(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="PhoneViewsConditioning",
            display_name="Phone Views Conditioning (Pixal3D)",
            category=CATEGORY,
            description="Pixal3D multi-view conditioning with each photo's own camera, instead of the fixed 90 degree rig of the stock node. Needs the pixal3d_multiview model.",
            inputs=[IO.ClipVision.Input("clip_vision_model", tooltip="dino_v3_L_naf_fp32"), Views.Input("views")],
            outputs=[IO.Conditioning.Output(display_name="positive"), IO.Conditioning.Output(display_name="negative")],
        )

    @classmethod
    def execute(cls, clip_vision_model, views):
        _need("nodes_trellis2", "_dino_encode_batch")
        image = (views["images"] * views["masks"][..., None]).movedim(-1, 1)
        image = comfy.utils.common_upscale(image, 1024, 1024, "lanczos", "disabled").clamp(0, 1).movedim(1, -1)
        return IO.NodeOutput(*conditioning.build(clip_vision_model, image, V.MESH_TO_WORLD @ views["c2w"], views["fov"], views["encoded"]))


class ScoutShape(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="PhoneScoutShape",
            display_name="Scout Shape (Voxel to Mesh)",
            category=CATEGORY,
            description="The rough structure voxels as a mesh in the model's own frame, for Align Phone Photos. (The stock Voxel to Mesh mirrors its axes for display.)",
            inputs=[IO.Voxel.Input("voxel", tooltip="Trellis2 VAE Decode Structure, at resolution 64.")],
            outputs=[IO.Mesh.Output()],
        )

    @classmethod
    def execute(cls, voxel):
        vertices, faces = _need("nodes_hunyuan3d", "voxel_to_mesh")(voxel.data[0], threshold=0.5)
        if faces.shape[0] < 12:
            raise ValueError("Phone Scan: the scout pass produced no shape. Try another seed.")
        return IO.NodeOutput(Types.MESH(vertices.flip(1)[None].float() / 2, faces[None].int()))


class AlignPhonePhotos(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AlignPhonePhotos",
            display_name="Align Phone Photos to Mesh",
            category=CATEGORY,
            description="Finds where each photo was really taken from by matching it to a generated mesh. Use it once on the scout shape (lock front, wide search) "
                        "and once on the finished, painted mesh before projecting the photos.",
            inputs=[
                Views.Input("views"),
                IO.Mesh.Input("mesh", tooltip="Mesh generated from these views. With vertex colours (Paint Mesh), colours are matched as well as outlines."),
                IO.Float.Input("search_degrees", default=25.0, min=0, max=60, step=1,
                               tooltip="How wrong the given angles may be. 0 only fine-tunes the current cameras."),
                IO.Boolean.Input("lock_front", default=True,
                                 tooltip="Keep the front camera, which defines the model's pose. On for the scout pass, off for the final pass."),
                IO.Float.Input("elastic_snap", default=0.0, min=0, max=0.15, step=0.005,
                               tooltip="Lets the photo bend by up to this fraction of the frame to land on the generated shape. For the final pass; 0 = rigid."),
            ],
            outputs=[Views.Output(display_name="views"), IO.Image.Output(display_name="preview", tooltip="The photos with the mesh outline drawn on top: it should hug the object."),
                     IO.String.Output(display_name="report")],
        )

    @classmethod
    def execute(cls, views, mesh, search_degrees, lock_front, elastic_snap):
        target = align.MeshTarget(*_mesh_on_gpu(mesh))
        out = {**views, "c2w": views["c2w"].clone(), "images": views["images"].clone(), "masks": views["masks"].clone()}
        if elastic_snap > 0:
            out["encoded"] = {}      # the images change, so their features have to be made anew
        n = len(views["names"])
        images, masks, fovs = views["images"], views["masks"], [float(f) for f in views["fov"]]
        if lock_front:
            target = align.match_scale(target, masks[0], views["c2w"][0], fovs[0])
        movable = range(1 if lock_front else 0, n)
        # An unpainted mesh borrows its colours from the other photos. Their cameras improve along with this one, so go twice.
        rounds = 2 if target.colors is None and n > 1 else 1
        pbar = comfy.utils.ProgressBar(3 * rounds * len(movable) + n)
        size = align.REFINE[-1][0]
        photo_masks = F.interpolate(masks[:, None].to(target.tri), size=(size, size), mode="area")
        overlap = lambda i: float(align._iou(target.render(torch.linalg.inv(out["c2w"][i]).to(target.tri)[None], fovs[i], size)[0], photo_masks[i:i + 1])[0])
        for turn in range(rounds):
            for i in movable:
                others = [j for j in range(n) if j != i]
                painted = target if target.colors is not None or not others else target.painted_by(
                    [(images[j], masks[j]) for j in others], torch.linalg.inv(out["c2w"][others]).to(target.tri), [fovs[j] for j in others])
                c2w, before, after = align.fit_camera(painted, images[i], masks[i], out["c2w"][i], fovs[i], search_degrees if turn == 0 else 0,
                                                      lambda: pbar.update(1), given=views["c2w"][i])
                if after > 0.4:
                    out["c2w"][i] = c2w

        lines, previews = [], []
        for i, name in enumerate(views["names"]):
            if elastic_snap > 0:
                offset = align.elastic_warp(target, images[i], masks[i], out["c2w"][i], fovs[i], 2 * elastic_snap)
                out["images"][i], out["masks"][i] = (x.cpu() for x in align.apply_warp(images[i].to(target.tri), masks[i].to(target.tri), offset))
            pbar.update(1)
            az, el, _ = V.camera_angles(out["c2w"][i], views["level"])
            match = overlap(i)
            verdict = "good" if match > 0.88 else "ok" if match > 0.78 else "POOR - check this photo's slot and angle"
            lines.append(f"{name}: taken from {az % 360:.0f} deg around, {el:.0f} deg above; outline match {match:.0%} {verdict}")
            previews.append(cls._overlay(target, out, i, fovs[i]))
        report = "\n".join(lines)
        logging.info("Phone Scan alignment\n" + report)
        return IO.NodeOutput(out, _to_out(torch.stack(previews)), report, ui=UI.PreviewText(report))

    @staticmethod
    def _overlay(target, views, i, fov, size=512):
        m, _ = target.render(torch.linalg.inv(views["c2w"][i]).to(target.tri)[None], fov, size)
        rim = (F.max_pool2d(m, 3, 1, 1) - m)[0, 0].cpu()[..., None]
        img = (views["images"][i] * (0.25 + 0.75 * views["masks"][i][..., None])).movedim(-1, 0)[None]
        img = F.interpolate(img, size=(size, size), mode="area")[0].movedim(0, -1)
        return img * (1 - rim) + torch.tensor([0.1, 1.0, 0.3]) * rim


class PhoneViewsToBake(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="PhoneViewsToBake",
            display_name="Phone Views to Texture Bake",
            category=CATEGORY,
            description="Prepares the aligned photos for Bake Texture From Views: evens out exposure and white balance between shots, removes uneven lighting "
                        "and matches the generated texture, which remains visible where no photo looked.",
            inputs=[
                Views.Input("views"),
                IO.Mesh.Input("mesh", tooltip="Unwrapped mesh carrying the generated base colour (Apply Texture to Mesh)."),
                IO.Float.Input("remove_lighting", default=0.6, min=0, max=1, step=0.05,
                               tooltip="0 = photo lighting stays baked in, 1 = overall brightness and large-scale light and shadow replaced by the generated albedo's. Fine detail always comes from the photos."),
                IO.Int.Input("edge_trim", default=6, min=0, max=64,
                             tooltip="Pixels trimmed off the object's outline in each photo, so no background colour ends up on the model."),
            ],
            outputs=[IO.Mesh.Output(display_name="mesh"), IO.Image.Output(display_name="images"), IO.Mask.Output(display_name="mask"),
                     IO.Load3DCamera.Output(display_name="camera_info")],
        )

    @classmethod
    def execute(cls, views, mesh, remove_lighting, edge_trim):
        if mesh.texture is None:
            raise ValueError("Phone Views to Texture Bake: the mesh has no texture. Connect Apply Texture to Mesh with the generated base colour.")
        cameras = [V.to_camera_info(c, f) for c, f in zip(views["c2w"], views["fov"])]
        rendered = _need("nodes_mesh_postprocess", "RenderMesh").execute(mesh, "texture", 768, 768, "#000000", camera_info=cameras).result
        dev = comfy.model_management.get_torch_device()
        photos, gain = tone.match(views["images"].to(dev), views["masks"].to(dev), rendered[0].to(dev).float(), rendered[1].to(dev).float(), remove_lighting)
        masks = views["masks"].to(dev)
        if edge_trim:
            masks = torch.stack([tone.erode(m, edge_trim) for m in masks])
        balanced = copy.copy(mesh)
        balanced.texture = tone.to_srgb(tone.to_linear(mesh.texture) * gain.to(mesh.texture))
        logging.info(f"Phone Scan: generated texture balanced to the photos by {[round(float(g), 2) for g in gain]} (RGB)")
        return IO.NodeOutput(balanced, _to_out(photos), _to_out(masks), cameras)


class LevelPhoneScan(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="LevelPhoneScan",
            display_name="Stand Mesh Upright",
            category=CATEGORY,
            description="The model comes out tilted by the angle the front photo looked down at it. This turns it upright again.",
            inputs=[IO.Mesh.Input("mesh"), Views.Input("views")],
            outputs=[IO.Mesh.Output()],
        )

    @classmethod
    def execute(cls, mesh, views):
        out = copy.copy(mesh)
        turn = lambda x: torch.cat([x[..., :3].float() @ views["level"].to(x.device).float().T, x[..., 3:].float()], -1)
        out.vertices = turn(mesh.vertices)
        for name in ("normals", "tangents"):
            if getattr(mesh, name, None) is not None:
                setattr(out, name, turn(getattr(mesh, name)))
        return IO.NodeOutput(out)


class PhoneScanExtension(ComfyExtension):
    @override
    async def get_node_list(self):
        return [PhonePhotosToViews, PhoneViewsConditioning, ScoutShape, AlignPhonePhotos, PhoneViewsToBake, LevelPhoneScan]
