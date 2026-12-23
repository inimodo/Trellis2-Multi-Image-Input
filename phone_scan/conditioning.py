"""Pixal3D multi-view conditioning with free cameras and on-demand feature maps."""
import torch

import comfy.model_management

STAGES = {"shape_512": ("patches_512", 512, 512), "shape_1024": ("patches_1024", 1024, 512), "tex_1024": ("patches_1024", 1024, 1024)}


class LazyFeatureMap:
    """Stands in for the [V,C,H,W] stack of NAF-upsampled feature maps of one stage, making each view's when it is read.

    ComfyUI's stock conditioning computes and stores all of them up front: about 13 GB in half precision for 4 views.
    The projection reads one view at a time (`feature_map_hr[v::num_views]`), so one at a time is all that has to exist."""

    def __init__(self, naf, features, composites, image_size, target):
        self.naf, self.features, self.composites = naf, features, composites
        self.image_size, self.target = image_size, (target, target)

    def __getitem__(self, views):
        from comfy_extras.nodes_trellis2 import _naf_upsample
        device = comfy.model_management.get_torch_device()
        out = _naf_upsample(self.naf, self.features[views], self.composites[views], self.image_size, self.target, device, device)
        # torch's half precision grid_sample overflows its 16-bit indices on the CPU with maps this large: garbage or a crash
        return out.float() if device.type == "cpu" else out


def build(clip_vision, images, c2w_world, fov, cache=None):
    """images [V,1024,1024,3] on black, c2w_world [V,4,4] in Pixal3D's Z-up world, fov [V] radians -> positive, negative.
    Same maths as ComfyUI's Pixal3DMultiViewConditioning, for any cameras. `cache` keeps the encoded images between the
    scout and the main pass, which only differ in their cameras."""
    from comfy.ldm.trellis2.model import compute_stage_proj_feats
    from comfy_extras.nodes_trellis2 import _dino_encode_batch
    if getattr(clip_vision, "naf", None) is None:
        raise ValueError("Phone Views Conditioning needs dino_v3_L_naf_fp32.safetensors (the DINOv3 file with NAF weights) as the CLIP Vision model.")
    out_device, device = comfy.model_management.intermediate_device(), comfy.model_management.get_torch_device()
    cache = {} if cache is None else cache
    if cache.get("clip_vision") is not clip_vision:
        cache.update(clip_vision=clip_vision, cond=_dino_encode_batch(clip_vision, images, out_device, want_patches=True))
    cond = cache["cond"]
    stages = {"ss": {"feature_map": cond["patches_512"], "feature_map_hr": None, "image_resolution": 512}}
    for name, (patches, size, target) in STAGES.items():
        stages[name] = {"feature_map": cond[patches], "image_resolution": size,
                        "feature_map_hr": LazyFeatureMap(clip_vision.naf, cond[patches], cond["composites"], size, target)}
    pack = {"stages": stages, "transform_matrix": c2w_world.to(out_device), "camera_angle_x": fov.to(out_device),
            "mesh_scale": torch.ones(1, device=out_device), "num_views": images.shape[0], "patch_size": 16}
    structure = compute_stage_proj_feats(pack, "ss", dense_grid_resolution=16, batch_size=1, device=device)
    # class and register tokens are averaged over the views, as in training
    g512, g1024 = cond["global_512"].mean(0, keepdim=True), cond["global_1024"].mean(0, keepdim=True)
    shared = {"proj_feat_pack": pack, "trellis2_proj_feats": structure}
    return ([[g512, {"embeds": g1024, **shared}]],
            [[torch.zeros_like(g512), {"embeds": torch.zeros_like(g1024), **shared}]])
