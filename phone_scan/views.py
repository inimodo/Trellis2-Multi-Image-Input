"""Turns handheld photos into the posed, consistently scaled square views Pixal3D multi-view expects.

Frames
  mesh frame : glTF style, Y up, the front of the object looks towards +Z. Unit cube [-0.5, 0.5].
  c2w        : camera-to-world in the mesh frame, camera looks down its local -Z with +Y up.
A view bundle ("PHONE_VIEWS") is a dict:
  names [V], images [V,S,S,3], masks [V,S,S], c2w [V,4,4], fov [V] (radians), level [3,3] (rotates the mesh upright),
  encoded (image features shared by the conditioning passes)
"""
import math

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F

import comfy.model_management

from . import rig

SLOTS = ("front", "left", "back", "right")
RIG_PAD = 1.1            # the unit cube spans 1/1.1 of the frame, as in Pixal3D's training rig
FULL_FRAME_DIAG = 43.27  # mm, for 35mm-equivalent focal lengths
# mesh frame (x, y, z) -> Pixal3D world (x, -z, y)
MESH_TO_WORLD = torch.tensor([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1.0]])


def orbit_c2w(azimuth_deg, elevation_deg, distance):
    """Camera on an orbit around the origin. Azimuth 0 faces the front (+Z); 90 is the object's own left side (+X)."""
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    back = torch.tensor([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
    right = torch.tensor([math.cos(a), 0.0, -math.sin(a)])
    c2w = torch.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, torch.linalg.cross(back, right), back, back * distance
    return c2w


def rebase_to_front(c2w):
    """Rotates the whole rig so view 0 is the canonical front view the model is trained on. Returns (c2w, rotation)."""
    front = torch.eye(4)
    front[2, 3] = c2w[0, :3, 3].norm()
    move = front @ torch.linalg.inv(c2w[0])
    return move @ c2w, move[:3, :3]


def camera_angles(c2w, level):
    """(azimuth, elevation, distance) of a camera relative to the upright object, in degrees."""
    p = level @ c2w[:3, 3]
    d = float(p.norm())
    return math.degrees(math.atan2(float(p[0]), float(p[2]))), math.degrees(math.asin(float(p[1]) / d)), d


def to_camera_info(c2w, fov):
    """ComfyUI camera dict for Render Mesh / Bake Texture From Views."""
    eye, up, fwd = c2w[:3, 3], c2w[:3, 1], -c2w[:3, 2]
    xyz = lambda v: {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}
    return {"position": xyz(eye), "target": xyz(eye + fwd * eye.norm()), "up": xyz(up),
            "fov": math.degrees(float(fov)), "zoom": 1.0, "cameraType": "perspective"}


def clean_mask(mask):
    """Keeps the main object: drops blobs under 5% of the largest one (stray background the matting let through)."""
    solid = (mask > 0.5).cpu().numpy()
    labels, n = ndi.label(solid)
    if n == 0:
        return None
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    keep = np.flatnonzero(sizes >= 0.05 * sizes.max())
    solid = np.isin(labels, keep)
    near = ndi.binary_dilation(solid, iterations=3)   # keeps the soft edge
    return mask * torch.from_numpy(near).to(mask), solid


def _axis_rotation(cx, cy):
    """Rotation whose +Z axis points at image-plane position (cx, cy) (x right, y down, z forward), without roll."""
    z = F.normalize(torch.tensor([cx, cy, 1.0]), dim=0)
    x = F.normalize(torch.linalg.cross(torch.tensor([0.0, 1.0, 0.0]), z), dim=0)
    return torch.stack([x, torch.linalg.cross(z, x), z], dim=1)


def _centre_object(solid, focal_px):
    """Virtual camera rotation centred on the object, and the object's width / height there in tan units."""
    H, W = solid.shape
    edge = solid & ~ndi.binary_erosion(solid)
    ys, xs = np.nonzero(edge)
    rays = torch.tensor(np.stack([(xs + 0.5 - W / 2) / focal_px, (ys + 0.5 - H / 2) / focal_px, np.ones(len(xs))], 1), dtype=torch.float32)
    R = torch.eye(3)
    for _ in range(4):
        p = rays @ R
        p = p[:, :2] / p[:, 2:]
        lo, hi = p.amin(0), p.amax(0)
        c = R @ torch.tensor([*((lo + hi) / 2).tolist(), 1.0])
        R = _axis_rotation(float(c[0] / c[2]), float(c[1] / c[2]))
    p = rays @ R
    p = p[:, :2] / p[:, 2:]
    return R, (p.amax(0) - p.amin(0)).tolist()


def _reproject(rgba, R, focal_px, half_tan, size):
    """Renders the photo [H,W,4] through the virtual pinhole camera: an exact re-crop without perspective error."""
    H, W = rgba.shape[:2]
    src = rgba.movedim(-1, 0)[None]
    shrink = 2 * half_tan * focal_px / size          # photo pixels per output pixel
    if shrink > 1:
        src = F.interpolate(src, size=(max(1, round(H / shrink)), max(1, round(W / shrink))), mode="bicubic", antialias=True)
    t = ((torch.arange(size) + 0.5) / size * 2 - 1) * half_tan
    y, x = torch.meshgrid(t, t, indexing="ij")
    d = torch.stack([x, y, torch.ones_like(x)], -1) @ R.T
    grid = d[..., :2] / d[..., 2:] * focal_px * 2 / torch.tensor([W, H])
    out = F.grid_sample(src, grid[None], mode="bicubic", padding_mode="border", align_corners=False)[0].movedim(0, -1)
    inside = (grid.abs() <= 1).all(-1)
    return out[..., :3].clamp(0, 1), out[..., 3].clamp(0, 1) * inside


def _solve_rig(items):
    """Cameras from the outlines of 2 or more photos. Returns (c2w around an object of size 1, report)."""
    points, fields, halves = [], [], []
    for it in items:
        H, W = it["solid"].shape

        def rays(x, y, it=it, H=H, W=W):
            p = torch.tensor(np.stack([(x - W / 2) / it["focal"], (y - H / 2) / it["focal"], np.ones(len(x))], 1), dtype=torch.float32) @ it["R"]
            return p[:, :2] / p[:, 2:]
        half = 0.75 * max(it["w"], it["h"])
        flat = torch.from_numpy(it["solid"]).float()[..., None].expand(-1, -1, 4)
        points.append(rig._outline(it["solid"], rays))
        fields.append(rig._field(_reproject(flat, it["R"], it["focal"], half, rig.FIELD)[1], half))
        halves.append(half)
    device = comfy.model_management.get_torch_device()
    c2w, heights, misfit = rig.solve(points, torch.stack(fields).to(device), halves, [it["az"] for it in items], [max(it["w"], it["h"]) for it in items])
    seen = ", ".join(f"{it['name']} {h:.0f}" for it, h in zip(items, heights))
    verdict = "good" if misfit < 0.01 else "ok" if misfit < 0.025 else "POOR - check the cut-outs, the slots and the focal length"
    return c2w, f"camera height in degrees: {seen}\noutlines disagree by {misfit:.1%} of the object's size: {verdict}"


def prepare(photos, focal_35mm, size, solve=False):
    """photos: [(name, azimuth, elevation, image [H,W,3], mask [H,W])], front first. Returns a view bundle.
    solve: work out heights and distances from the outlines instead of using the given elevation."""
    items = []
    for name, az, el, image, mask in photos:
        cleaned = clean_mask(mask)
        if cleaned is None:
            raise ValueError(f"Phone Scan: background removal found no object in the '{name}' photo. "
                             "Use a plainer background or more light.")
        mask, solid = cleaned
        H, W = solid.shape
        touching = [s for s, hit in (("top", solid[:2].any()), ("bottom", solid[-2:].any()),
                                     ("left", solid[:, :2].any()), ("right", solid[:, -2:].any())) if hit]
        focal_px = focal_35mm / FULL_FRAME_DIAG * math.hypot(H, W)
        R, (w, h) = _centre_object(solid, focal_px)
        items.append(dict(name=name, az=az, el=el, image=image, mask=mask, solid=solid, focal=focal_px, R=R, w=w, h=h, touching=touching))

    # The photos were taken from about the same distance, unless the outlines say otherwise. (That the object is equally
    # tall in every view only holds at eye level: seen from above, a brush is long from its end and flat from its side.)
    apparent = [max(it["w"], it["h"]) for it in items]
    report = ""
    if solve and len(items) > 1:
        cameras, report = _solve_rig(items)
    else:
        cameras = torch.stack([orbit_c2w(it["az"], it["el"], 1.0) for it in items])
    # The largest side of the object then fills the unit cube.
    distances = cameras[:, :3, 3].norm(dim=1)
    cameras[:, :3, 3] /= max(a * float(d) for a, d in zip(apparent, distances))
    images, masks, fov = [], [], []
    for it, camera in zip(items, cameras):
        distance = float(camera[:3, 3].norm())
        half_tan = RIG_PAD * 0.5 / distance
        img, msk = _reproject(torch.cat([it["image"], it["mask"][..., None]], -1), it["R"], it["focal"], half_tan, size)
        images.append(img)
        masks.append(msk)
        fov.append(2 * math.atan(half_tan))
    c2w, turn = rebase_to_front(cameras)
    return {"names": [it["name"] for it in items], "images": torch.stack(images), "masks": torch.stack(masks),
            "c2w": c2w, "fov": torch.tensor(fov), "level": turn.T, "encoded": {}, "report": report,
            "warnings": [f"'{it['name']}' photo: the object is cut off at the {', '.join(it['touching'])} edge" for it in items if it["touching"]]}
