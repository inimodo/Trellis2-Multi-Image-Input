"""Finds where each photo was really taken from by fitting its camera to a generated mesh.

Render-and-compare: coarse search over the viewing direction, then Levenberg-Marquardt on the six pose parameters with
finite differences. The renders are ray casts through ComfyUI's own mesh BVH, so the only dependency is ComfyUI.

Outlines alone do not fix the viewing direction of roundish objects; they can even pull it 20-30 degrees off. So the
mesh is painted with the *other* photos, and the surface that two photos share has to look the same in both.
"""
import copy
import math

import torch
import torch.nn.functional as F

SEARCH_RES = 64
REFINE = ((64, 0.03, 8), (112, 0.018, 7), (160, 0.01, 6))   # (render size, blur as fraction of the frame, iterations)
STEP = torch.tensor([0.02, 0.02, 0.02, 0.006, 0.006, 0.01])  # finite differences: 3 rotations (rad), x, y, log distance
COLOR_WEIGHT = 0.025                                         # against the mean squared outline difference
PRIOR_WEIGHT, PRIOR_ANGLE = 0.002, math.radians(15)          # how much, and how far, the given angles are trusted


def blur(x, sigma):
    """Gaussian blur of [N,C,H,W] with sigma in pixels; big blurs run on a downscaled copy."""
    if sigma < 0.3:
        return x
    H, W = x.shape[-2:]
    k = max(1, int(sigma / 4))
    if k > 1:
        small = F.interpolate(x, size=(max(8, H // k), max(8, W // k)), mode="area")
        return F.interpolate(blur(small, sigma * small.shape[-1] / W), size=(H, W), mode="bilinear", align_corners=False)
    r = min(max(1, math.ceil(3 * sigma)), min(H, W) - 1)
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    g = torch.exp(-0.5 * (t / sigma) ** 2)
    g = (g / g.sum()).expand(x.shape[1], 1, -1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), g[:, :, None, :], groups=x.shape[1])
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), g[:, :, :, None], groups=x.shape[1])


def masked_blur(x, mask, sigma):
    """Blur of [N,C,H,W] that only averages pixels inside mask [N,1,H,W]."""
    return blur(x * mask, sigma) / blur(mask, sigma).clamp_min(1e-4)


class MeshTarget:
    """A mesh ready for ray casting. colors: optional [N,4] per-vertex sRGB plus how far that colour is known (0 or 1)."""

    def __init__(self, vertices, faces, colors=None):
        from comfy_extras.nodes_mesh_postprocess import _build_triangle_bvh
        self.vertices, self.faces, self.colors = vertices, faces, colors
        self.tri = vertices[faces]
        self.bvh = _build_triangle_bvh(self.tri)

    def _cast(self, w2c, fov, size):
        from comfy_extras.nodes_mesh_postprocess import _closest_hit_rays_bvh
        t = ((torch.arange(size, device=self.tri.device) + 0.5) / size * 2 - 1) * math.tan(fov / 2)
        y, x = torch.meshgrid(-t, t, indexing="ij")
        local = F.normalize(torch.stack([x, y, -torch.ones_like(x)], -1).view(-1, 3), dim=-1)
        c2w = torch.linalg.inv(w2c)
        dirs = (local[None] @ c2w[:, :3, :3].transpose(1, 2)).reshape(-1, 3)
        orig = c2w[:, None, :3, 3].expand(-1, size * size, -1).reshape(-1, 3)
        return (orig, dirs, *_closest_hit_rays_bvh(orig, dirs, self.tri, self.bvh, tmin=1e-5))

    def render(self, w2c, fov, size):
        """w2c [N,4,4] -> masks [N,1,size,size] and colours [N,4,size,size] (None without vertex colours)."""
        from comfy_extras.nodes_mesh_postprocess import _barycentric
        n = w2c.shape[0]
        orig, dirs, dist, face, hit = self._cast(w2c, fov, size)
        mask = hit.view(n, 1, size, size).float()
        if self.colors is None:
            return mask, None
        color = torch.zeros(hit.shape[0], 4, device=mask.device)
        f = face[hit]
        bary = _barycentric(orig[hit] + dist[hit, None] * dirs[hit], self.tri[f])
        color[hit] = (bary[..., None] * self.colors[self.faces[f]]).sum(1)
        return mask, color.view(n, size, size, 4).movedim(-1, 1)

    def painted_by(self, views, w2c, fov, size=256):
        """This mesh with the vertex colours the given views [(image, mask)] see on it."""
        total = torch.zeros(self.vertices.shape[0], 4, device=self.tri.device)
        for (image, mask), pose, angle in zip(views, w2c, fov):
            _, _, dist, _, hit = self._cast(pose[None], angle, size)
            depth = F.max_pool2d((dist * hit).nan_to_num(0, 0, 0).view(1, 1, size, size), 3, 1, 1)
            p = self.vertices @ pose[:3, :3].T + pose[:3, 3]
            uv = torch.stack([p[:, 0], -p[:, 1]], -1) / (-p[:, 2:] * math.tan(angle / 2))
            photo = torch.cat([image, mask[..., None]], -1).movedim(-1, 0)[None].to(total)
            photo = F.interpolate(photo, size=(size, size), mode="area")
            look = lambda x, mode: F.grid_sample(x, uv.view(1, 1, -1, 2), mode=mode, align_corners=False)[0, :, 0].T
            rgba = look(photo, "bilinear")
            visible = (p.norm(dim=1) < look(depth, "nearest")[:, 0] + 0.03) & (rgba[:, 3] > 0.95)
            total += torch.cat([rgba[:, :3], torch.ones_like(rgba[:, 3:])], 1) * visible[:, None]
        out = copy.copy(self)
        out.colors = torch.cat([total[:, :3] / total[:, 3:].clamp_min(1), (total[:, 3:] > 0).float()], 1)
        return out


def _rotation(w):
    """Rotation vectors [N,3] -> matrices."""
    zero = torch.zeros_like(w[:, 0])
    return torch.linalg.matrix_exp(torch.stack([zero, -w[:, 2], w[:, 1], w[:, 2], zero, -w[:, 0], -w[:, 1], w[:, 0], zero], 1).view(-1, 3, 3))


def moved(w2c, p):
    """Pose w2c [4,4] changed by parameters p [N,6]: turn about the object, slide in the image, change of distance."""
    out = w2c.expand(p.shape[0], 4, 4).clone()
    out[:, :3, :3] = _rotation(p[:, :3]) @ w2c[:3, :3]
    out[:, :3, 3] = w2c[:3, 3] * torch.exp(p[:, 5:6])
    out[:, 0, 3] += p[:, 3]
    out[:, 1, 3] += p[:, 4]
    return out


def _features(mask, rgb, sigma):
    """What renders and photos are compared on: the soft silhouette, plus colour with lighting and exposure removed."""
    soft = blur(mask, sigma)
    if rgb is None:
        return soft
    mean = masked_blur(rgb, mask, sigma * 5)
    dev = blur(rgb * mask + mean * (1 - mask), sigma * 0.5) - mean
    scale = ((dev.square() * mask).sum((1, 2, 3), keepdim=True) / (3 * mask.sum((1, 2, 3), keepdim=True)).clamp_min(1)).sqrt()
    return torch.cat([soft, 0.25 * dev / (scale + 0.03) * mask], 1)


def _surface_difference(mask, color, photo_mask, photo, sigma):
    """Contrast-normalized difference of the surface both show, [N, 3HW], scaled so its squared norm is about 0 for a
    match and 2 for unrelated content whatever the exposure; and the share of the photo that could be compared."""
    known = mask * (color[:, 3:] > 0.99) * (photo_mask > 0.95)
    count = known.sum((1, 2, 3), keepdim=True)

    def detail(x):
        x = blur((x - masked_blur(x, known, sigma * 6)) * known, sigma) * known
        return x / ((x.square().sum((1, 2, 3), keepdim=True) / (3 * count.clamp_min(1))).sqrt() + 0.01)
    diff = (detail(color[:, :3]) - detail(photo.expand(mask.shape[0], -1, -1, -1))) / (3 * count.clamp_min(1)).sqrt()
    return diff.flatten(1), count[:, 0, 0, 0] / photo_mask.sum().clamp_min(1)


def _iou(a, b):
    a, b = a > 0.5, b > 0.5
    return (a & b).sum((1, 2, 3)) / (a | b).sum((1, 2, 3)).clamp_min(1)


def _fit_box(target, w2c, fov, want):
    """Slides and scales poses so the rendered silhouette's box matches the photo's box `want` (centre x, y, size)."""
    for _ in range(2):
        mask, _ = target.render(w2c, fov, SEARCH_RES)
        have = _box(mask)
        w2c = w2c.clone()
        ratio = (have[:, 2] / want[2]).clamp(0.5, 2.0)
        depth = -w2c[:, 2, 3] * ratio
        half = math.tan(fov / 2) * depth
        w2c[:, 0, 3] = w2c[:, 0, 3] * ratio + (want[0] - have[:, 0] * 1.0) * half
        w2c[:, 1, 3] = w2c[:, 1, 3] * ratio - (want[1] - have[:, 1] * 1.0) * half
        w2c[:, 2, 3] = -depth
    return w2c


def match_scale(target, mask, c2w, fov):
    """The mesh scaled about its origin so it is as large in the front view as the front photo says."""
    w2c, want = torch.linalg.inv(c2w).to(target.tri)[None], _box(F.interpolate(mask[None, None].to(target.tri), size=(160, 160), mode="area"))[0, 2]
    factor = 1.0
    for _ in range(3):
        pose = w2c.clone()
        pose[:, :3, 3] /= factor             # a bigger mesh looks like a closer camera
        factor *= float((want / _box(target.render(pose, fov, 160)[0])[0, 2]).clamp(0.8, 1.25))
    return MeshTarget(target.vertices * factor, target.faces, target.colors)


def _box(mask):
    """Silhouette centre x, y in [-1, 1] and size (sqrt of the area) per item."""
    n, _, h, w = mask.shape
    area = mask.sum((1, 2, 3)).clamp_min(1)
    t = (torch.arange(w, device=mask.device) + 0.5) / w * 2 - 1
    return torch.stack([(mask[:, 0].sum(1) * t).sum(1) / area, (mask[:, 0].sum(2) * t).sum(1) / area, area.sqrt() / w], 1)


def fit_camera(target, image, mask, c2w, fov, search_deg, tick=lambda: None, given=None):
    """Best pose for one photo. image [S,S,3], mask [S,S]; `given` is the user's camera, if c2w has moved on from it.
    Returns (c2w, silhouette IoU before, after)."""
    dev = target.tri.device
    start = torch.linalg.inv(c2w).to(dev)
    photo_m, photo_c = mask[None, None].to(dev).float(), image.movedim(-1, 0)[None].to(dev).float()
    levels = {s: (F.interpolate(photo_m, size=(s, s), mode="area"), F.interpolate(photo_c, size=(s, s), mode="area"))
              for s in {SEARCH_RES, *(r[0] for r in REFINE)}}

    given = start if given is None else torch.linalg.inv(given).to(dev)

    def cost(pose, size, sigma):
        m, c = target.render(pose, fov, size)
        pm, pc = levels[size]
        parts = [(blur(m, sigma * size) - blur(pm, sigma * size)).flatten(1) / size,
                 (pose[:, :3, :3] - given[:3, :3]).flatten(1) * math.sqrt(PRIOR_WEIGHT / 2) / PRIOR_ANGLE]
        if c is not None:
            diff, share = _surface_difference(m, c, pm, pc, sigma * size)
            trust = (share / 0.1).clamp(max=1)[:, None]          # too little shared surface counts as unrelated
            parts += [diff * (COLOR_WEIGHT * trust).sqrt(), (2 * COLOR_WEIGHT * (1 - trust)).sqrt()]
        return torch.cat(parts, 1)

    before = float(_iou(target.render(start[None], fov, REFINE[-1][0])[0], levels[REFINE[-1][0]][0])[0])
    candidates = start[None]
    if search_deg > 0:
        turns = torch.linspace(-1, 1, 7, device=dev) * math.radians(search_deg)
        tilts = torch.linspace(-1, 1, 3, device=dev) * math.radians(search_deg * 0.6)
        a, e = torch.meshgrid(turns, tilts, indexing="ij")
        p = torch.zeros(a.numel(), 6, device=dev)
        # turn about the camera's own axes: y swings the azimuth, x the elevation
        p[:, 1], p[:, 0] = a.flatten(), e.flatten()
        grid = _fit_box(target, moved(start, p), fov, _box(levels[SEARCH_RES][0])[0])
        order = cost(grid, SEARCH_RES, 0.03).square().sum(1).argsort()
        candidates = torch.cat([candidates, grid[order[:3]]])
    tick()

    def refine(pose, levels_):
        value = None
        for size, sigma, iterations in levels_:
            damping = 1e-3
            residual = cost(pose[None], size, sigma)[0]
            value = float(residual.square().sum())
            for _ in range(iterations):
                step = STEP.to(dev) * (sigma / 0.02) ** 0.5
                d = torch.diag(step)
                r = cost(moved(pose, torch.cat([d, -d])), size, sigma)
                J = ((r[:6] - r[6:]) / (2 * step[:, None])).T
                A, g = J.T @ J, J.T @ residual
                scale = torch.diag(A).clamp_min(1e-8)
                tries = torch.stack([torch.linalg.solve(A + torch.diag(scale * (damping * k) + 1e-6), -g) for k in (1.0, 30.0, 1000.0)])
                tries = torch.cat([tries, tries[:1] * 0.4]).clamp(-0.25, 0.25)
                poses = moved(pose, tries)
                rr = cost(poses, size, sigma)
                values = rr.square().sum(1)
                best = int(values.argmin())
                if float(values[best]) >= value * (1 - 1e-4):
                    break
                pose, residual, value = poses[best], rr[best], float(values[best])
                damping = max(1e-4, damping * (0.3 if best == 0 else 10.0 if best < 3 else 1.0))
        return pose, value

    coarse = [refine(c, REFINE[:1]) for c in candidates]
    pose = min(coarse, key=lambda pv: pv[1])[0]
    tick()
    pose, _ = refine(pose, REFINE[1:])
    after = float(_iou(target.render(pose[None], fov, REFINE[-1][0])[0], levels[REFINE[-1][0]][0])[0])
    tick()
    return torch.linalg.inv(pose).cpu(), before, after


def elastic_warp(target, image, mask, c2w, fov, limit, size=256, grid=10, steps=150):
    """Small smooth warp that snaps the photo onto the mesh render, taking up what a rigid camera cannot: the generated
    shape is never exactly the real one. Returns a sampling grid offset [1,2,grid,grid] in [-1, 1] image units."""
    dev = target.tri.device
    with torch.no_grad():
        m, c = target.render(torch.linalg.inv(c2w).to(dev)[None], fov, size)
        pm = F.interpolate(mask[None, None].to(dev).float(), size=(size, size), mode="area")
        pc = F.interpolate(image.movedim(-1, 0)[None].to(dev).float(), size=(size, size), mode="area")
        rgb = None if c is None else c[:, :3]
        pairs = [(_features(m, rgb, s * size), _features(pm, pc if c is not None else None, s * size)) for s in (0.03, 0.012)]
    t = (torch.arange(size, device=dev) + 0.5) / size * 2 - 1
    y, x = torch.meshgrid(t, t, indexing="ij")
    base = torch.stack([x, y], -1)[None]
    with torch.inference_mode(False), torch.enable_grad():
        pairs = [(a.clone(), b.clone()) for a, b in pairs]
        raw = torch.zeros(1, 2, grid, grid, device=dev, requires_grad=True)
        opt = torch.optim.Adam([raw], lr=0.03)
        for i in range(steps):
            want, have = pairs[0 if i < steps // 2 else 1]
            offset = limit * torch.tanh(raw)
            flow = F.interpolate(offset, size=(size, size), mode="bicubic", align_corners=True).movedim(1, -1)
            loss = (F.grid_sample(have, base + flow, padding_mode="border", align_corners=False) - want).square().mean()
            rough = ((offset[..., 1:] - offset[..., :-1]).square().mean() + (offset[..., 1:, :] - offset[..., :-1, :]).square().mean())
            loss = loss + 8.0 * rough
            opt.zero_grad()
            loss.backward()
            opt.step()
        return (limit * torch.tanh(raw)).detach()


def apply_warp(image, mask, offset):
    """Applies an elastic_warp offset to a full resolution view."""
    size = image.shape[0]
    offset = offset.to(image)
    t = (torch.arange(size, device=image.device) + 0.5) / size * 2 - 1
    y, x = torch.meshgrid(t, t, indexing="ij")
    flow = F.interpolate(offset, size=(size, size), mode="bicubic", align_corners=True).movedim(1, -1)
    grid = torch.stack([x, y], -1)[None] + flow
    out = F.grid_sample(torch.cat([image, mask[..., None]], -1).movedim(-1, 0)[None], grid, mode="bicubic", padding_mode="border", align_corners=False)
    out = out[0].movedim(0, -1).clamp(0, 1)
    return out[..., :3], out[..., 3]
