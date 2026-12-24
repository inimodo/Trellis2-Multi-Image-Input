"""Works out where the photos were taken from using nothing but the object's outlines, before any 3D shape exists.

Every point on the object's outline in one photo is a line of sight that touches the object somewhere. In the other photos
that same spot has to lie inside the outline too. Wrong heights, distances or angles leave lines of sight that miss
the object in another photo, so the rig that leaves the fewest is the right one ("silhouette coherence").
"""
import math

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F

HEIGHTS = (-5, 5, 15, 25, 35, 45, 55, 65)       # starting guesses for how far the phone looked down, degrees
TOLERANCE = 0.012                               # outline error that counts as one standard deviation, in object sizes
# how far each quantity may plausibly stray: angle around, height against the other photos, roll (deg), log distance
SPREAD_TURN, SPREAD_HEIGHT, SPREAD_ROLL, SPREAD_DISTANCE = 10.0, 7.0, 4.0, 0.2
FIELD = 160


def _outline(solid, rays, count=120):
    """Points spread evenly over the outline (tan units, y down) and a signed distance field, positive inside."""
    edge = np.argwhere(solid & ~ndi.binary_erosion(solid))
    pick = np.linspace(0, len(edge) - 1, min(len(edge), 4000)).astype(int)
    p = rays(edge[pick, 1] + 0.5, edge[pick, 0] + 0.5)
    chosen = [int(p[:, 0].argmin())]
    far = (p - p[chosen[0]]).norm(dim=1)
    for _ in range(count - 1):          # farthest point sampling: thin parts get their share
        chosen.append(int(far.argmax()))
        far = torch.minimum(far, (p - p[chosen[-1]]).norm(dim=1))
    return p[chosen]


def _field(mask, half):
    """Signed distance to the outline of a [S,S] mask that spans +-half tan units."""
    solid = mask > 0.5
    pixel = 2 * half / mask.shape[0]
    return torch.from_numpy((ndi.distance_transform_edt(solid) - ndi.distance_transform_edt(~solid)) * pixel).float()


def _rotation(turn, height, roll):
    """Camera axes (columns right, up, back) for angles in radians; same convention as views.orbit_c2w, then roll."""
    sa, ca, se, ce, sr, cr = turn.sin(), turn.cos(), height.sin(), height.cos(), roll.sin(), roll.cos()
    right = torch.stack([ca, torch.zeros_like(ca), -sa], -1)
    back = torch.stack([sa * ce, se, ca * ce], -1)
    up = torch.linalg.cross(back, right)
    return torch.stack([cr[..., None] * right + sr[..., None] * up, cr[..., None] * up - sr[..., None] * right, back], -1)


def solve(points, fields, halves, turns, sizes, steps=160):
    """points: per photo [N,2] outline points, tan units, y down. fields: [V,S,S] signed distances spanning +-halves[v].
    turns: the angles around the object the user gave, degrees. sizes: apparent object size per photo, tan units.

    Returns (c2w [V,4,4] around an object of size 1, heights in degrees, misfit in object sizes)."""
    V, K = len(points), len(HEIGHTS)
    dev = fields.device
    pts = torch.stack(points).to(dev)
    N = pts.shape[1]
    turns = torch.tensor(turns, dtype=torch.float32, device=dev)
    halves = torch.tensor(halves, dtype=torch.float32, device=dev)
    # The photographer keeps about the same distance, so the largest view shows the object's full size.
    distance = 1.0 / max(sizes)
    rays = torch.stack([pts[..., 0], -pts[..., 1], -torch.ones_like(pts[..., 0])], -1)
    other = torch.tensor([[j for j in range(V) if j != i] for i in range(V)], device=dev)
    rad = math.pi / 180

    with torch.inference_mode(False), torch.enable_grad():
        # ComfyUI runs nodes in inference mode, whose tensors cannot take part in autograd: copy all of them
        fields, rays, turns, halves, other = (x.clone() for x in (fields, rays, turns, halves, other))
        level = torch.tensor(HEIGHTS, dtype=torch.float32, device=dev).clone().requires_grad_(True)
        free = torch.zeros(K, V, 6, device=dev, requires_grad=True)    # turn, height, roll, log distance, x, y; in spreads
        opt = torch.optim.Adam([{"params": [level], "lr": 0.6}, {"params": [free], "lr": 0.06}])
        plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 1.0 if i < steps * 0.6 else 0.25 if i < steps * 0.85 else 0.08)

        def cameras():
            R = _rotation((turns + free[..., 0] * SPREAD_TURN) * rad, (level[:, None] + free[..., 1] * SPREAD_HEIGHT) * rad,
                          free[..., 2] * SPREAD_ROLL * rad)
            d = distance * torch.exp(free[..., 3] * SPREAD_DISTANCE)
            # where the object's centre is in the camera; it is near, not exactly on, the outline's centre
            at = torch.stack([free[..., 4] * 0.1, free[..., 5] * 0.1, -d], -1)
            return R, at, d

        def misses(samples):
            R, at, d = cameras()
            t = torch.linspace(-0.62, 0.62, samples, device=dev)
            p = rays[None, :, :, None] * (d[..., None, None] + t)[..., None]                                  # K V N T 3
            world = torch.einsum("kvij,kvntj->kvnti", R, p - at[:, :, None, None])
            low = None
            for o in range(V - 1):
                j = other[:, o]
                q = torch.einsum("kvji,kvntj->kvnti", R[:, j], world) + at[:, j][:, :, None, None]
                depth = (-q[..., 2]).clamp_min(0.05)
                uv = torch.stack([q[..., 0], -q[..., 1]], -1) / depth[..., None] / halves[j][None, :, None, None, None]
                f = F.grid_sample(fields[j][:, None], uv.movedim(1, 0).reshape(V, K * N, samples, 2), padding_mode="border", align_corners=False)
                f = f.view(V, K, N, samples).movedim(0, 1) - (uv.abs() - 1).clamp_min(0).sum(-1) * halves[j][None, :, None, None]
                f = f * depth
                low = f if low is None else torch.minimum(low, f)
            return (-low.amax(-1)).clamp_min(0)                                                                # K V N

        def cost(samples):
            miss = misses(samples)
            # quadratic up close, linear for gross misses such as a badly cut out corner
            robust = torch.where(miss < 0.05, miss.square(), 0.1 * miss - 0.0025)
            prior = free[..., :4].square().sum((1, 2)) + 0.3 * free[..., 4:].square().sum((1, 2)) + ((level - 30) / 30).square() * 0.5
            return robust.mean((1, 2)) / TOLERANCE ** 2 * 6 * V + prior, miss

        for i in range(steps):
            opt.zero_grad()
            cost(40 if i < steps * 0.6 else 72)[0].sum().backward()
            opt.step()
            plan.step()
        with torch.no_grad():
            total, miss = cost(160)
            best = int(total.argmin())
            R, at, d = cameras()
            c2w = torch.eye(4, device=dev).repeat(V, 1, 1)
            c2w[:, :3, :3] = R[best]
            c2w[:, :3, 3] = -torch.einsum("vij,vj->vi", R[best], at[best])
            heights = level[best] + free[best, :, 1] * SPREAD_HEIGHT
            return c2w.cpu(), heights.tolist(), float(miss[best].square().mean().sqrt())
