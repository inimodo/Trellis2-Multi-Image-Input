"""Run with ComfyUI's Python: cd tests && COMFYUI=/path/to/ComfyUI python -m pytest"""
import math
import os
import sys
import types

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.environ.get("COMFYUI", os.path.join(ROOT, "..", "..")), ROOT]
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing(False)
from comfy.cli_args import args  # noqa: E402

if not torch.cuda.is_available():
    args.cpu = True
from phone_scan import align, conditioning, tone, views as V  # noqa: E402


def box_mesh(size=(0.9, 0.6, 0.35)):
    """An L-shaped block, so every side looks different."""
    def box(lo, hi):
        c = torch.tensor([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        f = torch.tensor([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        return c, f
    a, b = box((-.45, -.4, -.2), (.45, -.05, .2)), box((-.45, -.05, -.2), (-.1, .4, .05))
    return torch.cat([a[0], b[0]]), torch.cat([a[1], b[1] + 8])


def test_rig_matches_stock_node():
    from comfy_extras.nodes_trellis2 import _orbit_camera_to_world, _VIEW_AZIMUTHS
    az = [_VIEW_AZIMUTHS[n] for n in V.SLOTS]
    stock = _orbit_camera_to_world(az, [0.0] * 4, 2.5)
    ours = V.MESH_TO_WORLD @ torch.stack([V.orbit_c2w(a, 0, 2.5) for a in az])
    assert torch.allclose(stock, ours, atol=1e-5)


def test_conditioning_matches_stock_node(monkeypatch):
    import comfy.model_management
    import comfy_extras.nodes_trellis2 as nt
    from comfy.ldm.trellis2.model import compute_stage_proj_feats
    torch.manual_seed(0)
    monkeypatch.setattr(comfy.model_management, "load_model_gpu", lambda *a, **k: None)

    def dino(clip, image, out_device, want_patches=False):
        n = image.shape[0]
        feat = lambda s: torch.nn.functional.interpolate(image.movedim(-1, 1), size=(s, s)).repeat(1, 2, 1, 1)
        return {"batch_size": n, "global_512": image.mean((1, 2))[:, None], "global_1024": image.amax((1, 2))[:, None],
                "patches_512": feat(32), "patches_1024": feat(64), "composites": [i.movedim(-1, 0)[None] for i in image]}

    class Naf(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, img, lr, target, output):
            t = tuple(x // 8 for x in target)
            output.copy_(torch.nn.functional.interpolate(torch.nn.functional.interpolate(lr, size=t), size=target) + img.mean())

    monkeypatch.setattr(nt, "_dino_encode_batch", dino)
    clip = types.SimpleNamespace(naf=types.SimpleNamespace(model=Naf().requires_grad_(False)), patcher=None)
    imgs = torch.rand(3, 64, 64, 3)
    c2w = V.MESH_TO_WORLD @ torch.stack([V.orbit_c2w(a, e, d) for a, e, d in ((0, 0, 2), (80, 10, 2.4), (200, -5, 1.9))])
    fov = torch.tensor([0.5, 0.4, 0.6])
    stock = nt._build_pixal3d_conditioning(clip, imgs, c2w, fov, torch.ones(1), num_views=3).result
    ours = conditioning.build(clip, imgs, c2w, fov)
    coords = torch.cat([torch.zeros(200, 1, dtype=torch.int), torch.randint(0, 32, (200, 3), dtype=torch.int)], 1)
    for s, o in zip(stock, ours):
        assert torch.equal(s[0][0], o[0][0]) and torch.equal(s[0][1]["embeds"], o[0][1]["embeds"])
        assert torch.equal(s[0][1]["trellis2_proj_feats"], o[0][1]["trellis2_proj_feats"])
        for stage in ("shape_512", "shape_1024", "tex_1024"):
            a, b = (compute_stage_proj_feats(x[0][1]["proj_feat_pack"], stage, coords=coords, coord_resolution=32) for x in (s, o))
            assert torch.equal(a, b)


def test_scout_mesh_is_in_the_model_frame():
    from comfy_api.latest import Types
    from phone_scan.nodes import ScoutShape
    grid = torch.zeros(1, 64, 64, 64)
    grid[0, 48:60, 4:8, 30:34] = 1       # x high, y low, z centre
    v = ScoutShape.execute(Types.VOXEL(grid)).result[0].vertices[0]
    lo, hi = v.amin(0), v.amax(0)
    assert torch.allclose(lo, torch.tensor([48., 4., 30.]) / 64 - .5) and torch.allclose(hi, torch.tensor([60., 8., 34.]) / 64 - .5)


def test_prepare_centres_and_keeps_true_proportions():
    """A long object seen from above is long from its end and flat from its side: it must not be scaled to equal height."""
    photos = []
    for name, az, h, w, cx, cy in (("front", 0, 300, 60, 200, 700), ("left", 90, 120, 480, 420, 300)):
        mask = torch.zeros(1000, 800)
        mask[cy - h // 2:cy + h // 2, cx - w // 2:cx + w // 2] = 1
        photos.append((name, az, 0.0, torch.ones(1000, 800, 3) * 0.5, mask))
    b = V.prepare(photos, 28, 512)
    height = []
    for m in b["masks"]:
        ys, xs = torch.nonzero(m > 0.5, as_tuple=True)
        assert abs((ys.min() + ys.max()) / 2 - 255.5) < 3 and abs((xs.min() + xs.max()) / 2 - 255.5) < 3
        height.append(float(ys.max() - ys.min() + 1))
    assert abs(float(xs.max() - xs.min() + 1) - 512 / V.RIG_PAD) < 8         # the longest side fills the cube
    assert 2.2 < height[0] / height[1] < 2.8


def test_outlines_alone_give_the_camera_heights_and_distances():
    v, f = box_mesh()
    target = align.MeshTarget(v, f)
    truth, photos = {"front": (0, 38, 2.0), "left": (84, 33, 2.3), "back": (186, 42, 1.8), "right": (275, 36, 2.0)}, []
    focal = 512 / math.tan(0.35) / 1024 * math.sqrt(2) ** -1 * V.FULL_FRAME_DIAG
    for i, (name, cam) in enumerate(truth.items()):
        mask, _ = target.render(torch.linalg.inv(V.orbit_c2w(*cam))[None], 0.7, 1024)
        photos.append((name, 90.0 * i, 15.0, torch.zeros(1024, 1024, 3), mask[0, 0]))
    with torch.inference_mode():        # as ComfyUI runs its nodes
        b = V.prepare(photos, focal, 256, solve=True)
    scale = b["c2w"][:, :3, 3].norm(dim=1) / torch.tensor([c[2] for c in truth.values()])
    assert scale.max() / scale.min() < 1.1
    got = [V.camera_angles(c, b["level"]) for c in b["c2w"]]
    for (az, el, _), (true_az, true_el, _) in zip(got, truth.values()):
        assert abs(el - true_el) < 10 and abs((az - got[0][0] - true_az + 180) % 360 - 180) < 10


def test_front_view_is_canonical_and_level_undoes_the_tilt():
    c2w, turn = V.rebase_to_front(torch.stack([V.orbit_c2w(0, 30, 2), V.orbit_c2w(90, 30, 2)]))
    assert torch.allclose(c2w[0, :3, :3], torch.eye(3), atol=1e-6)
    az, el, d = V.camera_angles(c2w[1], turn.T)
    assert abs(az - 90) < 1e-3 and abs(el - 30) < 1e-3 and abs(d - 2) < 1e-4


def test_camera_info_renders_like_our_own_renderer():
    from comfy_extras.nodes_mesh_postprocess import _mesh_view_camera
    c2w = V.orbit_c2w(70, 25, 2.2)
    c2w[:3, :3] = c2w[:3, :3] @ align._rotation(torch.tensor([[0.03, -0.05, 0.2]]))[0]     # aimed off-centre, rolled
    eye, f, r, u, fov, ortho = _mesh_view_camera(V.to_camera_info(c2w, 0.5), torch.device("cpu"))
    for got, want in ((eye, c2w[:3, 3]), (f, -c2w[:3, 2]), (r, c2w[:3, 0]), (u, c2w[:3, 1])):
        assert torch.allclose(got, want, atol=1e-5)
    assert abs(fov - 0.5) < 1e-6 and ortho is None


@pytest.mark.parametrize("d_az,d_el,scale", [(15, -8, 1.15), (-20, 10, 0.9)])
def test_alignment_recovers_a_wrong_camera(d_az, d_el, scale):
    v, f = box_mesh()
    target = align.MeshTarget(v, f)
    true = V.orbit_c2w(90, 12, 2.4)
    mask, _ = target.render(torch.linalg.inv(true)[None], 0.5, 256)
    mask = mask[0, 0]
    got, before, after = align.fit_camera(target, mask[..., None].expand(-1, -1, 3), mask, V.orbit_c2w(90 + d_az, 12 + d_el, 2.4 * scale), 0.5, 25)
    cos = torch.nn.functional.cosine_similarity(got[:3, 3], true[:3, 3], dim=0)
    assert math.degrees(math.acos(min(1.0, float(cos)))) < 2.5
    assert after > 0.97 and after > before


def painted_ball(n=48):
    """A slightly flattened ball with blotchy colours: its outline says nothing about where a photo was taken from."""
    th, ph = torch.meshgrid(torch.linspace(0.01, math.pi - 0.01, n), torch.arange(2 * n) * math.pi / n, indexing="ij")
    v = torch.stack([th.sin() * ph.sin(), th.cos() * 0.8, th.sin() * ph.cos()], -1).view(-1, 3) * 0.45
    i, j = torch.meshgrid(torch.arange(n - 1), torch.arange(2 * n), indexing="ij")
    a, b = (i * 2 * n + j).flatten(), (i * 2 * n + (j + 1) % (2 * n)).flatten()
    f = torch.cat([torch.stack([a, a + 2 * n, b], 1), torch.stack([b, a + 2 * n, b + 2 * n], 1)])
    waves = torch.randn(3, 6, 3, generator=torch.Generator().manual_seed(1)) * 9
    c = 0.5 + 0.2 * torch.sin(torch.einsum("cwk,vk->vcw", waves, v)).sum(-1).clamp(-2, 2)
    return v, f, torch.cat([c, torch.ones(len(v), 1)], 1)


def test_alignment_uses_what_the_photos_share_when_outlines_cannot_tell():
    v, f, c = painted_ball()
    real, bare = align.MeshTarget(v, f, c), align.MeshTarget(v, f)
    true = torch.stack([V.orbit_c2w(a, 10, 2.4) for a in (0, 76, 180)])
    masks, colors = real.render(torch.linalg.inv(true), 0.5, 256)
    photos = [(colors[i, :3].movedim(0, -1) * (1.0, 0.7, 1.2)[i], masks[i, 0]) for i in range(3)]      # exposure drifts
    painted = bare.painted_by([photos[0], photos[2]], torch.linalg.inv(true[[0, 2]]), [0.5, 0.5])

    def error(target):
        got = align.fit_camera(target, *photos[1], V.orbit_c2w(90, 10, 2.4), 0.5, 25)[0]
        return math.degrees(math.acos(min(1.0, float(torch.nn.functional.cosine_similarity(got[:3, 3], true[1, :3, 3], dim=0)))))
    assert error(bare) > 8
    assert error(painted) < 3


def test_tone_match_removes_exposure_drift_but_keeps_detail():
    torch.manual_seed(0)
    albedo = 0.3 + 0.3 * torch.rand(1, 64, 64, 3).repeat_interleave(8, 1).repeat_interleave(8, 2)
    masks = torch.ones(2, 512, 512)
    gains = torch.tensor([[1.3, 1.1, 0.9], [0.8, 0.9, 1.0]])
    photos = tone.to_srgb(tone.to_linear(albedo) * gains[:, None, None])
    out, _ = tone.match(photos, masks, albedo.expand(2, -1, -1, -1), masks, relight=0.0)
    assert (photos[0] - photos[1]).abs().mean() > 0.05
    assert (out[0] - out[1]).abs().mean() < 0.01
    assert torch.corrcoef(torch.stack([out[0].flatten(), albedo[0].flatten()]))[0, 1] > 0.98


def test_remove_lighting_restores_brightness_but_keeps_the_photos_colour():
    torch.manual_seed(0)
    texture = 0.4 + 0.2 * torch.rand(1, 64, 64, 1).repeat_interleave(8, 1).repeat_interleave(8, 2).expand(-1, -1, -1, 3)
    masks = torch.ones(1, 512, 512)
    photo = tone.to_srgb(tone.to_linear(texture) * torch.tensor([0.5, 0.4, 0.4]))         # reddish object in a dim room
    luma = lambda x: float((tone.to_linear(x).mean((0, 1, 2)) * torch.tensor([0.2126, 0.7152, 0.0722])).sum())
    for relight, want in ((0.0, luma(photo)), (1.0, luma(texture))):
        out, gain = tone.match(photo, masks, texture, masks, relight=relight)
        assert abs(luma(out) / want - 1) < 0.05
        red, green, _ = tone.to_linear(out).mean((0, 1, 2))
        assert abs(red / green - 1.25) < 0.03 and abs(gain[0] / gain[1] - 1.25) < 0.05       # the photo's colour
        assert (out - tone.to_srgb(tone.to_linear(texture) * gain)).abs().mean() < 0.01      # and both agree


def test_a_saturated_object_does_not_tint_its_grey_parts():
    torch.manual_seed(0)
    grain = 0.85 + 0.3 * torch.rand(1, 64, 64, 1).repeat_interleave(8, 1).repeat_interleave(8, 2)
    red_photo, red_made = torch.tensor([0.60, 0.030, 0.020]), torch.tensor([0.55, 0.004, 0.012])     # the model's red differs a bit
    grey = torch.full((3,), 0.15)
    left = (torch.arange(512) < 400)[None, None, :, None]
    photo = tone.to_srgb(torch.where(left, red_photo, grey) * grain) .expand(2, -1, -1, -1)
    made = tone.to_srgb(torch.where(left, red_made, grey) * grain).expand(2, -1, -1, -1)
    masks = torch.ones(2, 512, 512)
    for relight in (0.0, 0.6, 1.0):
        out, gain = tone.match(photo, masks, made, masks, relight=relight)
        part = tone.to_linear(out)[:, :, 440:].mean((0, 1, 2))
        assert part.max() / part.min() < 1.05 and gain.max() / gain.min() < 1.05
