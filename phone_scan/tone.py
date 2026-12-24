"""Makes separately exposed photos agree with each other and with the generated texture before they are projected."""
import torch
import torch.nn.functional as F

from .align import masked_blur


def to_linear(x):
    return x.clamp(0, 1).pow(2.2)


def to_srgb(x):
    return x.clamp(0, 1).pow(1 / 2.2)


def erode(mask, pixels):
    """Shrinks [H,W] masks by some pixels and feathers the rim, so no background colour reaches the texture."""
    k = 2 * pixels + 1
    m = -F.max_pool2d(-mask[None, None], k, stride=1, padding=pixels)
    return F.avg_pool2d(m, k, stride=1, padding=pixels, count_include_pad=False)[0, 0] * m[0, 0]


def match(photos, masks, renders, render_masks, relight, work=512):
    """photos [V,S,S,3], masks [V,S,S]; renders of the generated texture from the same cameras at any resolution.

    Every photo is balanced against the same generated texture, which cancels exposure and white balance drift between
    shots. The average colour of the photos is kept. `relight` additionally swaps the photos' large-scale shading (lamp on
    one side, soft shadows) and overall brightness for the generated albedo's: a photo cannot tell a dark object from a
    dim room. All fine detail stays photographic.
    Returns the photos and the per-channel gain [3] (linear light) that brings the generated texture to the same balance."""
    size = lambda x: F.interpolate(x, size=(work, work), mode="area")
    logs, blurs, means = [], [], []
    for photo, mask, render, rmask in zip(photos, masks, renders, render_masks):
        m = (size(mask[None, None]) > 0.9).float() * (size(rmask[None, None]) > 0.9).float()
        p = size(to_linear(photo).movedim(-1, 0)[None])
        r = size(to_linear(render).movedim(-1, 0)[None])
        ratio = (r + 0.003).log() - (p + 0.003).log()
        if m.sum() < 64:
            m = torch.ones_like(m)
            ratio = torch.zeros_like(ratio)
        # clipped highlights and black gaps say nothing about the balance
        usable = m * ((p.amax(1, keepdim=True) < 0.95) & (p.amax(1, keepdim=True) > 0.01) & (r.amax(1, keepdim=True) > 0.01)).float()
        if usable.sum() < 64:
            usable = m
        means.append((ratio * usable).sum((0, 2, 3)) / usable.sum())
        blurs.append(masked_blur(ratio, usable + 1e-3 * m, work * 0.05))
    common = torch.stack(means).mean(0)
    brightness = relight * (common * torch.tensor([0.2126, 0.7152, 0.0722]).to(common)).sum()
    out = []
    for photo, mean, low in zip(photos, means, blurs):
        shading = (low - mean[None, :, None, None]).clamp(-1.0, 1.0)
        gain = ((mean - common + brightness)[None, :, None, None] + relight * shading).exp()
        gain = F.interpolate(gain, size=photo.shape[:2], mode="bilinear", align_corners=False)[0].movedim(0, -1)
        out.append(to_srgb(to_linear(photo) * gain))
    return torch.stack(out), (brightness - common).exp()
