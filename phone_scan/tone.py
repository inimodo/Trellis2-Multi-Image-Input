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


LUMA = (0.2126, 0.7152, 0.0722)


def match(photos, masks, renders, render_masks, relight, work=512):
    """photos [V,S,S,3], masks [V,S,S]; renders of the generated texture from the same cameras at any resolution.

    Every photo is balanced against the same generated texture, which cancels exposure and white balance drift between
    shots. The average colour of the photos is kept. `relight` additionally swaps the photos' large-scale shading (lamp on
    one side, soft shadows) and overall brightness for the generated albedo's: a photo cannot tell a dark object from a
    dim room. All fine detail stays photographic.
    Returns the photos and the per-channel gain [3] (linear light) that brings the generated texture to the same balance."""
    size = lambda x: F.interpolate(x, size=(work, work), mode="area")
    luma = torch.tensor(LUMA).to(photos).view(1, 3, 1, 1)
    level = lambda x: (x * luma).sum(1, keepdim=True)
    blurs, exposures, tints = [], [], []
    for photo, mask, render, rmask in zip(photos, masks, renders, render_masks):
        m = (size(mask[None, None]) > 0.9).float() * (size(rmask[None, None]) > 0.9).float()
        p = size(to_linear(photo).movedim(-1, 0)[None])
        r = size(to_linear(render).movedim(-1, 0)[None])
        exposure = (level(r) + 0.003).log() - (level(p) + 0.003).log()
        if m.sum() < 64:
            m = torch.ones_like(m)
            exposure = torch.zeros_like(exposure)
        # clipped highlights and black gaps say nothing about the balance
        usable = m * ((p.amax(1, keepdim=True) < 0.95) & (level(p) > 0.005) & (level(r) > 0.005)).float()
        if usable.sum() < 64:
            usable = m
        exposures.append((exposure * usable).sum() / usable.sum())
        blurs.append(masked_blur(exposure, usable + 1e-3 * m, work * 0.05))
        # White balance shows on greyish surfaces only. A red one has next to no green and blue, so their ratios there are
        # noise, and would tint everything grey on the object.
        grey = torch.ones_like(usable)
        for x in (p, r):
            low, high = x.amin(1, keepdim=True), x.amax(1, keepdim=True)
            grey = grey * ((low / high.clamp_min(1e-4) - 0.3) / 0.3).clamp(0, 1) * (low > 0.005)
        grey = grey * usable
        tint = ((r + 0.003).log() - (p + 0.003).log() - exposure) * grey
        tints.append((tint.sum((0, 2, 3)) / (grey.sum() + 0.01 * usable.sum())).clamp(-0.4, 0.4))
    exposures, tints = torch.stack(exposures), torch.stack(tints)
    out = []
    for photo, exposure, tint, low in zip(photos, exposures, tints, blurs):
        shading = (low - exposure).clamp(-1.0, 1.0)
        gain = (exposure + (relight - 1) * exposures.mean() + (tint - tints.mean(0)).view(1, 3, 1, 1) + relight * shading).exp()
        gain = F.interpolate(gain, size=photo.shape[:2], mode="bilinear", align_corners=False)[0].movedim(0, -1)
        out.append(to_srgb(to_linear(photo) * gain))
    return torch.stack(out), ((relight - 1) * exposures.mean() - tints.mean(0)).exp()
