# Copyright (c) 2026 SID-Net authors. MIT License.
"""Edge-Conditioned Instance Decoupling (ECID).

Two adjacent ships whose centre distance is comparable to their own scale share
receptive fields, so their responses merge into one blob. ECID attacks the
*transition region* instead of the head output:

1. an edge-aware centre head reads ``[F, |Sobel(F)|]`` so that centre evidence is
   conditioned on hull outline consistency rather than on an isolated bright peak;
2. for every close pair a Gaussian band is placed at the midpoint of the pair,
   with bandwidth adapted to the pair distance, and the centre response inside
   that band is penalised.

Both terms are training-only: the feature path is untouched, so inference is
bit-identical to the baseline.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "sobel_magnitude",
    "EdgeCentreHead",
    "ECIDStage",
    "gaussian_radius",
    "build_centre_targets",
    "ecid_loss",
]

_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
_SOBEL_Y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)


def sobel_magnitude(x: torch.Tensor) -> torch.Tensor:
    """Fixed Sobel edge magnitude reduced to one channel (differentiable)."""
    b, c, h, w = x.shape
    wgt = torch.cat([_SOBEL_X, _SOBEL_Y], 0).to(dtype=x.dtype, device=x.device)
    g = F.conv2d(x, wgt.repeat(c, 1, 1, 1), padding=1, groups=c)
    # eps keeps the sqrt gradient finite at zero (otherwise NaN kills AMP steps)
    return g.pow(2).sum(1, keepdim=True).add(1e-6).sqrt()


class EdgeCentreHead(nn.Module):
    """1x1 centre head over ``[feature, edge magnitude]``; training-only."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels + 1, 1, 1)
        nn.init.constant_(self.conv.bias, -4.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.cat([x, sobel_magnitude(x)], 1))


class ECIDStage(nn.Module):
    """A detector stage with a training-only edge-aware centre head attached."""

    def __init__(self, stage: nn.Module, channels: int):
        super().__init__()
        self.stage = stage
        self.centre = EdgeCentreHead(channels)
        self.last_logit: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.stage(x)
        if self.training:
            self.last_logit = self.centre(y)
        return y


def gaussian_radius(h: float, w: float, min_overlap: float = 0.7) -> float:
    """CornerNet-style radius that keeps IoU above ``min_overlap``."""
    a1, b1, c1 = 1, h + w, w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (-b1 + (b1**2 - 4 * a1 * c1) ** 0.5) / (2 * a1)
    a2, b2, c2 = 4, 2 * (h + w), (1 - min_overlap) * w * h
    r2 = (-b2 + (b2**2 - 4 * a2 * c2) ** 0.5) / (2 * a2)
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (-b3 + (b3**2 - 4 * a3 * c3) ** 0.5) / (2 * a3)
    return max(1.0, min(r1, r2, r3))


def build_centre_targets(bboxes, batch_idx, bs, img_h, img_w, fh, fw, device,
                         band: str = "adaptive", sep_min_px: float = 40.0):
    """Gaussian centre heatmap and Gaussian repulsion band.

    Args:
        bboxes: normalised ``cx, cy, w, h`` in [0, 1], shape (N, 4).
        batch_idx: image index per box, shape (N,).
        band: ``"adaptive"`` (bandwidth from pair distance), ``"fixed"`` or ``"none"``.

    Returns:
        heat, band: each (B, 1, fh, fw) in [0, 1].
    """
    heat = torch.zeros(bs, 1, fh, fw, device=device, dtype=torch.float32)
    bnd = torch.zeros(bs, 1, fh, fw, device=device, dtype=torch.float32)
    if bboxes.numel() == 0:
        return heat, bnd

    sy, sx = img_h / fh, img_w / fw

    for i in range(bs):
        m = batch_idx == i
        if m.sum() == 0:
            continue
        b = bboxes[m]
        cx, cy = b[:, 0] * fw, b[:, 1] * fh

        for j in range(b.shape[0]):
            r = gaussian_radius(max(1.0, b[j, 3] * fh), max(1.0, b[j, 2] * fw))
            rr = max(1, int(3 * r))
            x0, x1 = max(0, int(cx[j] - rr)), min(fw, int(cx[j] + rr + 1))
            y0, y1 = max(0, int(cy[j] - rr)), min(fh, int(cy[j] + rr + 1))
            if x1 <= x0 or y1 <= y0:
                continue
            ys = torch.arange(y0, y1, device=device, dtype=torch.float32)[:, None]
            xs = torch.arange(x0, x1, device=device, dtype=torch.float32)[None, :]
            g = torch.exp(-((xs - cx[j]) ** 2 + (ys - cy[j]) ** 2) / (2 * r**2))
            heat[i, 0, y0:y1, x0:x1] = torch.maximum(heat[i, 0, y0:y1, x0:x1], g)

        if b.shape[0] > 1 and band != "none":
            size = torch.maximum(b[:, 2] * img_w, b[:, 3] * img_h)
            pts = torch.stack([cx * sx, cy * sy], 1)
            d = torch.cdist(pts, pts)
            d.fill_diagonal_(1e9)
            thr = torch.maximum(torch.full_like(d, sep_min_px), 1.2 * torch.maximum(size[:, None], size[None, :]))
            close = torch.triu(d < thr, diagonal=1)
            for p, q in close.nonzero(as_tuple=False).tolist():
                mxp, myp = (cx[p] + cx[q]) / 2, (cy[p] + cy[q]) / 2
                sigm = 2.0 if band == "fixed" else max(1.0, min(4.0, float(d[p, q]) / (2 * float(sx))))
                rr = int(3 * sigm)
                x0, x1 = max(0, int(mxp - rr)), min(fw, int(mxp + rr + 1))
                y0, y1 = max(0, int(myp - rr)), min(fh, int(myp + rr + 1))
                if x1 <= x0 or y1 <= y0:
                    continue
                ys = torch.arange(y0, y1, device=device, dtype=torch.float32)[:, None]
                xs = torch.arange(x0, x1, device=device, dtype=torch.float32)[None, :]
                g = torch.exp(-((xs - mxp) ** 2 + (ys - myp) ** 2) / (2 * sigm**2))
                bnd[i, 0, y0:y1, x0:x1] = torch.maximum(bnd[i, 0, y0:y1, x0:x1], g)

    return heat, bnd


def ecid_loss(logits, heat, band, lambda_c: float = 1.0, lambda_s: float = 0.2, warmup: float = 1.0):
    """Centre focal loss plus Gaussian-band separation penalty.

    Args:
        logits: (B, 1, H, W) raw centre logits.
        heat, band: targets from :func:`build_centre_targets`.
        warmup: scalar in [0, 1] that ramps the two weights during early training.
    """
    lc = float(lambda_c) * float(warmup)
    ls = float(lambda_s) * float(warmup)

    p = torch.sigmoid(logits.float().clamp(-8, 8)).clamp(1e-4, 1 - 1e-4)
    pos = (heat >= 0.999).float()
    pos_loss = -((1 - p) ** 2) * torch.log(p) * pos
    neg_loss = -((1 - heat) ** 4) * (p**2) * torch.log(1 - p) * (1 - pos)
    loss = lc * (pos_loss.sum() / pos.sum().clamp_min(1.0) + neg_loss.sum() / float(p.numel()))

    if band.sum() > 0:
        loss = loss + ls * (p * band).pow(2).sum() / band.sum().clamp_min(1e-6)
    return loss
