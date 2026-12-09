# Copyright (c) 2026 SID-Net authors. MIT License.
"""Auxiliary targets and losses for the structure branch.

Density ``D`` is the unit-amplitude Gaussian kernel density of ship centres: a
unit kernel keeps the target scale-consistent across sparse and dense scenes,
whereas per-image normalisation would make the same ship look "denser" in a
sparse image. Ambiguity ``A = exp(-d_min / tau)`` encodes how easily a ship can
be confused with its nearest neighbour.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["density_ambiguity_targets", "abs_aux_loss"]


def _gaussian_kernel(sigma: float, device, dtype) -> torch.Tensor:
    r = int(3 * sigma)
    ax = torch.arange(-r, r + 1, device=device, dtype=dtype)
    g = torch.exp(-(ax**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def _splat(centres: torch.Tensor, values: torch.Tensor, h: int, w: int, device, dtype) -> torch.Tensor:
    """Bilinear splat of per-centre values onto an h x w grid."""
    out = torch.zeros(h * w, device=device, dtype=dtype)
    if centres.numel() == 0:
        return out.view(1, 1, h, w)
    cx = centres[:, 0].clamp(0, max(w - 1.001, 0))
    cy = centres[:, 1].clamp(0, max(h - 1.001, 0))
    x0, y0 = cx.floor(), cy.floor()
    wx, wy = cx - x0, cy - y0

    def idx(yy, xx):
        return yy.long() * w + xx.long()

    out.index_add_(0, idx(y0, x0), values * (1 - wx) * (1 - wy))
    out.index_add_(0, idx(y0, x0 + 1), values * wx * (1 - wy))
    out.index_add_(0, idx(y0 + 1, x0), values * (1 - wx) * wy)
    out.index_add_(0, idx(y0 + 1, x0 + 1), values * wx * wy)
    return out.view(1, 1, h, w)


def density_ambiguity_targets(bboxes, batch_idx, bs, img_h, img_w, fh, fw, device,
                              sigma: float = 1.5, tau_px: float = 0.0):
    """Unit-amplitude density and neighbour-proximity ambiguity targets.

    Args:
        bboxes: normalised ``cx, cy, w, h``, shape (N, 4).
        tau_px: decay length in pixels; ``0`` uses ``max(16, 0.1 * min(H, W))``.
    """
    dtype = torch.float32
    dens = torch.zeros(bs, 1, fh, fw, device=device, dtype=dtype)
    amb = torch.zeros(bs, 1, fh, fw, device=device, dtype=dtype)
    if bboxes.numel() == 0:
        return dens, amb

    stride_y, stride_x = img_h / fh, img_w / fw
    tau = tau_px if tau_px > 0 else max(16.0, 0.1 * min(img_h, img_w))
    kern = _gaussian_kernel(sigma, device, dtype)
    pad = kern.shape[-1] // 2

    for i in range(bs):
        m = batch_idx == i
        if m.sum() == 0:
            continue
        cx, cy = bboxes[m, 0] * fw, bboxes[m, 1] * fh
        pts = torch.stack([cx * stride_x, cy * stride_y], 1)
        if pts.shape[0] > 1:
            d = torch.cdist(pts, pts)
            d.fill_diagonal_(1e9)
            dmin = d.min(1).values
        else:
            dmin = torch.full((1,), 1e9, device=device, dtype=dtype)
        a = torch.exp(-dmin / tau)
        dens[i] = F.conv2d(_splat(torch.stack([cx, cy], 1), torch.ones_like(cx), fh, fw, device, dtype),
                           kern, padding=pad)
        amb[i] = F.conv2d(_splat(torch.stack([cx, cy], 1), a, fh, fw, device, dtype), kern, padding=pad)

    return dens.clamp_(0, 1), amb.clamp_(0, 1)


def abs_aux_loss(aux_list, bboxes, batch_idx, img_hw, lambda_d: float = 0.05,
                 lambda_a: float = 0.05, lambda_g: float = 0.02,
                 pos_weight_d: float = 20.0, pos_weight_a: float = 10.0):
    """BCE on density / ambiguity heads plus an L1-style gate sparsity penalty.

    Args:
        aux_list: list of dicts produced by :class:`sidnet.modules.abs.ABSBlock`
            (keys ``d_logit``, ``a_logit``, ``gate``).
    """
    if not aux_list:
        return None

    img_h, img_w = img_hw
    bs = aux_list[0]["d_logit"].shape[0]
    device = aux_list[0]["d_logit"].device
    total = None

    for aux in aux_list:
        d_logit, a_logit, g = aux["d_logit"], aux["a_logit"], aux["gate"]
        if d_logit.shape[-2] > 80:  # bound activation memory at batch 32
            sc = d_logit.shape[-2] // 80
            d_logit = F.avg_pool2d(d_logit.float(), sc)
            a_logit = F.avg_pool2d(a_logit.float(), sc)
        fh, fw = d_logit.shape[-2:]
        dens_t, amb_t = density_ambiguity_targets(
            bboxes, batch_idx, bs, img_h, img_w, fh, fw, device
        )
        bce = F.binary_cross_entropy_with_logits
        term = lambda_d * bce(d_logit, dens_t.to(d_logit.dtype),
                              pos_weight=torch.tensor([pos_weight_d], device=device, dtype=d_logit.dtype))
        term = term + lambda_a * bce(a_logit, amb_t.to(a_logit.dtype),
                                     pos_weight=torch.tensor([pos_weight_a], device=device, dtype=a_logit.dtype))
        term = term + lambda_g * g.mean()
        total = term if total is None else total + term

    return total
