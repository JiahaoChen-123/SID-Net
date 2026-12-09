# Copyright (c) 2026 SID-Net authors. MIT License.
"""Adaptive Brain-inspired Structure Perception (ABS).

Shallow-stage structural encoder for SAR imagery. Four oriented Gabor-like
depthwise filters produce directional responses; each response is locally
contrast-normalised, converted into a soft spike train by a two-step leaky
integrator with time-dependent thresholds, and laterally inhibited before the
four directions are fused. A difficulty-conditioned gate selects the top-k
cells that receive structural detail, and the detail is injected through a
bounded multiplicative modulation.

The branch is *residual by construction*: with a zero gate the output equals the
input exactly, so training never starts from a degraded representation.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["OrientedStructureBranch", "DifficultyGate", "ABSBlock", "ABSStage"]


def _orientation_kernel(k: int, theta: float) -> torch.Tensor:
    """Single oriented Gabor-like kernel of shape (1, 1, k, k)."""
    half = (k - 1) / 2
    ys, xs = torch.meshgrid(
        torch.arange(-half, half + 1), torch.arange(-half, half + 1), indexing="ij"
    )
    xr = xs * math.cos(theta) + ys * math.sin(theta)
    yr = -xs * math.sin(theta) + ys * math.cos(theta)
    sigma = k / 3.0
    g = torch.exp(-(xr**2 + (0.5 * yr) ** 2) / (2 * sigma**2)) * torch.cos(math.pi * xr / 2.0)
    g = g - g.mean()
    g = g / (g.abs().sum() + 1e-6)
    return g.view(1, 1, k, k)


class OrientedStructureBranch(nn.Module):
    """Log compression -> oriented filters -> soft spikes -> lateral inhibition."""

    def __init__(self, channels: int, n_orient: int = 4, k: int = 3, t_steps: int = 2,
                 lateral: bool = True, leak: float = 0.6, tau: float = 0.15,
                 theta0: float = 0.6, d_theta: float = 0.3):
        super().__init__()
        self.n_orient = int(n_orient)
        self.t_steps = int(t_steps)
        self.lateral = bool(lateral)
        self.tau = float(tau)
        self.theta0 = float(theta0)
        self.d_theta = float(d_theta)

        self.dir_convs = nn.ModuleList()
        for i in range(self.n_orient):
            conv = nn.Conv2d(channels, channels, k, padding=k // 2, groups=channels, bias=False)
            with torch.no_grad():
                conv.weight.copy_(
                    _orientation_kernel(k, math.pi * i / self.n_orient).repeat(channels, 1, 1, 1)
                )
            self.dir_convs.append(conv)
        self.dir_scale = nn.Parameter(torch.full((1,), 0.5))

        self.leak = nn.Parameter(torch.tensor(float(leak)))
        self.norm = nn.GroupNorm(8 if channels % 8 == 0 else 1, channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xl = torch.sign(x) * torch.log1p(x.abs())
        total = None
        for conv in self.dir_convs:
            d = conv(xl) * self.dir_scale
            mu = F.avg_pool2d(d, 7, 1, 3)
            var = F.avg_pool2d(d * d, 7, 1, 3) - mu * mu
            dn = (d - mu) / (var.clamp_min(1e-6).sqrt() + 1e-3)

            v = torch.zeros_like(dn)
            spikes = torch.zeros_like(dn)
            for t in range(self.t_steps):
                v = self.leak * v + dn
                spikes = spikes + torch.sigmoid((v - (self.theta0 + self.d_theta * t)) / self.tau)
            spikes = spikes / self.t_steps

            if self.lateral:
                spikes = spikes - F.avg_pool2d(spikes, 5, 1, 2)
            total = spikes if total is None else total + spikes

        return self.act(self.norm(total / self.n_orient))


class DifficultyGate(nn.Module):
    """Density / ambiguity heads, fused into a top-k sparse gate with STE."""

    def __init__(self, channels: int, topk: float = 0.15):
        super().__init__()
        self.topk = float(topk)
        self.dens = nn.Conv2d(channels, 1, 3, padding=1)
        self.amb = nn.Conv2d(channels, 1, 3, padding=1)
        self.gate = nn.Conv2d(2, 1, 3, padding=1)

    def forward(self, x: torch.Tensor):
        d_logit = self.dens(x)
        mx = F.avg_pool2d(x, 7, 1, 3)
        vx = F.avg_pool2d(x * x, 7, 1, 3) - mx * mx
        a_logit = self.amb(vx.clamp_min(0))

        g = torch.sigmoid(self.gate(torch.cat([torch.sigmoid(d_logit), torch.sigmoid(a_logit)], 1)))
        flat = g.flatten(1)
        kk = max(1, int(flat.shape[1] * self.topk))
        thr = flat.topk(kk, dim=1).values[:, -1].view(g.shape[0], 1, 1, 1)
        gate = (g >= thr).to(g.dtype) + (g - g.detach())  # straight-through estimator
        return gate, dict(d_logit=d_logit, a_logit=a_logit, gate=g)


class ABSBlock(nn.Module):
    """Bounded multiplicative injection of structural detail."""

    def __init__(self, channels: int, topk: float = 0.15, t_steps: int = 2):
        super().__init__()
        self.structure = OrientedStructureBranch(channels, t_steps=t_steps)
        self.gate = DifficultyGate(channels, topk=topk)
        self.proj = nn.Conv2d(channels, channels, 1, bias=True)
        nn.init.zeros_(self.proj.bias)
        # sigmoid(-4) ~= 0.018: the branch starts almost off but strictly positive
        self.alpha_raw = nn.Parameter(torch.tensor(-4.0))
        self.last_aux: dict | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.structure(x)

        mu = f.mean(dim=(2, 3), keepdim=True)
        sd = f.std(dim=(2, 3), keepdim=True).clamp_min(1e-5)
        detail = torch.tanh(self.proj((f - mu) / sd))
        detail = detail * x.detach().std(dim=(2, 3), keepdim=True).clamp_min(1e-3)

        gate, aux = self.gate(x)
        self.last_aux = aux
        s = torch.sigmoid(self.alpha_raw)  # strictly positive, bounded in (0, 1)
        return x * (1.0 + s * gate * detail)


class ABSStage(nn.Module):
    """A detector stage followed by ABS; drop-in replacement for a C3k2 stage.

    ``stage`` is any module mapping (B, C, H, W) -> (B, C, H, W), e.g. the
    Ultralytics ``C3k2`` block. Nothing in this class depends on Ultralytics.
    """

    def __init__(self, stage: nn.Module, channels: int, topk: float = 0.15, t_steps: int = 2):
        super().__init__()
        self.stage = stage
        self.abs = ABSBlock(channels, topk=topk, t_steps=t_steps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.abs(self.stage(x))

    @property
    def last_aux(self):
        return self.abs.last_aux
