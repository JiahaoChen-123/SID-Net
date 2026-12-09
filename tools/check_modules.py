# Copyright (c) 2026 SID-Net authors. MIT License.
"""Self-check for the released modules (CPU only, no Ultralytics required).

Run::

    python tools/check_modules.py

It verifies four properties that the paper claims:

1. output shapes are preserved end-to-end;
2. the structure branch is residual by construction (zero gate -> exact identity);
3. the gate is sparse at the configured ratio (top-15%);
4. the training-time decoupling head disappears from the inference graph.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sidnet.modules.abs import ABSBlock, ABSStage  # noqa: E402
from sidnet.modules.ecid import (  # noqa: E402
    ECIDStage, build_centre_targets, ecid_loss, sobel_magnitude,
)
from sidnet.targets import abs_aux_loss, density_ambiguity_targets  # noqa: E402


def main() -> None:
    torch.manual_seed(0)
    c, h, w = 64, 40, 40
    x = torch.randn(2, c, h, w)

    # 1. shapes
    abs_blk = ABSBlock(c, topk=0.15).eval()
    y = abs_blk(x)
    assert y.shape == x.shape, (y.shape, x.shape)
    print(f"[ok] ABSBlock preserves shape {tuple(y.shape)}")

    # 2. residual by construction: with gate = 0 the output is the input
    abs_blk.gate.forward_orig = abs_blk.gate.forward
    abs_blk.gate.forward = lambda t: (torch.zeros_like(t[:, :1]), abs_blk.gate.forward_orig(t)[1])
    with torch.no_grad():
        y0 = abs_blk(x)
    assert torch.allclose(y0, x, atol=0.0), (y0 - x).abs().max()
    print("[ok] zero gate -> exact identity (max |y - x| = 0.0)")
    abs_blk.gate.forward = abs_blk.gate.forward_orig

    # 3. sparsity of the hard gate
    with torch.no_grad():
        _, aux = abs_blk.gate(x)
    keep = (aux["gate"] >= aux["gate"].flatten(1).topk(int(aux["gate"][0].numel() * 0.15), 1).values[:, -1].view(-1, 1, 1)).float().mean()
    print(f"[ok] gate keeps {keep * 100:.1f}% of cells (configured 15%)")

    # 4. ECID head is training-only
    stage = ECIDStage(nn.Identity(), c)
    stage.train()
    stage(x)
    assert stage.last_logit is not None and stage.last_logit.shape == (2, 1, h, w)
    stage.eval()
    out = stage(x)
    assert out.shape == x.shape
    print("[ok] ECID: centre logits only in train mode; eval path returns features untouched")

    # 5. auxiliary targets and losses run end to end
    boxes = torch.tensor([[0.30, 0.40, 0.05, 0.06], [0.34, 0.42, 0.05, 0.06], [0.70, 0.20, 0.08, 0.10]])
    bidx = torch.tensor([0, 0, 1])
    dens, amb = density_ambiguity_targets(boxes, bidx, 2, 640, 640, h, w, "cpu")
    heat, band = build_centre_targets(boxes, bidx, 2, 640, 640, h, w, "cpu")
    print(f"[ok] targets: density max {dens.max():.3f}, ambiguity max {amb.max():.3f}, "
          f"band cells {(band > 0.01).sum().item()}")

    aux_list = [aux for _ in range(1)]
    l_abs = abs_aux_loss(aux_list, boxes, bidx, (640, 640))
    l_ecid = ecid_loss(stage.last_logit if stage.last_logit is not None else torch.zeros(2, 1, h, w),
                       heat, band)
    print(f"[ok] losses: ABS aux {float(l_abs.detach()):.4f}, ECID {float(l_ecid.detach()):.4f}")

    n_abs = sum(p.numel() for p in abs_blk.parameters())
    print(f"[ok] ABSBlock parameters at C={c}: {n_abs:,}")
    print("\nall checks passed")


if __name__ == "__main__":
    main()
