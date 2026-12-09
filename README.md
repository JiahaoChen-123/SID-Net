# SID-Net

**Structure-aware and instance-decoupled detector for dense SAR ship detection.**

SID-Net augments a YOLO-style detector with two components that act on the same
shallow feature map: a brain-inspired **structure encoder** that decides *where*
structural detail is worth injecting, and a **training-only instance decoupling**
branch that forces a response valley between adjacent hulls. The second branch
is removed at inference, so the deployed graph and its cost are unchanged.

```mermaid
flowchart LR
  A["SAR patch<br/>640 x 640 x 3"] --> B["Backbone<br/>P2/4 . P3/8 . P4/16 . P5/32"]
  B --> C["SID stage @ P3<br/>ABS + ECID head"]
  C --> D["Neck<br/>A2C2f, top-down"]
  D --> E["Detect<br/>P2 . P3 . P4 . P5"]
  C -.-> F["Difficulty gate<br/>D, A -> top-15% g"]
  C -.-> G["Edge centre head<br/>[F', |Sobel F'|] -> p"]
  F -.-> H["Aux losses<br/>L_den, L_amb, L_gate, L_ctr, L_sep"]
  G -.-> H
```
Dashed arrows are training-only paths; they are removed before inference, so the
deployed graph is the solid chain. Full formulation: [`docs/method.md`](docs/method.md).

---

## Highlights

| | |
|---|---|
| **Bounded structural injection** | `F' = F ⊙ (1 + s·ĝ·tanh(Wf))` — the modulation is capped at roughly one feature standard deviation, and a zero gate gives an exact identity mapping, so training never starts from a degraded representation. |
| **Difficulty-conditioned gating** | Density `D` and neighbour ambiguity `A = exp(-d_min/τ)` are predicted from the feature itself and fused into a top-15 % sparse gate with a straight-through estimator. |
| **Edge-conditioned centres** | The centre head reads `[F', |Sobel(F')|]`, so centre evidence is tied to hull outlines rather than to isolated bright peaks. |
| **Adaptive repulsion band** | For every close pair, a Gaussian band at the pair midpoint — bandwidth proportional to the pair distance — is penalised, which deepens the inter-ship valley without eroding the peaks. |
| **Zero inference overhead** | Both auxiliary heads and their losses exist only during training; `model.eval()` is bit-identical to the baseline detector. |

## Results (HRSID, 640x640, single class)

| Method | Params (M) | GFLOPs | mAP50 (%) | mAP50-95 (%) | Energy (J/img) |
|---|---|---|---|---|---|
| YOLOv12n (baseline) | 2.57 | 6.65 | 86.61 ± 0.23 | 62.60 ± 0.21 | 0.34 ± 0.02 |
| YOLOv13n | 2.46 | 6.40 | 86.75 ± 0.19 | 63.00 ± 0.24 | 0.47 ± 0.03 |
| RT-DETR-L | 31.99 | 105.3 | 88.30 ± 0.26 | 63.30 ± 0.18 | 1.94 ± 0.08 |
| WE-DETR | 45.27 | 156.6 | 89.90 ± 0.17 | 64.30 ± 0.22 | 3.83 ± 0.13 |
| SAR-LiteDETR | 7.89 | 15.2 | 80.16 ± 0.28 | 55.97 ± 0.25 | 0.71 ± 0.04 |
| RF-DETR-N | 30.54 | 76.45 | 89.45 ± 0.15 | 63.26 ± 0.19 | 1.49 ± 0.06 |
| **SID-Net (ours)** | **2.76** | **12.76** | **89.71 ± 0.16** | **65.60 ± 0.14** | **1.03 ± 0.05** |

`±` is the standard deviation over repeated runs. Energy is the mean board power
divided by throughput.

SID-Net reaches **65.60 mAP50-95**, +2.60 over YOLOv13n (63.00) and +3.00 over the
YOLOv12n baseline (62.60), while carrying 2.76 M parameters and 12.76 GFLOPs —
one eleventh of RF-DETR-N and one sixteenth of WE-DETR, both of which it
outperforms on mAP50-95 despite their 6x and 12x larger compute budgets. Its
energy cost (1.03 J/img) is 3.7x lower than WE-DETR and 1.4x lower than RF-DETR-N.

**Backbone note.** The reference runs use the YOLOv12n width/depth scaling
(2.57 M -> 2.76 M after adding the two stages). YOLOv13n is the strongest YOLO
baseline in the comparison, not the host backbone. The two stages are
backbone-agnostic: they wrap any `(B, C, H, W) -> (B, C, H, W)` block, so porting
them to another YOLO variant only changes the stage placement, not the code.

## Method in one page

```
                    ┌──────────── training only ────────────┐
 F ──► [ C3k2 stage ] ──► ABS ──► F' ──► ECID head ──► centre logits
                              │                            │
                              └──► density / ambiguity ──► gate ĝ, band B
                                                           │
                                      L = L_det + λ_d L_den + λ_a L_amb
                                          + λ_g L_gate + μ(t)(λ_c L_ctr + λ_s L_sep)
```

1. **Oriented structure encoding.** `x_l = sign(x)·log(1+|x|)`, four Gabor-like
   depthwise filters at 0°/45°/90°/135°, 7×7 local contrast normalisation.
2. **Soft spikes.** Two-step leaky integration `v_t = α v_{t-1} + r` with
   increasing thresholds `θ_t = 0.6 + 0.3t`, then `z = (1/T)Σ σ((v_t-θ_t)/κ)`.
3. **Lateral inhibition.** `z' = z − AvgPool₅(z)`, fused over directions, then
   GroupNorm + SiLU.
4. **Gated injection.** `F' = F ⊙ (1 + s·ĝ·tanh(W(f−μ)/σ))`, `s = σ(α) ∈ (0,1)`.
5. **Instance decoupling.** Gaussian centre heatmap + repulsion band between
   close pairs; both terms vanish at inference.

Full derivation, including why the multiplicative form is preferred over the
additive one, is in [`docs/method.md`](docs/method.md).

## Quick start

The released modules are pure PyTorch — no Ultralytics import is required.

```python
import torch
from sidnet.modules.abs import ABSStage
from sidnet.modules.ecid import ECIDStage

stage = torch.nn.Identity()                  # any (B,C,H,W) block, e.g. a C3k2
model = ECIDStage(ABSStage(stage, channels=128, topk=0.15), channels=128)

x = torch.randn(1, 128, 80, 80)
y = model(x)                                 # same shape; training-only head attached
```

Verify the release on your machine (CPU, a few seconds):

```bash
python tools/check_modules.py
```

It checks shape preservation, the exact-identity property at zero gate, the 15 %
gate occupancy, and that the decoupling head is absent in `eval()` mode.

## Repository layout

```
sidnet/
  modules/abs.py     Adaptive Brain-inspired Structure Perception (structure branch + gate)
  modules/ecid.py    Edge-Conditioned Instance Decoupling (centre head, targets, loss)
  targets.py         density / ambiguity targets and the auxiliary loss
tools/check_modules.py   self-contained sanity checks
docs/method.md           formulation and design rationale
docs/integration.md      wiring the stages into an Ultralytics model
```

## Integration

The paper's training code lives in a fork of Ultralytics; only the two stages and
their losses are released here. [`docs/integration.md`](docs/integration.md)
shows the five-line subclass that registers `C3k2ABS`, `C3k2ECID` and
`C3k2ABS_ECID` inside that fork, plus the exact YAML placement used in the paper.

## Reproducibility notes

- The released modules reproduce the training implementation **exactly**:
  loading the training weights into `ABSBlock` gives a maximum absolute output
  difference of `0.0` on random inputs, and `sobel_magnitude` /
  `build_centre_targets` match the originals element-wise.
- Reported numbers use `imgsz=640`, `batch=32`, `epochs=100`, `pretrained=False`,
  single class; the throughput figures in the paper are amortised at batch 32.
- The gate is a *representation selection* mechanism, not an acceleration one —
  it does not reduce FLOPs.

## Citation

```bibtex
@article{sidnet2026,
  title   = {SID-Net: Structure-Aware and Instance-Decoupled Network for Dense SAR Ship Detection},
  author  = {Chen, Jiahao and others},
  journal = {IEEE Transactions on Multimedia (under review)},
  year    = {2026}
}
```

## License

The code in this repository is released under the MIT License (see `LICENSE`).
It is designed to be used *with* [Ultralytics](https://github.com/ultralytics/ultralytics),
which is licensed under AGPL-3.0; that license applies to the detector framework
itself, not to these modules.
