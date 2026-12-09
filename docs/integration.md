# Integration

The two stages wrap any `(B, C, H, W) → (B, C, H, W)` block, so nothing below is
specific to one YOLO variant. The snippet assumes an Ultralytics-style fork in
which `C3k2` is the bottleneck stage; substitute the equivalent block if your
backbone uses another one.

## 1. Drop the modules in

```
ultralytics/nn/modules/abs.py     <- sidnet/modules/abs.py
ultralytics/nn/modules/ecid.py    <- sidnet/modules/ecid.py
ultralytics/nn/modules/sidnet_targets.py  <- sidnet/targets.py
```

Export them from `ultralytics/nn/modules/__init__.py` so `parse_model` can
resolve the names.

## 2. Register the three stages

```python
# ultralytics/nn/modules/sidnet.py
import torch.nn as nn
from .block import C3k2
from .abs import ABSStage
from .ecid import ECIDStage


class C3k2ABS(C3k2):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True, topk=0.15):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        self.abs = ABSStage(nn.Identity(), c2, topk=topk)   # stage already applied

    def forward(self, x):
        return self.abs(super().forward(x))
```

Two details matter:

- Subclass `C3k2` and keep its signature, otherwise the Ultralytics parser will
  not insert the repeat count and the argument order shifts by one.
- Append the classes to `repeat_modules` **inside** `parse_model`, or use the
  same name pattern the fork already recognises. The `repeat_modules` set is a
  local `frozenset` in `ultralytics/nn/tasks.py`; add your classes to that
  literal, it cannot be patched from outside.

## 3. Model YAML

The paper's placement is one SID stage at P3 plus an extra P2 detection level:

```yaml
backbone:
  - [-1, 1, Conv, [64, 3, 2]]                  # 0  P1/2
  - [-1, 1, Conv, [128, 3, 2]]                 # 1  P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]          # 2
  - [-1, 1, Conv, [256, 3, 2]]                 # 3  P3/8
  - [-1, 2, C3k2ABS_ECID, [512, False, 0.25]]  # 4  <- SID stage
  - [-1, 1, Conv, [512, 3, 2]]                 # 5  P4/16
  - [-1, 4, A2C2f, [512, True, 4]]             # 6
  - [-1, 1, Conv, [1024, 3, 2]]                # 7  P5/32
  - [-1, 4, A2C2f, [1024, True, 1]]            # 8

head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 9
  - [[-1, 6], 1, Concat, [1]]                  # 10
  - [-1, 2, A2C2f, [512, False, -1]]           # 11
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 12
  - [[-1, 4], 1, Concat, [1]]                  # 13
  - [-1, 2, A2C2f, [256, False, -1]]           # 14  P3/8
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 15
  - [[-1, 2], 1, Concat, [1]]                  # 16
  - [-1, 2, A2C2f, [256, False, -1]]           # 17  P2/4
  - [14, 1, Conv, [256, 3, 2]]                 # 18
  - [[-1, 11], 1, Concat, [1]]                 # 19
  - [-1, 2, A2C2f, [512, False, -1]]           # 20  P4/16
  - [-1, 1, Conv, [512, 3, 2]]                 # 21
  - [[-1, 8], 1, Concat, [1]]                  # 22
  - [-1, 2, A2C2f, [1024, True]]               # 23  P5/32
  - [[17, 14, 20, 23], 1, Detect, [nc]]        # 24  Detect(P2, P3, P4, P5)
```

## 4. Attach the auxiliary losses

```python
aux = [m.last_aux for m in model.modules() if hasattr(m, "last_aux") and m.last_aux]
if aux:
    loss += abs_aux_loss(aux, batch["bboxes"], batch["batch_idx"], batch["img"].shape[-2:])

logits = [m.last_logit for m in model.modules() if getattr(m, "last_logit", None) is not None]
for lg in logits:
    heat, band = build_centre_targets(batch["bboxes"], batch["batch_idx"], bs, ih, iw,
                                      lg.shape[-2], lg.shape[-1], lg.device)
    loss += ecid_loss(lg, heat, band, lambda_c=1.0, lambda_s=0.2, warmup=min(1.0, step / 1230))
```

`warmup` ramps both auxiliary weights over roughly the first ten epochs
(1230 steps at 123 iterations per epoch). Do not skip it: applying the
separation penalty from step zero measurably slows detector convergence.

## 5. Porting to another YOLO variant

Only the stage placement changes. Two practical notes:

1. Put the SID stage where the feature map still has stride 8 — at stride 16 the
   band width in cells becomes too small to constrain anything.
2. If the host backbone uses a different bottleneck, wrap it instead of `C3k2`;
   `ABSStage` and `ECIDStage` take any module as their `stage` argument.
