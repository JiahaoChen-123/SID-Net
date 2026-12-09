# Method

Notation: `F ∈ R^{C×H×W}` is a shallow feature map, `D` the density field, `A` the
neighbour-ambiguity field, `g` the fused gate, `s` the injection strength,
`λ_c, λ_s` the centre and separation weights.

## 1. Adaptive Brain-inspired Structure Perception (ABS)

### 1.1 Sign-preserving log compression

SAR imagery is dominated by a few strong scatterers; a linear contrast stretch
suppresses the weak hull edges that carry the structural evidence. We compress
the dynamic range while keeping the sign:

```
x_l = sign(x) · log(1 + |x|)
```

### 1.2 Oriented structural filtering

Four depthwise 3×3 Gabor-like kernels at 0°, 45°, 90°, 135° produce directional
responses `D_k = α_k (W_k * x_l)`, with a learnable scalar `α_k`. The kernels are
initialised analytically and then fine-tuned, so the branch starts from a
band-pass filter bank rather than from noise.

### 1.3 Local contrast normalisation

Coherent speckle modulates the absolute response level across the scene. Each
oriented response is standardised by its 7×7 local mean and standard deviation:

```
D̂_k = (D_k − μ₇(D_k)) / sqrt(σ²₇(D_k) + ε)
```

### 1.4 Soft spikes with time-dependent thresholds

Structure evidence must persist over time steps to count; an isolated bright
pixel should not. A two-step leaky integrator with increasing thresholds
implements this as a differentiable surrogate of spike emission:

```
v_t = α · v_{t−1} + D̂_k ,      θ_t = θ₀ + Δθ · t
z_t = σ((v_t − θ_t)/κ) ,       z_k = (1/T) Σ_t z_t
```

with `α = 0.6`, `θ₀ = 0.6`, `Δθ = 0.3`, `κ = 0.15`, `T = 2`. The sigmoid is used
instead of a hard step because a step is not differentiable; the release
therefore names it a *soft* spike, not a binary one.

There is no explicit reset term. With `T = 2` a reset would discard half of the
evidence, and the rising threshold already provides the adaptation that a
refractory period would give.

### 1.5 Lateral inhibition

```
z'_k = z_k − AvgPool₅(z_k)
```

Homogeneous regions lose their redundant response while outline differences
survive. The four inhibited directions are averaged, GroupNorm-ed and passed
through SiLU to give the structural response `f`.

### 1.6 Difficulty-conditioned gate

The gate is predicted from the feature itself, not from the image:

```
d = σ(W_d * F)                    density log-odds
a = σ(W_a * Var₇(F))              ambiguity log-odds
g = σ(W_g * [d, a])
```

`ĝ = 1[g ≥ τ_k] + (g − sg[g])` keeps the top `k = 15 %` of cells and passes
gradients straight through. The hard threshold makes the selection sparse; the
straight-through term keeps it trainable.

### 1.7 Bounded multiplicative injection

```
F' = F ⊙ (1 + s · ĝ · tanh(W f)) ,     s = σ(α_raw) ∈ (0, 1)
```

Three properties follow, and each one is a reason the additive form was rejected:

| Property | Consequence |
|---|---|
| **Bounded** | The contribution cannot exceed roughly one feature standard deviation, so the branch cannot dominate the representation. |
| **Identity at zero gate** | `ĝ = 0 ⇒ F' ≡ F`; early training is not degraded while the gate is still uninformative. |
| **Positive** | `s > 0`, so the branch cannot degenerate into a subtractive (high-pass) filter — the failure mode observed with an unbounded additive injection, where the learned scale went negative and the structure term cancelled the detection signal. |

## 2. Edge-Conditioned Instance Decoupling (ECID)

### 2.1 Why the transition region

Two ships with centre distance `d_ij` comparable to their own scale share
receptive fields after downsampling, so their responses merge. Penalising the
head output is too late and too coarse; the place to act is the region *between*
the two centres.

### 2.2 Edge-conditioned centre head

```
c = Conv₁ₓ₁([F', M_edge(F')]) ,   M_edge = sqrt(Σ_c (Sobel_c(F'))² + ε)
```

The `ε` inside the square root is required: without it the gradient of the
square root at zero is undefined and AMP steps produce NaNs. Conditioning on the
edge magnitude ties centre evidence to hull-outline consistency instead of an
isolated brightness peak.

### 2.3 Adaptive repulsion band

For every pair with `d_ij < max(δ₀, γ·max(w_i, w_j))`, a 2-D Gaussian band
`B_ij` is placed at the midpoint of the pair, with bandwidth derived from `d_ij`:

```
L_sep = Σ_{i<j} ‖ p ⊙ B_ij ‖² / Σ B_ij
```

Compared with a single-point penalty, the band covers the whole transition
region and is therefore robust to localisation error; compared with penalising
the full box, it leaves the interior response — the evidence that a ship is
there — untouched.

### 2.4 Schedule and inference

The centre term is a focal loss on a Gaussian heatmap; both auxiliary weights
ramp linearly over the first training steps so the detector converges before the
auxiliary constraints take effect. At inference the head and both losses are
removed: the forward graph is identical to the baseline, so ECID adds **zero**
deployment cost.

## 3. Joint objective

```
L = L_det + λ_d L_den + λ_a L_amb + λ_g L_gate + μ(t)(λ_c L_ctr + λ_s L_sep)
```

`μ(t)` is the ramp; all auxiliary weights are fixed across the ablation study and
were not tuned on the test split.

## 4. What the release does *not* claim

- The gate selects *where* detail is injected; it does not accelerate inference
  and does not reduce FLOPs.
- The ambiguity channel is a weak modulator in practice (measured mean
  `σ(α) ≈ 0.01–0.06`). The paper therefore describes the gate as
  density-conditioned with an ambiguity term, not as a dual-condition gate.
- The centre head localises hull centres for training; it is not a detector and
  is not used at inference.
