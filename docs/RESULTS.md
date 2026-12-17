# Results

See [follow-up diagnostics](DIAGNOSTICS.md) for the fixed-weight λ sweep, linear fusion, map voting and Apollo exposure checks. The [table generators](../paper/README.md) reproduce the original tables from saved results.

Test set: 3 unseen scenes, 150 database images and 1,050 queries each (3,150 queries in total). A query
is correct if a retrieved database image lies within 10 m and 60° of heading.

## Main comparison (Recall %, test)

| Method | Dim. | R@1 | R@5 | R@10 | C0 | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CosPlace-R50 (zero-shot) | 512 | 26.8 | 50.3 | 60.8 | 66.9 | 35.8 | 17.6 | 24.9 | 17.6 | 10.4 | 14.4 |
| EigenPlaces-R50 (zero-shot) | 2048 | 28.1 | 53.0 | 64.1 | 64.9 | 34.2 | 17.1 | 25.3 | 22.2 | 15.6 | 17.1 |
| DINOv2-SALAD (zero-shot) | 8448 | 35.8 | 65.4 | 77.7 | 66.4 | 46.7 | 21.3 | 31.6 | 35.8 | 24.9 | 24.0 |
| GeM, lunar-trained | 1280 | 31.5 ± 0.4 | 64.7 ± 0.3 | 79.4 ± 0.2 | 55.0 | 34.8 | 19.8 | 35.3 | 30.1 | 25.1 | 20.3 |
| NetVLAD, lunar-trained | 8448 | 58.2 ± 0.7 | 86.6 ± 0.4 | 94.6 ± 0.2 | 79.0 | 67.5 | 46.1 | 65.2 | 56.0 | 48.3 | 45.6 |
| SALAD (λ=1), lunar-trained | 8448 | 59.4 ± 0.7 | 87.3 ± 0.7 | 94.8 ± 0.2 | 77.6 | 68.4 | 46.4 | 65.4 | 58.6 | 52.7 | 46.7 |
| OT, λ ≈ 0.5 (reference head), lunar-trained | 8448 | 59.8 ± 0.8 | 87.3 ± 0.5 | 94.6 ± 0.2 | 79.3 | 69.0 | 44.4 | 67.3 | 60.4 | 54.7 | 43.7 |

Per-condition columns give R@1. Conditions: C0 same Sun as the database (az 135°, el 30°); C1 el 15°;
C2 el 6°; C3 el 60°; C4 az +90°; C5 az +180°; C6 az +180° and el 8°.

### Joint backbone fine-tuning (GPU)

The last four DINOv2 blocks are trained together with the head (`src/train_ft.py`, 1000 steps, backbone
learning rate 1e-4 selected on the validation scene; mean ± std over 3 seeds, NVIDIA Tesla P40).

| Method | Dim. | R@1 | R@5 | R@10 | C0 | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GeM, fine-tuned | 1280 | 50.7 ± 3.2 | 81.4 ± 2.0 | 90.2 ± 1.5 | 65.2 | 55.1 | 37.2 | 57.3 | 51.6 | 48.1 | 40.6 |
| NetVLAD, fine-tuned | 8448 | **76.4 ± 0.7** | **94.3 ± 0.1** | **97.6 ± 0.2** | 91.6 | 85.3 | 63.0 | 86.1 | 78.9 | 71.8 | 58.1 |
| SALAD (λ=1), fine-tuned | 8448 | 73.5 ± 0.5 | 94.0 ± 0.2 | 97.4 ± 0.2 | 88.5 | 80.1 | 57.7 | 83.0 | 76.4 | 71.3 | 57.6 |
| λ=0 OT head, fine-tuned | 8448 | 73.1 ± 1.1 | 93.3 ± 0.4 | 97.2 ± 0.1 | 87.4 | 81.2 | 57.4 | 83.0 | 74.7 | 70.6 | 57.8 |
| OT, λ ≈ 0.5 (reference head), fine-tuned | 8448 | 71.3 ± 1.2 | 93.0 ± 0.4 | 97.1 ± 0.3 | 87.9 | 80.4 | 54.4 | 79.5 | 71.2 | 69.8 | 56.3 |

- Fine-tuning gains (R@1): GeM +19.2, NetVLAD +18.2, SALAD +14.1, reference head +11.5 (95% CI [9.7, 13.4]).
- Paired differences: NetVLAD − SALAD +2.9 [+1.6, +4.1]; reference head − SALAD −2.2 [−3.4, −0.9];
  λ=0 − reference head +1.8 [+0.4, +3.1]. See the assignment-family table below: fixed λ values lie within 1.5
  points, a trainable λ ends where it starts, and NetVLAD-style residual aggregation (bundling centroid subtraction, ℓ₂-normalised reduced features, linear scoring over reduced features, and k-means initialisation) is best.
- All confidence intervals are 95% paired bootstraps over the 450 test places (each place resampled with its
  seven queries), as in the paper.
- Global–local fusion on the fine-tuned Galatea (3 seeds): +3.1 ± 0.4 (FGW, R@1 74.5 ± 0.8),
  +3.3 ± 0.6 (MNN + MAGSAC++). Fine-tuned NetVLAD + FGW fusion (3 seeds): **R@1 78.8 ± 0.5**, R@5 95.3
  (fusion gain +2.4 ± 0.2; MNN + MAGSAC++ +1.9 ± 0.2).
- Single-illumination training with fine-tuning: Galatea 51.2 (−21.5 vs. seed-0 reference 72.8; hard 24.7 vs. 60.9),
  SALAD 54.0.
- Backbone learning-rate sweep (validation R@1, Galatea seed 0): 1e-5: 68.4, 3e-5: 70.4, **1e-4: 76.6**,
  3e-4: 68.9, 1e-3: 18.4.

### The assignment family (GPU, 3 seeds each)

| Assignment | Frozen R@1 | Frozen hard | Fine-tuned R@1 | Fine-tuned hard |
|---|---|---|---|---|
| λ=0, dust-bin | 60.1 ± 0.9 | 48.1 | 73.1 ± 1.1 | 61.9 |
| λ=0, no dust-bin | 60.3 ± 1.0 | 48.9 | 71.9 ± 1.4 | 61.2 |
| λ=0.25 | 60.0 ± 1.1 | 48.1 | 73.0 ± 1.4 | 62.4 |
| λ=0.5 | 59.4 ± 0.9 | 47.3 | 72.0 ± 0.8 | 60.7 |
| λ=0.75 | 58.6 ± 1.0 | 47.2 | 73.3 ± 0.1 | 61.6 |
| λ=1 (SALAD), dust-bin | 59.6 ± 0.4 | 48.7 | 73.5 ± 0.5 | 62.2 |
| λ=1, no dust-bin | 55.8 ± 1.5 | 44.1 | 74.4 ± 0.9 | 62.9 |
| trainable λ, init. 0.1 (ends 0.10) | 59.7 ± 1.5 | 48.1 | 71.5 ± 0.7 | 59.9 |
| trainable λ, init. 0.5, reference head (ends 0.50 / 0.52) | 59.5 ± 1.3 | 47.4 | 71.3 ± 1.2 | 60.1 |
| trainable λ, init. 0.9 (ends 0.90 / 0.91) | 59.1 ± 0.7 | 48.4 | 74.2 ± 0.8 | 62.7 |
| 100× lr on λ, z, init. 0.1 (ends 0.12–0.27) | 60.4 ± 1.1 | 48.9 | – | – |
| 100× lr on λ, z, init. 0.5 (ends 0.69–0.83) | 59.1 ± 1.2 | 47.6 | – | – |
| 100× lr on λ, z, init. 0.9 (ends 0.97–0.98) | 60.1 ± 0.4 | 49.1 | – | – |
| NetVLAD (residual, k-means) | 57.8 ± 0.7 | 46.3 | 76.4 ± 0.7 | 64.3 |

The OT rows share SALAD's aggregation and differ only in the assignment. Paired differences (95% CI):
without vs. with dust-bin at λ = 0: frozen +0.1 [−0.6, +0.8], fine-tuned −1.2 [−2.4, −0.0]; at λ = 1:
frozen −3.8 [−5.1, −2.4], fine-tuned +0.8 [−0.4, +2.1]. Trainable λ from 0.5 vs. fixed λ = 0.5: frozen +0.2 [−0.4, +0.7],
fine-tuned −0.6 [−1.9, +0.6]. Fine-tuned, trainable λ from 0.9 vs. from 0.5: +2.8 [+1.5, +4.1]; from 0.1 vs. fixed
λ = 0: −1.6 [−2.8, −0.4]. Fine-tuned NetVLAD vs. λ = 0 without dust-bin: +4.5 [+3.1, +5.8].

The default schedule leaves λ near its initial value. A higher learning rate moves λ upward without reaching a shared value across runs. This observation does not establish that the loss is flat.

### Why fusion works (Galatea seed 0, % of test queries)

Local-only ranking with FGW rescues 15.0% of queries but breaks 16.0%; fused, it rescues 7.6% and breaks 2.4%
(frozen stage 1). With the fine-tuned stage 1, local-only ranking breaks 17.6–21.0% and fusion 1.8–3.0%.
Overrides that break a correct result overturn a median global margin of 0.106, twice that of rescues (0.050).

### Cross-hardware reproduction of the frozen-backbone runs

Re-running all frozen-backbone experiments on GPUs (features re-extracted on the GPU; the zero-shot baselines
reproduce exactly) gives, over 5 seeds: GeM 32.3 ± 1.1, NetVLAD 58.1 ± 0.6, SALAD 60.0 ± 0.6, Galatea
59.7 ± 1.0, λ=0 60.1 ± 0.9 (3 seeds) — all within one standard deviation of the CPU numbers above.
GPU results are in `results/gpu/` (results.json, re-ranking scores and logs).

## Stage-2 re-ranking (top-10 Galatea seed-0 candidates, test)

`Local` sorts candidates by the local score only. `Fused` uses s = s_g + β·s_ℓ/(s_ℓ+κ), with β and κ tuned
on the validation scene.

| Local scorer | Local R@1 | Fused R@1 | Fused R@5 | β | κ |
|---|---|---|---|---|---|
| MNN | 59.2 | 66.0 | 89.5 | 1 | 80 |
| MNN + MAGSAC++ | 62.4 | 67.2 | 90.0 | 8 | 640 |
| OT, appearance only | 57.0 | 65.8 | 90.4 | 0.5 | 20 |
| OT + MAGSAC++ | 61.0 | 63.0 | 88.6 | 0.5 | 20 |
| LightGlue | 57.5 | 65.3 | 89.6 | 1 | 160 |
| LightGlue + MAGSAC++ | 60.0 | 65.7 | 89.8 | 4 | 640 |
| Partial FGW (ours) | 59.8 | 66.0 | 90.1 | 1 | 80 |
| Partial FGW + MAGSAC++ | 63.0 | 63.8 | 88.7 | 0.5 | 20 |

Global ranking alone gives R@1 60.8 / R@5 88.0. Across the three stage-1 seeds, fusion adds +6.3 ± 0.8
(FGW), +6.9 ± 0.4 (MNN + MAGSAC++) and +5.2 ± 0.6 (MNN) points of R@1.

## Ablations (test R@1 %)

| Variant | Seeds | R@1 | Hard (C2, C5, C6) |
|---|---|---|---|
| λ = 0 (softmax + dust-bin) | 3 | 59.9 | 48.4 |
| λ = 0.25 | 1 | 60.7 | 48.1 |
| λ trainable from 0.5 (λ̄ = 0.50) | 3 | 59.8 | 47.6 |
| λ trainable, 25× lr on λ, z (λ̄ = 0.56) | 1 | 60.3 | 47.3 |
| λ = 0.75 | 1 | 59.2 | 48.2 |
| λ = 1 (balanced) | 3 | 59.4 | 48.6 |
| no dust-bin | 1 | 62.1 | 49.3 |
| L = 1 Sinkhorn iteration | 1 | 59.9 | 46.6 |
| L = 10 | 1 | 60.7 | 47.7 |
| m = 16 clusters | 1 | 57.7 | 45.9 |
| m = 32 clusters | 1 | 61.1 | 47.9 |
| single-illumination training | 1 | 47.3 | 27.6 |
| SALAD, single-illumination training | 1 | 46.9 | 28.5 |

## Dust-bin analysis (test images, seed-0 heads)

- SALAD (balanced): 83.3% of token mass goes to the dust-bin. Its correlation with the sky fraction is ρ = 0.63, and the coefficient of variation of cluster mass is 0.18.
- Reference head (λ ≈ 0.5): 0.4% goes to the dust-bin, and the coefficient of variation of cluster mass is 6.4. Retrieval accuracy is identical, as Proposition 4 predicts.

## Run time (2-core CPU, no GPU)

| Component | ms |
|---|---|
| DINOv2 ViT-B/14, 210×280 image | 227.8 |
| SuperPoint, 320×240 image | 139.7 |
| GeM head | 2.9 |
| NetVLAD head | 1.8 |
| SALAD head | 3.0 |
| OT head, λ = 0.5 | 3.0 |
| OT matching per pair (200 kp) | 8.3 |
| LightGlue per pair | 19.2 |
| Partial FGW per pair | 42.7 |

## Real Apollo imagery (station-level Recall@1 %, see [`APOLLO.md`](APOLLO.md))

Panoramas: Apollo 15 to 17, 958 queries, random 6.5%. Rendered map: Apollo 15, 261 queries against 108 views,
random 11.1%. Means over three seeds (one for DINOv2-SALAD); 95% intervals resample query pans.

| Model | Panoramas | Rendered map, DESPINA | Rendered map, shaded |
|---|---|---|---|
| DINOv2-SALAD, zero-shot | 34.4 [26.8, 42.7] | 11.1 [4.8, 18.4] | 15.3 [6.4, 25.3] |
| GeM, frozen | 24.7 [20.0, 30.0] | 12.4 [8.7, 16.3] | 10.6 [5.1, 17.5] |
| NetVLAD, frozen | 33.0 [25.0, 41.6] | 12.1 [7.2, 18.0] | 11.2 [4.7, 18.8] |
| OT, lambda = 0, frozen | 33.4 [26.5, 40.4] | 11.4 [6.6, 17.1] | 12.6 [7.6, 18.3] |
| OT, lambda = 1 (SALAD), frozen | 36.5 [28.9, 43.9] | 13.7 [7.4, 21.0] | 12.9 [5.9, 22.2] |
| OT, lambda ~ 0.5, frozen | 31.8 [24.5, 39.2] | 11.9 [6.6, 18.2] | 11.7 [6.5, 17.9] |
| NetVLAD, fine-tuned | 34.6 [27.0, 42.4] | 20.6 [13.4, 28.7] | 12.9 [6.3, 20.6] |
| OT, lambda ~ 0.5, fine-tuned | 36.1 [29.4, 43.0] | 17.2 [10.7, 24.9] | 18.0 [9.8, 27.4] |

The [generator exposure check](APOLLO.md) limits interpretation of the map comparison. DESPINA minus shaded, fine-tuned NetVLAD: +7.7 [-0.8, +14.6].

## Follow-up controlled ablations (`results/audit_followup/`, `src/make_tables_followup.py`)

### Selected NetVLAD component ablations (fine-tuned, `bb_lr=1e-4`, LunarSim test)

| Variant | ℓ₂(hᵢ) | Linear | Residual | k-means | Seeds | R@1 | Δ vs. OT (95% CI) |
|---|---|---|---|---|---:|---:|---|
| OT, λ=0, no dust-bin | – | – | – | – | 3 | 71.9 ± 1.4 | – |
| + ℓ₂-norm hᵢ | ✓ | – | – | – | 3 | 72.2 ± 0.6 | +0.2 [−1.0, +1.4] |
| + ℓ₂-norm + residual (rand) | ✓ | – | ✓ | – | 1 | 56.5 | −15.4 [−17.8, −13.1] |
| + ℓ₂-norm + residual (k-means) | ✓ | – | ✓ | ✓ | 3 | 63.5 ± 0.4 | −8.4 [−10.0, −7.0] |
| + ℓ₂-norm + linear scorer (rand) | ✓ | ✓ | – | – | 1 | 59.6 | −12.3 [−14.4, −10.2] |
| + ℓ₂-norm + linear scorer (k-means) | ✓ | ✓ | – | ✓ | 3 | 63.1 ± 0.5 | −8.8 [−10.3, −7.4] |
| NetVLAD without k-means init | ✓ | ✓ | ✓ | – | 1 | 57.1 | −14.9 [−17.2, −12.5] |
| Full bridge reproduction (seed 0) | ✓ | ✓ | ✓ | ✓ | 1 | **77.7** | +5.7 [+3.8, +7.6] |
| NetVLAD (full) | ✓ | ✓ | ✓ | ✓ | 3 | **76.4 ± 0.7** | +4.5 [+3.1, +5.8] |

The component ablations use unequal numbers of seeds. They do not identify a three-way interaction.

### Albedo-fixed LunarSim v2 transfer check (seed 0, no augmentation)

Removing the duplicate `* 0.12` local-DEM albedo factor removes horizon saturation (`8.4%` → `0.0%` pixels ≥ 240 on `t1001`) and lifts zero-shot DINOv2-SALAD from `35.8%` to `39.8%` on LunarSim.

| Model | LunarSim v1 | LunarSim v2 | LunarLoc Light. | LunarLoc Flipped | Apollo Main | Apollo No-LM | A15 DESPINA | A15 Shaded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DINOv2-SALAD (zero-shot) | 35.8 | 39.8 | 52.4 | 40.7 | 34.5 | 29.7 | 11.1 | 15.3 |
| Fine-tuned OT (λ≈0.5, v1) | 72.7 | 67.2 | 49.0 | 38.0 | 39.1 | 35.0 | 20.7 | 17.2 |
| Fine-tuned NetVLAD (v1) | 77.4 | 71.4 | 47.1 | 32.6 | 36.4 | 32.5 | 21.1 | 13.0 |
| Fine-tuned OT (λ=0, v2) | 70.2 | 74.1 | **58.2** | 29.4 | 34.5 | **34.9** | 11.1 | 12.6 |
| Fine-tuned NetVLAD (v2) | 72.1 | **78.2** | 47.4 | 21.7 | 33.6 | 30.0 | 11.1 | 11.9 |

### Stage-2 re-ranking on recommended frozen heads (3 seeds) and 3-seed E6

- **Frozen NetVLAD (`57.8 ± 0.7%`):** +FGW **`66.1 ± 0.7%`** (`+8.3 [+6.7, +10.0]`), +MNN+MAGSAC++ `65.1 ± 0.6%`, +LightGlue (s0) `63.6%`.
- **Frozen OT, λ=0 (`60.1 ± 0.9%`):** +FGW **`66.9 ± 0.5%`** (`+6.7 [+5.4, +8.1]`), +MNN+MAGSAC++ `66.2 ± 0.7%`, +LightGlue (s0) `63.9%`.
- **Single-illumination training (3-seed GPU):** frozen OT `47.5 ± 0.6%` (`-12.0`), frozen SALAD `48.1 ± 1.1%` (`-11.5`), fine-tuned OT `49.8 ± 2.1%` (`-21.6`).


