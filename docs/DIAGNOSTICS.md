# What changes when the model weights stay fixed?

These experiments reuse existing test sets and checkpoints. They complement the [original results](RESULTS.md). No new networks were trained. The [experiment guide](../experiments/audit/README.md) lists runnable scripts and the [archived results](../results/audit/).

## Assignment sensitivity

For one frozen GPU checkpoint (`galatea_s0`), set λ at inference and keep the remaining weights fixed. The first three columns are Recall@1 percentages. The last two count changes to the retrieved image relative to λ=0.5.

| Test | λ=0 | λ=0.5 | λ=1 | Changed at 0 | Changed at 1 |
|---|---:|---:|---:|---:|---:|
| v1 | 54.19 | 61.17 | 58.03 | 38.22% | 40.16% |
| v2 | 49.11 | 54.95 | 54.83 | 39.24% | 42.19% |

Two different references can both count as correct. Re-training the heads can further reduce the observed spread in mean recall. Proposition 4 only removes column scale. With two tokens, a single cluster, ε=1, bin score 0, logits (8,4) and scalar features (1,−2), the pooled scalar goes from −0.96436 under softmax to +0.64239 at balanced convergence.

Across the three test scenes, the historical 45° heading cutoff and the paper's 60° cutoff differ for 35 query–reference labels. The two cutoffs yield identical aggregate top-1 recall for the eight re-extracted configurations on both renderer versions. The primary metric uses distance <10 m and wrapped yaw difference <60°.

## Fusion controls

Each fusion rule uses 35 validation settings and the same top-ten candidates per seed. We maximize validation R@1 plus half R@5. Results below average three frozen reference seeds. [Per-seed results and parameter choices](../results/audit/fusion.json) include additional one-seed scorers.

| Local evidence | Saturating | Linear | Logarithmic | Rank |
|---|---:|---:|---:|---:|
| MNN | 64.59 | 65.67 | 65.09 | 64.18 |
| MNN + MAGSAC++ | 66.38 | 66.84 | 65.88 | 65.22 |
| FGW | 66.18 | 65.52 | 65.44 | 64.40 |
| FGW + MAGSAC++ | 62.98 | 63.06 | 63.01 | 62.67 |

Retaining global similarity helps. The preferred fusion function depends on the scorer.

## Map voting across distance tolerances

A high-scoring frame can support several nearby reference poses. For each reference j, define its neighbors as other references within 10 m and 60°. Let s be cosine similarity, e an optional measured heading discrepancy in degrees, and u = s − b(e/20)². Set w = exp((u − max u)/T). Rank each j by its own w plus g times the sum of neighboring weights. Prediction needs the reference poses and query image. Only rows with heading also use a simulated sensor.

| LunarSim v2 NetVLAD, seed 0, no local re-ranking | 3 m | 5 m | 10 m | 20 m |
|---|---:|---:|---:|---:|
| Global cosine | 58.16 | 66.89 | 78.16 | 83.49 |
| Image and map, multiscale | 58.35 | 67.33 | 79.30 | 84.73 |
| Image and heading | 59.81 | 68.63 | 80.25 | 86.00 |
| Map and heading, multiscale | 59.11 | 68.57 | 82.29 | 87.33 |
| Full vote and heading, tuned at 10 m | 40.44 | 54.41 | 82.95 | 87.21 |

All columns require a heading error under 60°. The initial full vote with simulated heading improved 10 m recall while hurting 3 m recall. After seeing that tradeoff, we selected parameters by mean validation recall across all four radii. This produced (T, b, g) = (0.1, 0, 0.25) without a heading measurement and (0.1, 0.003, 0.5) with one. The latter improved 10 m recall on each terrain (85.52, 81.90, 79.43 versus 81.71, 80.00, 72.76). At 3 m, combining the image and heading alone performed best.

Heading measurements add Gaussian noise with 10° standard deviation to true yaw once per place, shared across light conditions. Simulated heading alone retrieved 19.78% at 10 m, indicating a route prior. This **post-hoc single-seed pilot** needs fresh terrains, multiple training seeds and less regular reference spacing. It is separate from the 78.8% v1 three-seed two-stage system.

## Apollo panorama sensitivity

[Archived rankings and summaries](../results/audit/pan.json) distinguish gallery choice from the Station 8 label change. Sessions use panorama order, names and available times, with stand-up photography treated separately.

| Protocol | Frames / pans | Uniform frame chance | Zero-shot SALAD | Single-Sun SALAD | Diverse frozen SALAD | Fine-tuned OT |
|---|---:|---:|---:|---:|---:|---:|
| Original | 958 / 41 | 6.45 | 34.45 | 39.98 | 36.46 | 36.12 |
| Station 8 merged with ALSEP | 977 / 42 | 6.72 | 36.75 | 41.86 | 38.49 | 37.43 |
| Same session only | 735 / 31 | 25.06 | 48.57 | 54.97 | 50.07 | 51.70 |
| Different EVA only | 223 / 10 | 13.24 | 51.12 | 50.67 | 45.59 | 41.70 |
| Different EVA, merged | 242 / 11 | 13.45 | 56.61 | 56.61 | 48.48 | 44.35 |

Only four LM or ALSEP stations support the cross-EVA comparison. The single-Sun checkpoint has one seed. The changing gallery and station mix prevent a causal interpretation.

- Subtracting each candidate's mean similarity to other available gallery panoramas raised zero-shot recall from 34.45% to 38.31% on the original protocol. The paired station bootstrap interval for the gain was +0.52 to +6.79 points conditional on the gallery. Strict cross-EVA recall stayed at 51.12%.
- In a [separate multi-view task](../results/audit/circle.json) with one prediction per panorama, fine-tuned OT reached 70.73% with symmetric centered matching and 69.92% with plurality voting. With eight evenly spaced views these scored 60.16% and 54.84%. Full circular alignment reached 58.54% versus 34.96% with shuffled reference order.

## Apollo 15 rendered map

The [frame membership join](../results/audit/overlap.json) compares NASA identifiers against 1,277 training and 284 validation images in the DESPINA main manifests. All nine stations have training-listed frames. [Detailed scores](../results/audit/overlap.txt) use the archived rankings.

| Generator membership | Queries | Fine-tuned NetVLAD on DESPINA | On shaded DEM |
|---|---:|---:|---:|
| Training | 98 | 17.69 | 11.22 |
| Validation | 22 | 27.27 | 1.52 |
| Neither list | 141 | 21.51 | 15.84 |
| All | 261 | 20.56 | 12.90 |

Potential exposure is through the generator. The retrieval heads trained separately. Manifest membership alone cannot prove exact generator weight lineage or memorization. A stronger test would hold out a mission from generator training.

The map uses observation times to set station-specific Sun angles. Holding rankings fixed and permuting station identities as blocks across frames and seeds gives an upper-tail fraction of 0.0010 for fine-tuned NetVLAD on DESPINA across 9! permutations. Restricting permutations to approximate Sun elevation groups of 20°, 30–31.5° and 39° raises the null mean to 15.19% and the fraction to 6/288. These groups are exploratory. Rendering every candidate at a common query time would better control lighting.

On the same 261 queries and 108 map skylines, [raw skyline matching](../results/audit/sky.json) gave 11.88%, removing offset and slope gave 9.96%, and angular shape search gave 11.11%. Median pooling by panorama reached 22.22% frame weighted, with successes confined to three stations.
