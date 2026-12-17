# Method summary

The full derivations are in [`paper/main.pdf`](../paper/main.pdf), and the proofs are in
[`paper/supplement.pdf`](../paper/supplement.pdf).

## Stage 1: semi-relaxed unbalanced OT aggregation ([`src/aggregators.py`](../src/aggregators.py))

- **Inputs.** Patch tokens tᵢ (n = 300) and a class token come from DINOv2 ViT-B/14. Two MLPs give
  cluster scores sᵢ ∈ ℝᵐ (m = 64) and features fᵢ ∈ ℝˡ (l = 128). A learnable dust-bin score z completes the
  score matrix S̄ = [S | z].
- **Problem.** Tokens carry unit mass, enforced hard. Cluster and dust-bin capacities b = (1ₘ, n − m) are
  only softly enforced, through a KL penalty τ:

  P^τ = argmax_{P ≥ 0, P1 = 1} ⟨S̄, P⟩ + εH(P) − τ·KL(Pᵀ1 ‖ b)

- **Algorithm** (`ot_assign`). This is log-domain Sinkhorn with the cluster-side update scaled by
  λ = τ/(τ + ε). λ = 1 gives balanced updates, and λ = 0 gives a token-wise softmax with a dust-bin.
  The learned λ values varied with initialization. See the [fixed-weight intervention](DIAGNOSTICS.md).
- **Aggregation.** V_{jk} = Σᵢ P_{ij} h_{ik}, where hᵢ is the 128-d reduced feature of token i. Each cluster row is intra-normalised, the result is
  concatenated with the 256-d scene token, and the whole vector is L2-normalised (8448-d in total).

| Proposition | Statement | Practical consequence |
|---|---|---|
| 1. Structure and limits | Positive marginals and ε give a unique plan. The endpoints use softmax and balanced transport. | NetVLAD also uses different logits and residuals. |
| 2. Convergence | For fixed λ < 1, the dual update has sup-norm contraction bound λ. | This bounds potential error. Recall after three steps is empirical. |
| 3. Dust-bin gate | Conditional on the dual offsets, bin probability is logistic in the score difference divided by ε. | At λ = 1, the shared bin logit cancels after the cluster update. |
| 4. Column scaling | Positive column rescalings cancel under exact intra-normalization of nonzero vectors. | Changes to token weights can reverse the pooled feature direction. |
| 5. FGW symmetry | With fixed descriptors and nondegenerate geometry, normalized distances are invariant under similarities. | Discrete permutation equivariance requires consistent handling of ties. |
| 6. Bounded override | With φ(u) = u/(u+κ), a reversal requires β times the transformed score advantage to exceed the global margin. | The corresponding raw count threshold is nonlinear. |

## Stage 2: partial fused Gromov–Wasserstein re-ranking ([`src/rerank.py`](../src/rerank.py))

- **Inputs.** SuperPoint keypoints (up to 384) for the query and for each of the top-K = 10 candidates.
- **Costs.** The appearance cost is M = 1 − ⟨d, e⟩. The structure matrices are mean-normalised intra-image
  distance matrices.
- **Solver.** An adaptation of entropic Gromov–Wasserstein (Peyré et al., 2016): 5 outer steps, each
  linearising the quadratic term at the current transported plan rescaled to unit mass and solving a
  dust-bin Sinkhorn problem on (1 − α)M + α·G, with α = 0.3, ε = 0.05 and dust-bin cost c_b = 0.25. For real transport mass m and normalized plan U, the quadratic gradient is 2mG(U). The implementation uses G(U), so it is a fixed-budget heuristic.
- **Score.** The local score s_ℓ is the number of mutual arg-max matches with confidence above 0.2. MAGSAC++
  verification is optional.
- **Fusion** ([`src/analyze_rerank.py`](../src/analyze_rerank.py)). The final score is
  s = s_g + β·s_ℓ/(s_ℓ + κ), with β and κ tuned on the validation scene.

## Training ([`src/train_eval.py`](../src/train_eval.py))

- **Backbone and loss.** The DINOv2 backbone is frozen (SALAD's GSV-Cities fine-tuned weights). Training
  uses the multi-similarity loss with its miner, and different places closer than 15 m are masked out of the
  negatives.
- **Optimiser.** AdamW at learning rate 4e-4 with a one-cycle schedule, for 500 steps of 24 places × 4 views.
