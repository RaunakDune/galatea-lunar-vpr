# Galatea: optimal-transport visual place recognition for the lunar surface

Code, benchmark and paper source for

> **Galatea: What Matters for Visual Place Recognition on the Moon? An Optimal-Transport Analysis of Aggregation and Re-ranking**
> Raunak Sarbajna and Christoph F. Eick, University of Houston. Manuscript in preparation.

**Project website and interactive demo: [lunarsim.org](https://lunarsim.org)**: play *Where on the Moon?*
(find a rover's location under changed sunlight and compare with the AI), explore the Sun Lab and read a
plain-language summary of the results.

[Manuscript](paper/main.pdf) · [Supplement](paper/supplement.pdf) · [New experimental results](docs/DIAGNOSTICS.md) · [Reproduce the analysis](experiments/audit/README.md)

Galatea is a two-stage visual place recognition (VPR) system for GNSS-denied lunar surface navigation:

1. **Global retrieval.** Frozen DINOv2 tokens are assigned to clusters and a dust-bin by a *semi-relaxed
   unbalanced optimal-transport* problem. At λ=0, each token uses softmax with a dust-bin. At λ=1 the updates use SALAD-style balanced scaling. NetVLAD also changes the scorer and pooling rule.
2. **Local re-ranking.** The top-K candidates are re-scored with a training-free *partial fused
   Gromov–Wasserstein* heuristic on SuperPoint keypoints, which rewards matches that keep their relative
   layout. A saturating score then fuses this local evidence with the global similarity.

The repository also contains **LunarSim-VPR**, a procedural, physically motivated lunar renderer and benchmark.
Each pose is rendered under seven Sun conditions with automatic exposure and resampled camera noise.

## Follow-up experiments

- **Changing λ after training** changed 42.19% of top choices on LunarSim v2 when moving from 0.5 to 1 with a single frozen head. Recall changed from 54.95% to 54.83%.
- **Map voting** improved v2 NetVLAD from 78.16% to 79.30% at 10 m using the image and geo-tagged map. With simulated heading, the multiscale version reached 82.29%. These are exploratory seed-0 runs without local re-ranking. See the [distance tradeoff and sensor controls](docs/DIAGNOSTICS.md).
- **Apollo 15** has 98 of 261 query identifiers in the DESPINA generator training manifest. Another 22 occur in validation. Fine-tuned NetVLAD reached 21.51% on the other 141 frames. This subset still shares stations with the training list.

Run `python experiments/audit/map_vote.py` from the repository root with NumPy to verify the four distance thresholds using the published scores.

![Recall@1 per illumination condition](results/percond.png)

## Key results (LunarSim-VPR v1 test set, 3 unseen scenes, 3,150 paired queries)

| Method | Recall@1 (%) | R@1, hardest Sun changes (%) |
|---|---|---|
| CosPlace-R50, zero-shot | 26.8 | 14.1 |
| EigenPlaces-R50, zero-shot | 28.1 | 16.6 |
| DINOv2-SALAD, zero-shot | 35.8 | 23.4 |
| GeM head, frozen backbone | 31.5 ± 0.4 | 21.7 |
| NetVLAD head, frozen backbone | 58.2 ± 0.7 | 46.7 |
| SALAD head (λ=1), frozen backbone | 59.4 ± 0.7 | 48.6 |
| OT head, λ ≈ 0.5 (reference head), frozen backbone | 59.8 ± 0.8 | 47.6 |
| Galatea (frozen) + FGW global–local fusion | 66.1 ± 0.1 | 52.2 (seed 0) |
| GeM, fine-tuned backbone | 50.7 ± 3.2 | 42.0 |
| **NetVLAD, fine-tuned backbone** | **76.4 ± 0.7** | **64.3** |
| SALAD (λ=1), fine-tuned backbone | 73.5 ± 0.5 | 62.2 |
| λ=0 OT head, fine-tuned backbone | 73.1 ± 1.1 | 61.9 |
| OT head, λ ≈ 0.5 (reference head), fine-tuned backbone | 71.3 ± 1.2 | 60.1 |
| Galatea (fine-tuned) + FGW fusion | 74.5 ± 0.8 | 63.0 |
| **NetVLAD (fine-tuned) + FGW fusion** | **78.8 ± 0.5** | **66.9** |

Trained rows give the mean ± std over 3 seeds. "Frozen": only the aggregation head is trained; "fine-tuned":
the last four DINOv2 blocks are trained with the head (GPU). "Hardest" averages conditions C2 (grazing Sun),
C5 (shadows reversed) and C6 (both). The main findings:

- Training the head on illumination-diverse lunar renders is worth +24 points over the best terrestrial
  model (frozen backbone). A single training Sun direction instead costs 13.6 points frozen and 21.5 points
  fine-tuned, more than backbone fine-tuning adds to the same head.
- Joint backbone fine-tuning adds 11–19 points of R@1 for every head.
- Fixed λ values span 1.5 points for separately trained frozen heads with a dust-bin. Column normalization cancels cluster scale, but changes in token weighting can still affect rankings.
- Fusing local and global scores helps across the tested combinations. In a three-seed control on frozen shortlists, linear fusion scored 66.84% with MNN + MAGSAC++ and saturating fusion scored 66.38%. FGW favored saturation by 0.66 points.

The full tables and ablations are in [`docs/RESULTS.md`](docs/RESULTS.md).

> **Scope.** The primary simulation benchmark uses the v1 renderer with a duplicate local albedo factor. The [v2 follow-up](docs/RESULTS.md) removes it. The [Apollo tests](docs/APOLLO.md) measure station recognition. Candidate lighting varies by station on the rendered map.

## Repository layout

```
src/            Python modules and entry points (renderer, models, training, re-ranking, analysis)
scripts/        setup.sh (third-party code and weights), run_experiments.sh, reproduce_all.sh
data/lunarsim/  LunarSim-VPR rendered images + metadata (features are NOT included; regenerate them)
data/apollo/    station labels of the Apollo surface panoramas used in the real-imagery tests
results/        per-run metrics, trained aggregation heads (head.pt), re-ranking scores, summaries
paper/          LaTeX source of the manuscript and supplement, figures, compiled PDFs
docs/           BENCHMARK.md, METHOD.md, RESULTS.md, REPRODUCE.md
```

## Installation

```bash
git clone https://github.com/RaunakDune/galatea-lunar-vpr
cd galatea-lunar-vpr
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/setup.sh        # clones DINOv2 / SALAD / LightGlue code and downloads official weights
```

Every path is set in [`src/paths.py`](src/paths.py), and each one can be overridden with an environment
variable: `GALATEA_DATA`, `GALATEA_RESULTS`, `GALATEA_WEIGHTS`, `GALATEA_EXT` and `GALATEA_PAPER`.

## Quick start

Render a lunar view under any Sun direction:

```python
import sys; sys.path.insert(0, "src")
import numpy as np
from lunarsim import Terrain, render
from PIL import Image

T = Terrain(seed=7)                                    # procedural regional + local DEM
img = render(T, x0=0.0, y0=0.0, yaw_deg=45.0,          # rover pose (m, deg)
             az_deg=135.0, el_deg=10.0,                # Sun azimuth / elevation (deg)
             rng=np.random.default_rng(0))
Image.fromarray(img).save("view.png")
```

Use the OT assignment on your own tokens:

```python
import torch
from aggregators import OTHead
head = OTHead(C=768, m=64, l=128, mode="learn")        # 'balanced' = SALAD, 'softmax' = λ=0
desc = head((torch.randn(2, 768, 15, 20), torch.randn(2, 768)))   # -> [2, 8448], L2-normalised
```

Evaluate on the shipped benchmark. This extracts features first (about 1.5 h on 2 CPU cores):

```bash
cd src
python3 extract.py              # writes data/lunarsim/*/t*/feats.pt
python3 zeroshot.py test val    # terrestrial baselines
python3 train_eval.py --name galatea_s0 --head ot --mode learn --steps 500 --P 24 --eval_split val,test --save_desc
```

Joint backbone fine-tuning needs a GPU (about 25 min per run on a Tesla P40):

```bash
python3 train_ft.py --name ft1e-4_galatea_s0 --head ot --mode learn --bb_lr 1e-4 --steps 1000 --device cuda:0 --save_desc
```

On a multi-GPU machine without a scheduler, `scripts/gpu_queue.sh` runs a job list across GPUs, and
`scripts/rerank_parallel.sh` spreads re-ranking over CPU cores.

For the original benchmark pipeline, run `bash scripts/reproduce_all.sh`.
Details are in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Related project: DESPINA

[DESPINA](https://doi.org/10.5194/isprs-annals-XI-2-2026-881-2026) (Nelson-Archer, Sarbajna and Eick,
ISPRS Annals 2026) synthesises photorealistic lunar horizon views for a given location and heading. It
works from LRO elevation models with DEM-conditioned diffusion (SDXL with a lunar LoRA, plus depth and
soft-edge ControlNets). DESPINA and LunarSim complement each other:

- LunarSim gives exact ground truth and explicit control of the Sun direction, for controlled
  illumination studies.
- DESPINA gives realistic appearance for *real* sites, but does not expose Sun-direction control.

Code: [UH-DAIS/DESPINA_technical_details](https://github.com/UH-DAIS/DESPINA_technical_details) ·
Data: [UH-DAIS/DESPINA_dataset](https://github.com/UH-DAIS/DESPINA_dataset)

**Real-imagery test:** Apollo 15 surface photographs retrieved against DESPINA views rendered from the
LROC NAC elevation model of the site, and against plain shaded renders of the same views. See
[`docs/APOLLO.md`](docs/APOLLO.md).

## Documentation

- [`docs/BENCHMARK.md`](docs/BENCHMARK.md): the LunarSim-VPR dataset card (renderer, splits, protocol, file format).
- [`docs/METHOD.md`](docs/METHOD.md): the formulation and the six propositions, with pointers into the code.
- [`docs/RESULTS.md`](docs/RESULTS.md): all result tables and how they are generated.
- [`docs/ROBUSTNESS.md`](docs/ROBUSTNESS.md): robustness to camera roll, pitch, position, heading and height.
- [`docs/APOLLO.md`](docs/APOLLO.md): the real Apollo imagery tests.
- [`docs/REPRODUCE.md`](docs/REPRODUCE.md): step-by-step reproduction, compute budget, troubleshooting.

## Citation

```bibtex
@misc{sarbajna2026galatea,
  title  = {Galatea: What Matters for Visual Place Recognition on the Moon? An Optimal-Transport
            Analysis of Aggregation and Re-ranking},
  author = {Sarbajna, Raunak and Eick, Christoph F.},
  year   = {2026},
  note   = {Manuscript in preparation. Code: https://github.com/RaunakDune/galatea-lunar-vpr}
}
```

GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

If you use DESPINA-generated imagery, please also cite:

```bibtex
@article{nelsonarcher2026despina,
  title   = {{DESPINA}: Synthesis of High-Fidelity Planetary Horizon Reconstructions Using {DEM}-Guided Diffusion},
  author  = {Nelson-Archer, Adam and Sarbajna, Raunak and Eick, Christoph F.},
  journal = {ISPRS Annals of the Photogrammetry, Remote Sensing and Spatial Information Sciences},
  volume  = {XI-2-2026},
  pages   = {881--890},
  year    = {2026},
  doi     = {10.5194/isprs-annals-XI-2-2026-881-2026}
}
```

## License and third-party code

The code in this repository is released under the [MIT License](LICENSE). The LunarSim-VPR images are
synthetic renders produced by this code and are covered by the same license. The two Apollo 11 photographs
used in a paper figure are NASA images in the public domain.

No third-party model weights or code are redistributed. `scripts/setup.sh` downloads them from their
official sources, each under its own license:

| Component | Used for | License |
|---|---|---|
| [DINOv2](https://github.com/facebookresearch/dinov2) | backbone architecture | Apache-2.0 |
| [SALAD](https://github.com/serizba/salad) | pretrained DINOv2-SALAD weights; aggregator loaded at run time for the zero-shot baseline | GPL-3.0 |
| [CosPlace](https://github.com/gmberton/CosPlace), [EigenPlaces](https://github.com/gmberton/EigenPlaces) | zero-shot baselines | MIT |
| [LightGlue / SuperPoint](https://github.com/cvg/LightGlue) | keypoints and learned-matcher baseline | Apache-2.0 (SuperPoint weights: non-commercial, see their repo) |

`src/nets.py` imports SALAD's GPL-3.0 aggregator from `third_party/` at run time to reproduce the zero-shot
baseline. If you redistribute a combined work that includes it, GPL-3.0 terms apply to that work. The OT
assignment in `src/aggregators.py` is an independent implementation.

## Author

**Raunak Sarbajna**, Department of Computer Science, University of Houston.
ORCID [0000-0002-3184-7226](https://orcid.org/0000-0002-3184-7226) ·
[Google Scholar](https://scholar.google.com/citations?user=Ypn_raEAAAAJ&hl=en).
Advisor: Dr. Christoph F. Eick.
