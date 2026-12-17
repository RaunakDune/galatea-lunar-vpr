# Reproducing the diagnostic experiments

Start in the repository root with Python and NumPy. The [results](../../docs/DIAGNOSTICS.md) use [archived score matrices and summaries](../../results/audit/). No GPU, downloaded model weights or network connection are needed for the following commands.

```bash
python experiments/audit/map_vote.py
python experiments/audit/decision.py
python experiments/audit/stress.py
python experiments/audit/multiscale.py
python experiments/audit/checks.py
python experiments/audit/fusion.py
```

- `map_vote.py` checks all 20 entries of the four-radius table. Its prediction function accepts reference poses, similarities and optional measured headings.
- `decision.py` selects temperature and yaw penalties on t901, evaluates t1001–1003, prints the fixed-weight λ comparisons and writes decision.json. Each NPZ file contains queries by references, plus database-first filenames and poses (x, y, yaw). Matrix keys are zs, frozen0.0/0.5/1.0, v1nv, v1ot, v2nv and v2ot. The frozen keys share one checkpoint. The transfer runs use seed 0.
- `stress.py` reads the published decision.json, checks pose and file alignment and repeats the sensor simulation. `multiscale.py` checks validation selection across four radii. Compare stdout with stress.txt and multiscale.txt.
- `checks.py` uses published confusion matrices, per-panorama hits and original LunarSim metadata to check station permutations, bootstrap changes, yaw controls, three-seed results and a column-normalization counterexample.
- `fusion.py` uses the repository's original trusted NumPy pickle files and writes fusion.json with per-seed scores, validation selections and terrain breakdowns.

Scripts read archived inputs relative to the checkout. Generated JSON files go to the working directory. Run in a scratch folder using absolute script paths to keep a clean checkout. Small floating-point differences are possible.

## Optional regeneration from external resources

The scripts below document how the archived inputs were produced. They require the original data and checkpoints, which are not all in the repository. Only load trusted PyTorch and NumPy files. Set `GALATEA_AUDIT_CACHE` to a directory with the following layout. The default is the home directory.

- `apollo_bench/apollo_center.pt` and `apollo_meta/pans_final.json` for pan.py and circle.py. Session boundaries use the original zero-based panorama order. The summaries in pan.json give percentages, while individual panorama records contain station, frame count and fractional scores in the stated column order. In circle.json a view budget of zero uses the whole panorama.
- `apollo_bench/r2r_a15.pt` and `despina/runs/main/train_set/meta_shard*.json` for overlap.py. The script saves the membership join and prints subset scores.
- For sky.py, also supply `apollo_bench/img` and `apollo_bench/views_a15`, Pillow, SciPy and the [DESPINA checkout](https://github.com/RaunakDune/despina-implementation-update/tree/157aec6) on PYTHONPATH. Run in an empty directory so cached profiles cannot come from an earlier run. Each sky.json record includes a confusion matrix and pairs of recall and upper-tail fraction.
- For extract.py, expose one GPU, install the backbone dependencies, and provide the original v1 images under data/lunarsim. The cache needs `galatea/data_v2` and the run directories in `galatea/results_gpu`, `galatea/results_robust` and `galatea/audit_exp` named in the script. The script writes eight NPZ files without training.

The simulation scores were selected on validation after prior results had been reviewed. The multiscale pilot followed observation of the initial test-set tradeoff. None of these checks adds an independent test set.
