"""Compare saturating and unsaturated tuned fusions on exactly the same candidates."""

import json
import sys
from pathlib import Path

import numpy as np
from study_paths import REPO as R

sys.path.insert(0, str(R / "src"))
from common import load_meta

out = {}


def load(split, i):
    f = next((R / "results/rerank").glob(f"galatea_s{i}_{split}_mnn*0.3*.npy"))
    a = np.load(f, allow_pickle=True).item()
    m = load_meta(split)
    z = [a[Path(x["dir"]).name] for x in m]
    Y = np.vstack([np.take_along_axis(x["pos"], b["cand"], 1) for x, b in zip(m, z)])
    return {k: np.vstack([b[k] for b in z]).astype(float) for k in z[0]}, Y


def run(X, Y, k, typ, b, c):
    s = X[k]
    if typ == "linear":
        L = s
    if typ == "log":
        L = np.log1p(s)
    if typ == "bounded":
        L = s / (s + c)
    if typ == "rank":
        L = (s[:, :, None] > s[:, None, :]).mean(2)
    order = np.argsort(-(X["gsim"] + b * L), axis=1)
    hit = np.take_along_axis(Y, order, 1)
    return hit[:, 0], hit[:, :5].any(1)


for i in range(3):
    X, Y = load("val", i)
    A, B = load("test", i)
    for k in [key for key in A if key not in ("cand", "gsim")]:
        for typ, grid in [
            (
                "bounded",
                [
                    (b, c)
                    for b in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0)
                    for c in (2, 5, 10, 20, 50)
                ],
            ),
            ("linear", [(b, None) for b in np.geomspace(0.0001, 0.1, 35)]),
            ("log", [(b, None) for b in np.geomspace(0.001, 1, 35)]),
            ("rank", [(b, None) for b in np.geomspace(0.005, 2, 35)]),
        ]:

            def merit(p):
                h, g = run(X, Y, k, typ, *p)
                return h.mean() + 0.5 * g.mean()

            best = max(grid, key=merit)
            h, g = run(A, B, k, typ, *best)
            out.setdefault(k, {}).setdefault(typ, []).append(
                dict(
                    seed=i,
                    parameters=best,
                    val=merit(best),
                    r1=h.mean() * 100,
                    r5=g.mean() * 100,
                    scene=(100 * h.reshape(3, -1).mean(1)).tolist(),
                    hard=100 * h.reshape(3, 7, -1)[:, [2, 5, 6]].mean(),
                )
            )
for k, v in out.items():
    print(
        k,
        {
            t: np.round(
                np.mean([[j["r1"], j["r5"], j["hard"]] for j in arr], 0), 2
            ).tolist()
            for t, arr in v.items()
        },
    )
json.dump(out, open("fusion.json", "w"), indent=1)
