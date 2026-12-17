import itertools
import json
import sys

import numpy as np
from study_paths import REPO as R
from study_paths import RESULTS

sys.path.insert(0, str(R / "src"))
from common import load_meta, yawdiff

S = json.load(open(RESULTS / "sky.json"))
# 20, 30-31 and 39 deg station-median Sun bins. Preserve the bin when shuffling.
assert S["stations"] == [
    "A15-1",
    "A15-10",
    "A15-2",
    "A15-4",
    "A15-6a",
    "A15-9",
    "A15-9a",
    "A15-ALSEP",
    "A15-LM",
]
bins = [[0, 2], [3, 4, 7, 8], [1, 5, 6]]
P = []
for t in itertools.product(*(itertools.permutations(k) for k in bins)):
    p = np.arange(9)
    p[sum(bins, [])] = sum(map(list, t), [])
    P.append(p)
print("within Sun group permutations", len(P))
for k, x in S.items():
    if not k.startswith(("despina", "shaded")):
        continue
    C = np.array(x["matrix"])
    vals = C[np.arange(9), np.array(P)].sum(1) / C.sum()
    print(
        k,
        "R1, unrestricted p, restricted mean, restricted p",
        np.round([*x["frame"], vals.mean() * 100, np.mean(vals >= vals[0] - 1e-8)], 5),
    )
p = json.load(open(RESULTS / "pan.json"))
for mode in [
    "original",
    "different EVA",
    "same EVA",
    "alias merged",
    "different EVA merged",
]:
    for f in ["salad_zs", "rft_galatea", "salad_fixedillum", "salad"]:
        x = p[mode][f]
        a = list(x["per_pan"].values())
        m = np.array([z[0] for z in a])
        W = np.array([z[1:] for z in a])
        z = W[:, 0]
        delta = (W[:, 3] - W[:, 1]) * 100
        v = np.array(
            [
                [np.sum(z[m == s] * delta[m == s]), np.sum(z[m == s])]
                for s in np.unique(m)
            ]
        )
        draws = np.random.default_rng(0).choice(len(v), (20000, len(v)))
        sums = v[draws].sum(1)
        ci = np.percentile(sums[:, 0] / sums[:, 1], [2.5, 97.5])
        print(
            mode,
            f,
            "reference/centered",
            np.round(np.array(x["frame_weighted"])[[0, 2]], 2),
            "station bootstrap change",
            ci.round(2),
        )

for t in load_meta("test"):
    q = t["meta"]["q"]
    db = t["meta"]["db"]
    dy = yawdiff(
        np.array([r["yaw"] for r in q])[:, None], np.array([r["yaw"] for r in db])
    )
    assert all(
        len({(x["x"], x["y"], x["yaw"]) for x in q if x["place"] == i}) == 1
        for i in range(150)
    )
    print(
        t["dir"][-5:],
        "chance",
        t["pos"].mean() * 100,
        "yaw only",
        100 * t["pos"][np.arange(len(q)), dy.argmin(1)].mean(),
        "45 vs 60 positive changes",
        np.sum(t["pos"] != ((dy <= 45) & (t["dist"] <= 10))),
    )
for k in [
    "netvlad",
    "lam0_nodust",
    "lam0",
    "galatea",
    "salad",
    "lam0.25",
    "lam0.5",
    "lam0.75",
]:
    h = np.array(
        [
            json.load(open(R / f"results/gpu/runs/ft1e-4_{k}_s{i}/results.json"))[
                "results"
            ]["test"]["hits_R1"]
            for i in range(3)
        ]
    ).reshape(3, 3, -1)
    print(
        "ft",
        k,
        "mean",
        round(h.mean() * 100, 3),
        "seeds",
        np.round(h.mean((1, 2)) * 100, 2),
        "terrains",
        np.round(h.mean((0, 2)) * 100, 2),
    )
# Two tokens, one real column, one bin. Exact balanced and softmax solutions.
a = 1 / (1 + np.exp(-np.array([8.0, 4.0])))
b = 1 / (1 + np.exp(-np.array([2.0, -2.0])))
print("pooled signs", a @ [1, -2], b @ [1, -2])
