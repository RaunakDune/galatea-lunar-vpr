"""Hold v2 NetVLAD settings fixed. Simulated heading error draws held across lighting."""

import json

import numpy as np
from decision import evaluate, load
from study_paths import RESULTS

M = json.load(open(RESULTS / "decision.json"))["v2"]["v2nv"]
for key, r in M.items():
    print(
        key,
        r["params"],
        np.round(r["terrain"], 2),
        round(r["median_m"], 2),
        round(r["p90_m"], 2),
    )
Z = [load("v2", j) for j in range(1001, 1004)]
db = [np.load(RESULTS / f"v2_t{j}.npz")["poses"] for j in range(1001, 1004)]


def success(z, a, b):
    ok, _, idx, d = evaluate(z, "v2nv", a, b)
    ang = z[5][np.arange(len(idx)), idx]
    return np.stack([(d < r) & (ang < 60) for r in (3, 5, 10, 20)], 1)


for key in M:
    if key == "shuffle":
        continue
    X = np.vstack([success(z, *M[key]["params"]) for z in Z])
    print(key, "3/5/10/20 m", np.round(X.mean(0) * 100, 2))
    if key == "global":
        base = X
    print("rescued/broken", sum(X[:, 2] & ~base[:, 2]), sum(base[:, 2] & ~X[:, 2]))
# hold the map kernel and fit fixed. Draw a new error per place.
for sd, bias in [(0, 0), (5, 0), (10, 0), (20, 0), (30, 0), (10, 20), (10, 45)]:
    rng = np.random.default_rng(453)
    sims = []
    for trial in range(20):
        scores = []
        for z, p in zip(Z, db):
            y = p[150:, 2] + np.tile(rng.normal(bias, sd, 150), 7)
            diff = np.abs((y[:, None] - p[None, :150, 2] + 180) % 360 - 180)
            zz = (*z[:4], diff, *z[5:])
            scores.append(
                [
                    evaluate(zz, "v2nv", *M[key]["params"])[0].mean() * 100
                    for key in ["heading", "both"]
                ]
            )
        sims.append(np.mean(scores, 0))
    print(
        "sd/bias",
        sd,
        bias,
        "avg heading/both",
        np.round(np.mean(sims, 0), 2),
        "sd",
        np.round(np.std(sims, 0), 2),
    )
for i, p in enumerate(db):
    f = np.load(RESULTS / f"v1_t{1001 + i}.npz")
    assert np.array_equal(f["poses"], p)
    assert np.array_equal(f["files"], np.load(RESULTS / f"v2_t{1001 + i}.npz")["files"])
print("v1 v2 pose/order equality OK")
