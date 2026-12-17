"""Score field over geo-tagged images. No test labels needed to choose predictions."""

import json

import numpy as np
from study_paths import RESULTS as root

out = {}


def load(v, i):
    a = np.load(root / f"{v}_t{i}.npz")
    n = len(a["poses"]) // 8
    db = a["poses"][:n]
    q = a["poses"][n:]
    assert len(q) == 7 * n and np.allclose(q.reshape(7, n, 3), q[:n])
    assert all(
        f.startswith("q_C" + str(j // n) + "_") for j, f in enumerate(a["files"][n:])
    )

    def offset(x, y):
        return np.linalg.norm(x[:, None, :2] - y[None, :, :2], axis=2), np.abs(
            (x[:, None, 2] - y[:, 2] + 180) % 360 - 180
        )

    D, H = offset(q, db)
    d, h = offset(db, db)
    # Additional heading instrument, simulated independent errors per place, held across light.
    rng = np.random.default_rng(i)
    obs = q.copy()
    obs[:, 2] += np.tile(rng.normal(0, 10, n), 7)
    _, E = offset(obs, db)
    W = ((d < 10) & (h < 60)).astype(float)
    A = {k: a[k].astype(float) for k in a.files if k not in ("poses", "files")}
    return A, (D < 10) & (H < 60), (D <= 10) & (H <= 45), W, E, H, D


def evaluate(z, k, scale=0, weight=0, shuffle=False):
    A, Y, Y45, W, E, H, D = z
    S = A[k]
    if shuffle:
        ix = np.random.default_rng(97).permutation(len(W))
        W = W[ix][:, ix]
    if weight:
        S = S - weight * (E / 20) ** 2
    if scale:
        P = np.exp((S - S.max(1, keepdims=True)) / scale)
        S = P @ W + 1.0e-12 * P
    pred = S.argmax(1)
    idx = (np.arange(len(S)), pred)
    return Y[idx], Y45[idx], pred, D[idx]


if __name__ == "__main__":
    for v in ["v2", "v1"]:
        val = load(v, 901)
        test = [load(v, i) for i in [1001, 1002, 1003]]

        def report(a):
            h = np.stack([t[0] for t in a]).reshape(3, 7, -1)
            d = np.stack([t[3] for t in a])
            return dict(
                r1=100 * h.mean(),
                r45=100 * np.mean([t[1] for t in a]),
                hard=100 * h[:, [2, 5, 6]].mean(),
                terrain=(h.mean((1, 2)) * 100).tolist(),
                by_sun=(100 * h.mean((0, 2))).tolist(),
                median_m=np.median(d),
                p90_m=np.percentile(d, 90),
            )

        print(
            v,
            "measured yaw baseline",
            np.mean([z[1][np.arange(len(z[1])), z[4].argmin(1)] for z in test]) * 100,
        )
        out[v] = {}
        for k in val[0]:
            row = {}
            for typ in ["global", "region", "heading", "both", "shuffle"]:
                if typ == "shuffle":
                    a, b = row["region"]["params"]
                else:
                    scales = (
                        [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
                        if typ in ("region", "both")
                        else [0]
                    )
                    weights = (
                        [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
                        if typ in ("heading", "both")
                        else [0]
                    )
                    a, b = max(
                        [(a, b) for a in scales for b in weights],
                        key=lambda ab: evaluate(val, k, *ab)[0].mean(),
                    )
                row[typ] = dict(
                    params=[a, b],
                    **report([evaluate(z, k, a, b, typ == "shuffle") for z in test]),
                )
            out[v][k] = row
            print(
                v,
                k,
                "45deg",
                round(row["global"]["r45"], 2),
                [
                    (j, round(r["r1"], 2), round(r["hard"], 2), r["params"])
                    for j, r in row.items()
                ],
            )
        for k in ["frozen0.0", "frozen1.0"]:
            print(
                v,
                k,
                "top1 disagrees vs .5",
                np.mean(
                    [z[0][k].argmax(1) != z[0]["frozen0.5"].argmax(1) for z in test]
                )
                * 100,
            )
    json.dump(out, open("decision.json", "w"), indent=1)
