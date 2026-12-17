"""Whole pan and fixed-budget views. Model selection is exploratory."""

import json

import numpy as np
import torch
from study_paths import CACHE

r = torch.load(
    CACHE / "apollo_bench/apollo_center.pt", weights_only=False, map_location="cpu"
)
s, mi, p = r["station"], r["mission"], r["pan"]
out = {}
for f in ["salad_zs", "rft_galatea", "salad_fixedillum"]:
    models = [n for n in r["desc"] if n == f or n.startswith(f + "_s")]
    runs = []
    for name in models:
        X = r["desc"][name].astype("f")
        A = X @ X.T
        rows = []
        for j in np.unique(p[mi >= 15]):
            q = np.where(p == j)[0]
            db = np.where((p != j) & (mi == mi[q[0]]))[0]
            if s[q[0]] not in s[db]:
                continue
            groups = np.unique(p[db])
            good = np.array([s[p == k][0] == s[q[0]] for k in groups])
            ix = [np.where(p[db] == k)[0] for k in groups]
            for budget in [4, 8, 0]:
                # Evenly spaced indices, approximating a circular camera sweep.
                u = q[(np.arange(budget) * len(q) // budget)] if budget else q
                S = A[np.ix_(u, db)]
                L = len(u)
                phase = np.arange(L) / L
                rng = np.random.default_rng(j + 7919 * budget)
                votes = p[db[S.argmax(1)]]
                scores = []
                for k, a in zip(groups, ix):
                    T = S[:, a]
                    H = len(a)
                    C = T - T.mean(0) - S.mean(1, keepdims=True)

                    def align(C):
                        # Uniform angular grid, two possible sweep directions; interpolate adjacent reference frames.
                        x = (
                            np.arange(2 * H)[None, None, :] / 2
                            + np.array([-1, 1])[:, None, None]
                            * phase[None, :, None]
                            * H
                        ) % H
                        b = np.floor(x).astype(int)
                        w = x - b
                        row = np.arange(L)[None, :, None]
                        return (
                            ((1 - w) * C[row, b % H] + w * C[row, (b + 1) % H])
                            .mean(1)
                            .max()
                        )

                    scores.append(
                        [
                            np.mean(votes == k),
                            T.mean(),
                            T.max(1).mean(),
                            (C.max(1).mean() + C.max(0).mean()) / 2,
                            align(C),
                            align(C[:, rng.permutation(H)]),
                        ]
                    )
                scores = np.array(scores)
                tie = scores == scores.max(0)
                rows.append(
                    [
                        int(j),
                        str(s[q[0]]),
                        budget,
                        *((tie * good[:, None]).sum(0) / tie.sum(0)).tolist(),
                    ]
                )
        runs.append(np.array([r[3:] for r in rows]))
    V = np.mean(runs, 0)
    out[f] = {
        "models": models,
        "details": [a[:3] + b.tolist() for a, b in zip(rows, V)],
    }
    for k in [4, 8, 0]:
        mask = np.array([a[2] == k for a in rows])
        print(f, k, np.round(100 * V[mask].mean(0), 2))
json.dump(
    {
        "columns": [
            "pan",
            "station",
            "budget",
            "vote",
            "mean",
            "forward",
            "distinctive",
            "phase",
            "shuffled",
        ],
        **out,
    },
    open("circle.json", "w"),
    indent=1,
)
