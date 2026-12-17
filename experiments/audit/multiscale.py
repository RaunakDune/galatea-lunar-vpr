"""Explore nearby references with each neighbor weighted at most half as much as the central frame.
Select on validation by averaging recalls at multiple radii."""

import numpy as np
from decision import load

for v in ["v1", "v2"]:
    val = load(v, 901)
    test = [load(v, i) for i in range(1001, 1004)]
    for k in ["zs", v + "nv", v + "ot"]:

        def metric(z, t, b, g):
            A, Y, Y45, W, E, H, D = z
            S = A[k] - b * (E / 20) ** 2
            L = np.exp((S - S.max(1, keepdims=True)) / t)
            # retain central candidate evidence, use up to 50% for its local map support
            V = L + g * (L @ W - L)
            idx = np.arange(len(S)), V.argmax(1)
            return np.stack([(D[idx] < r) & (H[idx] < 60) for r in (3, 5, 10, 20)])

        for heading in [False, True]:
            grid = [
                (t, b, g)
                for b in ([0, 0.001, 0.003, 0.01, 0.03] if heading else [0])
                for g in (0, 0.25, 0.5)
                for t in (0.001, 0.003, 0.01, 0.03, 0.1)
            ]
            pars = max(grid, key=lambda p: metric(val, *p).mean())
            M = np.array([metric(z, *pars) for z in test])
            print(
                v,
                k,
                heading,
                pars,
                "3/5/10/20",
                np.round(100 * M.mean((0, 2)), 2),
                "terrain10",
                np.round(M[:, 2].mean(1) * 100, 2),
            )
