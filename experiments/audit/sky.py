"""Compare photo skylines to the archived geometries; test station-level exchangeability."""

import collections
import itertools
import json
import re
from pathlib import Path

import numpy as np
import torch
from despina.metrics import extract_skyline, resample_skyline
from PIL import Image
from study_paths import CACHE

D = CACHE / "apollo_bench"
r = torch.load(D / "r2r_a15.pt", weights_only=False, map_location="cpu")
V = r["views"]
stations, d = np.unique([v["station"] for v in V], return_inverse=True)
q = np.searchsorted(stations, r["q_station"])
assert np.all(stations[q] == r["q_station"]) and np.all(np.bincount(d) == 12)
n = len(stations)
perm = np.array(list(itertools.permutations(range(n))), dtype=np.int16)
result = {"stations": stations.tolist(), "q_counts": np.bincount(q).tolist()}


def test(name, choices):
    C = np.mean(
        [np.bincount(q * n + a, minlength=n * n).reshape(n, n) for a in choices], 0
    )
    R = C / C.sum(1, keepdims=True)

    def stat(C):
        v = C[np.arange(n), perm].sum(1)
        return [100 * C.trace() / C.sum(), float(np.mean(v >= C.trace() - 1e-8))]

    result[name] = {"frame": stat(C), "station": stat(R), "matrix": C.tolist()}
    print(
        name,
        np.round(stat(C) + stat(R), 4),
        "per station",
        np.round(R.diagonal() * 100, 1),
        flush=True,
    )


for tag, models in r["db"].items():
    groups = collections.defaultdict(list)
    for a, b in models.items():
        groups[re.sub("_s[0-9]+$", "", a)].append(d[b["cand"][:, 0]])
    for f, choices in groups.items():
        test(tag + " " + f, choices)
N = 256
F = np.array(
    [
        resample_skyline(np.load(D / "views_a15" / v["name"] / "skyline.npy"), N, 1024)
        for v in V
    ]
)
print("Bad refs", np.sum(~np.isfinite(F).all(1)))
if not Path("profiles.npy").exists():
    Y = np.array(
        [
            extract_skyline(
                Image.open(D / "img" / (f + ".png")).convert("L").resize((N, N)),
                sky="dark",
            )
            for f in r["q_frames"]
        ]
    )
    np.save("profiles.npy", Y)
Y = np.load("profiles.npy")


def score(name, A, B):
    S = ((A[:, None] - B[None]) ** 2).mean(-1)
    S[:, ~np.isfinite(B).all(1)] = np.inf
    test(name, [d[S.argmin(1)]])


score("raw skyline", Y, F)


def residual(A):
    x = np.linspace(-1, 1, A.shape[1])
    return A - A.mean(1, keepdims=True) - (A @ x)[:, None] * x / (x @ x)


score("linear nuisance removed", residual(Y), residual(F))


# Search nearby headings inside each 49 degree map view. Normalize residual
# relief and pool across adjacent sub-windows by sharing a single alignment.
def unit(A):
    return A / np.maximum(np.linalg.norm(A, axis=-1, keepdims=True), 1e-5)


x = np.arange(N) - N / 2 + 0.5
fl = N / 2 / np.tan(np.deg2rad(24.5))


def sample(A, t):
    return np.array([np.interp(fl * np.tan(np.deg2rad(t)), x, y) for y in A])


t = np.linspace(-15, 15, 101)
U = unit(residual(sample(Y, t)))
best = np.full((len(q), len(V)), -np.inf)
for off in np.arange(-9, 9.01, 0.5):
    W = unit(residual(sample(F, t + off)))
    best = np.fmax(best, U @ W.T)
test("shape search", [d[best.argmax(1)]])
# multiview, unordered robust score under unknown heading
P = np.array(r["q_pan"])
H = np.stack([best[:, d == j].max(1) for j in range(n)], 1)
m = np.array([np.median(H[P == p], 0).argmax() for p in P])
test("pan median shape", [m])
json.dump(result, open("sky.json", "w"), indent=1)
