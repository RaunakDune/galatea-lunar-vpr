"""Compare panorama galleries and multi-view aggregation using archived CPU descriptors."""

import collections
import json
import re

import numpy as np
import torch
from study_paths import CACHE

home = CACHE
torch.set_num_threads(2)
D = home / "apollo_bench"
p = torch.load(D / "apollo_center.pt", weights_only=False, map_location="cpu")
ps = json.load(open(home / "apollo_meta/pans_final.json"))
st, mi, pan = p["station"], p["mission"], p["pan"]
assert all(
    f in ps[j]["frames"] and s == ps[j]["station"]
    for f, j, s in zip(p["frames"], pan, st)
)
# SEVA distinct from numbered EVAs. Indices checked against station/time metadata.
ev = np.array(
    [
        np.searchsorted(
            {15: [22, 25, 34], 16: [38, 43, 51], 17: [55, 60, 69]}.get(m, []),
            j,
            side="right",
        )
        for j, m in zip(pan, mi)
    ]
)
fam = collections.defaultdict(list)
for name in p["desc"]:
    fam[re.sub("_s[0-9]+$", "", name)].append(name)
print(fam)
out = {}
for regime in [
    "original",
    "different EVA",
    "same EVA",
    "alias merged",
    "different EVA merged",
]:
    s = st.copy()
    if "merged" in regime:
        s = np.where(st == "A15-8", "A15-ALSEP", s)
    allowed = (mi[:, None] == mi) & (pan[:, None] != pan)
    if "different" in regime:
        allowed &= ev[:, None] != ev
    if "same" in regime:
        allowed &= ev[:, None] == ev
    pos = allowed & (s[:, None] == s)
    use = pos.any(1) & (mi >= 15)
    pans = np.unique(pan[use])
    stats = {
        "n": int(use.sum()),
        "pans": len(pans),
        "chance": float(np.mean(pos[use].sum(1) / allowed[use].sum(1)) * 100),
        "stations": dict(collections.Counter(s[use])),
    }
    print(regime, stats, flush=True)
    out[regime] = {"meta": stats}
    for f, names in fam.items():
        if regime != "original" and f not in [
            "salad_zs",
            "salad_fixedillum",
            "salad",
            "galatea",
            "netvlad",
            "lam0",
            "rft_netvlad",
            "rft_galatea",
        ]:
            continue
        results = []
        for name in names:
            X = p["desc"][name].astype("f")
            # Recompute from fp16 descriptors for modified galleries.
            A = X @ X.T
            rows = []
            for j in pans:
                q = np.where(pan == j)[0]
                db = np.where(allowed[q[0]])[0]
                S = A[np.ix_(q, db)]
                hits = s[db] == s[q[0]]
                raw = hits[S.argmax(1)]
                base = (
                    (s[p["models"][name]["cand"][q, 0]] == s[q])
                    if regime in ["original", "alias merged"]
                    else raw
                )
                # Hub correction uses only gallery, excludes candidate's own panorama.
                G = A[np.ix_(db, db)]
                G[pan[db, None] == pan[db]] = np.nan
                hub = (
                    np.nanmean(G, 1)
                    if np.unique(pan[db]).size > 1
                    else np.zeros(db.size)
                )
                B = S - hub[None, :]
                # Each candidate panorama offers a set of overlapping views.
                # Compare mean best view, symmetric cover, and reciprocal distinctiveness.
                groups = np.unique(pan[db])
                scores = []
                for k in groups:
                    ix = pan[db] == k
                    T = S[:, ix]
                    R = T - T.mean(0, keepdims=True) - S.mean(1, keepdims=True)
                    scores.append(
                        [
                            T.max(1).mean(),
                            (T.max(1).mean() + T.max(0).mean()) / 2,
                            (R.max(1).mean() + R.max(0).mean()) / 2,
                        ]
                    )
                ok = np.array([hits[pan[db] == k][0] for k in groups])
                win = ok[np.argmax(scores, 0)]
                rows.append(
                    [
                        int(j),
                        str(s[q[0]]),
                        len(q),
                        base.mean(),
                        raw.mean(),
                        hits[B.argmax(1)].mean(),
                        *win.astype(float),
                        ok.mean(),
                    ]
                )
            results.append(np.array([r[3:] for r in rows]))
        Z = np.mean(results, 0)
        w = np.array([r[2] for r in rows])
        out[regime][f] = {
            "seeds": len(names),
            "frame_weighted": (100 * np.average(Z, 0, weights=w)).tolist(),
            "pan_weighted": (100 * Z.mean(0)).tolist(),
            "per_pan": {r[0]: [r[1], r[2], *z] for r, z in zip(rows, Z.tolist())},
        }
        print(f, np.round(100 * np.average(Z, 0, weights=w), 2), flush=True)
json.dump(
    {
        "columns": [
            "reference",
            "fp16",
            "gallery_center",
            "forward",
            "symmetric",
            "distinctive",
            "uniform_pan",
        ],
        **out,
    },
    open("pan.json", "w"),
    indent=1,
)
