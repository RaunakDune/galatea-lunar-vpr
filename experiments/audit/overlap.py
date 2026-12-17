"""DESPINA training-set membership by NASA frame ID, for the archived A15 map."""

import collections
import json
import re

import numpy as np
import torch
from study_paths import CACHE

D = CACHE / "despina/runs/main/train_set"
rows = [x for f in sorted(D.glob("meta_shard*.json")) for x in json.load(open(f))]


def key(x):
    m = re.search(r"AS(\d+)-(\d+)-(\d+)", x.upper())
    return tuple(map(int, m.groups())) if m else x


idx = {key(x["stem"]): x["split"] for x in rows}
if not rows or len(idx) != len(rows):
    raise ValueError(
        "Missing or duplicate training records. Check GALATEA_AUDIT_CACHE."
    )
print(len(rows), len(idx), collections.Counter(idx.values()))
r = torch.load(
    CACHE / "apollo_bench/r2r_a15.pt", weights_only=False, map_location="cpu"
)
spl = np.array([idx.get(key(f), "unlisted") for f in r["q_frames"]])
print(collections.Counter(spl))
st = r["q_station"]
db = np.array([v["station"] for v in r["views"]])
out = {f: [str(s), str(k)] for f, s, k in zip(r["q_frames"], st, spl)}
for group in ["train", "val", "unlisted", "nontrain"]:
    sel = spl == group if group != "nontrain" else spl != "train"
    if not sel.any():
        continue
    print(group, dict(collections.Counter(st[sel])))
    for tag, z in r["db"].items():
        for fam in ["salad_zs", "rft_galatea", "rft_netvlad"]:
            hits = np.array(
                [
                    db[a["cand"][:, 0]] == st
                    for k, a in z.items()
                    if k == fam or k.startswith(fam + "_s")
                ]
            )
            print(tag, fam, hits.shape, round(100 * hits[:, sel].mean(), 2))
json.dump(out, open("overlap.json", "w"), indent=1)
