"""Re-extract image scores using one visible GPU. Writes NPZ files in the working directory."""

import copy
import json
import sys

import numpy as np
import torch
from PIL import Image
from study_paths import CACHE
from study_paths import REPO as repo

sys.path.insert(0, str(repo / "src"))
import aggregators as ag
import nets

G = CACHE / "galatea"
assert torch.cuda.device_count() == 1
torch.set_grad_enabled(False)
ds = nets.DinoSalad().cuda().eval()
bb = ds.model
heads = {}


def head(R, h):
    h.load_state_dict(torch.load(R / "head.pt", map_location="cpu", weights_only=True))
    return h.cuda().eval()


ref = head(G / "results_gpu/runs/galatea_s0", ag.OTHead())
for tag, folder in [
    ("v1nv", "results_robust/runs/rft_netvlad_s0"),
    ("v1ot", "results_robust/runs/rft_galatea_s0"),
    ("v2nv", "audit_exp/runs/ft1e-4_v2_netvlad_s0"),
    ("v2ot", "audit_exp/runs/ft1e-4_v2_lam0_s0"),
]:
    R = G / folder
    model = copy.deepcopy(bb)
    weights = torch.load(R / "backbone_ft.pt", map_location="cpu", weights_only=True)
    assert set(weights) == {
        k
        for k in model.state_dict()
        if k.startswith(("blocks.8.", "blocks.9.", "blocks.10.", "blocks.11.", "norm."))
    }
    model.load_state_dict(weights, strict=False)
    h = (
        ag.NetVLADHead()
        if tag.endswith("nv")
        else ag.OTHead(mode="learn" if tag == "v1ot" else "softmax")
    )
    heads[tag] = (model, head(R, h))


def tokens(z, b):
    for block in b.blocks[8:]:
        z = block(z)
    z = b.norm(z)
    return z[:, 1:].transpose(1, 2).reshape(len(z), 768, 15, 20), z[:, 0]


for ver, root in [("v2", G / "data_v2"), ("v1", repo / "data/lunarsim")]:
    for split in ("val", "test"):
        for d in sorted((root / split).glob("t*")):
            m = json.load(open(d / "meta.json"))
            rows = m["db"] + m["q"]
            n = len(m["db"])
            data = {}
            for i in range(0, len(rows), 32):
                imgs = [np.array(Image.open(d / a["file"])) for a in rows[i : i + 32]]
                z = bb.prepare_tokens_with_masks(
                    nets.to_rgb_tensor(imgs, (210, 280)).cuda()
                )
                for block in bb.blocks[:8]:
                    z = block(z)
                t = tokens(z, bb)
                y = {"zs": ds.agg(t)}
                for lam in [0.0, 0.5, 1.0]:
                    ref.mode = "fixed"
                    ref.lam0 = lam
                    y["frozen" + str(lam)] = ref(t)
                for k, (model, h) in heads.items():
                    y[k] = h(tokens(z, model))
                for k, x in y.items():
                    data.setdefault(k, []).append(x.cpu().numpy())
            A = {k: np.concatenate(x) for k, x in data.items()}
            np.savez_compressed(
                ver + "_" + d.name + ".npz",
                **{k: x[n:] @ x[:n].T for k, x in A.items()},
                poses=np.array([[r["x"], r["y"], r["yaw"]] for r in rows]),
                files=np.array([r["file"] for r in rows]),
            )
            print(ver, d.name, "finished", flush=True)
