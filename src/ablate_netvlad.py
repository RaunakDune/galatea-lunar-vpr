"""Controlled ablation isolating the four bundled differences between OTHead(lam=0, no dust-bin)
and NetVLADHead under joint backbone fine-tuning (identical protocol to train_ft.py):
  1. --norm_h        : L2-normalise reduced patch features h_i before pooling
  2. --linear_score  : score clusters via linear Conv1d(l, m, 1) on h_i instead of 2-layer MLP on raw tokens
  3. --residual      : subtract weighted learned centroids from pooled cluster sums
  4. --kmeans_init   : initialise centroids (and linear scorer, if enabled) via k-means on 200 training images

Usage:
  python ablate_netvlad.py --name ft1e-4_nvabl_normh_s0 --norm_h --seed 0 --bb_lr 1e-4 --device cuda:0
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import paths
import os, json, glob, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import nets
from aggregators import mlp_conv, TokenMLP
from common import ROOT, load_meta, recall_from_sim, summarize

p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--norm_h', action='store_true')
p.add_argument('--linear_score', action='store_true')
p.add_argument('--residual', action='store_true')
p.add_argument('--kmeans_init', action='store_true')
p.add_argument('--m', type=int, default=64)
p.add_argument('--l', type=int, default=128)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--steps', type=int, default=1000)
p.add_argument('--lr', type=float, default=4e-4)
p.add_argument('--bb_lr', type=float, default=1e-4)
p.add_argument('--ft_blocks', type=int, default=4)
p.add_argument('--P', type=int, default=24)
p.add_argument('--train_glob', default=f'{ROOT}/train/t*')
p.add_argument('--eval_split', default='val,test')
p.add_argument('--device', default='cuda:0')
p.add_argument('--prefix_cache', default='', help='optional path to cache/reuse frozen prefix tensors')
args = p.parse_args()

torch.manual_seed(args.seed); np.random.seed(args.seed)
DEV = torch.device(args.device)
OUT = f'{paths.RESULTS}/runs/{args.name}'
os.makedirs(OUT, exist_ok=True)
DINO_SIZE = (210, 280)


class BridgeHead(nn.Module):
    """Parameterised bridge from OTHead(lam=0, no dust-bin) to NetVLADHead."""

    def __init__(self, C=768, m=64, l=128, token_dim=256, drop=0.3,
                 norm_h=False, linear_score=False, residual=False):
        super().__init__()
        self.m, self.l = m, l
        self.norm_h, self.linear_score, self.residual = norm_h, linear_score, residual
        self.f = mlp_conv(C, 512, l, drop)
        if linear_score:
            self.assign = nn.Conv1d(l, m, 1)
        else:
            self.score = mlp_conv(C, 512, m, drop)
        if residual:
            self.centroids = nn.Parameter(torch.randn(m, l) * 0.1)
        self.tok = TokenMLP(C, token_dim)

    def forward(self, x):
        f, t = x
        z = self.f(f).flatten(2)                                   # B, l, n
        if self.norm_h:
            z = F.normalize(z, dim=1)
        logits = self.assign(z) if self.linear_score else self.score(f).flatten(2)
        a = F.softmax(logits, dim=1)                               # B, m, n
        V = torch.einsum('bmn,bln->bml', a, z)
        if self.residual:
            V = V - a.sum(-1, keepdim=True) * self.centroids[None]
        V = F.normalize(V, dim=-1).flatten(1)
        return F.normalize(torch.cat([self.tok(t), V], -1), dim=-1)


# ------------------------------------------------------------------ backbone split
ds = nets.DinoSalad()
bb = ds.model.to(DEV)
NB = len(bb.blocks)
K0 = NB - args.ft_blocks
for prm in bb.parameters():
    prm.requires_grad_(False)
train_mods = list(bb.blocks[K0:]) + [bb.norm]
for mod in train_mods:
    for prm in mod.parameters():
        prm.requires_grad_(True)


@torch.no_grad()
def prefix(imgs):
    x = nets.to_rgb_tensor(imgs, DINO_SIZE).to(DEV)
    z = bb.prepare_tokens_with_masks(x)
    for blk in bb.blocks[:K0]:
        z = blk(z)
    return z.half().cpu()


def suffix(z):
    for blk in bb.blocks[K0:]:
        z = blk(z)
    z = bb.norm(z)
    B = z.shape[0]
    f = z[:, 1:].reshape(B, DINO_SIZE[0] // 14, DINO_SIZE[1] // 14, -1).permute(0, 3, 1, 2)
    return f, z[:, 0]


def cache_dir(d, names, bs=64):
    out = []
    for i in range(0, len(names), bs):
        out.append(prefix([np.array(Image.open(f'{d}/{n}')) for n in names[i:i + bs]]))
    return torch.cat(out)


# ------------------------------------------------------------------ data
t0 = time.time()
if args.prefix_cache and os.path.exists(args.prefix_cache):
    cached = torch.load(args.prefix_cache, weights_only=False)
    Z, lab, xy, terr = cached['Z'], cached['lab'], cached['xy'], cached['terr']
else:
    lab, xy, terr, Z = [], [], [], []
    for ti, d in enumerate(sorted(glob.glob(args.train_glob))):
        meta = json.load(open(f'{d}/meta.json'))
        assert len(meta['db']) == 0
        Z.append(cache_dir(d, [m['file'] for m in meta['q']]))
        for mm in meta['q']:
            lab.append(ti * 10000 + mm['place']); xy.append((mm['x'], mm['y'])); terr.append(ti)
    Z = torch.cat(Z)
    lab = np.array(lab); xy = np.array(xy); terr = np.array(terr)
    if args.prefix_cache:
        tmp = f'{args.prefix_cache}.{os.getpid()}.tmp'
        torch.save({'Z': Z, 'lab': lab, 'xy': xy, 'terr': terr}, tmp)
        os.replace(tmp, args.prefix_cache)

Z = Z.pin_memory()
places = np.unique(lab)
by_place = {pl: np.nonzero(lab == pl)[0] for pl in places}
place_xy = {pl: xy[by_place[pl]].mean(0) for pl in places}
print(f'train: {len(lab)} imgs, {len(places)} places, ready in {time.time() - t0:.0f}s', flush=True)

# ------------------------------------------------------------------ head
head = BridgeHead(m=args.m, l=args.l, norm_h=args.norm_h,
                  linear_score=args.linear_score, residual=args.residual)
if args.kmeans_init:
    with torch.no_grad():
        idx = np.random.choice(len(lab), 200, replace=False)
        f, _ = suffix(Z[idx].float().to(DEV))
        z = head.f(f.cpu()).flatten(2)
        if args.norm_h:
            z = F.normalize(z, dim=1)
        z = z.permute(0, 2, 1).reshape(-1, args.l)
        from sklearn.cluster import KMeans
        km = KMeans(args.m, n_init=1, random_state=args.seed).fit(z.numpy())
        c = torch.tensor(km.cluster_centers_, dtype=torch.float32)
        if args.residual:
            head.centroids.data = c
        if args.linear_score:
            head.assign.weight.data = (2 * 10 * F.normalize(c, dim=1))[:, :, None]
            head.assign.bias.data = -10 * c.norm(dim=1)
head = head.to(DEV)

bb_params = [prm for mod in train_mods for prm in mod.parameters()]
groups = [{'params': list(head.parameters()), 'lr': args.lr}, {'params': bb_params, 'lr': args.bb_lr}]
opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g['lr'] for g in groups], total_steps=args.steps,
                                            pct_start=0.1)


def ms_loss(D, labels, ign, alpha=1.0, beta=50.0, base=0.0, eps=0.1):
    S = D @ D.T
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=D.device)
    posm = same & ~eye
    negm = ~same & ~ign
    loss, cnt = 0.0, 0
    for i in range(len(labels)):
        sp, sn = S[i][posm[i]], S[i][negm[i]]
        if len(sp) == 0 or len(sn) == 0:
            continue
        hn = sn[sn + eps > sp.min()]
        hp = sp[sp - eps < sn.max()]
        if len(hn) == 0 and len(hp) == 0:
            continue
        lp = torch.log1p(torch.exp(-alpha * (hp - base)).sum()) / alpha if len(hp) else 0.0
        ln = torch.log1p(torch.exp(beta * (hn - base)).sum()) / beta if len(hn) else 0.0
        loss = loss + lp + ln; cnt += 1
    return loss / max(cnt, 1)


rng = np.random.default_rng(args.seed)
t1 = time.time()
head.train(); bb.train()
for step in range(args.steps):
    pl = rng.choice(places, args.P, replace=False)
    idx = np.concatenate([by_place[q] for q in pl])
    L = torch.tensor(lab[idx], device=DEV)
    pxy = np.array([place_xy[lab[i]] for i in idx]); ptr = terr[idx]
    near = (np.linalg.norm(pxy[:, None] - pxy[None], axis=-1) < 15) & (ptr[:, None] == ptr[None])
    ign = torch.tensor(near, device=DEV) & (L[:, None] != L[None, :])
    D = head(suffix(Z[idx].to(DEV, non_blocking=True).float()))
    loss = ms_loss(D, L, ign)
    if not torch.is_tensor(loss):
        sched.step(); continue
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step % 100 == 0 or step == args.steps - 1:
        print(f'step {step} loss {float(loss):.4f} {time.time() - t1:.0f}s', flush=True)
train_time = time.time() - t1
del Z
head.eval(); bb.eval()
torch.save(head.state_dict(), f'{OUT}/head.pt')


@torch.no_grad()
def describe_dir(d, names, bs=64):
    out = []
    for i in range(0, len(names), bs):
        z = prefix([np.array(Image.open(f'{d}/{n}')) for n in names[i:i + bs]]).float().to(DEV)
        out.append(head(suffix(z)).cpu())
    return torch.cat(out)


res_all = {}
for split in args.eval_split.split(','):
    T = load_meta(split)
    hits, conds = [], []
    for Tt in T:
        names = [m['file'] for m in Tt['meta']['db']] + [m['file'] for m in Tt['meta']['q']]
        D = describe_dir(Tt['dir'], names).numpy()
        db, q = D[:Tt['ndb']], D[Tt['ndb']:]
        h, _ = recall_from_sim(q @ db.T, Tt['pos'])
        hits.append(h); conds.append(Tt['qcond'])
    r = summarize(hits, conds)
    for N in (1, 5, 10):
        r[f'hits_R{N}'] = np.concatenate([h[N] for h in hits]).astype(int).tolist()
    res_all[split] = r
    print(split, {k: round(v, 1) for k, v in r.items() if not k.startswith('hits') and '_' not in k}, flush=True)

info = {'args': vars(args), 'train_time_s': train_time, 'gpu': torch.cuda.get_device_name(DEV),
        'n_params_head': sum(prm.numel() for prm in head.parameters()),
        'n_params_backbone_trained': sum(prm.numel() for prm in bb_params)}
with torch.no_grad():
    info['desc_dim'] = int(head((torch.zeros(1, 768, 15, 20, device=DEV), torch.zeros(1, 768, device=DEV))).shape[1])
json.dump({'info': info, 'results': res_all}, open(f'{OUT}/results.json', 'w'))
print('DONE', args.name, flush=True)
