"""Aggregate all results into LaTeX tables, a numbers file (macros used in the text), and figures.
Every number in the paper's experiments section is produced here from the raw result files."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import paths
import os
import json, glob, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import CONDS

R = paths.RESULTS
P = paths.PAPER
SH = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6']
SHW = ['Czero', 'Cone', 'Ctwo', 'Cthree', 'Cfour', 'Cfive', 'Csix']
macros = {}


def M(name, val, fmt='{:.1f}'):
    macros[name] = fmt.format(val) if not isinstance(val, str) else val


RG = os.path.join(R, 'gpu')          # GPU runs (backbone fine-tuning, cross-hardware reproduction)


def load_run(name, split='test', root=None):
    f = f'{root or R}/runs/{name}/results.json'
    if not os.path.exists(f):
        return None
    j = json.load(open(f))
    return j['results'].get(split), j['info']


def agg(prefix, seeds=(0, 1, 2), split='test', root=None):
    rs = [load_run(f'{prefix}_s{s}', split, root) for s in seeds]
    rs = [r for r in rs if r is not None and r[0] is not None]
    if not rs:
        return None
    keys = ['R@1', 'R@5', 'R@10'] + [f'R@1_{c}' for c in CONDS]
    out = {k: (float(np.mean([r[0][k] for r in rs])), float(np.std([r[0][k] for r in rs])), len(rs)) for k in keys}
    out['info'] = rs[0][1]
    out['lams'] = [r[1].get('lam') for r in rs]
    out['dust'] = [r[1].get('dustbin') for r in rs]
    out['hits'] = {N: np.mean([np.array(r[0][f'hits_R{N}']) for r in rs], 0) for N in (1, 5, 10)}
    out['n'] = len(rs)
    return out


def cell(m, s=None, n=1, bold=False):
    t = f'{m:.1f}' if (s is None or n < 2) else f'{m:.1f}{{\\scriptsize$\\pm${s:.1f}}}'
    return f'\\textbf{{{t}}}' if bold else t


BOOT = os.environ.get('GALATEA_BOOT', 'place')   # 'place' (default) or 'query'


def paired_boot(a, b, B=5000, seed=0):
    """95% CI of mean(a-b) (percentage points).
    BOOT='query' resamples queries. BOOT='place' resamples places: test queries are ordered by scene, then Sun
    condition, then place (3 x 7 x 150), so query k belongs to place (k // 1050) * 150 + k % 150, and all seven
    queries of a resampled place enter together. Each place is one draw, which accounts for the correlation
    between the seven Sun conditions of a place."""
    rng = np.random.default_rng(seed)
    d = (np.asarray(a, float) - np.asarray(b, float)) * 100
    n = len(d)
    if BOOT == 'place' and n % 1050 == 0:
        k = np.arange(n); pid = (k // 1050) * 150 + k % 150
        npl = pid.max() + 1
        per = np.bincount(pid, weights=d, minlength=npl); cnt = np.bincount(pid, minlength=npl)
        s = np.array([(lambda i: per[i].sum() / cnt[i].sum())(rng.integers(0, npl, npl)) for _ in range(B)])
    else:
        s = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B)])
    return d.mean(), np.percentile(s, 2.5), np.percentile(s, 97.5)


# ------------------------------------------------------------------ main table
zs = json.load(open(f'{R}/zeroshot_test_val.json'))
rows = []
for key, lab, dim in [('CosPlace-R50', 'CosPlace-R50~\\cite{berton2022cosplace}', 512),
                      ('EigenPlaces-R50', 'EigenPlaces-R50~\\cite{berton2023eigenplaces}', 2048),
                      ('DINOv2-SALAD', 'DINOv2-SALAD~\\cite{izquierdo2024optimal}', 8448)]:
    r = zs[f'test/{key}']
    rows.append(('zs', lab, dim, {k: (r[k], None, 1) for k in r if k.startswith('R@') and ('_' not in k or k.startswith('R@1_'))},
                 {N: np.array(r[f'hits_R{N}']) for N in (1, 5, 10)}))
heads = {}
for pre, lab in [('gem', 'GeM'), ('netvlad', 'NetVLAD'), ('lam0', 'OT, $\\lambda{=}0$'), ('salad', 'OT, $\\lambda{=}1$ (SALAD)'),
                 ('galatea', 'OT, $\\lambda{\\approx}0.5$')]:
    a = agg(pre)
    if a:
        heads[pre] = a
        rows.append(('tr', lab, a['info']['desc_dim'], a, a['hits']))

ftheads = {}
for pre, lab in [('gem', 'GeM'), ('netvlad', 'NetVLAD'), ('lam0', 'OT, $\\lambda{=}0$'), ('salad', 'OT, $\\lambda{=}1$ (SALAD)'),
                 ('galatea', 'OT, $\\lambda{\\approx}0.5$')]:
    a = agg('ft1e-4_' + pre, root=RG)
    if a:
        ftheads[pre] = a
        rows.append(('ft', lab, a['info']['desc_dim'], a, a['hits']))

best = {k: max(r[3][k][0] for r in rows) for k in ['R@1', 'R@5', 'R@10'] + [f'R@1_{c}' for c in CONDS]}
L = ['\\begin{table*}[t]', '\\centering',
     '\\caption{Recall (\\%) on the LunarSim-VPR test set (3 unseen scenes, 3150 queries; mean$\\pm$std over 3 seeds). '
     '\\emph{Frozen}: only the head is trained; \\emph{fine-tuned}: the last four backbone blocks are trained with it. '
     'Columns C0--C6: R@1 per condition (\\cref{tab:conds}).}', '\\label{tab:main}', '\\footnotesize', '\\setlength{\\tabcolsep}{4pt}',
     '\\begin{tabular}{@{}llr ccc ccccccc@{}}', '\\toprule',
     '& Method & Dim. & R@1 & R@5 & R@10 & ' + ' & '.join(SH) + ' \\\\', '\\midrule']
for i, (kind, lab, dim, d, _) in enumerate(rows):
    if i in (3, 8):
        L.append('\\midrule')
    grp = {0: '\\multirow{3}{*}{\\rotatebox{90}{\\scriptsize zero-shot}}',
           3: '\\multirow{5}{*}{\\rotatebox{90}{\\scriptsize frozen}}',
           8: '\\multirow{5}{*}{\\rotatebox{90}{\\scriptsize fine-tuned}}'}.get(i, '')
    cells = [cell(*d[k], bold=abs(d[k][0] - best[k]) < 0.05) for k in ['R@1', 'R@5', 'R@10']]
    cells += [cell(d[f'R@1_{c}'][0], bold=abs(d[f'R@1_{c}'][0] - best[f'R@1_{c}']) < 0.05) for c in CONDS]
    L.append(f'{grp} & {lab} & {dim} & ' + ' & '.join(cells) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
open(f'{P}/tab_main.tex', 'w').write('\n'.join(L))

for key, nm in [('DINOv2-SALAD', 'zsSalad'), ('CosPlace-R50', 'zsCos'), ('EigenPlaces-R50', 'zsEig')]:
    r = zs[f'test/{key}']
    for k in ['R@1', 'R@5', 'R@10']:
        M(nm + k.replace('@', '').replace('1', 'one').replace('5', 'five').replace('0', 'zero'), r[k])
    for c, s in zip(CONDS, SHW):
        M(nm + s, r[f'R@1_{c}'], '{:.0f}')
for pre, nm in [('gem', 'gem'), ('netvlad', 'nv'), ('salad', 'sal'), ('galatea', 'gal')]:
    if pre in heads:
        a = heads[pre]
        for k in ['R@1', 'R@5', 'R@10']:
            kk = k.replace('@', '').replace('1', 'one').replace('5', 'five').replace('0', 'zero')
            M(nm + kk, a[k][0]); M(nm + kk + 'sd', a[k][1])
        for c, s in zip(CONDS, SHW):
            M(nm + s, a[f'R@1_{c}'][0], '{:.0f}')
if 'galatea' in heads:
    M('galLam', np.mean(heads['galatea']['lams']), '{:.2f}')
    zsS = zs['test/DINOv2-SALAD']
    d, lo, hi = paired_boot(heads['galatea']['hits'][1], np.array(zsS['hits_R1']))
    M('gainZsMean', d); M('gainZsLo', lo); M('gainZsHi', hi)
    if 'salad' in heads:
        d, lo, hi = paired_boot(heads['galatea']['hits'][1], heads['salad']['hits'][1])
        M('galVsSalMean', d, '{:+.1f}'); M('galVsSalLo', lo, '{:+.1f}'); M('galVsSalHi', hi, '{:+.1f}')
    # relative drop C0 -> C6
    for nm, src in [('zsSalad', {c: zsS[f'R@1_{c}'] for c in CONDS}),
                    ('gal', {c: heads['galatea'][f'R@1_{c}'][0] for c in CONDS})]:
        hard = np.mean([src[c] for c in ['C2_el6', 'C5_az+180', 'C6_az+180_el8']])
        M(nm + 'Hard', hard)

# ------------------------------------------------------------------ ablations (lambda etc.)
abl = []
def addabl(label, prefix, seeds=(0, 1, 2)):
    a = agg(prefix, seeds)
    if a:
        abl.append((label, a))
    return a
addabl('$\\lambda=0$ (NetVLAD assignment + dust-bin)', 'lam0')
addabl('$\\lambda=0.25$ (fixed)', 'lam0.25', (0,))
addabl('$\\lambda$ trainable, init.\\ 0.5 (reference head)', 'galatea')
addabl('$\\lambda$ trainable, $25\\times$ lr on $\\lambda,z$', 'galatea_fast', (0, 1, 2))
addabl('$\\lambda=0.75$ (fixed)', 'lam0.75', (0,))
addabl('$\\lambda=1$ (SALAD, balanced)', 'salad')
abl2 = []
for label, prefix in [('$L=1$ Sinkhorn iteration', 'galatea_L1'),
                      ('$L=10$ iterations', 'galatea_L10'), ('$m=16$ clusters', 'galatea_m16'),
                      ('$m=32$ clusters', 'galatea_m32'),
                      ('single-illumination training', 'galatea_fixedillum')]:
    a = agg(prefix, (0,))
    if a:
        abl2.append((label, a))
ref0 = agg('galatea', (0,))
L = ['\\begin{table}[t]', '\\centering',
     '\\caption{Ablations of the reference head (test, \\%, seed~0; hard = mean R@1 over C2, C5, C6). '
     'Single-illumination: the training scenes re-rendered with the same poses under the database Sun only.}',
     '\\label{tab:ablation}', '\\footnotesize', '\\setlength{\\tabcolsep}{3.5pt}', '\\begin{tabular}{@{}lccc@{}}',
     '\\toprule', 'Variant & R@1 & R@5 & hard \\\\', '\\midrule']
def hard(a):
    return np.mean([a[f'R@1_{c}'][0] for c in ['C2_el6', 'C5_az+180', 'C6_az+180_el8']])
if ref0:
    L.append(f'Frozen backbone, reference & {ref0["R@1"][0]:.1f} & {ref0["R@5"][0]:.1f} & {hard(ref0):.1f} \\\\')
    for label, a in abl2:
        L.append(f'\\quad {label} & {a["R@1"][0]:.1f} & {a["R@5"][0]:.1f} & {hard(a):.1f} \\\\')
    sfa = agg('salad_fixedillum', (0,))
    if sfa:
        L.append(f'\\quad SALAD, single-illumination & {sfa["R@1"][0]:.1f} & {sfa["R@5"][0]:.1f} & {hard(sfa):.1f} \\\\')
_f0 = agg('ft1e-4_galatea', (0,), root=RG)
if _f0:
    L.append('\\midrule')
    L.append(f'Fine-tuned backbone, reference & {_f0["R@1"][0]:.1f} & {_f0["R@5"][0]:.1f} & {hard(_f0):.1f} \\\\')
    for lab_, pre_ in [('single-illumination training', 'ft1e-4_galatea_fixedillum'), ('SALAD, single-illumination', 'ft1e-4_salad_fixedillum')]:
        a = agg(pre_, (0,), root=RG)
        if a:
            L.append(f'\\quad {lab_} & {a["R@1"][0]:.1f} & {a["R@5"][0]:.1f} & {hard(a):.1f} \\\\')
L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
open(f'{P}/tab_ablation.tex', 'w').write('\n'.join(L))
for label, a in abl + abl2:
    pass
lamtab = {lab: a for lab, a in abl}
for prefix, nm in [('lam0', 'lamZero'), ('galatea_fast', 'galFast'), ('galatea_fixedillum', 'fixIll'),
                   ('galatea_nodust', 'noDust'), ('galatea_L1', 'Lone'), ('galatea_L10', 'Lten'),
                   ('galatea_m16', 'mSixteen'), ('galatea_m32', 'mThirtytwo'), ('lam0.25', 'lamQuarter'), ('lam0.75', 'lamThreeq')]:
    a = agg(prefix, (0, 1, 2))
    if a:
        M(nm + 'Rone', a['R@1'][0]); M(nm + 'Hard', hard(a))
        if a['lams'][0] is not None:
            M(nm + 'Lam', np.mean(a['lams']), '{:.2f}')
if ref0:
    M('galSzeroRone', ref0['R@1'][0]); M('galSzeroHard', hard(ref0))
fi = agg('galatea_fixedillum', (0,))
if fi and ref0:
    M('fixIllDrop', ref0['R@1'][0] - fi['R@1'][0])

# ------------------------------------------------------------------ dust-bin analysis
if os.path.exists(f'{R}/dustbin_analysis.json'):
    db = json.load(open(f'{R}/dustbin_analysis.json'))
    if 'salad_s0' in db:
        M('salDust', 100 * db['salad_s0']['dust_frac_mean']); M('salCV', db['salad_s0']['cluster_mass_cv'], '{:.2f}')
        M('salSkyCorr', db['salad_s0']['corr_sky_dust'], '{:.2f}')
    if 'galatea_s0' in db:
        M('galDust', 100 * db['galatea_s0']['dust_frac_mean']); M('galCV', db['galatea_s0']['cluster_mass_cv'], '{:.1f}')

open(f'{P}/numbers.tex', 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(macros.items())) + '\n')
print(f'{len(macros)} macros written'); print(open(f'{P}/numbers.tex').read())

# ------------------------------------------------------------------ re-ranking (stage 2)
from analyze_rerank import recall_after, tune
VALF = f'{R}/rerank/galatea_s0_val_mnn-uot-fgw-lg_a0.3_c0.25.npy'
TESTF = f'{R}/rerank/galatea_s0_test_mnn-uot-fgw-lg_a0.3_c0.25.npy'
if os.path.exists(VALF) and os.path.exists(TESTF):
    sv = np.load(VALF, allow_pickle=True).item()
    st = np.load(TESTF, allow_pickle=True).item()
    g = recall_after(st, 'test', None)
    rows = [('Global only (stage 1)', g, g, None)]
    M('rrGlobRone', g['R@1']); M('rrGlobRfive', g['R@5'])
    names = [('mnn', 'MNN'), ('uot', 'OT, appearance only'), ('lg', 'LightGlue~\\cite{lindenberger2023lightglue} (learned)'),
             ('fgw', 'Partial FGW (ours)')]
    BET = (0.1, 0.25, 0.5, 1, 2, 4, 8); KAP = (5, 10, 20, 40, 80, 160, 320, 640)
    rr = {}
    for m, lab in names:
        for suf, sl in [('', ''), ('_ransac', ' + MAGSAC++')]:
            key = m + suf
            b, k = tune(sv, 'val', key, BET, KAP)
            loc = recall_after(st, 'test', key, 'local')
            fus = recall_after(st, 'test', key, 'fused', b, k)
            rr[key] = (loc, fus, b, k)
            rows.append((lab + sl, loc, fus, (b, k)))
    bestf = max(r[2]['R@1'] for r in rows[1:])
    L = ['\\begin{table}[t]', '\\centering',
         '\\caption{Stage-2 re-ranking of the top-10 candidates of the frozen reference head (seed~0; test, \\%). \\emph{Local}: sort by the local '
         'score only. \\emph{Fused}: \\cref{eq:fusion} with $(\\beta,\\kappa)$ chosen on the validation scene.}',
         '\\label{tab:rerank}', '\\footnotesize', '\\setlength{\\tabcolsep}{3pt}',
         '\\begin{tabular}{@{}lcccc@{}}', '\\toprule', '& \\multicolumn{2}{c}{Local} & \\multicolumn{2}{c}{Fused} \\\\',
         '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}', 'Local scorer & R@1 & R@5 & R@1 & R@5 \\\\', '\\midrule']
    L.append(f'none (global ranking) & \\multicolumn{{2}}{{c}}{{--}} & {g["R@1"]:.1f} & {g["R@5"]:.1f} \\\\')
    for lab, loc, fus, bk in rows[1:]:
        bf = '\\textbf{%.1f}' % fus['R@1'] if abs(fus['R@1'] - bestf) < 0.05 else '%.1f' % fus['R@1']
        L.append(f'{lab} & {loc["R@1"]:.1f} & {loc["R@5"]:.1f} & {bf} & {fus["R@5"]:.1f} \\\\')
    L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    open(f'{P}/tab_rerank.tex', 'w').write('\n'.join(L))
    for key, nm in [('fgw', 'rrFgw'), ('lg', 'rrLg'), ('uot', 'rrUot'), ('mnn', 'rrMnn'), ('mnn_ransac', 'rrMnnR'), ('lg_ransac', 'rrLgR'), ('fgw_ransac', 'rrFgwR')]:
        loc, fus, b, k = rr[key]
        M(nm + 'Rone', fus['R@1']); M(nm + 'Rfive', fus['R@5']); M(nm + 'LocRone', loc['R@1'])
        M(nm + 'Beta', b, '{:g}'); M(nm + 'Kappa', k, '{:g}')
        for c, s in zip(CONDS, SHW):
            M(nm + s, fus[f'R@1_{c}'], '{:.0f}')
        M(nm + 'Hard', np.mean([fus[f'R@1_{c}'] for c in ['C2_el6', 'C5_az+180', 'C6_az+180_el8']]))
    d, lo, hi = paired_boot(rr['fgw'][1]['hits1'], g['hits1'])
    M('rrGainMean', d); M('rrGainLo', lo); M('rrGainHi', hi)
    d, lo, hi = paired_boot(rr['fgw'][1]['hits1'], rr['lg'][1]['hits1'])
    M('fgwVsLgMean', d, '{:+.1f}'); M('fgwVsLgLo', lo, '{:+.1f}'); M('fgwVsLgHi', hi, '{:+.1f}')
    d, lo, hi = paired_boot(rr['fgw'][1]['hits1'], rr['uot'][1]['hits1'])
    M('fgwVsUotMean', d, '{:+.1f}'); M('fgwVsUotLo', lo, '{:+.1f}'); M('fgwVsUotHi', hi, '{:+.1f}')
    M('fullVsZs', rr['fgw'][1]['R@1'] - zs['test/DINOv2-SALAD']['R@1'])
    json.dump({k: {'local_R1': v[0]['R@1'], 'fused_R1': v[1]['R@1'], 'fused_R5': v[1]['R@5'], 'beta': v[2], 'kappa': v[3]}
               for k, v in rr.items()}, open(f'{R}/rerank_summary.json', 'w'), indent=1)
    open(f'{P}/numbers.tex', 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(macros.items())) + '\n')
    print('rerank tables written')

# ------------------------------------------------------------------ re-ranking zero-shot SALAD (MNN)
ZV, ZT = f'{R}/rerank/salad_zs_val_mnn.npy', f'{R}/rerank/salad_zs_test_mnn.npy'
if os.path.exists(ZV) and os.path.exists(ZT):
    sv = np.load(ZV, allow_pickle=True).item(); st = np.load(ZT, allow_pickle=True).item()
    b, k = tune(sv, 'val', 'mnn_ransac', (0.1, 0.25, 0.5, 1, 2, 4, 8), (5, 10, 20, 40, 80, 160, 320, 640))
    r = recall_after(st, 'test', 'mnn_ransac', 'fused', b, k)
    M('zsRRRone', r['R@1']); M('zsRRRfive', r['R@5'])
    M('zsRRHard', np.mean([r[f'R@1_{c}'] for c in ['C2_el6', 'C5_az+180', 'C6_az+180_el8']]))
    r0 = recall_after(st, 'test', None)   # share of hard queries with no true match among the 10 candidates
    M('zsHardMiss', 100 - np.mean([r0[f'R@10_{c}'] for c in ['C2_el6', 'C5_az+180', 'C6_az+180_el8']]), '{:.0f}')
    open(f'{P}/numbers.tex', 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(macros.items())) + '\n')
    print('zs rerank macros written')

# ------------------------------------------------------------------ series for the per-condition figure
series = {}
for key in ['CosPlace-R50', 'EigenPlaces-R50', 'DINOv2-SALAD']:
    series[key + ' (zero-shot)'] = [zs[f'test/{key}'][f'R@1_{c}'] for c in CONDS]
for pre, lab in [('netvlad', 'NetVLAD (frozen)'), ('galatea', 'OT λ≈0.5 (frozen)')]:
    a = agg(pre)
    if a:
        series[lab] = [a[f'R@1_{c}'][0] for c in CONDS]
if os.path.exists(TESTF):
    series['OT λ≈0.5 (frozen) + FGW fusion'] = [rr['fgw'][1][f'R@1_{c}'] for c in CONDS]
for pre, lab in [('netvlad', 'NetVLAD (fine-tuned)'), ('galatea', 'OT λ≈0.5 (fine-tuned)')]:
    a = agg('ft1e-4_' + pre, root=RG)
    if a:
        series[lab] = [a[f'R@1_{c}'][0] for c in CONDS]
json.dump(series, open(f'{R}/percond_series.json', 'w'), indent=1)

# ------------------------------------------------------------------ timing
if os.path.exists(f'{R}/timing.json'):
    T = json.load(open(f'{R}/timing.json'))
    for k, nm in [('backbone_ms', 'tBackbone'), ('head_gem_ms', 'tGem'), ('head_netvlad_ms', 'tNv'),
                  ('head_salad_ms', 'tSal'), ('head_galatea_ms', 'tGal'), ('pair_uot_ms', 'tUot'),
                  ('pair_fgw_ms', 'tFgw'), ('pair_lightglue_ms', 'tLg'), ('superpoint_ms', 'tSp')]:
        M(nm, T[k], '{:.1f}' if T[k] < 10 else '{:.0f}')
    M('tFgwK', T['pair_fgw_ms'] * 10, '{:.0f}'); M('tLgK', T['pair_lightglue_ms'] * 10, '{:.0f}')
    open(f'{P}/numbers.tex', 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(macros.items())) + '\n')

# ------------------------------------------------------------------ multi-seed re-ranking gains
BET = (0.1, 0.25, 0.5, 1, 2, 4, 8); KAP = (5, 10, 20, 40, 80, 160, 320, 640)
ms = {}
for m in ['mnn', 'mnn_ransac', 'fgw']:
    fu, gl = [], []
    for s in [0, 1, 2]:
        tag = 'mnn-uot-fgw-lg' if s == 0 else 'mnn-fgw'
        fv, ft = f'{R}/rerank/galatea_s{s}_val_{tag}_a0.3_c0.25.npy', f'{R}/rerank/galatea_s{s}_test_{tag}_a0.3_c0.25.npy'
        if not (os.path.exists(fv) and os.path.exists(ft)):
            continue
        sv = np.load(fv, allow_pickle=True).item(); st = np.load(ft, allow_pickle=True).item()
        b, k = tune(sv, 'val', m, BET, KAP)
        fu.append(recall_after(st, 'test', m, 'fused', b, k)['R@1']); gl.append(recall_after(st, 'test', None)['R@1'])
    if len(fu) == 3:
        g = np.array(fu) - np.array(gl)
        nm = {'mnn': 'msMnn', 'mnn_ransac': 'msMnnR', 'fgw': 'msFgw'}[m]
        M(nm + 'Rone', np.mean(fu)); M(nm + 'Ronesd', np.std(fu)); M(nm + 'Gain', g.mean()); M(nm + 'Gainsd', g.std())
open(f'{P}/numbers.tex', 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(macros.items())) + '\n')

# ------------------------------------------------------------------ extra ablation macros
fi = agg('galatea_fixedillum', (0,)); sf = agg('salad_fixedillum', (0,))
if fi:
    M('fixIllCzero', fi['R@1_C0_same'][0], '{:.0f}')
    M('fixIllHardVal', hard(fi))
if sf:
    M('salFixIllRone', sf['R@1'][0])
if ref0:
    M('galSzeroCzero', ref0['R@1_C0_same'][0], '{:.0f}')
open(f'{P}/numbers.tex', 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(macros.items())) + '\n')

# ------------------------------------------------------------------ joint backbone fine-tuning (GPU)
HARD = ['C2_el6', 'C5_az+180', 'C6_az+180_el8']
ftall = {}
for pre, nm in [('gem', 'Gem'), ('netvlad', 'Nv'), ('salad', 'Sal'), ('galatea', 'Gal'), ('lam0', 'LamZero')]:
    a = agg('ft1e-4_' + pre, root=RG)
    if a:
        ftall[pre] = a
        M('ft' + nm + 'Rone', a['R@1'][0]); M('ft' + nm + 'Ronesd', a['R@1'][1])
        M('ft' + nm + 'Rfive', a['R@5'][0]); M('ft' + nm + 'Hard', hard(a))
        fr = agg(pre)
        if fr:
            M('ft' + nm + 'Gain', a['R@1'][0] - fr['R@1'][0])
        if a['lams'][0] is not None and pre == 'galatea':
            M('ftGalLam', np.mean(a['lams']), '{:.2f}')
for x, y, nm in [('galatea', 'salad', 'ftGalVsSal'), ('netvlad', 'galatea', 'ftNvVsGal'), ('netvlad', 'salad', 'ftNvVsSal'),
                 ('lam0', 'galatea', 'ftLamZeroVsGal')]:
    if x in ftall and y in ftall:
        d, lo, hi = paired_boot(ftall[x]['hits'][1], ftall[y]['hits'][1])
        M(nm + 'Mean', d, '{:+.1f}'); M(nm + 'Lo', lo, '{:+.1f}'); M(nm + 'Hi', hi, '{:+.1f}')
if 'galatea' in ftall:
    d, lo, hi = paired_boot(ftall['galatea']['hits'][1], heads['galatea']['hits'][1])
    M('ftGainMean', d); M('ftGainLo', lo); M('ftGainHi', hi)
sweep = {}
for lr, nm in [('1e-5', 'A'), ('3e-5', 'B'), ('1e-4', 'C'), ('3e-4', 'D'), ('1e-3', 'E')]:
    r = load_run(f'ftsweep_galatea_lr{lr}_s0', 'val', RG)
    if r:
        sweep[lr] = r[0]['R@1']; M('ftSweep' + nm, r[0]['R@1'])
ffi = agg('ft1e-4_galatea_fixedillum', (0,), root=RG); fsi = agg('ft1e-4_salad_fixedillum', (0,), root=RG)
ft0 = agg('ft1e-4_galatea', (0,), root=RG)
if ffi and ft0:
    M('ftFixIllRone', ffi['R@1'][0]); M('ftFixIllHard', hard(ffi)); M('ftFixIllDrop', ft0['R@1'][0] - ffi['R@1'][0])
    M('ftGalSzeroRone', ft0['R@1'][0]); M('ftGalSzeroHard', hard(ft0))
    M('ftFixIllCzero', ffi['R@1_C0_same'][0], '{:.0f}'); M('ftGalSzeroCzero', ft0['R@1_C0_same'][0], '{:.0f}')
if fsi:
    M('ftSalFixIllRone', fsi['R@1'][0])

# fused re-ranking on fine-tuned stage 1
ftrr = {}
for m in ['mnn', 'mnn_ransac', 'fgw']:
    fu, gl, hs = [], [], []
    for s in [0, 1, 2]:
        tag = 'mnn-uot-fgw-lg' if s == 0 else 'mnn-fgw'
        fv = f'{RG}/rerank/ft1e-4_galatea_s{s}_val_{tag}_a0.3_c0.25.npy'
        ft_ = f'{RG}/rerank/ft1e-4_galatea_s{s}_test_{tag}_a0.3_c0.25.npy'
        if not (os.path.exists(fv) and os.path.exists(ft_)):
            continue
        sv = np.load(fv, allow_pickle=True).item(); st = np.load(ft_, allow_pickle=True).item()
        b, k = tune(sv, 'val', m, BET, KAP)
        rf = recall_after(st, 'test', m, 'fused', b, k)
        fu.append(rf['R@1']); gl.append(recall_after(st, 'test', None)['R@1'])
        hs.append(np.mean([rf[f'R@1_{c}'] for c in HARD]))
    if fu:
        nm = {'mnn': 'ftMnn', 'mnn_ransac': 'ftMnnR', 'fgw': 'ftFgw'}[m]
        g = np.array(fu) - np.array(gl)
        M(nm + 'Rone', np.mean(fu)); M(nm + 'Ronesd', np.std(fu)); M(nm + 'Gain', g.mean()); M(nm + 'Gainsd', g.std())
        M(nm + 'Hard', np.mean(hs)); M(nm + 'N', len(fu), '{:d}')
        ftrr[m] = (fu, gl)
fv = f'{RG}/rerank/ft1e-4_netvlad_s0_val_mnn-fgw_a0.3_c0.25.npy'; ft_ = fv.replace('_val_', '_test_')
if os.path.exists(fv) and os.path.exists(ft_):
    sv = np.load(fv, allow_pickle=True).item(); st = np.load(ft_, allow_pickle=True).item()
    for m, nm in [('fgw', 'ftNvFgw'), ('mnn_ransac', 'ftNvMnnR')]:
        b, k = tune(sv, 'val', m, BET, KAP)
        rf = recall_after(st, 'test', m, 'fused', b, k); g = recall_after(st, 'test', None)
        M(nm + 'Rone', rf['R@1']); M(nm + 'Rfive', rf['R@5']); M(nm + 'Gain', rf['R@1'] - g['R@1'])
        M(nm + 'Hard', np.mean([rf[f'R@1_{c}'] for c in HARD]))
    M('ftNvSzeroRone', g['R@1'])

# cross-hardware reproduction of the frozen-backbone runs (GPU, 5 seeds) -> supplement table
rep = []
for pre, lab in [('gem', 'GeM'), ('netvlad', 'NetVLAD'), ('salad', 'SALAD ($\\lambda{=}1$)'),
                 ('galatea', 'OT, $\\lambda{\\approx}0.5$'), ('lam0', '$\\lambda=0$')]:
    cpu = agg(pre); gpu = agg(pre, (0, 1, 2, 3, 4), root=RG)
    if cpu and gpu:
        rep.append((lab, cpu, gpu))
if rep:
    L = ['\\begin{table}[t]', '\\centering', '\\caption{Cross-hardware reproduction of the frozen-backbone heads '
         '(test R@1, \\%, mean$\\pm$std). CPU: the runs reported in the paper (3 seeds). GPU: the same code and '
         'protocol re-run on NVIDIA Tesla P40 GPUs (5 seeds).}', '\\label{tab:repro}', '\\footnotesize',
         '\\begin{tabular}{@{}lccc@{}}', '\\toprule', 'Head & CPU (3 seeds) & GPU (5 seeds) & GPU hard \\\\', '\\midrule']
    for lab, c, g in rep:
        L.append(f'{lab} & {cell(*c["R@1"])} & {cell(*g["R@1"])} & {hard(g):.1f} \\\\')
    L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    open(f'{P}/tab_repro.tex', 'w').write('\n'.join(L))
if sweep:
    L = ['\\begin{table}[t]', '\\centering', '\\caption{Backbone learning rate for joint fine-tuning, selected on the '
         'validation scene (reference head, seed 0, R@1 \\%).}', '\\label{tab:lrsweep}', '\\footnotesize',
         '\\begin{tabular}{@{}l' + 'c' * len(sweep) + '@{}}', '\\toprule',
         'Backbone lr & ' + ' & '.join('$%s\\cdot10^{-%s}$' % (k.split('e-')[0], k.split('e-')[1]) for k in sweep) + ' \\\\',
         '\\midrule', 'Val.\\ R@1 & ' + ' & '.join(f'{v:.1f}' for v in sweep.values()) + ' \\\\',
         '\\bottomrule', '\\end{tabular}', '\\end{table}']
    open(f'{P}/tab_lrsweep.tex', 'w').write('\n'.join(L))
open(f'{P}/numbers.tex', 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(macros.items())) + '\n')
print('fine-tuning macros written')

# ------------------------------------------------------------------ assignment family: frozen vs fine-tuned (GPU, 3 seeds)
fam = [('$\\lambda=0$, dust-bin', 'lam0'), ('$\\lambda=0$, no dust-bin', 'lam0_nodust'), ('$\\lambda=0.25$', 'lam0.25'),
       ('$\\lambda=0.5$', 'lam0.5'), ('$\\lambda=0.75$', 'lam0.75'), ('$\\lambda=1$ (SALAD), dust-bin', 'salad'),
       ('$\\lambda=1$, no dust-bin', 'salad_nodust'),
       ('trainable $\\lambda$, init.\\ 0.1', 'laminit0.1'), ('trainable $\\lambda$, init.\\ 0.5 (ref.)', 'galatea'),
       ('trainable $\\lambda$, init.\\ 0.9', 'laminit0.9'),
       ('\\quad $100\\times$ lr on $\\lambda,z$, init.\\ 0.1', 'lamfast100_init0.1'),
       ('\\quad $100\\times$ lr on $\\lambda,z$, init.\\ 0.5', 'lamfast100_init0.5'),
       ('\\quad $100\\times$ lr on $\\lambda,z$, init.\\ 0.9', 'lamfast100_init0.9'),
       ('NetVLAD (residual, $k$-means)', 'netvlad')]
L = ['\\begin{table}[t]', '\\centering',
     '\\caption{The assignment family with a frozen and a fine-tuned backbone (test R@1, \\%, mean$\\pm$std over 3 '
     'seeds; hard: mean R@1 over C2, C5, C6). All runs in this table were made on the same GPUs. The OT rows share the '
     'aggregation architecture and differ only in the assignment. Middle block: $\\lambda$ trainable from three '
     'initial values, at the default and at a $100\\times$ learning rate on $\\lambda$ and the dust-bin score $z$ '
     '(final values of $\\lambda$ in \\cref{sec:family,sec:ft}). NetVLAD aggregates residuals to $k$-means-initialised '
     'centroids and has no dust-bin.}', '\\label{tab:family}', '\\footnotesize', '\\setlength{\\tabcolsep}{3pt}',
     '\\begin{tabular}{@{}lcccc@{}}', '\\toprule', '& \\multicolumn{2}{c}{Frozen} & \\multicolumn{2}{c}{Fine-tuned} \\\\',
     '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}', 'Assignment & R@1 & hard & R@1 & hard \\\\', '\\midrule']
famres = {}
for lab, pre in fam:
    fr = agg(pre, root=RG); ft = agg('ft1e-4_' + pre, root=RG)
    famres[pre] = (fr, ft)
    c1 = f'{cell(*fr["R@1"])} & {hard(fr):.1f}' if fr else '-- & --'
    c2 = f'{cell(*ft["R@1"])} & {hard(ft):.1f}' if ft else '-- & --'
    if pre in ('netvlad', 'laminit0.1'):
        L.append('\\midrule')
    L.append(f'{lab} & {c1} & {c2} \\\\')
L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
open(f'{P}/tab_family.tex', 'w').write('\n'.join(L))
fnm = {'lam0': 'LamZero', 'lam0_nodust': 'LamZeroND', 'lam0.25': 'LamQ', 'lam0.5': 'LamH', 'galatea': 'Gal', 'lam0.75': 'LamTQ',
       'laminit0.1': 'InitLo', 'laminit0.9': 'InitHi', 'lamfast100_init0.1': 'FastLo', 'lamfast100_init0.5': 'FastMid',
       'lamfast100_init0.9': 'FastHi',
       'salad': 'Sal', 'salad_nodust': 'SalND', 'netvlad': 'Nv'}
for pre, (fr, ft) in famres.items():
    if fr:
        M('famFr' + fnm[pre], fr['R@1'][0]); M('famFr' + fnm[pre] + 'sd', fr['R@1'][1])
    if ft:
        M('famFt' + fnm[pre], ft['R@1'][0]); M('famFt' + fnm[pre] + 'sd', ft['R@1'][1])
for (x, y, nm) in [('laminit0.9', 'galatea', 'InitHiVsGal'), ('laminit0.1', 'lam0', 'InitLoVsZero'),
                   ('laminit0.9', 'salad', 'InitHiVsSal'), ('lamfast100_init0.9', 'lamfast100_init0.1', 'FastHiVsLo'),
                   ('galatea', 'lam0.5', 'GalVsHalf'), ('galatea', 'salad', 'GalVsSal'), ('lam0_nodust', 'lam0', 'NDvsD'), ('netvlad', 'lam0_nodust', 'NvVsND'), ('salad_nodust', 'salad', 'SalNDvsD')]:
    for k, idx in [('Fr', 0), ('Ft', 1)]:
        a, b = famres.get(x, (None, None))[idx], famres.get(y, (None, None))[idx]
        if a and b:
            d, lo, hi = paired_boot(a['hits'][1], b['hits'][1])
            M('fam' + k + nm + 'Mean', d, '{:+.1f}'); M('fam' + k + nm + 'Lo', lo, '{:+.1f}'); M('fam' + k + nm + 'Hi', hi, '{:+.1f}')
for pre in ['laminit0.1', 'galatea', 'laminit0.9', 'lamfast100_init0.1', 'lamfast100_init0.5', 'lamfast100_init0.9']:
    for k, idx in [('Fr', 0), ('Ft', 1)]:
        a_ = famres.get(pre, (None, None))[idx]
        if a_ and a_['lams'][0] is not None:
            ls = [float(json.load(open(f))['info']['lam']) for f in sorted(glob.glob(f"{RG}/runs/{'ft1e-4_' if k == 'Ft' else ''}{pre}_s[012]/results.json"))]
            M(f'lam{k}{fnm[pre]}', np.mean(ls), '{:.2f}'); M(f'lam{k}{fnm[pre]}Min', min(ls), '{:.2f}'); M(f'lam{k}{fnm[pre]}Max', max(ls), '{:.2f}')
trn = [famres[p][0]['R@1'][0] for p in ['laminit0.1', 'galatea', 'laminit0.9', 'lamfast100_init0.1', 'lamfast100_init0.5', 'lamfast100_init0.9'] if famres.get(p) and famres[p][0]]
if trn:
    M('famFrTrainRange', max(trn) - min(trn)); M('famFrTrainLo', min(trn)); M('famFrTrainHi', max(trn))
lamfr = [famres[p][0]['R@1'][0] for p in ['lam0', 'lam0.25', 'lam0.5', 'lam0.75', 'salad'] if famres.get(p) and famres[p][0]]
if len(lamfr) == 5:
    M('famFrLamRange', max(lamfr) - min(lamfr))
lamft = [famres[p][1]['R@1'][0] for p in ['lam0', 'lam0.25', 'lam0.5', 'lam0.75', 'salad'] if famres.get(p) and famres[p][1]]
if len(lamft) == 5:
    M('famFtLamRange', max(lamft) - min(lamft))

# ------------------------------------------------------------------ why fusion works: rescued / broken queries
def rescue_break(vf, tf, methods=('fgw', 'mnn_ransac', 'lg')):
    sv = np.load(vf, allow_pickle=True).item(); st = np.load(tf, allow_pickle=True).item()
    g = recall_after(st, 'test', None)['hits1']
    out = {}
    for m in methods:
        if m not in next(iter(st.values())):
            continue
        b, k = tune(sv, 'val', m, BET, KAP)
        for mode in ('local', 'fused'):
            h = recall_after(st, 'test', m, mode, b, k)['hits1']
            out[(m, mode)] = ((~g & h).mean() * 100, (g & ~h).mean() * 100)
    return out, st, g
rb = {}
for tag, vf in [('Fr', f'{R}/rerank/galatea_s0_val_mnn-uot-fgw-lg_a0.3_c0.25.npy'),
                ('Ft', f'{RG}/rerank/ft1e-4_galatea_s0_val_mnn-uot-fgw-lg_a0.3_c0.25.npy')]:
    tf = vf.replace('_val_', '_test_')
    if os.path.exists(vf) and os.path.exists(tf):
        out, st, g = rescue_break(vf, tf)
        rb[tag] = out
        for (m, mode), (r_, b_) in out.items():
            nm = 'rb' + tag + {'fgw': 'Fgw', 'mnn_ransac': 'MnnR', 'lg': 'Lg'}[m] + ('Loc' if mode == 'local' else 'Fus')
            M(nm + 'Res', r_); M(nm + 'Brk', b_)
        if tag == 'Fr':   # global margin of the local-only overrides (FGW)
            from analyze_rerank import gt
            G = gt('test'); mb, mr = [], []
            for name, S in st.items():
                pos = G[name][0]; cand = S['cand']; gs = S['gsim']; ls = S['fgw'].astype(float); nq = len(cand)
                loc = np.argmax(ls + 1e-3 * gs, 1); ar = np.arange(nq)
                gok = pos[ar, cand[:, 0]]; lok = pos[ar, cand[ar, loc]]; mg = gs[:, 0] - gs[ar, loc]
                mb += list(mg[gok & ~lok]); mr += list(mg[~gok & lok])
            M('marginBroken', np.median(mb), '{:.3f}'); M('marginRescued', np.median(mr), '{:.3f}')
if rb:
    L = ['\\begin{table}[t]', '\\centering',
         '\\caption{Why fusion works: share of test queries (\\%) whose top-1 result re-ranking \\emph{rescues} '
         '(global wrong $\\to$ correct) or \\emph{breaks} (global correct $\\to$ wrong), for local-only ranking '
         'and for the fused score, on the reference head, seed~0.}', '\\label{tab:rescue}', '\\footnotesize', '\\setlength{\\tabcolsep}{3pt}',
         '\\begin{tabular}{@{}llcccc@{}}', '\\toprule', '& & \\multicolumn{2}{c}{Local only} & \\multicolumn{2}{c}{Fused} \\\\',
         '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}', 'Stage 1 & Scorer & resc. & broken & resc. & broken \\\\', '\\midrule']
    for tag, lab in [('Fr', 'frozen'), ('Ft', 'fine-tuned')]:
        if tag not in rb:
            continue
        for i, (m, ml) in enumerate([('mnn_ransac', 'MNN+MAGSAC++'), ('lg', 'LightGlue'), ('fgw', 'partial FGW')]):
            lo_ = rb[tag][(m, 'local')]; fu_ = rb[tag][(m, 'fused')]
            L.append(f'{lab if i == 0 else ""} & {ml} & {lo_[0]:.1f} & {lo_[1]:.1f} & {fu_[0]:.1f} & {fu_[1]:.1f} \\\\')
        if tag == 'Fr':
            L.append('\\midrule')
    L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    open(f'{P}/tab_rescue.tex', 'w').write('\n'.join(L))

# ------------------------------------------------------------------ bounded override: how often the hard limit binds
# Proposition (bounded override): a pair with global margin >= beta*phi(s_max) cannot be reversed. For each tuned
# configuration, s_max is the largest local score observed on the test set; the limit binds for a query when the
# margin between its two best global candidates is at least that value.
ov = []
for tag, vf, ms in [('Fr', f'{R}/rerank/galatea_s0_val_mnn-uot-fgw-lg_a0.3_c0.25.npy', ('fgw', 'mnn_ransac', 'lg')),
                    ('Ft', f'{RG}/rerank/ft1e-4_galatea_s0_val_mnn-uot-fgw-lg_a0.3_c0.25.npy', ('fgw', 'mnn_ransac', 'lg')),
                    ('Nv', f'{RG}/rerank/ft1e-4_netvlad_s0_val_mnn-fgw_a0.3_c0.25.npy', ('fgw', 'mnn_ransac'))]:
    tf = vf.replace('_val_', '_test_')
    if not (os.path.exists(vf) and os.path.exists(tf)):
        continue
    sv = np.load(vf, allow_pickle=True).item(); st = np.load(tf, allow_pickle=True).item()
    gs = np.concatenate([S['gsim'] for S in st.values()]); mg = gs[:, 0] - gs[:, 1]
    ov.append((tag, 'margin', np.median(mg), None))
    for m in ms:
        b, k = tune(sv, 'val', m, BET, KAP)
        ls = np.concatenate([S[m] for S in st.values()]).astype(float)
        cap = b * ls.max() / (ls.max() + k)
        ov.append((tag, m, cap, 100 * (mg >= cap).mean()))
        print(f'override limit {tag} {m}: beta={b} kappa={k} limit={cap:.3f} binds for {ov[-1][3]:.1f}% of queries')
if ov:
    caps = [o for o in ov if o[1] != 'margin']; mgs = [o[2] for o in ov if o[1] == 'margin']
    M('ovCapLo', min(o[2] for o in caps), '{:.2f}'); M('ovCapHi', max(o[2] for o in caps), '{:.2f}')
    M('ovMarginLo', min(mgs), '{:.3f}'); M('ovMarginHi', max(mgs), '{:.3f}')
    M('ovBindFr', max(o[3] for o in caps if o[0] == 'Fr'))
    M('ovBindMax', max(o[3] for o in caps))
    open(f'{P}/numbers.tex', 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(macros.items())) + '\n')

# ------------------------------------------------------------------ fusion on fine-tuned NetVLAD, 3 seeds
for m, nm in [('fgw', 'nvFgw'), ('mnn_ransac', 'nvMnnR')]:
    fu, gl, hs, r5 = [], [], [], []
    for s in [0, 1, 2]:
        fv = f'{RG}/rerank/ft1e-4_netvlad_s{s}_val_mnn-fgw_a0.3_c0.25.npy'; ft_ = fv.replace('_val_', '_test_')
        if not (os.path.exists(fv) and os.path.exists(ft_)):
            continue
        sv = np.load(fv, allow_pickle=True).item(); st = np.load(ft_, allow_pickle=True).item()
        b, k = tune(sv, 'val', m, BET, KAP)
        rf = recall_after(st, 'test', m, 'fused', b, k)
        fu.append(rf['R@1']); r5.append(rf['R@5']); gl.append(recall_after(st, 'test', None)['R@1'])
        hs.append(np.mean([rf[f'R@1_{c}'] for c in HARD]))
        if m == 'fgw':
            pc_nv = pc_nv + [[rf[f'R@1_{c}'] for c in CONDS]] if 'pc_nv' in dir() else [[rf[f'R@1_{c}'] for c in CONDS]]
    if len(fu) == 3:
        g = np.array(fu) - np.array(gl)
        M('ms' + nm + 'Rone', np.mean(fu)); M('ms' + nm + 'Ronesd', np.std(fu)); M('ms' + nm + 'Rfive', np.mean(r5))
        M('ms' + nm + 'Gain', g.mean()); M('ms' + nm + 'Gainsd', g.std()); M('ms' + nm + 'Hard', np.mean(hs))
open(f'{P}/numbers.tex', 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(macros.items())) + '\n')
print('framework macros written')

if 'pc_nv' in dir() and len(pc_nv) == 3:
    ser = json.load(open(f'{R}/percond_series.json'))
    ser['NetVLAD (fine-tuned) + FGW fusion'] = list(np.mean(pc_nv, 0))
    json.dump(ser, open(f'{R}/percond_series.json', 'w'), indent=1)

# ------------------------------------------------------------------ robustness to tilt and viewpoint (supplement)
# results/robust/summary.json is written by robust_report.py (see docs/ROBUSTNESS.md)
RBF = os.path.join(R, 'robust', 'summary.json')
if os.path.exists(RBF):
    RS = json.load(open(RBF))
    g = lambda v, k: RS[v]['groups'][k]['R@1'][0]
    gs = lambda v, k: RS[v]['groups'][k]['R@1']
    mo = lambda v, k: RS[v]['models'][k]['R@1']
    b = g('roll_0', 'fr_gal')
    M('rbBase', b); M('rbFtNvBase', g('roll_0', 'ft_nv'))
    for pre, nm in [('galatea', 'Gal'), ('netvlad', 'Nv')]:   # retrained fine-tuned runs (backbone stored)
        rr = [json.load(open(f))['results']['test']['R@1'] for f in sorted(glob.glob(f'{R}/robust/runs/rft_{pre}_s*/results.json'))]
        if rr:
            M(f'rbRetrain{nm}', np.mean(rr))
    for v, n in [('roll_1', 'One'), ('roll_5', 'Five'), ('roll_15', 'Fifteen')]:
        M(f'rbRoll{n}', g(v, 'fr_gal')); M(f'rbFtNvRoll{n}', g(v, 'ft_nv'))
    d = RS['roll_1']['models']['galatea_s0']['dR1_vs_roll0']
    M('rbRollOneDrop', -d[0]); M('rbRollOneLo', -d[2]); M('rbRollOneHi', -d[1])
    big = [x for v in ('roll_45', 'roll_90', 'roll_180') for x in
           [RS[v]['groups'][k]['R@1'][0] for k in RS[v]['groups']] + [m['R@1'] for k, m in RS[v]['models'].items() if '+' in k]]
    M('rbRollBigMax', max(big), '{:.0f}')
    M('rbRollUpside', g('roll_180', 'fr_gal')); M('rbFtNvRollUpside', g('roll_180', 'ft_nv'))
    M('rbDerotGal', g('derot_180', 'fr_gal')); M('rbDerotFtNv', g('derot_180', 'ft_nv'))
    dg = [b - g(f'derot_{r}', 'fr_gal') for r in (15, 30, 45, 90, 180)]
    df = [g('roll_0', k) - g(f'derot_{r}', k) for r in (15, 30, 45, 90, 180) for k in ('ft_gal', 'ft_nv')]
    M('rbDerotCostGalLo', min(dg), '{:.0f}'); M('rbDerotCostGalHi', max(dg), '{:.0f}')
    M('rbDerotCostFtLo', min(df), '{:.0f}'); M('rbDerotCostFtHi', max(df), '{:.0f}')
    M('rbPitchUpGal', g('pitch_30', 'fr_gal')); M('rbPitchUpNv', g('pitch_30', 'fr_nv'))
    M('rbPitchUpFtGal', g('pitch_30', 'ft_gal')); M('rbPitchUpFtNv', g('pitch_30', 'ft_nv'))
    M('rbPitchDownMax', max(RS['pitch_-30']['groups'][k]['R@1'][0] for k in RS['pitch_-30']['groups']))
    M('rbPitchFiveDrop', b - min(g('pitch_-5', 'fr_gal'), g('pitch_5', 'fr_gal')))
    M('rbOffEightDrop', g('offset_0', 'fr_gal') - g('offset_8', 'fr_gal'), '{:.0f}')
    M('rbOffFourDrop', b - g('offset_4', 'fr_gal'), '{:.0f}')
    M('rbHeadFifteenDrop', b - g('heading_15', 'fr_gal'), '{:.0f}'); M('rbHeadThirtyDrop', b - g('heading_30', 'fr_gal'), '{:.0f}')
    M('rbHeadNoPos', RS['heading_45']['n_no_positive'], '{:d}')
    M('rbHeightNearLo', b - max(g('height_1.0', 'fr_gal'), g('height_2.5', 'fr_gal')), '{:.0f}')
    M('rbHeightNearHi', b - min(g('height_1.0', 'fr_gal'), g('height_2.5', 'fr_gal')), '{:.0f}')
    M('rbHeightFarLo', b - max(g('height_0.5', 'fr_gal'), g('height_4.0', 'fr_gal')), '{:.0f}')
    M('rbHeightFarHi', b - min(g('height_0.5', 'fr_gal'), g('height_4.0', 'fr_gal')), '{:.0f}')
    fus = [mo(v, f'galatea_s0+{m}') - mo(v, 'galatea_s0') for v in ('roll_1', 'roll_5', 'pitch_-5', 'pitch_5', 'offset_2', 'offset_4')
           for m in ('fgw', 'mnn_ransac')]
    M('rbFusLo', min(fus), '{:.0f}'); M('rbFusHi', max(fus), '{:.0f}')
    M('rbRollFifteenFgw', mo('roll_15', 'galatea_s0+fgw')); M('rbRollFifteenMnn', mo('roll_15', 'galatea_s0+mnn_ransac'))
    rows = [('Upright (baseline)', 'roll_0'), ('Roll $1^\\circ$', 'roll_1'), ('Roll $5^\\circ$', 'roll_5'),
            ('Roll $15^\\circ$', 'roll_15'), ('Roll $45^\\circ$', 'roll_45'), ('Roll $180^\\circ$', 'roll_180'),
            ('Roll $45^\\circ$, gravity-corr.', 'derot_45'), ('Roll $180^\\circ$, gravity-corr.', 'derot_180'),
            ('Pitch $-30^\\circ$', 'pitch_-30'), ('Pitch $-15^\\circ$', 'pitch_-15'), ('Pitch $+15^\\circ$', 'pitch_15'),
            ('Pitch $+30^\\circ$', 'pitch_30'), ('Offset $0$\\,m', 'offset_0'), ('Offset $4$\\,m', 'offset_4'),
            ('Offset $8$\\,m', 'offset_8'), ('Heading $+15^\\circ$', 'heading_15'), ('Heading $+30^\\circ$', 'heading_30'),
            ('Height $0.5$\\,m', 'height_0.5'), ('Height $1.0$\\,m', 'height_1.0'), ('Height $2.5$\\,m', 'height_2.5'),
            ('Height $4.0$\\,m', 'height_4.0')]
    sd = lambda v, k: '%.1f{\\scriptsize$\\pm$%.1f}' % tuple(gs(v, k))
    L = ['\\begin{table*}[t]', '\\centering',
         '\\caption{Robustness to camera tilt and viewpoint: R@1 (\\%) over all seven Sun conditions on the test set '
         '(3150 queries per row; chance $2.2\\%$). Each row re-renders the benchmark queries at the benchmark poses '
         'with one factor changed; the database is the original upright one. Mean$\\pm$std over 3 seeds; fusion on '
         'the frozen reference head, seed 0, with the validation-tuned $(\\beta,\\kappa)$ of the main paper.}',
         '\\label{tab:robust}', '\\footnotesize', '\\begin{tabular}{@{}lcccccccc@{}}', '\\toprule',
         ' & Zero-shot & \\multicolumn{2}{c}{Frozen backbone} & \\multicolumn{2}{c}{Fine-tuned backbone} & '
         '\\multicolumn{2}{c}{Frozen ref.\\ head + fusion} \\\\',
         '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(l){7-8}',
         'Variant & SALAD & OT & NetVLAD & OT & NetVLAD & FGW & MNN+MAGSAC++ \\\\', '\\midrule']
    for lab, v in rows:
        L.append(f"{lab} & {g(v, 'zs'):.1f} & {sd(v, 'fr_gal')} & {sd(v, 'fr_nv')} & {sd(v, 'ft_gal')} & {sd(v, 'ft_nv')} & "
                 f"{mo(v, 'galatea_s0+fgw'):.1f} & {mo(v, 'galatea_s0+mnn_ransac'):.1f} \\\\")
        if v in ('roll_0', 'roll_180', 'derot_180', 'pitch_30', 'offset_8', 'heading_30'):
            L.append('\\addlinespace[2pt]')
    L += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    open(f'{P}/tab_robust.tex', 'w').write('\n'.join(L))
    open(f'{P}/numbers.tex', 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(macros.items())) + '\n')
    print('robustness macros written')
