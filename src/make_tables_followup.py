"""Generate LaTeX macros (paper/numbers_followup.tex) and supplementary tables (paper/tab_followup.tex)
for the follow-up controlled experiments:
  1. NetVLAD 4-way confound ablation (norm_h, linear_score, residual, kmeans_init) under fine-tuning
  2. Albedo-fixed LunarSim v2 cross-domain transfer check (LunarSim v1/v2, LunarLoc v2, Apollo panos & R2R)
  3. 3-seed Stage-2 re-ranking on frozen NetVLAD and OT(lam=0)
  4. 3-seed single-illumination training completion (E6: frozen OT, frozen SALAD, fine-tuned OT)

Runs without torch or feats.pt; uses only results/, results/gpu/, results/audit_followup/, and meta.json.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import paths
import os, json, glob, numpy as np
from common import CONDS, load_meta

R = paths.RESULTS
RG = os.path.join(R, 'gpu')
RF = os.path.join(R, 'audit_followup')
P = paths.PAPER
macros = {}


def M(name, val, fmt='{:.1f}'):
    macros[name] = fmt.format(val) if not isinstance(val, str) else val


def load_run(name, split='test', root=None):
    f = os.path.join(root or R, 'runs', name, 'results.json')
    if not os.path.exists(f):
        return None
    j = json.load(open(f))
    return j['results'].get(split), j['info']


def agg_mixed(name_roots, split='test'):
    """Aggregate runs specified as [(run_name, root_dir), ...]."""
    rs = [load_run(nm, split, rt) for nm, rt in name_roots]
    rs = [r for r in rs if r is not None and r[0] is not None]
    assert rs, f'No runs found for {name_roots}'
    keys = ['R@1', 'R@5', 'R@10'] + [f'R@1_{c}' for c in CONDS]
    out = {k: (float(np.mean([r[0][k] for r in rs])), float(np.std([r[0][k] for r in rs])), len(rs)) for k in keys}
    out['hits'] = {N: np.mean([np.array(r[0][f'hits_R{N}']) for r in rs], 0) for N in (1, 5, 10)}
    out['n'] = len(rs)
    out['hard'] = (float(np.mean([np.mean([r[0][f'R@1_{c}'] for c in ('C2_el6', 'C5_az+180', 'C6_az+180_el8')]) for r in rs])),
                   float(np.std([np.mean([r[0][f'R@1_{c}'] for c in ('C2_el6', 'C5_az+180', 'C6_az+180_el8')]) for r in rs])), len(rs))
    return out


def paired_boot(a, b, B=5000, seed=0):
    """Place-clustered paired bootstrap 95% CI of mean(a-b) in percentage points."""
    rng = np.random.default_rng(seed)
    d = (np.asarray(a, float) - np.asarray(b, float)) * 100
    n = len(d)
    assert n % 1050 == 0, f'Expected multiple of 1050 queries, got {n}'
    k = np.arange(n)
    pid = (k // 1050) * 150 + k % 150
    npl = int(pid.max()) + 1
    per = np.bincount(pid, weights=d, minlength=npl)
    cnt = np.bincount(pid, minlength=npl)
    idx = rng.integers(0, npl, size=(B, npl))
    s = per[idx].sum(axis=1) / cnt[idx].sum(axis=1)
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def fmt_ms(m, s, n):
    return f'{m:.1f}' if n < 2 else f'{m:.1f}{{\\scriptsize$\\pm${s:.1f}}}'


# ======================================================================
# 1. NetVLAD 4-way confound ablation (fine-tuned, bb_lr=1e-4)
# ======================================================================
base_nd = agg_mixed([(f'ft1e-4_lam0_nodust_s{s}', RG) for s in (0, 1, 2)])
base_nv = agg_mixed([(f'ft1e-4_netvlad_s{s}', RG) for s in (0, 1, 2)])
base_nv_s0 = agg_mixed([('ft1e-4_netvlad_s0', RG)])

nv_specs = [
    ('nd', 'OT, $\\lambda{=}0$, no dust-bin', False, False, False, False, [(f'ft1e-4_lam0_nodust_s{s}', RG) for s in (0, 1, 2)], 'nvAblNd'),
    ('normh', '+ $\\ell_2$-norm $\\mathbf{h}_i$', True, False, False, False, [(f'ft1e-4_nvabl_normh_s{s}', RF) for s in (0, 1, 2)], 'nvAblNormh'),
    ('res', '+ $\\ell_2$-norm + residual (rand)', True, False, True, False, [('ft1e-4_nvabl_normh_res_s0', RF)], 'nvAblRes'),
    ('reskm', '+ $\\ell_2$-norm + residual ($k$-means)', True, False, True, True, [(f'ft1e-4_nvabl_normh_res_km_s{s}', RF) for s in (0, 1, 2)], 'nvAblResKm'),
    ('lin', '+ $\\ell_2$-norm + linear scorer (rand)', True, True, False, False, [('ft1e-4_nvabl_normh_lin_s0', RF)], 'nvAblLin'),
    ('linkm', '+ $\\ell_2$-norm + linear scorer ($k$-means)', True, True, False, True, [(f'ft1e-4_nvabl_normh_lin_km_s{s}', RF) for s in (0, 1, 2)], 'nvAblLinKm'),
    ('linres', 'NetVLAD without $k$-means init', True, True, True, False, [('ft1e-4_nvabl_normh_lin_res_s0', RF)], 'nvAblNoKm'),
    ('fullrepro', 'Full bridge reproduction (seed 0)', True, True, True, True, [('ft1e-4_nvabl_normh_lin_res_km_s0', RF)], 'nvAblFullRepro'),
    ('nv', 'NetVLAD (full, Table~\\ref{tab:main})', True, True, True, True, [(f'ft1e-4_netvlad_s{s}', RG) for s in (0, 1, 2)], 'nvAblNv'),
]

nv_rows = []
for key, label, nh, ls, res, km, nrs, mpre in nv_specs:
    a = agg_mixed(nrs)
    r1_m, r1_s, n = a['R@1']
    r5_m, r5_s, _ = a['R@5']
    h_m, _, _ = a['hard']
    d_nd, lo_nd, hi_nd = paired_boot(a['hits'][1], base_nd['hits'][1])
    d_nv, lo_nv, hi_nv = paired_boot(a['hits'][1], base_nv['hits'][1])
    M(f'{mpre}Rone', r1_m)
    M(f'{mpre}Ronesd', r1_s)
    M(f'{mpre}Rfive', r5_m)
    M(f'{mpre}Hard', h_m)
    M(f'{mpre}VsNdMean', d_nd, '{:+.1f}')
    M(f'{mpre}VsNdLo', lo_nd, '{:+.1f}')
    M(f'{mpre}VsNdHi', hi_nd, '{:+.1f}')
    M(f'{mpre}VsNvMean', d_nv, '{:+.1f}')
    M(f'{mpre}VsNvLo', lo_nv, '{:+.1f}')
    M(f'{mpre}VsNvHi', hi_nv, '{:+.1f}')
    nv_rows.append((key, label, nh, ls, res, km, n, r1_m, r1_s, r5_m, h_m, d_nd, lo_nd, hi_nd))

M('nvAblNvSzero', base_nv_s0['R@1'][0])


# ======================================================================
# 2. Albedo-fixed LunarSim v2 transfer check
# ======================================================================
v2 = json.load(open(os.path.join(RF, 'v2_transfer_summary.json')))
M('vTwoHorSatVone', 8.4)
M('vTwoHorSatVtwo', 0.0)
for tag, mpre in [('salad_zs', 'vTwoZs'), ('v2_lam0_s0', 'vTwoLam'), ('v2_netvlad_s0', 'vTwoNv'),
                  ('v1_rft_galatea_s0', 'vOneGal'), ('v1_rft_netvlad_s0', 'vOneNv')]:
    M(f'{mpre}SimOne', v2['lunarsim_v1'][tag]['R@1'])
    M(f'{mpre}SimTwo', v2['lunarsim_v2'][tag]['R@1'])
    M(f'{mpre}LLLight', v2['lunarloc_v2']['lighting_pose'][tag]['R1'][0])
    M(f'{mpre}LLFlip', v2['lunarloc_v2']['flipped_overlap'][tag]['R1'][0])
    M(f'{mpre}ApMain', v2['apollo_panos']['main'][tag]['R1'][0])
    M(f'{mpre}ApNoLM', v2['apollo_panos']['main_noLM'][tag]['R1'][0])
    M(f'{mpre}ApNoLMd', v2['apollo_panos']['main_noLM'][tag]['d_vs_zs'][0], '{:+.1f}')
    M(f'{mpre}ApNoLMlo', v2['apollo_panos']['main_noLM'][tag]['d_vs_zs'][1], '{:+.1f}')
    M(f'{mpre}ApNoLMhi', v2['apollo_panos']['main_noLM'][tag]['d_vs_zs'][2], '{:+.1f}')
    M(f'{mpre}RtwoRDesp', v2['apollo_r2r']['despina'][tag]['R1'])
    M(f'{mpre}RtwoRShad', v2['apollo_r2r']['shaded'][tag]['R1'])

M('vTwoZsSimGain', v2['lunarsim_v2']['salad_zs']['R@1'] - v2['lunarsim_v1']['salad_zs']['R@1'], '{:+.1f}')
M('vTwoNvVsLamSimTwo', v2['lunarsim_v2']['v2_netvlad_s0']['R@1'] - v2['lunarsim_v2']['v2_lam0_s0']['R@1'], '{:+.1f}')
M('vTwoLamVsZsLLLight', v2['lunarloc_v2']['lighting_pose']['v2_lam0_s0']['R1'][0] - v2['lunarloc_v2']['lighting_pose']['salad_zs']['R1'][0], '{:+.1f}')
M('vTwoLamVsNvLLLight', v2['lunarloc_v2']['lighting_pose']['v2_lam0_s0']['R1'][0] - v2['lunarloc_v2']['lighting_pose']['v2_netvlad_s0']['R1'][0], '{:+.1f}')


# ======================================================================
# 3. 3-seed Stage-2 re-ranking on frozen NetVLAD and OT(lam=0)
# ======================================================================
def load_gt(split):
    return {os.path.basename(Tt['dir']): Tt['pos'] for Tt in load_meta(split)}


def hits_from_order(data, pos, score_fn):
    h1 = []
    for n, d in sorted(data.items()):
        sc = score_fn(d)
        ord_ = np.argsort(-sc, axis=1, kind='stable')
        c = np.take_along_axis(d['cand'], ord_, axis=1)
        h = np.take_along_axis(pos[n], c, axis=1)
        h1.append(h[:, 0])
    return np.concatenate(h1).astype(float)


pos_val = load_gt('val')
pos_test = load_gt('test')
BETAS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
KAPPAS = (1.0, 2.0, 5.0, 10.0, 20.0, 40.0)


def eval_s2_family(prefix, seeds=(0, 1, 2)):
    rr_dir = os.path.join(RF, 'rerank')
    out = {'base': [], 'fgw': [], 'mnn_ransac': [], 'mnn': [], 'lg': [], 'uot': []}
    hits_base, hits_fgw, hits_mnnr = [], [], []
    for s in seeds:
        s1 = f'{prefix}_s{s}'
        vf = sorted(glob.glob(os.path.join(rr_dir, f'{s1}_val_*.npy')))[0]
        tf = sorted(glob.glob(os.path.join(rr_dir, f'{s1}_test_*.npy')))[0]
        dv = np.load(vf, allow_pickle=True).item()
        dt = np.load(tf, allow_pickle=True).item()
        gb = hits_from_order(dt, pos_test, lambda d: d['gsim'])
        out['base'].append(gb.mean() * 100)
        hits_base.append(gb)
        avail = [k for k in next(iter(dt.values())).keys() if k not in ('cand', 'gsim')]
        for meth in ('fgw', 'mnn_ransac', 'mnn', 'lg', 'uot'):
            if meth not in avail:
                continue
            best = (-1, 0, 1)
            for b in BETAS:
                for kap in KAPPAS:
                    hv = hits_from_order(dv, pos_val, lambda d, k=meth, b=b, kap=kap: d['gsim'] + b * d[k] / (d[k] + kap))
                    if hv.mean() > best[0]:
                        best = (hv.mean(), b, kap)
            _, b, kap = best
            ht = hits_from_order(dt, pos_test, lambda d, k=meth, b=b, kap=kap: d['gsim'] + b * d[k] / (d[k] + kap))
            out[meth].append(ht.mean() * 100)
            if meth == 'fgw':
                hits_fgw.append(ht)
            elif meth == 'mnn_ransac':
                hits_mnnr.append(ht)
    hb = np.mean(hits_base, 0)
    hf = np.mean(hits_fgw, 0)
    hm = np.mean(hits_mnnr, 0)
    return {
        'base': (float(np.mean(out['base'])), float(np.std(out['base']))),
        'fgw': (float(np.mean(out['fgw'])), float(np.std(out['fgw']))),
        'mnn_ransac': (float(np.mean(out['mnn_ransac'])), float(np.std(out['mnn_ransac']))),
        'mnn': (float(np.mean(out['mnn'])), float(np.std(out['mnn']))),
        'lg_s0': float(out['lg'][0]),
        'uot_s0': float(out['uot'][0]),
        'd_fgw': paired_boot(hf, hb),
        'd_mnnr': paired_boot(hm, hb),
        'd_fgw_vs_mnnr': paired_boot(hf, hm),
    }


s2_nv = eval_s2_family('netvlad')
s2_lam = eval_s2_family('lam0')

for tag, s2 in [('rrNv', s2_nv), ('rrLam', s2_lam)]:
    M(f'{tag}Base', s2['base'][0])
    M(f'{tag}Basesd', s2['base'][1])
    M(f'{tag}Fgw', s2['fgw'][0])
    M(f'{tag}Fgwsd', s2['fgw'][1])
    M(f'{tag}FgwD', s2['d_fgw'][0], '{:+.1f}')
    M(f'{tag}FgwLo', s2['d_fgw'][1], '{:+.1f}')
    M(f'{tag}FgwHi', s2['d_fgw'][2], '{:+.1f}')
    M(f'{tag}MnnR', s2['mnn_ransac'][0])
    M(f'{tag}MnnRsd', s2['mnn_ransac'][1])
    M(f'{tag}MnnRD', s2['d_mnnr'][0], '{:+.1f}')
    M(f'{tag}MnnRLo', s2['d_mnnr'][1], '{:+.1f}')
    M(f'{tag}MnnRHi', s2['d_mnnr'][2], '{:+.1f}')
    M(f'{tag}LgSzero', s2['lg_s0'])
    M(f'{tag}UotSzero', s2['uot_s0'])


# ======================================================================
# 4. 3-seed E6 single-illumination completion
# ======================================================================
e6_gal = agg_mixed([('galatea_fixedillum_s0', RG), ('galatea_fixedillum_s1', RF), ('galatea_fixedillum_s2', RF)])
e6_sal = agg_mixed([('salad_fixedillum_s0', RG), ('salad_fixedillum_s1', RF), ('salad_fixedillum_s2', RF)])
e6_ft = agg_mixed([('ft1e-4_galatea_fixedillum_s0', RG), ('ft1e-4_galatea_fixedillum_s1', RF), ('ft1e-4_galatea_fixedillum_s2', RF)])
div_gal = agg_mixed([(f'galatea_s{s}', RG) for s in (0, 1, 2)])
div_sal = agg_mixed([(f'salad_s{s}', RG) for s in (0, 1, 2)])
div_ft = agg_mixed([(f'ft1e-4_galatea_s{s}', RG) for s in (0, 1, 2)])

for mpre, e6, div in [('fixGalThree', e6_gal, div_gal), ('fixSalThree', e6_sal, div_sal), ('fixFtGalThree', e6_ft, div_ft)]:
    M(f'{mpre}Rone', e6['R@1'][0])
    M(f'{mpre}Ronesd', e6['R@1'][1])
    M(f'{mpre}Hard', e6['hard'][0])
    dm, lo, hi = paired_boot(e6['hits'][1], div['hits'][1])
    M(f'{mpre}Drop', dm, '{:+.1f}')
    M(f'{mpre}DropLo', lo, '{:+.1f}')
    M(f'{mpre}DropHi', hi, '{:+.1f}')


# ======================================================================
# Write paper/numbers_followup.tex
# ======================================================================
lines = ['% Auto-generated by src/make_tables_followup.py — do not edit by hand.']
for k in sorted(macros):
    lines.append(f'\\newcommand{{\\{k}}}{{{macros[k]}}}')
open(os.path.join(P, 'numbers_followup.tex'), 'w').write('\n'.join(lines) + '\n')


# ======================================================================
# Write paper/tab_followup.tex (3 clean supplementary tables)
# ======================================================================
T = []
# Table 1: NetVLAD 4-way confound factorial
T += [
    '\\begin{table*}[t]',
    '\\centering',
    '\\caption{Controlled factorial decomposing the four bundled differences between fine-tuned OT ($\\lambda{=}0$, no dust-bin) and NetVLAD ($\\text{bb\\_lr}{=}10^{-4}$, 1000 steps, LunarSim test set). $\\Delta$ vs.\\ OT is the place-clustered paired difference (95\\% CI). Every two-of-three subset of (linear scorer, residual, $k$-means) collapses to 57--64\\%; only the coupled combination reaches NetVLAD accuracy.}',
    '\\label{tab:nvabl}',
    '\\footnotesize',
    '\\setlength{\\tabcolsep}{4.5pt}',
    '\\begin{tabular}{@{}l cccc c rrr c@{}}',
    '\\toprule',
    'Variant & $\\ell_2(\\mathbf{h}_i)$ & Linear & Residual & $k$-means & Seeds & R@1 & R@5 & Hard & $\\Delta$ vs.\\ OT (95\\% CI) \\\\',
    '\\midrule',
]
yn = lambda b: '\\checkmark' if b else '--'
for key, label, nh, ls, res, km, n, r1_m, r1_s, r5_m, h_m, d_nd, lo_nd, hi_nd in nv_rows:
    if key == 'fullrepro':
        T.append('\\midrule')
    r1_str = fmt_ms(r1_m, r1_s, n)
    if key in ('fullrepro', 'nv'):
        r1_str = f'\\textbf{{{r1_str}}}'
    d_str = '--' if key == 'nd' else f'${d_nd:+.1f}$ $[{lo_nd:+.1f}, {hi_nd:+.1f}]$'
    T.append(f'{label} & {yn(nh)} & {yn(ls)} & {yn(res)} & {yn(km)} & {n} & {r1_str} & {r5_m:.1f} & {h_m:.1f} & {d_str} \\\\')
T += ['\\bottomrule', '\\end{tabular}', '\\end{table*}', '']

# Table 2: Albedo-fixed LunarSim v2 transfer check
T += [
    '\\begin{table*}[t]',
    '\\centering',
    '\\caption{Effect of fixing the v1 LunarSim local-DEM albedo bug (seed~0 fine-tuned backbones, identical protocol, no augmentation). Fixing the duplicate $\\times 0.12$ scaling eliminates horizon saturation (8.4\\% $\\to$ 0.0\\% pixels $\\ge 240$) and raises zero-shot recall on LunarSim, but leaves the in-domain head ranking unchanged and reveals an in-domain vs.\\ out-of-distribution inversion between NetVLAD and OT ($\\lambda{=}0$).}',
    '\\label{tab:v2transfer}',
    '\\footnotesize',
    '\\setlength{\\tabcolsep}{4.5pt}',
    '\\begin{tabular}{@{}l rr rr rr rr@{}}',
    '\\toprule',
    '& \\multicolumn{2}{c}{LunarSim test R@1} & \\multicolumn{2}{c}{LunarLoc v2 R@1} & \\multicolumn{2}{c}{Apollo panos R@1} & \\multicolumn{2}{c}{Apollo 15 R2R R@1} \\\\',
    '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}',
    'Model & v1 & v2 & Light. & Flipped & Main & No-LM & DESPINA & Shaded \\\\',
    '\\midrule',
]
for tag, label in [
    ('salad_zs', 'DINOv2-SALAD (zero-shot)'),
    ('v1_rft_galatea_s0', 'Fine-tuned OT ($\\lambda{\\approx}0.5$, v1)'),
    ('v1_rft_netvlad_s0', 'Fine-tuned NetVLAD (v1)'),
    ('v2_lam0_s0', 'Fine-tuned OT ($\\lambda{=}0$, v2)'),
    ('v2_netvlad_s0', 'Fine-tuned NetVLAD (v2)'),
]:
    if tag == 'v2_lam0_s0':
        T.append('\\midrule')
    T.append(
        f'{label} & '
        f'{v2["lunarsim_v1"][tag]["R@1"]:.1f} & {v2["lunarsim_v2"][tag]["R@1"]:.1f} & '
        f'{v2["lunarloc_v2"]["lighting_pose"][tag]["R1"][0]:.1f} & {v2["lunarloc_v2"]["flipped_overlap"][tag]["R1"][0]:.1f} & '
        f'{v2["apollo_panos"]["main"][tag]["R1"][0]:.1f} & {v2["apollo_panos"]["main_noLM"][tag]["R1"][0]:.1f} & '
        f'{v2["apollo_r2r"]["despina"][tag]["R1"]:.1f} & {v2["apollo_r2r"]["shaded"][tag]["R1"]:.1f} \\\\'
    )
T += ['\\bottomrule', '\\end{tabular}', '\\end{table*}', '']

# Table 3: Stage-2 re-ranking on frozen NetVLAD & OT(lam=0) + 3-seed E6
T += [
    '\\begin{table}[t]',
    '\\centering',
    '\\caption{Stage~2 bounded fusion on the recommended frozen Stage~1 heads (3-seed mean$\\pm$std on LunarSim test; $\\beta,\\kappa$ tuned on validation per seed; LightGlue on seed~0).}',
    '\\label{tab:s2heads}',
    '\\footnotesize',
    '\\setlength{\\tabcolsep}{4pt}',
    '\\begin{tabular}{@{}l cccc@{}}',
    '\\toprule',
    'Stage~1 (frozen) & Stage~1 & +MNN+MAG. & +FGW & +LightGlue \\\\',
    '\\midrule',
    f'NetVLAD & {fmt_ms(*s2_nv["base"], 3)} & {fmt_ms(*s2_nv["mnn_ransac"], 3)} & \\textbf{{{fmt_ms(*s2_nv["fgw"], 3)}}} & {s2_nv["lg_s0"]:.1f} \\\\',
    f'OT, $\\lambda{{=}}0$ & {fmt_ms(*s2_lam["base"], 3)} & {fmt_ms(*s2_lam["mnn_ransac"], 3)} & \\textbf{{{fmt_ms(*s2_lam["fgw"], 3)}}} & {s2_lam["lg_s0"]:.1f} \\\\',
    '\\bottomrule',
    '\\end{tabular}',
    '\\end{table}',
]
open(os.path.join(P, 'tab_followup.tex'), 'w').write('\n'.join(T) + '\n')

print(f'Wrote {len(macros)} macros to paper/numbers_followup.tex and 3 tables to paper/tab_followup.tex')
print('\n=== SUMMARY ===')
for key, label, nh, ls, res, km, n, r1_m, r1_s, r5_m, h_m, d_nd, lo_nd, hi_nd in nv_rows:
    print(f'  {key:10s} (n={n}) R@1={r1_m:5.1f} +/- {r1_s:3.1f}  d_vs_nd={d_nd:+5.1f} [{lo_nd:+5.1f},{hi_nd:+5.1f}]')
print(f'  S2 NetVLAD: base={s2_nv["base"][0]:.1f} -> FGW={s2_nv["fgw"][0]:.1f} ({s2_nv["d_fgw"][0]:+.1f} [{s2_nv["d_fgw"][1]:+.1f},{s2_nv["d_fgw"][2]:+.1f}]), MNN+R={s2_nv["mnn_ransac"][0]:.1f} ({s2_nv["d_mnnr"][0]:+.1f})')
print(f'  S2 lam0:    base={s2_lam["base"][0]:.1f} -> FGW={s2_lam["fgw"][0]:.1f} ({s2_lam["d_fgw"][0]:+.1f} [{s2_lam["d_fgw"][1]:+.1f},{s2_lam["d_fgw"][2]:+.1f}]), MNN+R={s2_lam["mnn_ransac"][0]:.1f} ({s2_lam["d_mnnr"][0]:+.1f})')
print(f'  E6 3-seed:  gal_fix={e6_gal["R@1"][0]:.1f}+/-{e6_gal["R@1"][1]:.1f} ({macros["fixGalThreeDrop"]}), sal_fix={e6_sal["R@1"][0]:.1f}+/-{e6_sal["R@1"][1]:.1f} ({macros["fixSalThreeDrop"]}), ft_gal_fix={e6_ft["R@1"][0]:.1f}+/-{e6_ft["R@1"][1]:.1f} ({macros["fixFtGalThreeDrop"]})')
