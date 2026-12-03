"""Tables and macros for the stage-2 extensions: CLIPPER, 3-D structural terms (oracle depth) and
re-ranking on the Apollo panoramas.

Reads results/{rerank_summary,clipper_summary,fgw3d_summary,fgw3d_diag}.json and
results/apollo/apollo_rerank_summary.json. Writes
  paper/numbers_stage2.tex   macros
  paper/tab_rerank.tex       the main re-ranking table in a compact form (R@1 only, MAGSAC++ as columns),
                             replacing the version of make_tables.py, with the CLIPPER and 3-D rows
  paper/tab_stage2_supp.tex  supplement: 3-D variants, robustness sets, Apollo re-ranking per head
usage: python src/make_tables_stage2.py   (after make_tables.py)
"""
import json, os, re
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
R, P = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'paper')
cl = json.load(open(f'{R}/clipper_summary.json'))
f3 = json.load(open(f'{R}/fgw3d_summary.json'))
dg = json.load(open(f'{R}/fgw3d_diag.json'))
apo = json.load(open(f'{R}/apollo/apollo_rerank_summary.json'))
mac = {}
f1 = lambda x: f'{x:.1f}'
sg = lambda x: f'{x:+.1f}'.replace('-0.0', '0.0').replace('+0.0', '0.0')


def ci_mac(name, v):
    mac[name + 'Mean'], mac[name + 'Lo'], mac[name + 'Hi'] = sg(v[0]), sg(v[1]), sg(v[2])


# ---------------------------------------------------------------- CLIPPER (LunarSim test)
CL = {'clipper2d': 'clTwo', 'clipper2d_ransac': 'clTwoR', 'clipper3d': 'clThree', 'clipper3d_ransac': 'clThreeR'}
for k, nm in CL.items():
    v = cl['rows'][k]
    mac[nm + 'Rone'] = f1(v['fused']['R@1']); mac[nm + 'LocRone'] = f1(v['local']['R@1'])
    mac[nm + 'Hard'] = f1(v['fused']['hard'])
    mac[nm + 'Eps'] = re.search(r'_e([\d.]+)', v['selected']).group(1)
    ci_mac(nm + 'VsFgw', v['d_vs_fgw']); ci_mac(nm + 'VsMnnR', v['d_vs_mnn_ransac']); ci_mac(nm + 'VsGlob', v['d_vs_global'])

# ---------------------------------------------------------------- FGW with 3-D structure
sel = f3['selected']['']
mode, alpha = re.match(r'fgw(\w+?)_a([\d.]+)$', sel).groups()
t3 = f3['test'][sel]
mac['fgwThreeRone'] = f1(t3['fused']['R@1']); mac['fgwThreeLocRone'] = f1(t3['local']['R@1'])
mac['fgwThreeHard'] = f1(t3['fused']['hard']); mac['fgwThreeAlpha'] = alpha
ci_mac('fgwThreeVsTwo', t3['dR1_fused_vs_2d']); ci_mac('fgwThreeRVsTwoR', f3['test'][sel + '_ransac']['dR1_fused_vs_2d'])
plain = [k for k in f3['test'] if k.startswith('fgw3d') and not k.endswith('_ransac')]
bt = max(plain, key=lambda k: f3['test'][k]['fused']['R@1'])
mac['fgwThreeBestTestRone'] = f1(f3['test'][bt]['fused']['R@1']); ci_mac('fgwThreeBestTestVsTwo', f3['test'][bt]['dR1_fused_vs_2d'])
mac['fgwThreeNvar'] = len(plain)
rb = f3['robust']
off = [rb[f'offset_{d}']['dR1_3d_vs_2d'] for d in (0, 2, 4, 6, 8)]
mac['rbThreeOffLo'], mac['rbThreeOffHi'] = f1(-max(x[0] for x in off)), f1(-min(x[0] for x in off))
mac['rbThreeOffFourTwo'], mac['rbThreeOffFourThree'] = f1(rb['offset_4']['fgw']['R@1']), f1(rb['offset_4'][sel]['R@1'])
hp = [rb[v]['dR1_3d_vs_2d'][0] for v in rb if v.startswith(('heading', 'pitch'))]
mac['rbThreeHPMax'] = f1(max(abs(x) for x in hp))
mac['diagCorrFrac'] = f'{100 * dg["median_corr_fraction"]:.0f}'
mac['diagCorr'] = f'{dg["median_true_corr"]:.0f}'; mac['diagKp'] = f'{dg["median_keypoints"]:.0f}'
mac['diagDistTwo'] = f'{100 * dg["distortion_median"]["2d"]:.0f}'
mac['diagDistThree'] = f'{100 * dg["distortion_median"]["3d"]:.1f}'

# ---------------------------------------------------------------- Apollo panoramas
FAM = apo['families']
SC = ['mnn_ransac', 'lg_ransac', 'fgw', 'clipper16']
gains = [FAM[f]['scorers'][s]['d_fused_sim'][0] for f in FAM for s in SC]
mac['apGainLo'], mac['apGainHi'] = f1(min(gains)), f1(max(gains))
lo_all = [FAM[f]['scorers'][s]['d_fused_sim'][1] for f in FAM for s in SC]
mac['apGainCiLoMin'] = f1(min(lo_all))
lomo = [FAM[f]['scorers'][s]['d_fused_lomo'][0] for f in FAM for s in SC]
mac['apLomoLo'], mac['apLomoHi'] = f1(min(lomo)), f1(max(lomo))
z = FAM['salad_zs']
mac['apZsGlob'] = f1(z['global_R1'][0]); mac['apZsFgw'] = f1(z['scorers']['fgw']['fused_sim_R1'][0])
ci_mac('apZsFgwGain', z['scorers']['fgw']['d_fused_sim'])
mac['apZsTopTen'] = f1(z['top10_contains_positive'][0])
loc_gain = [FAM[f]['scorers'][s]['local_R1'][0] - FAM[f]['global_R1'][0] for f in FAM for s in SC]
mac['apLocGainLo'], mac['apLocGainHi'] = f1(min(loc_gain)), f1(max(loc_gain))
best = max(((f, s) for f in FAM for s in SC), key=lambda fs: FAM[fs[0]]['scorers'][fs[1]]['fused_sim_R1'][0])
mac['apBestRone'] = f1(FAM[best[0]]['scorers'][best[1]]['fused_sim_R1'][0])
spread = [max(FAM[f]['scorers'][s]['fused_sim_R1'][0] for s in SC) - min(FAM[f]['scorers'][s]['fused_sim_R1'][0] for s in SC)
          for f in FAM]
mac['apScorerSpread'] = f1(max(spread))
rs = json.load(open(f'{R}/rerank_summary.json'))
glob_r1 = f3['test']['global']['R@1']
gains_2d = [rs[k]['fused_R1'] - glob_r1 for k in ('mnn', 'mnn_ransac', 'uot', 'uot_ransac', 'lg', 'lg_ransac', 'fgw', 'fgw_ransac')]
gains_2d += [cl['rows'][k]['fused']['R@1'] - glob_r1 for k in ('clipper2d', 'clipper2d_ransac')]
mac['rrTwoDFusLo'], mac['rrTwoDFusHi'] = f1(min(gains_2d)), f1(max(gains_2d))
open(f'{P}/numbers_stage2.tex', 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(mac.items())) + '\n')

# ---------------------------------------------------------------- main re-ranking table (rebuilt, compact)
c3 = {'local_R1': t3['local']['R@1'], 'fused_R1': t3['fused']['R@1']}
c3r = {'local_R1': f3['test'][sel + '_ransac']['local']['R@1'], 'fused_R1': f3['test'][sel + '_ransac']['fused']['R@1']}
cr = lambda k: {'local_R1': cl['rows'][k]['local']['R@1'], 'fused_R1': cl['rows'][k]['fused']['R@1']}
ROWS = [('MNN', rs['mnn'], rs['mnn_ransac']), ('OT, appearance only', rs['uot'], rs['uot_ransac']),
        (r'LightGlue~\cite{lindenberger2023lightglue} (learned)', rs['lg'], rs['lg_ransac']),
        ('Partial FGW (ours)', rs['fgw'], rs['fgw_ransac']),
        (r'CLIPPER~\cite{lusk2021clipper}', cr('clipper2d'), cr('clipper2d_ransac')),
        (r'Partial FGW, 3-D$^\dagger$', c3, c3r),
        (r'CLIPPER, 3-D$^\dagger$', cr('clipper3d'), cr('clipper3d_ransac'))]
bestf = max(max(a['fused_R1'], b['fused_R1']) for _, a, b in ROWS)
bf = lambda v: ('\\textbf{%.1f}' if abs(v - bestf) < 0.05 else '%.1f') % v
T = [r'\begin{table}[t]', r'\centering',
     r'\caption{Stage-2 re-ranking of the top-10 candidates of the frozen reference head (seed~0; test R@1, \%). '
     r'\emph{Local}: sort by the local score only. \emph{Fused}: \cref{eq:fusion} with $(\beta,\kappa)$ chosen on the '
     r'validation scene, as are the CLIPPER tolerances. +M: with MAGSAC++ verification. '
     r'$^\dagger$Distances between exact 3-D keypoint positions from the renderer.}',
     r'\label{tab:rerank}', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{@{}lcccc@{}}', r'\toprule',
     r'& \multicolumn{2}{c}{Local} & \multicolumn{2}{c}{Fused} \\', r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
     r'Local scorer & & +M & & +M \\', r'\midrule',
     f'none (global ranking) & \\multicolumn{{2}}{{c}}{{--}} & \\multicolumn{{2}}{{c}}{{{f3["test"]["global"]["R@1"]:.1f}}} \\\\']
for i, (lab, a, b) in enumerate(ROWS):
    if i == 5:
        T.append(r'\midrule')
    T.append(f'{lab} & {a["local_R1"]:.1f} & {b["local_R1"]:.1f} & {bf(a["fused_R1"])} & {bf(b["fused_R1"])} \\\\')
T += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
open(f'{P}/tab_rerank.tex', 'w').write('\n'.join(T))

# ---------------------------------------------------------------- supplement tables
L = [r'\begin{table}[t]', r'\centering', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}',
     r'\caption{Partial FGW with 3-D structure matrices (oracle depth): fused R@1 (\%) on validation and test, and '
     r'the test difference to image-plane FGW (95\% CI over places). \emph{3d}: Euclidean distance, normalised to mean~1; '
     r'\emph{3dlog}: $\log(1+d)$, mean~1; \emph{3dclip}: $\min(d,200\,\mathrm{m})$ and \emph{3dlogfix}: $\log(1+d)$, '
     r'each divided by one fixed scale. Selected on validation: ' + mode + r', $\alpha=' + alpha + r'$.}',
     r'\label{tab:fgw3d}', r'\begin{tabular}{@{}lcccc@{}}', r'\toprule',
     r'Structure & $\alpha$ & Val. & Test & $\Delta$ vs.\ image plane \\', r'\midrule',
     f'image plane & 0.3 & {f3["val"]["fgw"]["R@1"]:.1f} & {f3["test"]["fgw"]["fused"]["R@1"]:.1f} & -- \\\\']
for k in sorted(plain, key=lambda k: (re.match(r'fgw(\w+?)_a', k).group(1), k)):
    m_, a_ = re.match(r'fgw(\w+?)_a([\d.]+)$', k).groups()
    d = f3['test'][k]['dR1_fused_vs_2d']
    L.append(f'{m_} & {a_} & {f3["val"][k]["R@1"]:.1f} & {f3["test"][k]["fused"]["R@1"]:.1f} & '
             f'{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}] \\\\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
VAR = [('heading', (15, 30, 45), r'heading $\pm{}^\circ$'), ('offset', (0, 2, 4, 6, 8), r'offset (m)'),
       ('pitch', (-30, -15, -5, 5, 15, 30), r'pitch ($^\circ$)')]
L += [r'\begin{table}[t]', r'\centering', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}',
      r'\caption{Robustness variants: R@1 (\%) of the frozen reference head before and after fusion with image-plane '
      r'and 3-D FGW (' + mode + r', $\alpha=' + alpha + r'$), and the 3-D minus image-plane difference (95\% CI over places).}',
      r'\label{tab:fgw3drob}', r'\begin{tabular}{@{}lcccc@{}}', r'\toprule',
      r'Variant & Global & FGW & FGW 3-D & $\Delta$ \\', r'\midrule']
for kind, vals_, lab in VAR:
    L.append(r'\multicolumn{5}{@{}l}{\emph{' + lab + r'}} \\')
    for v in vals_:
        e = rb[f'{kind}_{v}']; d = e['dR1_3d_vs_2d']
        L.append(f'\\quad {v} & {e["global"]["R@1"]:.1f} & {e["fgw"]["R@1"]:.1f} & {e[sel]["R@1"]:.1f} & '
                 f'{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}] \\\\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
NAMES = [('salad_zs', 'DINOv2-SALAD (zero-shot)'), ('gem', 'GeM'), ('netvlad', 'NetVLAD'), ('salad', r'OT, $\lambda=1$'),
         ('galatea', r'OT, $\lambda\approx0.5$'), ('rft_netvlad', 'NetVLAD, fine-tuned'), ('rft_galatea', r'OT, fine-tuned')]
L += [r'\begin{table*}[t]', r'\centering', r'\footnotesize', r'\setlength{\tabcolsep}{5pt}',
      r'\caption{Apollo panoramas (A15--17, ' + str(apo['n_queries']) + r' queries): station-level R@1 (\%) of the '
      r'global ranking and after fusion of the top~10 with each local scorer, with $(\beta,\kappa)$ transferred from '
      r'the LunarSim validation scene. Last column: FGW fusion with $(\beta,\kappa)$ tuned on the other two missions '
      r'(leave one mission out). Top~10: queries whose top~10 contain the right station. Mean over seeds.}',
      r'\label{tab:apollorr}', r'\begin{tabular}{@{}lccccccc@{}}', r'\toprule',
      r'Model & Global & Top~10 & MNN+M. & LG+M. & FGW & CLIPPER & FGW (LOMO) \\', r'\midrule']
for f, lab in NAMES:
    e = FAM[f]
    L.append(f'{lab} & {e["global_R1"][0]:.1f} & {e["top10_contains_positive"][0]:.1f} & ' +
             ' & '.join(f'{e["scorers"][s]["fused_sim_R1"][0]:.1f}' for s in SC) +
             f' & {e["scorers"]["fgw"]["fused_lomo_R1"][0]:.1f} \\\\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']
open(f'{P}/tab_stage2_supp.tex', 'w').write('\n'.join(L))
print(len(mac), 'macros; tables written')
