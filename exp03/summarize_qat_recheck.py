"""Group summaries/qat_calibration_recheck.json the way the paper tables do (mean ± sample sd over the
43/44/45 and 46/47/48 report seeds), paired by seed. Writes summaries/qat_calibration_recheck.md.

  python exp03/summarize_qat_recheck.py
"""
import json, os, re
import numpy as np
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'summaries')
R = json.load(open(f'{S}/qat_calibration_recheck.json'))
G = {}
for t, r in R.items():
    m = re.match(r'(Q[CW]?)_kuralsnet_npu_seg_wm([\d.]+)_ss(\d)_R64-D(\d+)_qlr([\de.-]+)_s(\d+)$', t)
    if m and int(m.group(6)) != 42:
        s = int(m.group(6)); G.setdefault((m.group(1), m.group(2), m.group(3), int(m.group(4)), m.group(5), '46-48' if s > 45 else '43-45'), {})[s] = r
ms = lambda a: f'{np.mean(a):.4f} ± {np.std(a, ddof=1):.4f}'
dl = lambda a: f"{np.mean(a):+.4f} ± {np.std(a, ddof=1):.4f} ({' / '.join(f'{x:+.3f}' for x in a)})"
L = ['| family | width | grid | QAT lr | seeds | best epochs | FP32 test mIoU | QAT as reported by trainer | QAT as saved | **QAT, train-only calibration** | QAT - FP32, reported | QAT - FP32, train-only | UAV IoU FP32 -> QAT train-only |', '|' + '---|' * 13]
col = lambda g, a, b: np.array([g[s][a][b] for s in sorted(g)])
for k in sorted(G, key=lambda k: (k[0] != 'QC', k[5] != '46-48', k[1], k[3], k[4])):
    g = G[k]
    if len(g) < 3 or any(r['fp32'] is None for r in g.values()):
        print('skipped', k, sorted(g)); continue
    f, tr, sv, rc = col(g, 'fp32', 'test'), col(g, 'trainer', 'test'), col(g, 'as_saved', 'test'), col(g, 'recal', 'test')
    uf, ur = ([g[s][a]['test_cls'][1] for s in sorted(g)] for a in ('fp32', 'recal'))
    L.append(f"| {k[0]} | {k[1]}x ss{k[2]} | D{k[3]} | {k[4]} | {k[5]} | {'/'.join(str(g[s]['best_epoch']) for s in sorted(g))} | {ms(f)} | {ms(tr)} | {ms(sv)} | **{ms(rc)}** | {dl(tr - f)} | {dl(rc - f)} | {np.mean(uf):.4f} -> {np.mean(ur):.4f} ({' / '.join(f'{x:+.3f}' for x in np.array(ur) - uf)}) |")
p = {D: G.get(('QC', '1.0', '1', D, q, '46-48')) for D, q in ((8, '0.0001'), (16, '0.0001'), (32, '3e-05'))}
if all(p.values()):
    L += ['', 'Primary resolution study, paired against D8 (seeds 46/47/48), train-only calibration:', '']
    L += [f"- D{D} - D8: {dl(col(p[D], 'recal', 'test') - col(p[8], 'recal', 'test'))}; as reported {dl(col(p[D], 'trainer', 'test') - col(p[8], 'trainer', 'test'))}" for D in (16, 32)]
pre = [r for r in R.values() if r['best_epoch'] * 344 < 24000]
d = np.array([r['recal']['test'] - r['trainer']['test'] for r in R.values()])
L += ['', f'{len(pre)} of {len(R)} QAT checkpoints were saved before the observer freeze. Change from trainer-reported to train-only test mIoU over all runs: '
      f'mean {d.mean():+.4f}, sd {d.std(ddof=1):.4f}, range {d.min():+.4f} to {d.max():+.4f}.']
print('\n'.join(L)); open(f'{S}/qat_calibration_recheck.md', 'w').write('# QAT results re-scored with train-only activation calibration\n\nSee the docstring of `exp03/recheck_qat_calibration.py` for what was wrong and what each column means.\n\n' + '\n'.join(L) + '\n')
