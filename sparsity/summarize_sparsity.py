"""Sparsity-study table from exp03/summaries/qat_calibration_recheck.json (mean over 8 Train-frame calibration orders
per checkpoint, then mean ± sd over seeds 46/47/48, deltas paired by seed). Prints markdown."""
import json, os
import numpy as np
S = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'exp03', 'summaries')
R = json.load(open(f'{S}/qat_calibration_recheck.json'))
V = {'leaky, 2w+1 (deployed recipe)': 'QC_kuralsnet_npu_seg_wm1.0_ss1_R64-D8_qlr0.0001_s{}', 'leaky, sym127': 'SK_leaky_sym127_qat_s{}',
     'ReLU, sym127, dense': 'SC_relu_dense_qat_s{}', 'ReLU 1:2': 'SC_relu_nm12_qat_s{}', 'ReLU 2:4': 'SC_relu_nm24_qat_s{}', 'ReLU 1:4': 'SC_relu_nm14_qat_s{}'}
g = {v: {k: np.array([R[t.format(s)]['recal'][k] if c is None else R[t.format(s)]['recal'][k][c] for s in (46, 47, 48)])
         for k, c in (('val', None), ('test', None), ('val_cls', 1), ('test_cls', 1))} for v, t in V.items()}
ms = lambda a: f'{a.mean():.3f} ± {a.std(ddof=1):.3f}'
dl = lambda a: f"{a.mean():+.3f} ({' / '.join(f'{x:+.3f}' for x in a)})"
a, b, c = list(V)[:3]
print('| variant | val mIoU | test mIoU | UAV IoU test | UAV IoU val | test mIoU vs 2w+1 | test mIoU vs ReLU dense | UAV test vs leaky sym127 | UAV val vs leaky sym127 | calibration-order sd (mIoU / UAV) |\n' + '|' + '---|' * 10)
for v, t in V.items():
    d = [R[t.format(s)]['recal_draws'] for s in (46, 47, 48)]
    o = [np.mean([np.std([f(x) for x in r], ddof=1) for r in d]) for f in (lambda x: x['test'], lambda x: x['test_cls'][1])]
    print(f"| {v} | {ms(g[v]['val'])} | {ms(g[v]['test'])} | {ms(g[v]['test_cls'])} | {ms(g[v]['val_cls'])} | {dl(g[v]['test'] - g[a]['test'])} | {dl(g[v]['test'] - g[c]['test'])} | "
          f"{dl(g[v]['test_cls'] - g[b]['test_cls'])} | {dl(g[v]['val_cls'] - g[b]['val_cls'])} | {o[0]:.3f} / {o[1]:.3f} |")
for D, t in ((8, V[a].format(48)), (16, 'QC_kuralsnet_npu_seg_wm1.0_ss1_R64-D16_qlr0.0001_s48'), (32, 'QC_kuralsnet_npu_seg_wm1.0_ss1_R64-D32_qlr3e-05_s46')):
    d = [x['test'] for x in R[t]['recal_draws']]
    print(f"\nD{D} package: as saved {R[t]['as_saved']['test']:.4f}; train-calibrated mean {np.mean(d):.4f}, range {min(d):.4f}-{max(d):.4f}", end='')
print()
