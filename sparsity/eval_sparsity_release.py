"""Evaluate int8 release packages for the ReLU / sym127 / N:M study with the golden integer replay.

  python sparsity/eval_sparsity_release.py --packages model_release_d8_w1.0_s1_traincal model_release_d8_relu_sym127_nm24_s48 ...
  (a bare name is looked up in sparsity/packages/, then exp03/)

Per package (legacy test split, same 264 frames as model_release_d8_w1.0_s1/metrics.json):
  - int8 replay test mIoU / per-class IoU (4 classes)
  - weight sparsity: exact-zero fraction of stored weights; N:M layers and their share of MACs
  - activation sparsity: fraction of exact-zero int8 INPUT operands per conv layer (what a
    zero-skipping datapath sees), element-wise and as all-zero aligned groups of 8 channels
  - MACs per frame: dense; with N:M weight skipping (only kept weights multiply); with
    zero-activation skipping (element-level, upper bound); both combined (a MAC is needed only if
    weight != 0 AND input != 0 -- exact count from the int8 operands)
  - weight storage: dense int8 bytes vs N:M packed (N values + N*ceil(log2 M) index bits per group)
Writes summaries/sparsity_relu_sym127_eval.{json,md}.
"""
import argparse, json, math, os, sys
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ROOT))
EXP03 = os.path.join(os.path.dirname(ROOT), 'exp03'); sys.path.insert(0, EXP03)
from load_release import load_release  # noqa
import kurals.int8_inference as q8  # noqa
from kurals.utils.functions import dsp_log_quantize  # noqa

DATA = os.path.expanduser('~/datasets_local/KuRALS_CW_8x64/KuRALS_CW')


def legacy_test_frames():
    """(rd_code int8 (8,64) natural Doppler order, label (8,64)) for the legacy Test split --
    same rule as kurals/loaders/dataset.py KuRALS_CW._split."""
    L = json.load(open(f'{DATA}/light_dataset_frame_oriented.json', encoding='gbk'))
    cr = np.cumsum([0.8, 0.1, 0.1]); out = []
    for seq, fr in L.items():
        fr = [f if isinstance(f, str) else f[0] for f in fr]
        if '机场人车' not in seq:
            n = len(fr); te = fr[int(n * cr[1]):]
        else:
            n = len(fr) - 200; te = fr[int(200 * cr[1]):200] + fr[200 + int(n * cr[1]):]
        for f in te:
            mag = np.load(f'{DATA}/{seq}/range_doppler_numpy/{f}.npy')
            m = np.load(f'{DATA}/{seq}/annotations/dense/{f}/range_doppler.npy')
            code = dsp_log_quantize(torch.tensor(mag)).numpy()
            out.append((np.roll(code, -4, 0).astype(np.int8), np.roll(m.argmax(0), -4, 0)))
    return out


def find(p):
    hits = [d for d in (p, f'{ROOT}/packages/{p}', f'{EXP03}/{p}') if os.path.isdir(d)]
    if not hits:
        raise FileNotFoundError(p)
    return hits[0]


def evaluate(pkg, frames):
    arrays, manifest = load_release(pkg)
    topo = {L['name']: L for L in manifest['topology']}
    stats = {n: dict(el=0, zero=0, g8=0, g8z=0, macs=0, macs_nm=0, macs_act=0, macs_both=0) for n in topo}
    orig = q8.conv_layer

    def traced(x_float, arrs, meta, out_scale_override=None):
        n = meta['name']
        xi = torch.clamp(torch.round(x_float / meta['in_scale']), -128, 127)          # (1,C,H,W)
        w = torch.from_numpy(arrs[f'{n}.weight_int8'].astype(np.float64))
        if meta.get('weight_encoding', 'odd2w1') == 'odd2w1':
            w = 2 * w + 1
        nzx = (xi != 0).double(); nzw = (w != 0).double(); one = torch.ones_like(w)
        pad = (meta['kernel_size'] - 1) // 2; kw = dict(stride=meta['stride'], padding=pad, groups=meta['groups'])
        ones_x = torch.ones_like(xi)
        s = stats[n]
        # MAC counts excluding padding taps (exact, by convolving indicator tensors)
        s['macs'] += F.conv2d(ones_x, one, **kw).sum().item()
        s['macs_nm'] += F.conv2d(ones_x, nzw, **kw).sum().item()
        s['macs_act'] += F.conv2d(nzx, one, **kw).sum().item()
        s['macs_both'] += F.conv2d(nzx, nzw, **kw).sum().item()
        C = xi.shape[1]
        s['el'] += xi.numel(); s['zero'] += (xi == 0).sum().item()
        g = min(8, C); padc = (-C) % g
        z = F.pad((xi == 0).double(), (0, 0, 0, 0, 0, padc), value=1.0)
        zz = z.view(1, -1, g, *xi.shape[-2:]).amin(2)
        s['g8'] += zz.numel(); s['g8z'] += zz.sum().item()
        return orig(x_float, arrs, meta, out_scale_override)

    q8.conv_layer = traced
    preds, labs = [], []
    try:
        for x, y in frames:
            preds.append(q8.kuralsnet_npu_seg_int8_forward(x[None], manifest, arrays).argmax(0)); labs.append(y)
    finally:
        q8.conv_layer = orig
    P, Y = np.stack(preds), np.stack(labs)
    ious = [float(((P == c) & (Y == c)).sum() / max(((P == c) | (Y == c)).sum(), 1)) for c in range(4)]
    tot = {k: sum(s[k] for s in stats.values()) for k in ('macs', 'macs_nm', 'macs_act', 'macs_both', 'el', 'zero', 'g8', 'g8z')}
    nf = len(frames)
    # weight storage
    dense_b = packed_b = 0; zeros = total = 0; nm_layers = []
    for n, L in topo.items():
        w = arrays[f'{n}.weight_int8']
        total += w.size; dense_b += w.size
        if L.get('weight_encoding', 'odd2w1') != 'odd2w1':      # odd2w1: stored 0 means w_eff = 1
            zeros += int((w == 0).sum())
        if L.get('nm_sparsity'):
            N, M = (int(v) for v in L['nm_sparsity'].split(':'))
            groups = w.size // M
            packed_b += groups * N + math.ceil(groups * N * max(1, math.ceil(math.log2(M))) / 8)
            nm_layers.append(n)
        else:
            packed_b += w.size
    per_layer = {n: dict(act_zero_frac=s['zero'] / s['el'], act_zero_g8_frac=s['g8z'] / s['g8'],
                         macs=s['macs'] / nf, macs_nm=s['macs_nm'] / nf, macs_both=s['macs_both'] / nf,
                         act=topo[n]['act_name'], nm=topo[n].get('nm_sparsity'),
                         weight_encoding=topo[n].get('weight_encoding', 'odd2w1')) for n, s in stats.items()}
    return dict(package=os.path.basename(pkg), test_frames=nf, test_miou=float(np.mean(ious)), test_iou_by_class=ious,
                weight_zero_frac=zeros / total, nm_layers=nm_layers,
                weight_bytes_dense_int8=dense_b, weight_bytes_nm_packed=packed_b,
                act_input_zero_frac=tot['zero'] / tot['el'], act_input_zero_g8_frac=tot['g8z'] / tot['g8'],
                macs_dense=tot['macs'] / nf, macs_nm_skip=tot['macs_nm'] / nf,
                macs_act_skip=tot['macs_act'] / nf, macs_both_skip=tot['macs_both'] / nf,
                per_layer=per_layer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--packages', nargs='+', required=True)
    ap.add_argument('--out', default=f'{ROOT}/summaries/sparsity_relu_sym127_eval')
    a = ap.parse_args()
    frames = legacy_test_frames()
    res = [evaluate(find(p), frames) for p in a.packages]
    json.dump(res, open(a.out + '.json', 'w'), indent=1)
    base = res[0]['macs_dense']
    lines = ['| package | test mIoU (int8 replay) | UAV IoU | weight zeros | weight bytes dense / N:M-packed | act-input zeros (elem / 8-ch groups) | MACs dense | N:M skip | act skip | both |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for r in res:
        lines.append(f"| {r['package']} | {r['test_miou']:.4f} | {r['test_iou_by_class'][1]:.3f} | {r['weight_zero_frac']:.1%} | "
                     f"{r['weight_bytes_dense_int8']} / {r['weight_bytes_nm_packed']} | {r['act_input_zero_frac']:.1%} / {r['act_input_zero_g8_frac']:.1%} | "
                     f"{r['macs_dense']/1e6:.2f} M | {r['macs_nm_skip']/1e6:.2f} M ({r['macs_nm_skip']/base:.2f}x) | "
                     f"{r['macs_act_skip']/1e6:.2f} M ({r['macs_act_skip']/base:.2f}x) | {r['macs_both_skip']/1e6:.2f} M ({r['macs_both_skip']/base:.2f}x) |")
    open(a.out + '.md', 'w').write('\n'.join(lines) + '\n\nMAC counts exclude zero-padding taps (exact, from the int8 operands); '
                                   '"act skip"/"both" are element-level upper bounds -- a real datapath skips at its own granularity.\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
