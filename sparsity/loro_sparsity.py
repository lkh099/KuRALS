"""Held-out-recording test of leaky vs ReLU vs ReLU+N:M (sym127 int8, KuRALSNetNPUSeg 1.0x, R64-D8).

The Exp03 split cuts inside every recording, so its test frames neighbour training frames. Here each
of the 9 recordings is the test set once (leave-one-recording-out). Protocol, fixed before any result:
  split     test = recording i; val = next recording that is not the airport one; train = the other 7
  task      target vs background, cross-entropy (classes 2/3 exist only in the airport recording)
  training  identical stages for every variant, batch 32, Adam, cosine, hflip/vflip:
              FP32 200 ep lr 2e-3 -> FP32 100 ep lr 5e-4 (N:M: magnitude-pruned at its start; dense: plain
              continuation) -> sym127 QAT 100 ep lr 1e-4, observers frozen at 70 % of the iterations
  selection best val target IoU per stage, every 5 epochs; test read once, at the end
  scores    simulated-integer int8 forward (argmax equals the golden replay); Pd thresholds set on val
            for a 1e-3 per-background-cell false-alarm rate; weak = lowest third of annotated SCR
  report    seeds averaged within a recording, then paired deltas over recordings. Headline = the 8 UAV
            recordings; the airport one (no UAV; people/vehicles unseen in training) is separate

  python sparsity/loro_sparsity.py --fold 0 --seed 0 [--device cpu --threads 2]     # resumable per variant
  python sparsity/loro_sparsity.py --report
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label as cc
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(ROOT))
from kurals.models.kuralsnet_npu_seg import KuRALSNetNPUSeg  # noqa: E402
from kurals.models.quant import compute_nm_masks  # noqa: E402
from kurals.utils.functions import dsp_log_quantize  # noqa: E402
DATA = os.path.expanduser('~/datasets_local/KuRALS_CW_8x64/KuRALS_CW')
SMOKE = int(os.environ.get('LORO_SMOKE', 1))        # >1 divides every epoch count (pipeline check only)
OUT = f'{ROOT}/runs_loro' + ('_smoke' if SMOKE > 1 else ''); AIRPORT = 3
VARIANTS = {'leaky': ('leaky', None), 'relu': ('relu', None), 'relu_nm12': ('relu', '1:2'), 'relu_nm24': ('relu', '2:4')}


def load():
    ann = json.load(open(f'{DATA}/annotations.json', encoding='gbk')); X, Y, rec, scr, names = [], [], [], [], []
    for r, seq in enumerate(l.strip() for l in open(f'{DATA}/sequence.txt', encoding='utf-8') if l.strip()):
        names.append(seq)
        for f in sorted(os.listdir(f'{DATA}/{seq}/range_doppler_numpy')):
            f = f[:-4]; scan, beam = f.rsplit('_', 2)[1:]
            X.append(np.load(f'{DATA}/{seq}/range_doppler_numpy/{f}.npy')); rec.append(r)
            Y.append(np.load(f'{DATA}/{seq}/annotations/dense/{f}/range_doppler.npy').argmax(0) > 0)
            scr.append(float(next(iter(ann[seq][f'MTD_Scan_{scan}'][beam].values()))['scr']))
    roll = lambda a: np.roll(a, -4, -2)
    return roll(dsp_log_quantize(torch.tensor(np.stack(X))).numpy()).astype(np.float32)[:, None], roll(np.stack(Y)), np.array(rec), np.array(scr), names


def build(variant, nm, dev):
    act, pat = VARIANTS[variant]
    return KuRALSNetNPUSeg(n_classes=2, n_frames=1, bottleneck_kernel_size=3, dropout_rate=0.1, encoder_depth=1, stem_stride=1,
                           eltwise_act='linear', fixed_input_scale=1.0, act=act, weight_mode='sym127', nm_sparsity=pat if nm else None).to(dev)


def scores(net, X):
    net.eval()
    with torch.no_grad():
        return torch.cat([torch.softmax(net(b), 1)[:, 1] for b in X.split(256)]).cpu().numpy()


def iou(p, y):
    return float((p & y).sum() / max((p | y).sum(), 1))


def train(net, X, Y, tr, va, epochs, lr, seed, quant=False, max_steps=None):
    torch.manual_seed(seed); rng = np.random.RandomState(seed); dev = X.device
    net.set_quant_enabled(quant); opt = torch.optim.Adam(net.parameters(), lr=lr); n = len(tr) // 32
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * n); best = (-1, None, 0); step = 0
    for ep in range(epochs):
        net.train(); perm = tr[torch.randperm(len(tr))]
        for k in range(n):
            b = perm[k * 32:(k + 1) * 32].to(dev); x, y = X[b], Y[b]
            dims = [d for d in (-1, -2) if rng.rand() < .5]
            if dims:
                x, y = x.flip(dims), y.flip(dims)
            if quant and step == int(.7 * epochs * n):
                net.freeze_observers()
            loss = F.cross_entropy(net(x), y); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
            if max_steps and step >= max_steps:
                return None
        if ep % 5 == 4:
            v = iou(scores(net, X[va.to(dev)]) > .5, Y[va.to(dev)].cpu().numpy() > 0)
            if v > best[0]:
                best = (v, {k: t.detach().clone() for k, t in net.state_dict().items()}, ep + 1)
    net.load_state_dict(best[1])
    return best[0], best[2]


def metrics(s, y, thr, weak):
    p = s > thr; hit = n = hw = nw = 0
    for q, g, w in zip(p, y, weak):
        lab, k = cc(g)
        for j in range(1, k + 1):
            h = bool(q[lab == j].any()); n += 1; hit += h; nw += w; hw += h and w
    return dict(pd=hit / max(n, 1), pd_weak=hw / nw if nw else None, n_weak=int(nw), far=float((p & ~y).sum() / (~y).sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fold', type=int); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--bench', action='store_true'); ap.add_argument('--report', action='store_true'); a = ap.parse_args()
    if a.report:
        return report()
    torch.set_num_threads(a.threads); os.makedirs(OUT, exist_ok=True)
    Xn, Yn, rec, scr, names = load(); weak = scr <= np.nanquantile(scr, 1 / 3)
    X, Y = torch.tensor(Xn, device=a.device), torch.tensor(Yn.astype(np.int64), device=a.device)
    v = (a.fold + 1) % 9
    while v in (AIRPORT, a.fold):
        v = (v + 1) % 9
    idx = lambda m: torch.tensor(np.nonzero(m)[0])
    tr, va, te = idx((rec != a.fold) & (rec != v)), idx(rec == v), idx(rec == a.fold)
    if a.bench:
        for q in (False, True):
            net = build('relu', False, a.device); train(net, X, Y, tr, va, 1, 1e-4, 0, q, 5); t = time.time()
            k = 0
            while time.time() - t < 12:
                train(net, X, Y, tr, va, 1, 1e-4, 0, q, 40); k += 40
            print(a.device, a.threads, 'quant' if q else 'fp32', '%.1f ms/step' % ((time.time() - t) / k * 1e3), flush=True)
        return
    parents = {}
    for name, (act, pat) in VARIANTS.items():
        f = f'{OUT}/{name}_f{a.fold}_s{a.seed}'
        if os.path.exists(f + '.json'):
            continue
        t0 = time.time(); base = f'{OUT}/fp32_{act}_f{a.fold}_s{a.seed}.pt'
        if act not in parents:
            if not os.path.exists(base):
                torch.manual_seed(a.seed); net = build('relu' if act == 'relu' else 'leaky', False, a.device)
                r = train(net, X, Y, tr, va, 200 // SMOKE, 2e-3, a.seed); torch.save(dict(sd=net.state_dict(), val=r), base)
            parents[act] = torch.load(base, map_location=a.device)
        net = build(name, True, a.device); miss = net.load_state_dict(parents[act]['sd'], strict=False)
        assert not miss.unexpected_keys and all(k.endswith('nm_mask') for k in miss.missing_keys)
        if pat:
            compute_nm_masks(net)
        ft = train(net, X, Y, tr, va, 100 // SMOKE, 5e-4, a.seed); qat = train(net, X, Y, tr, va, 100 // SMOKE, 1e-4, a.seed, quant=True)
        sv, st = scores(net, X[va.to(a.device)]), scores(net, X[te.to(a.device)]); yv, yt = Yn[va], Yn[te]
        thr = float(np.quantile(sv[~yv], 1 - 1e-3))
        json.dump(dict(variant=name, fold=a.fold, seed=a.seed, val_rec=v, recording=names[a.fold], fp32_val=parents[act]['val'], ft_val=ft, qat_val=qat,
                       iou=iou(st > .5, yt), argmax=metrics(st, yt, .5, weak[te]), far1e3=metrics(st, yt, thr, weak[te]), thr=thr, secs=time.time() - t0), open(f + '.json', 'w'))
        torch.save(net.state_dict(), f + '.pt'); print(name, a.fold, a.seed, 'val', qat, 'test iou %.3f' % iou(st > .5, yt), '%.0fs' % (time.time() - t0), flush=True)


def report():
    import glob
    from scipy.stats import wilcoxon
    R = [json.load(open(f)) for f in glob.glob(f'{OUT}/*_f*_s*.json')]; seeds = sorted({r['seed'] for r in R})
    get = {'target IoU': lambda r: r['iou'], 'Pd @ val FAR 1e-3': lambda r: r['far1e3']['pd'], 'weak Pd @ val FAR 1e-3': lambda r: r['far1e3']['pd_weak'],
           'Pd (argmax)': lambda r: r['argmax']['pd'], 'realised FAR x1e3 (val 1e-3 threshold)': lambda r: 1e3 * r['far1e3']['far'], 'FAR x1e3 (argmax)': lambda r: 1e3 * r['argmax']['far']}
    cell = {}
    for r in R:
        for m, g in get.items():
            if g(r) is not None:
                cell.setdefault((m, r['variant'], r['fold']), []).append(g(r))
    n = {len(v) for (m, _, _), v in cell.items() if m == 'target IoU'}; L = [f'{len(R)} runs, seeds {seeds}, seeds per cell {sorted(n)}', '']
    uav = [f for f in range(9) if f != AIRPORT]; M = lambda m, v, f: float(np.mean(cell[(m, v, f)]))
    L += ['## 8 UAV recordings (mean ± sd over recordings; delta = paired by recording, better/worse counts, two-sided Wilcoxon p)', '',
          '| metric | ' + ' | '.join(VARIANTS) + ' | ReLU - leaky | 1:2 - ReLU | 2:4 - ReLU | 1:2 - leaky | 2:4 - leaky |', '|' + '---|' * (len(VARIANTS) + 6)]
    for m in get:
        fs = [f for f in uav if (m, 'leaky', f) in cell]; a = {v: np.array([M(m, v, f) for f in fs]) for v in VARIANTS}
        def d(x, y):
            z = a[x] - a[y]; p = wilcoxon(z).pvalue if np.any(z) else 1.0
            return f'{z.mean():+.3f} ± {z.std(ddof=1):.3f} ({(z > 0).sum()}/{(z < 0).sum()} up/down, p={p:.2f})'
        L.append(f'| {m} (n={len(fs)}) | ' + ' | '.join(f'{a[v].mean():.3f} ± {a[v].std(ddof=1):.3f}' for v in VARIANTS) + ' | ' +
                 ' | '.join(d(*k) for k in (('relu', 'leaky'), ('relu_nm12', 'relu'), ('relu_nm24', 'relu'), ('relu_nm12', 'leaky'), ('relu_nm24', 'leaky'))) + ' |')
    L += ['', '## Per recording, target IoU (mean over seeds [seed sd])', '', '| recording | ' + ' | '.join(VARIANTS) + ' |', '|' + '---|' * (len(VARIANTS) + 1)]
    name = {r['fold']: r['recording'] for r in R}
    for f in range(9):
        L.append(f"| {f} {name[f].split('秒_')[-1]}{' (airport, unseen target types)' if f == AIRPORT else ''} | " + ' | '.join(f"{M('target IoU', v, f):.3f} [{np.std(cell[('target IoU', v, f)], ddof=1) if len(cell[('target IoU', v, f)]) > 1 else 0:.3f}]" for v in VARIANTS) + ' |')
    print('\n'.join(L)); open(f'{ROOT}/summaries/loro_sparsity_table.md', 'w').write('\n'.join(L) + '\n'); json.dump(R, open(f'{ROOT}/summaries/loro_sparsity_runs.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
