"""Re-score QAT checkpoints with activation scales calibrated on TRAIN frames only.

Before the observer fix in kurals/models/quant.py, EMAObserver also updated during the trainer's
validation and test passes, and checkpoints were written after the test pass, so any checkpoint
saved before quant_freeze_iters carries scales calibrated on test frames. For every finished QAT run:
  trainer   what the trainer recorded (ranges moving while it evaluated)
  as_saved  the checkpoint exactly as written
  recal     same weights, ranges re-estimated on shuffled Train frames, frozen; mean over ORDERS
            shuffles of the same frames, with each draw kept in recal_draws   <- quote this
  fp32      the run's FP32 parent as recorded by the trainer (no observers, unaffected)
float64 simulated-integer forward (argmax equals the golden replay). No retraining.

  seq 0 95 | OMP_NUM_THREADS=1 xargs -P 48 -I{} python exp03/recheck_qat_calibration.py --shard {}/96   # CPU, one run each
  python exp03/recheck_qat_calibration.py --merge 96  # -> summaries/qat_calibration_recheck.json
Draw 0 is the calibration make_release.py exports.
"""
import argparse, glob, json, os, re, sys
import numpy as np
import torch
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [ROOT, os.path.dirname(ROOT)]
from pipeline import ckpt, result, run_dir  # noqa: E402
from kurals.models.quant import recalibrate_observers  # noqa: E402
from kurals.utils.checkpoint_io import load_segmentation_model  # noqa: E402
from kurals.utils.functions import dsp_log_quantize  # noqa: E402

ORDERS = 8


def splits(D):
    """{split: (X, Y)}; same index rule as kurals/loaders/dataset.py KuRALS_CW._split."""
    root = [l.split(':', 1)[1].strip() for l in open(f'{ROOT}/configs/rd_r64_d{D}.yaml') if l.startswith('dataset_root')][0]
    L = json.load(open(f'{root}/light_dataset_frame_oriented.json', encoding='gbk')); cr = np.cumsum([.8, .1, .1])
    cut = lambda fr: (fr[:int(len(fr) * cr[0])], fr[int(len(fr) * cr[0]):int(len(fr) * cr[1])], fr[int(len(fr) * cr[1]):])
    out = {w: ([], []) for w in ('train', 'val', 'test')}
    for seq, fr in L.items():
        fr = [f if isinstance(f, str) else f[0] for f in fr]
        for part in ([fr[:200], fr[200:]] if '机场人车' in seq else [fr]):
            for w, names in zip(out, cut(part)):
                for f in names:
                    out[w][0].append(np.load(f'{root}/{seq}/range_doppler_numpy/{f}.npy'))
                    out[w][1].append(np.load(f'{root}/{seq}/annotations/dense/{f}/range_doppler.npy').argmax(0))
    roll = lambda a: np.roll(a, -(a.shape[-2] // 2), -2)
    return {w: (torch.tensor(roll(dsp_log_quantize(torch.tensor(np.stack(x))).numpy()))[:, None].double(), roll(np.stack(y)))
            for w, (x, y) in out.items()}


def score(net, X, Y):
    with torch.no_grad():
        P = torch.cat([net(b).argmax(1).cpu() for b in X.split(64)]).numpy()
    return [float(((P == c) & (Y == c)).sum() / max(((P == c) | (Y == c)).sum(), 1)) for c in range(4)]


def parent(tag):
    if tag.startswith('S'):
        return None
    stem, s = re.sub(r'^Q([A-Z]*)_', r'B\1_', tag).split('_qlr')[0], tag.rsplit('_s', 1)[1]
    c = [d for d in glob.glob(f'{ROOT}/runs/{stem}_lr*_s{s}') if os.path.exists(d + '/DONE')]
    if len(c) > 1:      # several FP32 recipes finished: the parent is fixed by resolution_final.py (QC_) / resolution_fixed_w1.py (Q_ 1.0x)
        want = f'_lr0.002_e200_s{s}' if tag.startswith('QC_') else f'_lr0.001_s{s}'
        c = [d for d in c if d.endswith(want)]
    return os.path.basename(c[0]) if len(c) == 1 else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--shard', default='0/1'); ap.add_argument('--merge', type=int)
    a = ap.parse_args(); part = lambda i, n: f'{ROOT}/summaries/.recheck_{i}of{n}.json'
    if a.merge:
        out = {}
        for i in range(a.merge):
            out.update(json.load(open(part(i, a.merge)))); os.remove(part(i, a.merge))
        json.dump(dict(sorted(out.items())), open(f'{ROOT}/summaries/qat_calibration_recheck.json', 'w'), indent=1)
        print('merged', len(out)); return
    i, n = (int(v) for v in a.shard.split('/'))
    tags = sorted(os.path.basename(d) for p in ('Q_', 'QC_', 'QW_', 'SK_', 'SC_') for d in glob.glob(f'{ROOT}/runs/{p}*') if os.path.exists(d + '/DONE'))
    tags = tags[i::n]; out = {}
    for D in (8, 16, 32):
        if not any((int(m.group(1)) if (m := re.search(r'R64-D(\d+)', t)) else 8) == D for t in tags):
            continue
        data = splits(D); Xtr = data['train'][0]
        print(f'D{D}', {w: len(y) for w, (_, y) in data.items()}, flush=True)
        for t in tags:
            m = re.search(r'R64-D(\d+)', t)
            if (int(m.group(1)) if m else 8) != D:
                continue
            r = result(t); net, _ = load_segmentation_model(json.load(open(run_dir(t) + '/config.json')), ckpt(t), torch.device('cpu'), quant_mode='on')
            net.double(); f = parent(t); fr = result(f) if f else None
            rec = dict(doppler=D, best_epoch=r['best_epoch'], trainer=dict(val=r['val_miou'], test=r['test_miou']),
                       fp32=dict(tag=f, val=fr['val_miou'], test=fr['test_miou'], test_cls=fr['test_iou_by_class']) if fr else None)
            one = lambda: {k: v for w in ('val', 'test') for c in [score(net, *data[w])] for k, v in ((w, float(np.mean(c))), (w + '_cls', c))}
            rec['as_saved'] = one(); rec['recal_draws'] = []
            for k in range(ORDERS):
                recalibrate_observers(net, Xtr[torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(k))].split(6))
                rec['recal_draws'].append(one())
            rec['recal'] = {k: np.mean([d[k] for d in rec['recal_draws']], axis=0).tolist() for k in rec['as_saved']}
            out[t] = rec
            print(f"{t} ep{rec['best_epoch']} test: trainer {rec['trainer']['test']:.4f} as_saved {rec['as_saved']['test']:.4f} "
                  f"recal {rec['recal']['test']:.4f}" + (f" fp32 {rec['fp32']['test']:.4f}" if fr else ''), flush=True)
    json.dump(out, open(part(i, n), 'w'))


if __name__ == '__main__':
    main()
