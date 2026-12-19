"""Re-evaluate the 18 ReLU/sym127/N:M QAT checkpoints on the legacy val AND test splits.

as_saved_*: checkpoint as written by the trainer. Its activation observers keep updating in eval
  mode until quant_freeze_iters (~epoch 70), and the trainer saves after its val and then test
  passes, so earlier checkpoints carry activation scales calibrated on TEST frames.
recal_*: same weights, observers re-calibrated on shuffled TRAIN frames only, then frozen
  (leak-free scales; this is the number to quote).
Both use the simulated integer pipeline in float64, whose argmax equals the golden replay.

  python exp03/eval_recalibrated.py
Writes summaries/sparsity_relu_sym127_recal.json
"""
import glob, json, os, sys
import numpy as np
import torch
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [ROOT, os.path.dirname(ROOT)]
from pipeline import ckpt, result, run_dir  # noqa: E402
from eval_sparsity_release import DATA  # noqa: E402
from kurals.utils.checkpoint_io import load_segmentation_model  # noqa: E402
from kurals.models.quant import EMAObserver  # noqa: E402
from kurals.utils.functions import dsp_log_quantize  # noqa: E402

VARIANTS = dict(leaky_2w1='QC_kuralsnet_npu_seg_wm1.0_ss1_R64-D8_qlr0.0001_s{}', leaky_sym127='SK_leaky_sym127_qat_s{}',
                relu_dense='SC_relu_dense_qat_s{}', relu_nm12='SC_relu_nm12_qat_s{}',
                relu_nm24='SC_relu_nm24_qat_s{}', relu_nm14='SC_relu_nm14_qat_s{}')


def split_frames(which):
    """Same index rule as kurals/loaders/dataset.py KuRALS_CW._split."""
    L = json.load(open(f'{DATA}/light_dataset_frame_oriented.json', encoding='gbk')); cr = np.cumsum([.8, .1, .1])
    cut = lambda fr, n: {'train': fr[:int(n * cr[0])], 'val': fr[int(n * cr[0]):int(n * cr[1])], 'test': fr[int(n * cr[1]):n]}[which]
    X, Y = [], []
    for seq, fr in L.items():
        fr = [f if isinstance(f, str) else f[0] for f in fr]
        parts = cut(fr[:200], 200) + cut(fr[200:], len(fr) - 200) if '机场人车' in seq else cut(fr, len(fr))
        for f in parts:
            X.append(np.roll(dsp_log_quantize(torch.tensor(np.load(f'{DATA}/{seq}/range_doppler_numpy/{f}.npy'))).numpy(), -4, 0))
            Y.append(np.roll(np.load(f'{DATA}/{seq}/annotations/dense/{f}/range_doppler.npy').argmax(0), -4, 0))
    return torch.tensor(np.stack(X))[:, None], np.stack(Y)


def ious(P, Y):
    return [float(((P == c) & (Y == c)).sum() / max(((P == c) | (Y == c)).sum(), 1)) for c in range(4)]


def main():
    data = {w: split_frames(w) for w in ('val', 'test')}
    Xtr = split_frames('train')[0]; Xtr = Xtr[torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(0))]
    print({w: len(d[1]) for w, d in data.items()}, 'class-3 px', {w: int((d[1] == 3).sum()) for w, d in data.items()})
    out = {}
    for v, t in VARIANTS.items():
        for s in (46, 47, 48):
            tag = t.format(s); cfg = json.load(open(run_dir(tag) + '/config.json'))
            net, q = load_segmentation_model(cfg, ckpt(tag), torch.device('cuda'), quant_mode='on'); assert q
            rec = dict(trainer_val=result(tag)['val_miou'], trainer_test=result(tag)['test_miou'])
            net.double().eval(); obs = [m for m in net.modules() if isinstance(m, EMAObserver)]
            for name in ('as_saved', 'recal'):
                if name == 'recal':
                    for m in obs: m.frozen = False
                    with torch.no_grad():
                        for b in Xtr.split(6): net(b.to('cuda', torch.float64))
                    net.freeze_observers()
                for w, (X, Y) in data.items():
                    with torch.no_grad():
                        P = torch.cat([net(b.to('cuda', torch.float64)).argmax(1).cpu() for b in X.split(64)]).numpy()
                    i = ious(P, Y); rec[f'{w}_{name}'] = float(np.mean(i)); rec[f'{w}_{name}_cls'] = i
            rec['best_epoch'] = result(tag)['best_epoch']
            out[f'{v}_s{s}'] = rec
            print(f'{v}_s{s}', {k: round(x, 4) for k, x in rec.items() if not k.endswith('cls')}, flush=True)
    json.dump(out, open(f'{ROOT}/summaries/sparsity_relu_sym127_recal.json', 'w'), indent=1)

    print('\n| variant | val mIoU | test mIoU | UAV IoU (test) | d val vs leaky 2w+1 (46/47/48) | d test vs leaky 2w+1 | d test vs ReLU dense |\n|---|---|---|---|---|---|---|')
    g = lambda v, k: np.array([out[f'{v}_s{s}'][k] for s in (46, 47, 48)])
    ms = lambda a: f'{a.mean():.3f} ± {a.std(ddof=1):.3f}'
    dl = lambda a: f"{a.mean():+.3f} ({' / '.join(f'{x:+.3f}' for x in a)})"
    for v in VARIANTS:
        uav = np.array([out[f'{v}_s{s}']['test_recal_cls'][1] for s in (46, 47, 48)])
        print(f"| {v} | {ms(g(v, 'val_recal'))} | {ms(g(v, 'test_recal'))} | {ms(uav)} | {dl(g(v, 'val_recal') - g('leaky_2w1', 'val_recal'))} "
              f"| {dl(g(v, 'test_recal') - g('leaky_2w1', 'test_recal'))} | {dl(g(v, 'test_recal') - g('relu_dense', 'test_recal'))} |")


if __name__ == '__main__':
    main()
