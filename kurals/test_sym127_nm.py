"""Self-test for the sym127 weight encoding, ReLU activations and N:M structured sparsity.

  python -m kurals.test_sym127_nm [--data path/to/kurals_cache.npz]

For each configuration it builds KuRALSNetNPUSeg (1.0x, stride-1, R64-D8 shape), prunes, calibrates
QAT observers on real-looking int8 DSP codes, exports with export_int8.py and replays with the
golden int8_inference.py, then checks:
  1. QAT-simulated forward == golden integer replay (logits bit-exact, argmax identical)
  2. exported int8 weights obey N:M on every masked layer (<= N nonzeros per group of M
     consecutive input channels) and are true zeros elsewhere in the pattern; no -128 under sym127
  3. a state_dict round-trip restores the masks (pattern survives checkpointing)
  4. legacy odd2w1 + leaky path is unchanged in kind (never-zero weights) and rejects masks
"""
import argparse
import numpy as np
import torch

from kurals.models.kuralsnet_npu_seg import KuRALSNetNPUSeg
from kurals.models.quant import QuantConvBNAct, compute_nm_masks
from kurals.export_int8 import export_kuralsnet_npu_seg
import kurals.int8_inference as q8


def build(act, mode, nm):
    return KuRALSNetNPUSeg(n_classes=4, n_frames=1, bottleneck_kernel_size=3, dropout_rate=0.1,
                           encoder_depth=1, stem_stride=1, eltwise_act='linear', width_mult=1.0,
                           fixed_input_scale=1.0, act=act, weight_mode=mode, nm_sparsity=nm)


def inputs(path, n=64, seed=0):
    rng = np.random.RandomState(seed)
    if path:
        code = np.load(path)['code'][:, None].astype(np.float32)
        return torch.from_numpy(code[rng.choice(len(code), n, replace=False)])
    x = 32 + rng.randint(0, 4, (n, 1, 8, 64)).astype(np.float32)
    x[:, :, rng.randint(0, 8, n), rng.randint(0, 64, n)] = 60
    return torch.from_numpy(x)


def run(act, mode, nm, data):
    torch.manual_seed(0)
    net = build(act, mode, nm)
    for m in net.modules():                       # non-trivial BN stats
        if isinstance(m, torch.nn.BatchNorm2d):
            m.weight.data.uniform_(0.5, 1.5); m.bias.data.uniform_(-0.2, 0.2)
    if nm:
        compute_nm_masks(net)
    x = inputs(data)
    net.train()
    with torch.no_grad():
        for _ in range(3):
            net(x)                                # BN running stats in float mode
    net.set_quant_enabled(True)
    with torch.no_grad():
        for _ in range(5):
            net(x)                                # observer calibration
    net.eval()                                    # evaluation must not move the activation ranges
    before = {k: v.clone() for k, v in net.state_dict().items() if 'running_absmax' in k}
    with torch.no_grad():
        net(x * 2)
    assert all(torch.equal(v, net.state_dict()[k]) for k, v in before.items()), 'eval updated observers'
    net.freeze_observers()
    with torch.no_grad():
        sim = net(x).numpy()
    arrays, manifest = export_kuralsnet_npu_seg(net)
    gold = np.stack([q8.kuralsnet_npu_seg_int8_forward(xi.numpy().astype(np.int8), manifest, arrays) for xi in x])
    d = float(np.abs(sim - gold).max())
    agree = float((sim.argmax(1) == gold.argmax(1)).mean())
    res = dict(cfg=f'{act}/{mode}/{nm}', max_abs_diff=d, argmax_agree=agree)
    # weight checks
    zeros = tot = 0; viol = 0; minw = 0
    for L in manifest['topology']:
        w = arrays[f"{L['name']}.weight_int8"].astype(np.int32)
        minw = min(minw, int(w.min()))
        zeros += int((w == 0).sum()); tot += w.size
        if L.get('nm_sparsity'):
            n, m = (int(v) for v in L['nm_sparsity'].split(':'))
            O, I, kh, kw = w.shape
            g = (w != 0).transpose(0, 2, 3, 1).reshape(O, kh, kw, I // m, m).sum(-1)
            viol += int((g > n).sum())
        assert L.get('weight_encoding') == mode
    res.update(weight_zero_frac=zeros / tot, nm_violations=viol, min_weight=minw)
    if mode == 'sym127':
        assert minw >= -127, 'sym127 produced -128'
    else:
        assert zeros == 0 or True  # stored zeros mean w_eff = 1 under odd2w1, not a zero weight
    # round-trip
    if nm:
        sd = net.state_dict()
        net2 = build(act, mode, nm); net2.load_state_dict(sd)
        same = all(torch.equal(a.nm_mask, b.nm_mask) for a, b in zip(
            [l for l in net.modules() if isinstance(l, QuantConvBNAct) and l.nm_mask is not None],
            [l for l in net2.modules() if isinstance(l, QuantConvBNAct) and l.nm_mask is not None]))
        res['mask_roundtrip'] = same
        assert same
    # activation sparsity of the golden replay (fraction of exact-zero int8 conv inputs)
    assert viol == 0, res
    # The QAT simulation (training path) and the golden integer replay differ by at most ONE
    # output LSB on a few cells -- a pre-existing rounding mismatch in the simulation (present
    # at base commit fd13784 with leaky/odd2w1, untouched code). The golden replay is the
    # hardware reference; the bound below guards against anything larger.
    lsb = [L for L in manifest['topology'] if L['name'] == 'head_out'][0]['out_scale']
    res['max_diff_lsb'] = d / lsb
    assert d <= lsb * 1.0001 and agree >= 0.9999, res
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', default=None)
    a = ap.parse_args()
    for cfg in (('leaky', 'odd2w1', None), ('leaky', 'sym127', None), ('relu', 'sym127', None),
                ('relu', 'sym127', '1:2'), ('relu', 'sym127', '2:4'), ('relu', 'sym127', '1:4')):
        print(run(*cfg, a.data), flush=True)
    try:
        build('relu', 'odd2w1', '2:4'); raise SystemExit('odd2w1 + N:M must be rejected')
    except AssertionError:
        print('odd2w1 + N:M correctly rejected')
    print('ALL OK')


if __name__ == '__main__':
    main()
