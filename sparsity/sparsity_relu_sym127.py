"""ReLU + sym127 (true-zero int8 weights) + N:M structured weight sparsity for KuRALSNetNPUSeg 1.0x.

R64-D8, width 1.0, stem_stride 1, dsp_log input, 4 classes, legacy split, best-val selection --
the same recipe as model_release_d8_w1.0_s1 so numbers are comparable to its 0.6831 int8 replay.

  A  dense ReLU FP32 from scratch           lr 2e-3, 200 ep           tag SA_relu_fp32_s{seed}
  B  N:M (1:2, 2:4, 1:4) one-shot magnitude prune of A, FP32 fine-tune with fixed mask
                                            lr 5e-4, 100 ep           tag SB_relu_nm{N}{M}_fp32_s{seed}
  C  QAT, sym127 weights, masks kept        lr 1e-4, 100 ep, observers frozen at iter 24000
       dense (from A) and each N:M (from B)                           tag SC_relu_{dense|nmNM}_qat_s{seed}
  K  control: leaky + sym127 QAT from the release's own leaky FP32 parent
       (BC_..._s48) -> isolates the weight-encoding change from the ReLU change
                                                                      tag SK_leaky_sym127_qat_s{seed}
N:M groups = M consecutive input channels per output channel per kernel tap, on every dense conv
with Cin % M == 0 (all 1x1 pointwise except stem.pw and the residual pw's... see
kurals/models/quant.py enable_nm_sparsity); depthwise and Cin=1 convs stay dense.

  python sparsity/sparsity_relu_sym127.py [--seeds 48]        # resumable (DONE files)
"""
import argparse, json, os, sys, threading
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'exp03'))
from pipeline import job, run_all, ckpt, result, log  # noqa: E402

NM = ['1:2', '2:4', '1:4']
BASE = dict(act='relu', weight_mode='sym127')
QAT = dict(quant_warmup_iters=0, quant_freeze_iters=24000)
LEAKY_PARENT = 'BC_kuralsnet_npu_seg_wm1.0_ss1_R64-D8_lr0.002_e200_s{seed}'


def nm_tag(nm):
    return 'nm' + nm.replace(':', '')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='48')
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(',')]
    M = 'kuralsnet_npu_seg'

    def control():
        jobs = []
        for s in seeds:
            parent = ckpt(LEAKY_PARENT.format(seed=s))
            if parent and os.path.exists(parent):
                jobs.append(job(M, 8, s, 1e-4, stage='qat', exp='SK', epochs=100, finetune=parent,
                                qat=dict(QAT, act='leaky', weight_mode='sym127'), tag=f'SK_leaky_sym127_qat_s{s}'))
        run_all(jobs)
    t = threading.Thread(target=control); t.start()

    log('A: dense ReLU FP32', seeds)
    run_all([job(M, 8, s, 2e-3, exp='SA', epochs=200, qat=BASE, tag=f'SA_relu_fp32_s{s}') for s in seeds])
    log('B: N:M prune + FP32 fine-tune')
    run_all([job(M, 8, s, 5e-4, exp='SB', epochs=100, finetune=ckpt(f'SA_relu_fp32_s{s}'),
                 qat=dict(BASE, nm_sparsity=nm), tag=f'SB_relu_{nm_tag(nm)}_fp32_s{s}') for s in seeds for nm in NM])
    log('C: QAT sym127')
    jobs = [job(M, 8, s, 1e-4, stage='qat', exp='SC', epochs=100, finetune=ckpt(f'SA_relu_fp32_s{s}'),
                qat=dict(QAT, **BASE), tag=f'SC_relu_dense_qat_s{s}') for s in seeds]
    jobs += [job(M, 8, s, 1e-4, stage='qat', exp='SC', epochs=100, finetune=ckpt(f'SB_relu_{nm_tag(nm)}_fp32_s{s}'),
                 qat=dict(QAT, nm_sparsity=nm, **BASE), tag=f'SC_relu_{nm_tag(nm)}_qat_s{s}') for s in seeds for nm in NM]
    run_all(jobs)
    t.join()
    out = {}
    for s in seeds:
        for tag in ([f'SA_relu_fp32_s{s}', f'SC_relu_dense_qat_s{s}', f'SK_leaky_sym127_qat_s{s}']
                    + [f'SB_relu_{nm_tag(n)}_fp32_s{s}' for n in NM] + [f'SC_relu_{nm_tag(n)}_qat_s{s}' for n in NM]):
            out[tag] = result(tag)
            log(tag, out[tag])
    os.makedirs(os.path.join(ROOT, 'summaries'), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, 'summaries', 'sparsity_relu_sym127_runs.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
