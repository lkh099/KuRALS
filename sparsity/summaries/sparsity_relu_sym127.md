# ReLU + sym127 true-zero weights + N:M structured sparsity (KuRALSNetNPUSeg 1.0x, R64-D8)

Seeds 46/47/48, legacy within-recording split (test frames sit next
to training frames of the same recording, so this is not a held-out-recording result; that is `loro_sparsity.md`).

## Calibration: what was wrong, and that it did not matter
Until this commit `EMAObserver` also updated during the trainer's validation and test passes, and the
checkpoint was written after the test pass, so QAT checkpoints saved before `quant_freeze_iters`
(about epoch 70; 16 of these 18) carry activation scales calibrated on test frames. Weights never
trained on test data. Fixed in `quant.py` (observers move in training mode only); `make_release.py`
now re-calibrates on Train frames, and every package of this study is exported that way.

Re-scoring all 96 QAT runs of Exp03 with train-only scales changes test mIoU by -0.0002 on average
(sd 0.016, `exp03/summaries/qat_calibration_recheck.md`): **the leak added noise, not bias.**

A larger effect showed up on the way: re-ordering the *same* Train frames moves a single checkpoint's
test mIoU by sd 0.004-0.020. Scores below therefore average 8 calibration orders per
checkpoint; each package is one draw (order 0), so its own `metrics.json` differs a little.

## Accuracy (mean ± sd over 3 seeds; deltas paired by seed 46/47/48)
| variant | val mIoU | test mIoU | UAV IoU test | UAV IoU val | test mIoU vs 2w+1 | test mIoU vs ReLU dense | UAV test vs leaky sym127 | UAV val vs leaky sym127 | calibration-order sd (mIoU / UAV) |
|---|---|---|---|---|---|---|---|---|---|
| leaky, 2w+1 (deployed recipe) | 0.570 ± 0.019 | 0.628 ± 0.052 | 0.702 ± 0.007 | 0.745 ± 0.052 | +0.000 (+0.000 / +0.000 / +0.000) | +0.048 (-0.081 / +0.138 / +0.088) | -0.010 (+0.001 / -0.017 / -0.014) | -0.009 (-0.018 / -0.015 / +0.004) | 0.020 / 0.015 |
| leaky, sym127 | 0.576 ± 0.019 | 0.617 ± 0.061 | 0.711 ± 0.015 | 0.754 ± 0.042 | -0.011 (+0.003 / -0.052 / +0.015) | +0.037 (-0.078 / +0.086 / +0.103) | +0.000 (+0.000 / +0.000 / +0.000) | +0.000 (+0.000 / +0.000 / +0.000) | 0.015 / 0.012 |
| ReLU, sym127, dense | 0.573 ± 0.014 | 0.580 ± 0.073 | 0.676 ± 0.013 | 0.755 ± 0.029 | -0.048 (+0.081 / -0.138 / -0.088) | +0.000 (+0.000 / +0.000 / +0.000) | -0.035 (-0.022 / -0.026 / -0.057) | +0.000 (+0.027 / +0.048 / -0.074) | 0.004 / 0.010 |
| ReLU 1:2 | 0.573 ± 0.028 | 0.602 ± 0.052 | 0.674 ± 0.016 | 0.765 ± 0.029 | -0.026 (+0.065 / -0.100 / -0.041) | +0.023 (-0.016 / +0.038 / +0.047) | -0.037 (-0.012 / -0.062 / -0.038) | +0.010 (+0.044 / +0.026 / -0.039) | 0.013 / 0.009 |
| ReLU 2:4 | 0.579 ± 0.005 | 0.584 ± 0.039 | 0.682 ± 0.010 | 0.734 ± 0.043 | -0.044 (+0.059 / -0.084 / -0.106) | +0.005 (-0.022 / +0.054 / -0.018) | -0.029 (-0.014 / -0.043 / -0.030) | -0.020 (+0.030 / -0.016 / -0.074) | 0.007 / 0.010 |
| ReLU 1:4 | 0.569 ± 0.010 | 0.566 ± 0.049 | 0.674 ± 0.029 | 0.738 ± 0.022 | -0.062 (+0.053 / -0.108 / -0.130) | -0.013 (-0.028 / +0.030 / -0.042) | -0.037 (-0.027 / -0.068 / -0.017) | -0.016 (+0.008 / +0.025 / -0.080) | 0.007 / 0.012 |

## Sparsity (int8 replay of the train-calibrated packages, 3-seed mean)
| variant | zero weights | weight bytes, N:M packed | zero activations: element / 8-ch group | MACs: skip zero W | skip zero A | both |
|---|---|---|---|---|---|---|
| leaky, sym127 | 0.8 % | 29,161 | 17.7 % / 0.1 % | 0.99x | 0.80x | 0.80x |
| ReLU dense | 0.7 % | 29,161 | 49.5 % / 1.7 % | 0.99x | 0.47x | 0.46x |
| ReLU 1:2 | 42 % | 18,367 | 49.4 % / 1.5 % | 0.59x | 0.46x | 0.28x |
| ReLU 2:4 | 42 % | 19,909 | 49.4 % / 1.6 % | 0.59x | 0.46x | 0.28x |
| ReLU 1:4 | 64 % | 12,199 | 49.7 % / 1.7 % | 0.38x | 0.46x | 0.19x |

## Reading (n = 3: directions, not significance claims)
1. **sym127 vs 2w+1: no measurable cost** (val +0.006, test -0.011 with mixed signs, UAV +0.010).
2. **ReLU vs leaky: not resolved.** Test UAV IoU is lower in all 3 seeds for every ReLU variant
   (mean -0.03 to -0.04), but the validation split shows no such loss (dense ReLU +0.000, mixed signs).
   4-class mIoU signs disagree between seeds.
3. **N:M on top of ReLU: no resolved loss** for 1:2 and 2:4; 1:4 has the lowest mean (-0.013 test).
   1:2 and 2:4 need the same MACs; 1:2 needs less index metadata, 2:4 varies least between seeds.
4. ReLU zeros are scattered: half of the elements, under 2 % of aligned 8-channel groups, so the
   activation-skip savings need per-element gating.

## Caveats
- 4-class mIoU is dominated by class 3, which has **12 labelled pixels in test** and 18 in val.
- Skip counts are element-level upper bounds, before PE granularity, indexing and load balance.
- Fine-tune lr (5e-4) and QAT lr (1e-4, from the leaky recipe) were not searched.
- The taped-out RTL decodes weights as 2w+1; sym127 packages need a datapath change.

## Method
sym127: per-output-channel symmetric int8, w_eff = w, [-127, 127]. ReLU on every hidden conv; head_out
and the residual pw before the add stay linear. N:M: groups of M consecutive input channels on the 11
pointwise convs from stageA.pw to head_out; stem and depthwise dense. Dense ReLU FP32 from scratch (200 ep)
-> one-shot magnitude prune + FP32 fine-tune (100 ep) -> QAT (100 ep). Driver: `sparsity/sparsity_relu_sym127.py`.
Data: `exp03/summaries/qat_calibration_recheck.json`, `sparsity_relu_sym127_{eval,runs}.json`; table: `sparsity/summarize_sparsity.py`.
