# ReLU + sym127 true-zero weights + N:M structured sparsity (KuRALSNetNPUSeg 1.0x, R64-D8)

Branch `relu-sym127-nm-sparsity`, seeds 46/47/48, legacy within-recording split (test frames sit next
to training frames of the same recording, so this is not a held-out-recording result).

## Read first: test frames leak into the saved activation scales
`EMAObserver` keeps updating in eval mode until `quant_freeze_iters` (iteration 24000, about epoch 70),
and `learners/model.py` saves the checkpoint after its validation and then its test pass. Every QAT
checkpoint whose best epoch is earlier (16 of these 18, **including the deployed
`model_release_d8_w1.0_s1`, epoch 29**) therefore has activation scales calibrated on test frames.
Weights are never trained on test data. It is also why trainer-reported mIoU differs from the replay.

The table below re-calibrates each checkpoint on shuffled **training** frames, freezes, and
re-evaluates (`exp03/eval_recalibrated.py`). The int8 packages in this branch are exported **as
saved**, so their own `metrics.json` carries the leak. The trainer itself is not changed here.
Epoch selection still used the trainer's (observer-contaminated) validation score.

## Results, leak-free calibration (mean ± sd over 3 seeds, deltas paired by seed 46/47/48)
| variant | val mIoU | test mIoU | UAV IoU (test) | test mIoU vs leaky 2w+1 | test mIoU vs ReLU dense |
|---|---|---|---|---|---|
| leaky, 2w+1 (deployed recipe) | 0.570 ± 0.016 | 0.611 ± 0.058 | 0.709 ± 0.021 | - | |
| leaky, sym127 | 0.576 ± 0.018 | 0.616 ± 0.063 | 0.716 ± 0.018 | +0.005 (+0.023 / -0.045 / +0.037) | |
| ReLU, sym127, dense | 0.569 ± 0.017 | 0.579 ± 0.073 | 0.672 ± 0.023 | -0.032 (+0.105 / -0.136 / -0.064) | - |
| ReLU 1:2 | 0.575 ± 0.029 | 0.598 ± 0.052 | 0.665 ± 0.012 | -0.013 (+0.093 / -0.100 / -0.030) | +0.019 (-0.012 / +0.036 / +0.034) |
| ReLU 2:4 | 0.580 ± 0.006 | 0.582 ± 0.036 | 0.678 ± 0.006 | -0.029 (+0.079 / -0.080 / -0.087) | +0.003 (-0.025 / +0.056 / -0.023) |
| ReLU 1:4 | 0.566 ± 0.008 | 0.562 ± 0.051 | 0.664 ± 0.030 | -0.049 (+0.077 / -0.112 / -0.111) | -0.017 (-0.028 / +0.024 / -0.047) |

The deployed seed-48 model scores 0.649 this way, versus 0.683 as saved.

## Sparsity (int8 replay of the exported packages, 3-seed mean)
| variant | zero weights | weight bytes, N:M packed | zero activations: element / 8-ch group | MACs: skip zero W | skip zero A | both |
|---|---|---|---|---|---|---|
| leaky, sym127 | 0.8 % | 29,161 | 16.5 % / 0.1 % | 0.99x | 0.81x | 0.81x |
| ReLU dense | 0.7 % | 29,161 | 49.4 % / 1.6 % | 0.99x | 0.47x | 0.46x |
| ReLU 1:2 | 42 % | 18,367 | 49.1 % / 1.4 % | 0.59x | 0.47x | 0.28x |
| ReLU 2:4 | 42 % | 19,909 | 49.2 % / 1.5 % | 0.59x | 0.47x | 0.29x |
| ReLU 1:4 | 64 % | 12,199 | 49.4 % / 1.6 % | 0.38x | 0.46x | 0.19x |

## Reading (n = 3, so these are directions, not significance claims)
1. **sym127 vs 2w+1: no measurable cost** (val +0.006, test +0.005, UAV +0.007).
2. **ReLU vs leaky: UAV IoU on test is lower in all 3 seeds** (-0.044 / -0.035 / -0.052 vs leaky
   sym127), and every N:M variant is below leaky in every seed. On the validation split the UAV
   difference has mixed signs, and 4-class mIoU does not resolve it.
3. **N:M on top of ReLU: no resolved loss** for 1:2 and 2:4; 1:4 has the lowest mean (-0.017 test).
   2:4 varies least between seeds. 1:2 and 2:4 have the same MACs; 1:2 needs less index metadata.
4. ReLU zeros are scattered: about half of the elements, under 2 % of aligned 8-channel groups.
   The activation-skip savings need per-element gating.

## Caveats
- 4-class mIoU is dominated by class 3, which has **12 labelled pixels in test** and 18 in val.
- Skip counts are element-level upper bounds, before PE granularity, indexing and load balance.
- Fine-tune lr (5e-4) and QAT lr (1e-4, from the leaky recipe) were not searched.
- The taped-out RTL decodes weights as 2w+1; sym127 packages need a datapath change.

## Method
sym127: per-output-channel symmetric int8, w_eff = w, [-127, 127]. ReLU on every hidden conv; head_out
and the residual pw before the add stay linear. N:M: groups of M consecutive input channels on the 11
pointwise convs from stageA.pw to head_out; stem and depthwise dense. Dense ReLU FP32 from scratch (200 ep)
-> one-shot magnitude prune + FP32 fine-tune (100 ep) -> QAT (100 ep). Driver: `exp03/sparsity_relu_sym127.py`.
Data: `sparsity_relu_sym127_{recal,eval,runs}.json`.
