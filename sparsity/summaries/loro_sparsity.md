# Held-out-recording test: leaky vs ReLU vs ReLU + N:M (sym127 int8, 1.0x, R64-D8)

Script `sparsity/loro_sparsity.py` (protocol in its docstring, fixed before results were read). Full table:
`loro_sparsity_table.md`; every run: `loro_sparsity_runs.json`. 9 recordings x 3 seeds x 4 variants = 108 runs.
Task is target vs background, so scores are not comparable with the 4-class mIoU of `sparsity_relu_sym127.md`.

## Result, 8 UAV recordings

| | leaky | ReLU | ReLU 1:2 | ReLU 2:4 |
|---|---|---|---|---|
| target IoU | 0.677 | 0.675 | 0.667 | 0.671 |
| Pd, threshold set on val for FAR 1e-3 | 0.896 | 0.897 | 0.895 | 0.895 |
| weak-target Pd, same threshold | 0.815 | 0.820 | 0.812 | 0.812 |

Paired target-IoU difference, mean [95 % t-interval over the 8 recordings]:

| | all runs (headline) | without recording 1 (post hoc) |
|---|---|---|
| ReLU - leaky | -0.002 [-0.014, +0.010] | -0.000 [-0.014, +0.013] |
| 1:2 - ReLU | -0.008 [-0.043, +0.027] | +0.006 [-0.009, +0.020] |
| 2:4 - ReLU | -0.004 [-0.038, +0.030] | +0.010 [-0.006, +0.025] |

- No IoU or Pd difference was detected. For ReLU the interval excludes an average IoU loss above about 0.014.
  For N:M, all runs included, a loss of up to about 0.04 is not excluded.
- Calibrated Pd intervals are within about +/-0.02 for every comparison.
- The realised false-alarm rate at the calibrated threshold averages 0.86-0.97e-3.

## One N:M training failure

Recording 1, seed 1: 1:2 and 2:4 fell to test IoU 0.398 / 0.406 (dense ReLU 0.696). Both share one FP32 parent,
whose best validation epoch was 10 of 200, so this is one event, not two. It was visible on validation: IoU went
0.540 -> 0.433 and 0.573 -> 0.446 from the pruned FP32 stage to QAT. It stays in the headline. A validation check
after QAT, with a rerun on failure, would have caught it; that check was not part of the protocol.

## Airport recording (people/vehicles, types absent from training)

| | leaky | ReLU | 1:2 | 2:4 |
|---|---|---|---|---|
| target IoU (argmax) | 0.200 | 0.141 | 0.134 | 0.122 |
| Pd, val-calibrated threshold | 0.390 | 0.535 | 0.562 | 0.612 |

All variants do poorly here. The ordering flips with the threshold, so this one recording does not rank them.

## Limits

- 8 UAV recordings from one radar; 3 seeds do not add recordings. Not a formal equivalence test.
- 1:4 and the legacy 2w+1 weights were not run here. UAV vs person/vehicle classification is not tested.
- Scores come from the simulated-integer forward. Its argmax matched the golden model in a pre-run check
  (briefly trained models, 40 frames, all four variants); these 108 final models were not replayed.
- Jobs ran partly on GPU, partly on CPU; all variants of a recording/seed ran on the same device.
