# Structured sparsity for the accelerator: ReLU + true-zero int8 weights + N:M

KuRALSNetNPUSeg 1.0x, R64-D8, 23 layers, 4.95 M MACs. Three changes to the deployed recipe:

| change | config key | what it gives the hardware |
|---|---|---|
| leaky ReLU -> ReLU | `act = relu` | about half of the activation operands are exactly zero |
| weights `2w+1` -> `w` in [-127, 127] | `weight_mode = sym127` | real zero weights |
| N of every M consecutive input channels kept | `nm_sparsity = 1:2 / 2:4 / 1:4` | fixed-rate weight skipping on 11 pointwise convs (~80 % of MACs) |

The stem and the depthwise convs stay dense. **The taped-out RTL decodes weights as `2w+1` and cannot run
these packages**; `kurals/manifest_to_cfg_input.py` refuses them without `--allow-sym127`.

## Results

| variant | MACs after skipping zero weights and activations | weight bytes | UAV IoU, test, 3 seeds | target IoU, 8 held-out UAV recordings |
|---|---|---|---|---|
| leaky, sym127 | 0.80x | 29,161 | 0.711 | 0.677 |
| ReLU, dense | 0.46x | 29,161 | 0.676 | 0.675 |
| **ReLU, 1:2** (recommended) | **0.28x** | 18,367 | 0.674 | 0.667 |
| ReLU, 2:4 | 0.28x | 19,909 | 0.682 | 0.671 |
| ReLU, 1:4 | 0.19x | 12,199 | 0.674 | not run |

The two accuracy columns are different tasks and splits; do not compare across them. No held-out difference was
detected, but an N:M loss of up to about 0.04 IoU is not excluded. MAC figures are element-level upper bounds:
the activation zeros are scattered (< 2 % of 8-channel groups are all zero). 1:2 is preferred over 2:4 because the
accuracy and MACs tie and its index logic is simpler. One N:M run collapsed in QAT: check validation after QAT.

Details and caveats: [`summaries/sparsity_relu_sym127.md`](summaries/sparsity_relu_sym127.md),
[`summaries/loro_sparsity.md`](summaries/loro_sparsity.md).

## Layout

| path | content |
|---|---|
| `packages/` | 17 int8 packages `model_release_d8_{variant}_s{seed}`, with sample inputs and golden per-layer outputs |
| `checkpoints/` | FP32 and QAT `.pt` files, seeds 46 / 47 / 48 |
| `summaries/` | reports and the raw numbers behind them |
| `sparsity_relu_sym127.py` | training driver (uses `exp03/pipeline.py`; runs land in `exp03/runs/`) |
| `eval_sparsity_release.py` | golden-replay accuracy, zero counts and MAC counts per package |
| `summarize_sparsity.py` | 3-seed accuracy table, from `exp03/summaries/qat_calibration_recheck.json` |
| `loro_sparsity.py` | held-out-recording test (output in `sparsity/runs_loro/`, not committed) |

The implementation is in `kurals/`: `models/quant.py` (encoding, masks), `export_int8.py`, and the golden reference
`int8_inference.py`.

## Check

    python -m kurals.test_sym127_nm                                                             # self-test
    python exp03/load_release.py --package sparsity/packages/model_release_d8_relu_sym127_nm12_s48   # golden replay
    python exp03/make_release.py --run SC_relu_nm12_qat_s48 --out sparsity/packages/<name>      # re-export (needs exp03/runs)
