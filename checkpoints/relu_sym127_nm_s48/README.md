# ReLU + sym127 + N:M structured sparsity checkpoints (KuRALSNetNPUSeg 1.0x, R64-D8, seed 48)

Branch `relu-sym127-nm-sparsity`. Produced by `exp03/sparsity_relu_sym127.py`; each directory has the
training `config.json`, the best-validation checkpoint `results/val_doppler_model.pt` and its
`val_doppler_results.json`. Weight-encoding / activation / sparsity are config keys
(`act`, `weight_mode`, `nm_sparsity`); N:M masks are buffers inside the `.pt`, so
`kurals/utils/checkpoint_io.load_segmentation_model(cfg, path, device)` restores the pattern.

| dir | stage | parent | act | weights | N:M |
|---|---|---|---|---|---|
| SA_relu_fp32_s48 | FP32 from scratch, lr 2e-3, 200 ep | — | relu | (fp32) | dense |
| SB_relu_nm{12,24,14}_fp32_s48 | one-shot magnitude prune of SA + FP32 fine-tune, lr 5e-4, 100 ep | SA | relu | (fp32) | 1:2 / 2:4 / 1:4 |
| SC_relu_dense_qat_s48 | QAT lr 1e-4, 100 ep, observers frozen @24k it | SA | relu | sym127 | dense |
| SC_relu_nm{12,24,14}_qat_s48 | QAT as above, masks kept | SB_* | relu | sym127 | 1:2 / 2:4 / 1:4 |
| SK_leaky_sym127_qat_s48 | control: QAT with sym127 from the deployed release's leaky FP32 parent (BC_..._s48) | BC s48 | leaky | sym127 | dense |

int8 packages (golden replay bit-exact): `exp03/model_release_d8_{leaky_sym127,relu_sym127_dense,relu_sym127_nm12,relu_sym127_nm24,relu_sym127_nm14}_s48`.
Results and caveats: `exp03/summaries/sparsity_relu_sym127.md`.

N:M grouping: M consecutive **input channels** of one output channel at one kernel tap, on every
dense (non-depthwise) conv with Cin % M == 0 = the 11 pointwise convs from stageA.pw to head_out
(~80 % of MACs). stem (Cin = 1) and all depthwise convs stay dense.
**The taped-out RTL decodes weights as 2w+1; these sym127 packages need a datapath that multiplies
by the stored byte (and skips zeros).** `manifest_to_cfg_input.py` refuses them without `--allow-sym127`.

**Calibration:** these `.pt` files are as the trainer wrote them; unless the best epoch is after the observer freeze
(about epoch 70) their activation scales were last updated on validation/test frames. The int8 packages are re-calibrated
on Train frames. Averaged over all Exp03 QAT runs this did not bias test mIoU (`exp03/summaries/qat_calibration_recheck.md`).
