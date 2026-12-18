# ReLU + sym127 true-zero weights + N:M structured sparsity — KuRALSNetNPUSeg 1.0x, R64-D8

2026-12-18 · branch `relu-sym127-nm-sparsity` · **one seed (48)** · legacy within-recording split
(same as `model_release_d8_w1.0_s1`, so numbers are comparable to its 0.6831; note this split
places test frames next to training frames of the same recording).

## Changes
- **Weight quantization `sym127`**: per-output-channel symmetric int8 in [-127, 127], w_eff = w,
  true zero (vs the taped-out `odd2w1`: stored w → 2w+1, never zero). Golden `int8_inference.py`
  reads `weight_encoding` per layer; legacy packages replay unchanged (bit-exact).
- **ReLU** for every hidden conv (head_out and the residual pw before the add stay linear — NPU
  eltwise rule), retrained end to end from scratch.
- **N:M (1:2, 2:4, 1:4)**: groups of M consecutive input channels per output channel per tap on
  the 11 pointwise convs (stageA.pw … head_out, 80 % of MACs); stem and depthwise dense. One-shot
  magnitude prune of the dense ReLU FP32 model → FP32 fine-tune with fixed mask → QAT (sym127).

## Results (int8 golden replay, legacy test split, 264 frames; MACs exclude padding taps)

| package | val mIoU (QAT) | **test mIoU int8** | UAV IoU | weight zeros | weight bytes (N:M packed) | act-input zeros elem / 8-ch grp | MACs: dense → skip zero-W → skip zero-A → both |
|---|---|---|---|---|---|---|---|
| deployed `model_release_d8_w1.0_s1` (leaky, 2w+1) | 0.614 | 0.683 | 0.700 | 0 % | 29,161 | 18.6 % / 0.0 % | 4.82 M → 1.00× → 0.79× → 0.79× |
| leaky + sym127 (control) | 0.606 | **0.704** | 0.714 | 0.8 % | 29,161 | 18.5 % / 0.0 % | → 0.99× → 0.79× → 0.79× |
| ReLU + sym127 dense | 0.573 | 0.582 | 0.662 | 0.8 % | 29,161 | 50.3 % / 2.3 % | → 0.99× → 0.45× → 0.45× |
| ReLU 1:2 | 0.552 | 0.649 | 0.689 | 42.4 % | 18,367 | 49.8 % / 2.1 % | → 0.59× → 0.46× → **0.28×** |
| ReLU 2:4 | 0.586 | 0.564 | 0.686 | 42.4 % | 19,909 | 50.2 % / 2.3 % | → 0.59× → 0.45× → **0.28×** |
| ReLU 1:4 | 0.557 | 0.537 | 0.702 | 63.6 % | 12,199 | 49.3 % / 2.3 % | → 0.38× → 0.46× → **0.19×** |

FP32 stages: dense ReLU val 0.573 (leaky FP32 parent 0.584); after pruning + FP32 fine-tune
1:2 0.537, 2:4 0.555, 1:4 0.558.

## Reading
1. **sym127 costs nothing** (leaky control 0.704 vs 0.683 int8 test, val 0.606 vs 0.614): the
   true-zero encoding is free accuracy-wise and removes the unlearnable +Σx term of 2w+1.
2. **ReLU costs ≈ 0.03 val mIoU** (0.573 vs 0.606 at QAT) for this seed, and doubles exact-zero
   activations (18.6 % → 50 %). Test mIoU falls more (0.70 → 0.58) but that gap is mostly class 3
   (vehicles: 91 frames, a handful of test pixels; IoU swings 0.07–0.67 between runs). UAV IoU
   0.66–0.73 across every variant.
3. **N:M adds no clear further loss on top of ReLU**: val 0.55–0.59 vs dense ReLU 0.573; UAV IoU
   equal or higher. 1:4 keeps UAV IoU 0.702 with 36 % of the weight MACs.
4. **Activation zeros are element-scattered**: 50 % exact zeros but only ~2 % all-zero aligned
   8-channel groups — group-level skipping gets almost nothing; the 0.45× activation-skip and
   0.19–0.28× combined figures need per-element zero gating (or zero-value compression) in the PE.

## Caveats
- One seed. Earlier R64-D8 work measured seed-to-seed test-mIoU sd ≈ 0.07–0.08 (driven by
  class 3), so differences of a few hundredths are **not** resolved. Seeds 46/47 needed.
- Best epochs are early for most ReLU/sparse runs (QAT ep 2–13, FP32 fine-tune ep 2–6): val
  peaks soon after pruning/quantizing and drifts down; QAT lr 1e-4 (inherited from the leaky
  recipe) and the 5e-4 fine-tune lr were not re-searched.
- "skip" MAC counts are element-level upper bounds from the actual int8 operands; real savings
  depend on the PE's skip granularity, index/metadata cost and load balance.
- Packed N:M bytes = N int8 values + N·⌈log2 M⌉ index bits per group; dense layers stored as-is.
- The taped-out RTL decodes 2w+1; these packages need an RTL change (multiply by the stored byte).
