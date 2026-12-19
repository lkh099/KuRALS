| package | test mIoU (int8 replay) | UAV IoU | weight zeros | weight bytes dense / N:M-packed | act-input zeros (elem / 8-ch groups) | MACs dense | N:M skip | act skip | both |
|---|---|---|---|---|---|---|---|---|---|
| model_release_d8_leaky_2w1_s46 | 0.5628 | 0.695 | 0.0% | 29161 / 29161 | 16.7% / 0.2% | 4.82 M | 4.82 M (1.00x) | 3.90 M (0.81x) | 3.90 M (0.81x) |
| model_release_d8_leaky_sym127_s46 | 0.5681 | 0.699 | 0.7% | 29161 / 29161 | 16.5% / 0.2% | 4.82 M | 4.79 M (0.99x) | 3.91 M (0.81x) | 3.88 M (0.80x) |
| model_release_d8_relu_sym127_dense_s46 | 0.6469 | 0.653 | 0.8% | 29161 / 29161 | 49.6% / 1.2% | 4.82 M | 4.79 M (0.99x) | 2.23 M (0.46x) | 2.21 M (0.46x) |
| model_release_d8_relu_sym127_nm12_s46 | 0.6489 | 0.677 | 42.4% | 29161 / 18367 | 49.2% / 1.3% | 4.82 M | 2.83 M (0.59x) | 2.24 M (0.46x) | 1.37 M (0.28x) |
| model_release_d8_relu_sym127_nm24_s46 | 0.6236 | 0.679 | 42.5% | 29161 / 19909 | 49.0% / 1.2% | 4.82 M | 2.82 M (0.59x) | 2.27 M (0.47x) | 1.39 M (0.29x) |
| model_release_d8_relu_sym127_nm14_s46 | 0.6220 | 0.665 | 63.5% | 29161 / 12199 | 49.0% / 1.0% | 4.82 M | 1.83 M (0.38x) | 2.23 M (0.46x) | 0.95 M (0.20x) |
| model_release_d8_leaky_2w1_s47 | 0.6396 | 0.729 | 0.0% | 29161 / 29161 | 18.3% / 0.0% | 4.82 M | 4.82 M (1.00x) | 3.84 M (0.80x) | 3.84 M (0.80x) |
| model_release_d8_leaky_sym127_s47 | 0.5975 | 0.744 | 0.9% | 29161 / 29161 | 18.2% / 0.0% | 4.82 M | 4.78 M (0.99x) | 3.84 M (0.80x) | 3.81 M (0.79x) |
| model_release_d8_relu_sym127_dense_s47 | 0.5059 | 0.690 | 0.6% | 29161 / 29161 | 48.4% / 1.4% | 4.82 M | 4.79 M (0.99x) | 2.31 M (0.48x) | 2.30 M (0.48x) |
| model_release_d8_relu_sym127_nm12_s47 | 0.5360 | 0.648 | 42.5% | 29161 / 18367 | 48.9% / 1.1% | 4.82 M | 2.82 M (0.59x) | 2.28 M (0.47x) | 1.38 M (0.29x) |
| model_release_d8_relu_sym127_nm24_s47 | 0.5580 | 0.674 | 42.5% | 29161 / 19909 | 48.7% / 1.2% | 4.82 M | 2.82 M (0.58x) | 2.27 M (0.47x) | 1.38 M (0.29x) |
| model_release_d8_relu_sym127_nm14_s47 | 0.5268 | 0.635 | 63.6% | 29161 / 12199 | 50.5% / 1.7% | 4.82 M | 1.83 M (0.38x) | 2.22 M (0.46x) | 0.92 M (0.19x) |
| model_release_d8_w1.0_s1_traincal | 0.6498 | 0.700 | 0.0% | 29161 / 29161 | 18.5% / 0.0% | 4.82 M | 4.82 M (1.00x) | 3.83 M (0.79x) | 3.83 M (0.79x) |
| model_release_d8_leaky_sym127_s48 | 0.6836 | 0.720 | 0.8% | 29161 / 29161 | 18.5% / 0.0% | 4.82 M | 4.79 M (0.99x) | 3.85 M (0.80x) | 3.82 M (0.79x) |
| model_release_d8_relu_sym127_dense_s48 | 0.5845 | 0.662 | 0.8% | 29161 / 29161 | 50.4% / 2.4% | 4.82 M | 4.79 M (0.99x) | 2.19 M (0.45x) | 2.17 M (0.45x) |
| model_release_d8_relu_sym127_nm12_s48 | 0.6185 | 0.661 | 42.4% | 29161 / 18367 | 50.0% / 2.1% | 4.82 M | 2.83 M (0.59x) | 2.19 M (0.45x) | 1.34 M (0.28x) |
| model_release_d8_relu_sym127_nm24_s48 | 0.5642 | 0.694 | 42.4% | 29161 / 19909 | 50.6% / 2.3% | 4.82 M | 2.83 M (0.59x) | 2.17 M (0.45x) | 1.34 M (0.28x) |
| model_release_d8_relu_sym127_nm14_s48 | 0.5388 | 0.700 | 63.6% | 29161 / 12199 | 49.5% / 2.4% | 4.82 M | 1.83 M (0.38x) | 2.20 M (0.46x) | 0.93 M (0.19x) |

MAC counts exclude zero-padding taps (exact, from the int8 operands); "act skip"/"both" are element-level upper bounds -- a real datapath skips at its own granularity.
