| package | test mIoU (int8 replay) | UAV IoU | weight zeros | weight bytes dense / N:M-packed | act-input zeros (elem / 8-ch groups) | MACs dense | N:M skip | act skip | both |
|---|---|---|---|---|---|---|---|---|---|
| model_release_d8_leaky_2w1_s46 | 0.5458 | 0.698 | 0.0% | 29161 / 29161 | 14.0% / 0.2% | 4.82 M | 4.82 M (1.00x) | 4.05 M (0.84x) | 4.05 M (0.84x) |
| model_release_d8_leaky_sym127_s46 | 0.5840 | 0.705 | 0.7% | 29161 / 29161 | 14.5% / 0.2% | 4.82 M | 4.79 M (0.99x) | 4.03 M (0.84x) | 4.00 M (0.83x) |
| model_release_d8_relu_sym127_dense_s46 | 0.6442 | 0.655 | 0.8% | 29161 / 29161 | 49.9% / 1.3% | 4.82 M | 4.79 M (0.99x) | 2.23 M (0.46x) | 2.22 M (0.46x) |
| model_release_d8_relu_sym127_nm12_s46 | 0.6289 | 0.700 | 42.4% | 29161 / 18367 | 49.2% / 1.3% | 4.82 M | 2.83 M (0.59x) | 2.23 M (0.46x) | 1.37 M (0.28x) |
| model_release_d8_relu_sym127_nm24_s46 | 0.6318 | 0.679 | 42.5% | 29161 / 19909 | 49.3% / 1.2% | 4.82 M | 2.82 M (0.59x) | 2.26 M (0.47x) | 1.38 M (0.29x) |
| model_release_d8_relu_sym127_nm14_s46 | 0.6204 | 0.670 | 63.5% | 29161 / 12199 | 49.1% / 1.0% | 4.82 M | 1.83 M (0.38x) | 2.23 M (0.46x) | 0.94 M (0.20x) |
| model_release_d8_leaky_2w1_s47 | 0.6219 | 0.664 | 0.0% | 29161 / 29161 | 16.8% / 0.0% | 4.82 M | 4.82 M (1.00x) | 3.88 M (0.80x) | 3.88 M (0.80x) |
| model_release_d8_leaky_sym127_s47 | 0.6072 | 0.710 | 0.9% | 29161 / 29161 | 16.4% / 0.0% | 4.82 M | 4.78 M (0.99x) | 3.89 M (0.81x) | 3.86 M (0.80x) |
| model_release_d8_relu_sym127_dense_s47 | 0.4988 | 0.701 | 0.6% | 29161 / 29161 | 48.0% / 1.2% | 4.82 M | 4.79 M (0.99x) | 2.34 M (0.49x) | 2.33 M (0.48x) |
| model_release_d8_relu_sym127_nm12_s47 | 0.5001 | 0.667 | 42.5% | 29161 / 18367 | 48.4% / 1.0% | 4.82 M | 2.82 M (0.59x) | 2.31 M (0.48x) | 1.40 M (0.29x) |
| model_release_d8_relu_sym127_nm24_s47 | 0.5641 | 0.694 | 42.5% | 29161 / 19909 | 48.1% / 1.1% | 4.82 M | 2.82 M (0.58x) | 2.29 M (0.48x) | 1.39 M (0.29x) |
| model_release_d8_relu_sym127_nm14_s47 | 0.5300 | 0.630 | 63.6% | 29161 / 12199 | 49.6% / 1.4% | 4.82 M | 1.83 M (0.38x) | 2.25 M (0.47x) | 0.93 M (0.19x) |
| model_release_d8_w1.0_s1 | 0.6831 | 0.700 | 0.0% | 29161 / 29161 | 18.6% / 0.0% | 4.82 M | 4.82 M (1.00x) | 3.79 M (0.79x) | 3.79 M (0.79x) |
| model_release_d8_leaky_sym127_s48 | 0.7041 | 0.714 | 0.8% | 29161 / 29161 | 18.5% / 0.0% | 4.82 M | 4.79 M (0.99x) | 3.82 M (0.79x) | 3.79 M (0.79x) |
| model_release_d8_relu_sym127_dense_s48 | 0.5819 | 0.662 | 0.8% | 29161 / 29161 | 50.3% / 2.3% | 4.82 M | 4.79 M (0.99x) | 2.19 M (0.45x) | 2.18 M (0.45x) |
| model_release_d8_relu_sym127_nm12_s48 | 0.6494 | 0.689 | 42.4% | 29161 / 18367 | 49.8% / 2.1% | 4.82 M | 2.83 M (0.59x) | 2.20 M (0.46x) | 1.35 M (0.28x) |
| model_release_d8_relu_sym127_nm24_s48 | 0.5641 | 0.686 | 42.4% | 29161 / 19909 | 50.2% / 2.3% | 4.82 M | 2.83 M (0.59x) | 2.19 M (0.45x) | 1.35 M (0.28x) |
| model_release_d8_relu_sym127_nm14_s48 | 0.5371 | 0.702 | 63.6% | 29161 / 12199 | 49.3% / 2.3% | 4.82 M | 1.83 M (0.38x) | 2.20 M (0.46x) | 0.93 M (0.19x) |

MAC counts exclude zero-padding taps (exact, from the int8 operands); "act skip"/"both" are element-level upper bounds -- a real datapath skips at its own granularity.
