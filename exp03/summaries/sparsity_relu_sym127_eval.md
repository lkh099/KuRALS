| package | test mIoU (int8 replay) | UAV IoU | weight zeros | weight bytes dense / N:M-packed | act-input zeros (elem / 8-ch groups) | MACs dense | N:M skip | act skip | both |
|---|---|---|---|---|---|---|---|---|---|
| model_release_d8_w1.0_s1 | 0.6831 | 0.700 | 0.0% | 29161 / 29161 | 18.6% / 0.0% | 4.82 M | 4.82 M (1.00x) | 3.79 M (0.79x) | 3.79 M (0.79x) |
| model_release_d8_leaky_sym127_s48 | 0.7041 | 0.714 | 0.8% | 29161 / 29161 | 18.5% / 0.0% | 4.82 M | 4.79 M (0.99x) | 3.82 M (0.79x) | 3.79 M (0.79x) |
| model_release_d8_relu_sym127_dense_s48 | 0.5819 | 0.662 | 0.8% | 29161 / 29161 | 50.3% / 2.3% | 4.82 M | 4.79 M (0.99x) | 2.19 M (0.45x) | 2.18 M (0.45x) |
| model_release_d8_relu_sym127_nm12_s48 | 0.6494 | 0.689 | 42.4% | 29161 / 18367 | 49.8% / 2.1% | 4.82 M | 2.83 M (0.59x) | 2.20 M (0.46x) | 1.35 M (0.28x) |
| model_release_d8_relu_sym127_nm24_s48 | 0.5641 | 0.686 | 42.4% | 29161 / 19909 | 50.2% / 2.3% | 4.82 M | 2.83 M (0.59x) | 2.19 M (0.45x) | 1.35 M (0.28x) |
| model_release_d8_relu_sym127_nm14_s48 | 0.5371 | 0.702 | 63.6% | 29161 / 12199 | 49.3% / 2.3% | 4.82 M | 1.83 M (0.38x) | 2.20 M (0.46x) | 0.93 M (0.19x) |

MAC counts exclude zero-padding taps (exact, from the int8 operands); "act skip"/"both" are element-level upper bounds -- a real datapath skips at its own granularity.
