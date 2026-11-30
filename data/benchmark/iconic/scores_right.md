region: right

all: PSNR (dB) up | SSIM up | LPIPS down (mean +- SE over targets)
| method | PSNR | SSIM | LPIPS | targets |
|---|---|---|---|---|
| released | 10.64 ± 0.27 | 0.333 ± 0.021 | 0.601 ± 0.018 | 55 |
| ours | 11.11 ± 0.33 | 0.361 ± 0.023 | 0.577 ± 0.018 | 55 |
| ours_own_look | 13.19 ± 0.38 | 0.392 ± 0.023 | 0.491 ± 0.018 | 55 |

inputs_before: PSNR (dB) up | SSIM up | LPIPS down (mean +- SE over targets)
| method | PSNR | SSIM | LPIPS | targets |
|---|---|---|---|---|
| released | 11.07 ± 0.43 | 0.401 ± 0.027 | 0.554 ± 0.030 | 25 |
| ours | 11.95 ± 0.47 | 0.445 ± 0.028 | 0.532 ± 0.030 | 25 |
| ours_own_look | 14.00 ± 0.57 | 0.469 ± 0.031 | 0.446 ± 0.029 | 25 |

inputs_after: PSNR (dB) up | SSIM up | LPIPS down (mean +- SE over targets)
| method | PSNR | SSIM | LPIPS | targets |
|---|---|---|---|---|
| released | 10.29 ± 0.33 | 0.277 ± 0.027 | 0.641 ± 0.020 | 30 |
| ours | 10.40 ± 0.42 | 0.291 ± 0.029 | 0.614 ± 0.020 | 30 |
| ours_own_look | 12.52 ± 0.47 | 0.328 ± 0.030 | 0.528 ± 0.019 | 30 |

per set, PSNR:
| set | released | ours | ours_own_look |
|---|---|---|---|
| 537_model0/old_targets | 10.73 | 9.59 | 11.11 |
| 537_model0/old_references | 11.50 | 10.90 | 13.22 |
| 261113_model0/old_targets | 9.67 | 9.77 | 11.90 |
| 261113_model0/old_references | 9.00 | 12.78 | 13.40 |
| 160281_model0/old_targets_era0 | 9.94 | 10.45 | 12.86 |
| 160281_model0/old_targets_era1 | 10.66 | 11.15 | 12.10 |
| 160281_model0/old_references | 10.48 | 11.21 | 11.83 |
| 27953_model0/old_targets_era1 | 8.87 | 8.63 | 10.70 |
| 27953_model0/old_references | 11.31 | 13.08 | 14.88 |
| 102311_model3/old_targets | 11.87 | 12.83 | 16.48 |
| 102311_model3/old_references | 13.05 | 11.76 | 16.64 |
