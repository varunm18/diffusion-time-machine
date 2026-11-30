region: full

all: PSNR (dB) up | SSIM up | LPIPS down (mean +- SE over targets)
| method | PSNR | SSIM | LPIPS | targets |
|---|---|---|---|---|
| released | 10.53 ± 0.25 | 0.336 ± 0.020 | 0.594 ± 0.017 | 55 |
| ours | 10.90 ± 0.27 | 0.359 ± 0.022 | 0.575 ± 0.016 | 55 |
| ours_own_look | 12.91 ± 0.35 | 0.386 ± 0.023 | 0.494 ± 0.017 | 55 |

inputs_before: PSNR (dB) up | SSIM up | LPIPS down (mean +- SE over targets)
| method | PSNR | SSIM | LPIPS | targets |
|---|---|---|---|---|
| released | 11.05 ± 0.39 | 0.408 ± 0.028 | 0.537 ± 0.027 | 25 |
| ours | 11.64 ± 0.31 | 0.445 ± 0.027 | 0.525 ± 0.025 | 25 |
| ours_own_look | 13.76 ± 0.52 | 0.467 ± 0.031 | 0.441 ± 0.027 | 25 |

inputs_after: PSNR (dB) up | SSIM up | LPIPS down (mean +- SE over targets)
| method | PSNR | SSIM | LPIPS | targets |
|---|---|---|---|---|
| released | 10.11 ± 0.31 | 0.276 ± 0.024 | 0.642 ± 0.018 | 30 |
| ours | 10.27 ± 0.39 | 0.286 ± 0.026 | 0.616 ± 0.018 | 30 |
| ours_own_look | 12.20 ± 0.45 | 0.318 ± 0.028 | 0.537 ± 0.017 | 30 |

per set, PSNR:
| set | released | ours | ours_own_look |
|---|---|---|---|
| 537_model0/old_targets | 10.54 | 9.96 | 11.02 |
| 537_model0/old_references | 11.33 | 11.63 | 13.22 |
| 261113_model0/old_targets | 9.43 | 9.42 | 11.70 |
| 261113_model0/old_references | 8.86 | 12.02 | 12.48 |
| 160281_model0/old_targets_era0 | 10.09 | 10.56 | 12.69 |
| 160281_model0/old_targets_era1 | 10.49 | 10.44 | 11.81 |
| 160281_model0/old_references | 10.52 | 11.20 | 12.07 |
| 27953_model0/old_targets_era1 | 8.47 | 8.68 | 10.27 |
| 27953_model0/old_references | 11.54 | 11.85 | 14.65 |
| 102311_model3/old_targets | 11.63 | 12.59 | 15.71 |
| 102311_model3/old_references | 12.97 | 11.53 | 16.37 |
