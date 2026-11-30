/fs/nexus-scratch/ltahboub/diffusion-time-machine/external/MVGenMaster/.venv/lib/python3.10/site-packages/torchvision/models/_utils.py:208: UserWarning: The parameter 'pretrained' is deprecated since 0.13 and may be removed in the future, please use 'weights' instead.
  warnings.warn(
/fs/nexus-scratch/ltahboub/diffusion-time-machine/external/MVGenMaster/.venv/lib/python3.10/site-packages/torchvision/models/_utils.py:223: UserWarning: Arguments other than a weight enum or `None` for 'weights' are deprecated since 0.13 and may be removed in the future. The current behavior is equivalent to passing `weights=AlexNet_Weights.IMAGENET1K_V1`. You can also use `weights=AlexNet_Weights.DEFAULT` to get the most up-to-date weights.
  warnings.warn(msg)
/fs/nexus-scratch/ltahboub/diffusion-time-machine/external/MVGenMaster/.venv/lib/python3.10/site-packages/lpips/lpips.py:107: FutureWarning: You are using `torch.load` with `weights_only=False` (the current default value), which uses the default pickle module implicitly. It is possible to construct malicious pickle data which will execute arbitrary code during unpickling (See https://github.com/pytorch/pytorch/blob/main/SECURITY.md#untrusted-models for more details). In a future release, the default value for `weights_only` will be flipped to `True`. This limits the functions that could be executed during unpickling. Arbitrary objects will no longer be allowed to be loaded via this mode unless they are explicitly allowlisted by the user via `torch.serialization.add_safe_globals`. We recommend you start setting `weights_only=True` for any use case where you don't have full control of the loaded file. Please open an issue on GitHub for any issues related to this experimental feature.
  self.load_state_dict(torch.load(model_path, map_location='cpu'), strict=False)
region full; 46 held-out Notre-Dame photos (mean ± SE over photos)
| method | PSNR (dB) | SSIM | LPIPS |
|---|---|---|---|
| ours_own_look | 14.49 ± 0.31 | 0.395 ± 0.019 | 0.379 ± 0.013 |
| ours_refs_look | 12.50 ± 0.23 | 0.361 ± 0.016 | 0.437 ± 0.012 |
| nsc_dense | 17.32 ± 0.35 | 0.499 ± 0.020 | 0.502 ± 0.020 |

by cell (references -> target; a photo counts once per set that scores it):
| method | cell | PSNR | SSIM | LPIPS | n |
|---|---|---|---|---|---|
| nsc_dense | aft-aft | 17.55 | 0.493 | 0.521 | 21 |
| nsc_dense | aft-mod | 17.14 | 0.530 | 0.480 | 16 |
| nsc_dense | mod-aft | 17.77 | 0.509 | 0.516 | 19 |
| nsc_dense | mod-mod | 17.07 | 0.494 | 0.483 | 21 |
| ours_own_look | aft-aft | 14.75 | 0.399 | 0.377 | 21 |
| ours_own_look | aft-mod | 14.18 | 0.417 | 0.397 | 16 |
| ours_own_look | mod-aft | 15.09 | 0.409 | 0.380 | 19 |
| ours_own_look | mod-mod | 14.19 | 0.393 | 0.361 | 21 |
| ours_refs_look | aft-aft | 12.55 | 0.367 | 0.427 | 21 |
| ours_refs_look | aft-mod | 12.04 | 0.367 | 0.475 | 16 |
| ours_refs_look | mod-aft | 13.11 | 0.371 | 0.437 | 19 |
| ours_refs_look | mod-mod | 11.99 | 0.359 | 0.426 | 21 |
wrote data/benchmark/nsc/dense/scores_full.json
