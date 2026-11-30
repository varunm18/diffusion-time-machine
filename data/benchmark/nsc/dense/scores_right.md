/fs/nexus-scratch/ltahboub/diffusion-time-machine/external/MVGenMaster/.venv/lib/python3.10/site-packages/torchvision/models/_utils.py:208: UserWarning: The parameter 'pretrained' is deprecated since 0.13 and may be removed in the future, please use 'weights' instead.
  warnings.warn(
/fs/nexus-scratch/ltahboub/diffusion-time-machine/external/MVGenMaster/.venv/lib/python3.10/site-packages/torchvision/models/_utils.py:223: UserWarning: Arguments other than a weight enum or `None` for 'weights' are deprecated since 0.13 and may be removed in the future. The current behavior is equivalent to passing `weights=AlexNet_Weights.IMAGENET1K_V1`. You can also use `weights=AlexNet_Weights.DEFAULT` to get the most up-to-date weights.
  warnings.warn(msg)
Downloading: "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth" to /fs/nexus-scratch/ltahboub/diffusion-time-machine/external/NeuSC/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth
  0%|          | 0.00/233M [00:00<?, ?B/s] 11%|█         | 26.1M/233M [00:00<00:00, 272MB/s] 26%|██▌       | 60.1M/233M [00:00<00:00, 321MB/s] 42%|████▏     | 96.8M/233M [00:00<00:00, 350MB/s] 57%|█████▋    | 134M/233M [00:00<00:00, 364MB/s]  73%|███████▎  | 170M/233M [00:00<00:00, 370MB/s] 88%|████████▊ | 206M/233M [00:00<00:00, 354MB/s]100%|██████████| 233M/233M [00:00<00:00, 350MB/s]
/fs/nexus-scratch/ltahboub/diffusion-time-machine/external/MVGenMaster/.venv/lib/python3.10/site-packages/lpips/lpips.py:107: FutureWarning: You are using `torch.load` with `weights_only=False` (the current default value), which uses the default pickle module implicitly. It is possible to construct malicious pickle data which will execute arbitrary code during unpickling (See https://github.com/pytorch/pytorch/blob/main/SECURITY.md#untrusted-models for more details). In a future release, the default value for `weights_only` will be flipped to `True`. This limits the functions that could be executed during unpickling. Arbitrary objects will no longer be allowed to be loaded via this mode unless they are explicitly allowlisted by the user via `torch.serialization.add_safe_globals`. We recommend you start setting `weights_only=True` for any use case where you don't have full control of the loaded file. Please open an issue on GitHub for any issues related to this experimental feature.
  self.load_state_dict(torch.load(model_path, map_location='cpu'), strict=False)
region right; 46 held-out Notre-Dame photos (mean ± SE over photos)
| method | PSNR (dB) | SSIM | LPIPS |
|---|---|---|---|
| ours_own_look | 14.66 ± 0.36 | 0.398 ± 0.021 | 0.378 ± 0.014 |
| ours_refs_look | 12.78 ± 0.26 | 0.368 ± 0.018 | 0.433 ± 0.013 |
| nsc_dense | 16.76 ± 0.37 | 0.493 ± 0.021 | 0.513 ± 0.020 |

by cell (references -> target; a photo counts once per set that scores it):
| method | cell | PSNR | SSIM | LPIPS | n |
|---|---|---|---|---|---|
| nsc_dense | aft-aft | 17.01 | 0.499 | 0.526 | 21 |
| nsc_dense | aft-mod | 16.49 | 0.510 | 0.511 | 16 |
| nsc_dense | mod-aft | 17.22 | 0.522 | 0.513 | 19 |
| nsc_dense | mod-mod | 16.61 | 0.478 | 0.498 | 21 |
| ours_own_look | aft-aft | 15.11 | 0.416 | 0.372 | 21 |
| ours_own_look | aft-mod | 14.36 | 0.413 | 0.402 | 16 |
| ours_own_look | mod-aft | 15.30 | 0.428 | 0.376 | 19 |
| ours_own_look | mod-mod | 14.15 | 0.380 | 0.364 | 21 |
| ours_refs_look | aft-aft | 12.92 | 0.387 | 0.420 | 21 |
| ours_refs_look | aft-mod | 12.17 | 0.358 | 0.486 | 16 |
| ours_refs_look | mod-aft | 13.36 | 0.394 | 0.429 | 19 |
| ours_refs_look | mod-mod | 12.24 | 0.357 | 0.421 | 21 |
wrote data/benchmark/nsc/dense/scores_right.json
