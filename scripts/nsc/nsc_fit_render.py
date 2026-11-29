#!/usr/bin/env python
"""Render a trained NSC scene (``benchmark_to_nsc.py``) at its targets, each with ITS OWN appearance embedding.

A target photo was not among the photos NSC was trained on, so it has no trained per-image embedding. As in the
NeRF-W evaluation protocol, the target's appearance and environment-map embeddings are fitted to the LEFT half of
the target photo (``x < width / 2``) with every network weight frozen (initialised at the mean of the input photos'
embeddings), then the full view is rendered at the target camera and date. Score the right half to keep the fitted
pixels out of the metric (``benchmark_score.py --region right``); the full frame is reported too.

Runs in NSC's environment, from anywhere (``source external/NeuSC/.smoke/env.sh``, ``workspace`` set to the NSC
workspace); arguments after ``--`` go to NSC's config parser:

    python scripts/nsc/nsc_fit_render.py --out data/benchmark/nsc/nsc/<set> -- --cfg_file <workspace>/configs/<set>.yaml
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
NSC = REPO / "external" / "NeuSC"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-ref", type=int, default=3, help="training photos (their embeddings are rows 0..n_ref-1)")
    p.add_argument("--fit-iters", type=int, default=500)
    p.add_argument("--fit-rays", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--epoch", type=int, default=-1,
                   help="checkpoint <epoch>.pth to render from (default -1: latest.pth), e.g. the last one before a NaN")
    args, rest = p.parse_known_args()
    rest = rest[1:] if rest and rest[0] == "--" else rest
    out = args.out.resolve()
    sys.argv = [sys.argv[0]] + rest
    sys.path.insert(0, str(NSC))
    os.chdir(NSC)                                   # NSC loads its modules by relative path
    import torch
    from PIL import Image
    from lib.config import cfg
    from lib.datasets.nsc.colmap import Dataset
    from lib.networks import make_network
    from lib.utils import net_utils

    network = make_network(cfg).cuda()
    net_utils.load_network(network, cfg.trained_model_dir, resume=True, epoch=args.epoch)
    network.eval()
    for param in network.parameters():
        param.requires_grad_(False)
    tables = [network.app_embeddings, network.env_net.embeddings, network.mask_net.embeddings]
    test = Dataset(data_root=cfg.test_dataset.data_root, split="test", ann_file=cfg.test_dataset.ann_file,
                   input_ratio=1.0, input_sample=[0, -1, 1])
    out.mkdir(parents=True, exist_ok=True)
    for j in range(len(test)):
        item = test[j]
        emb = args.n_ref + j                        # an unused row of every embedding table
        rays = torch.from_numpy(item["rays"]).cuda()
        rays[:, 9] = emb
        rgb = torch.from_numpy(item["rgb"]).float().cuda()
        h, w = item["meta"]["h"], item["meta"]["w"]
        left = torch.nonzero((torch.arange(h * w, device="cuda") % w) < w // 2).squeeze(1)
        with torch.no_grad():
            for table in tables:
                table.weight[emb] = table.weight[: args.n_ref].mean(0)
        rows = [table.weight[emb].clone().requires_grad_(True) for table in tables[:2]]   # appearance, sky
        optimizer = torch.optim.Adam(rows, lr=args.lr)
        app, env = network.app_embeddings.weight, network.env_net.embeddings.weight
        for step in range(args.fit_iters):
            pick = left[torch.randint(len(left), (args.fit_rays,), device="cuda")]
            with torch.no_grad():
                app[emb], env[emb] = rows[0].detach(), rows[1].detach()
            # route the gradient to the two rows: the tables read them through these leaf tensors
            app_saved, env_saved = network.app_embeddings.forward, network.env_net.embeddings.forward
            network.app_embeddings.forward = lambda ids, r=rows[0], t=app: torch.where(
                (ids == emb)[..., None], r.expand(*ids.shape, -1), t[ids])
            network.env_net.embeddings.forward = lambda ids, r=rows[1], t=env: torch.where(
                (ids == emb)[..., None], r.expand(*ids.shape, -1), t[ids])
            output = network({"rays": rays[pick][None], "step": 10 ** 9})
            network.app_embeddings.forward, network.env_net.embeddings.forward = app_saved, env_saved
            loss = ((output["rgb_1"][0] - rgb[pick]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            app[emb], env[emb] = rows[0].detach(), rows[1].detach()
            output = network({"rays": rays[None], "step": 10 ** 9})
        image = output["rgb_1"][0].clamp(0, 1).reshape(h, w, 3).cpu().numpy()
        Image.fromarray((image * 255).round().astype(np.uint8)).save(out / f"t{j}.png")
        print(f"{item['meta']['name']}: fitted on the left half (final loss {loss.item():.4f}) -> {out / f't{j}.png'}",
              flush=True)


if __name__ == "__main__":
    main()
