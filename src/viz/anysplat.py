"""
Helpers for running feed-forward AnySplat 3DGS inference and exporting
Sim(3)-aligned multi-year 3DGS workspaces for the 4D Rerun viewer.

Example Python usage (Google Colab / CUDA):
    from src.viz.anysplat import (
        export_anysplat_workspace,
        import_anysplat,
        install_anysplat_shims,
        patch_anysplat_for_t4,
    )

    install_anysplat_shims()
    patch_anysplat_for_t4("/content/AnySplat")
    AnySplat, export_ply, process_image = import_anysplat("/content/AnySplat")
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import types
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy.spatial.transform import Rotation


def _is_torch_tensor(val: Any) -> bool:
    """Return True if val is a PyTorch Tensor without hard-requiring torch."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    return isinstance(val, torch_mod.Tensor)


def _to_numpy(val: Any) -> np.ndarray:
    """Convert an array-like or PyTorch Tensor into a float32 NumPy array."""
    if _is_torch_tensor(val):
        return val.detach().cpu().float().numpy()
    return np.asarray(val, dtype=np.float32)


def prob_opacity_to_logit(opacities_prob: Any, eps: float = 1e-4) -> Any:
    """
    Convert [0, 1] probability opacities (AnySplat convention) to logits
    expected by standard 3DGS PLY viewers.
    """
    if not 0.0 < eps < 0.5:
        raise ValueError(f"eps must be in (0, 0.5), got {eps}")

    if _is_torch_tensor(opacities_prob):
        import torch

        clamped = opacities_prob.float().clamp(eps, 1.0 - eps)
        return torch.logit(clamped)

    arr = np.asarray(opacities_prob, dtype=np.float32)
    clamped = np.clip(arr, eps, 1.0 - eps)
    return np.log(clamped / (1.0 - clamped)).astype(np.float32)


def estimate_sim3_from_poses(
    c2w_src: Any,
    c2w_dst: Any,
) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Estimate a rotation-first Sim(3) transform (R, s, t) mapping source camera
    poses into the destination frame: p_dst ≈ s * (R @ p_src) + t.

    Args:
        c2w_src: Source OpenCV camera-to-world matrices of shape [V, 4, 4].
        c2w_dst: Destination OpenCV camera-to-world matrices of shape [V, 4, 4].

    Returns:
        (R_align [3, 3], s_align float, t_align [3]).
    """
    src = _to_numpy(c2w_src)
    dst = _to_numpy(c2w_dst)
    if src.ndim != 3 or src.shape[1:] != (4, 4):
        raise ValueError(f"Expected c2w_src shape (V, 4, 4), got {src.shape}")
    if dst.shape != src.shape:
        raise ValueError(f"Shape mismatch: c2w_src {src.shape} vs c2w_dst {dst.shape}")
    if src.shape[0] == 0:
        raise ValueError("Cannot estimate Sim(3) from empty camera pose list")

    # Relative rotation averaging via orthogonal Procrustes / SVD.
    M = np.einsum("vij,vkj->ik", dst[:, :3, :3], src[:, :3, :3])
    U, _, Vt = np.linalg.svd(M)
    S = np.eye(3, dtype=np.float32)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1.0
    R_align = (U @ S @ Vt).astype(np.float32)

    X = src[:, :3, 3] @ R_align.T
    Y = dst[:, :3, 3]
    Xc = X - X.mean(axis=0)
    Yc = Y - Y.mean(axis=0)
    denom = float(np.sum(Xc**2))
    s_align = float(np.sum(Xc * Yc) / denom) if denom > 1e-12 else 1.0
    if s_align <= 0:
        s_align = 1.0
    t_align = (Y.mean(axis=0) - s_align * X.mean(axis=0)).astype(np.float32)
    return R_align, s_align, t_align


def transform_gaussians_sim3(
    means: Any,
    scales: Any,
    rotations_xyzw: Any,
    R_align: np.ndarray,
    s_align: float,
    t_align: np.ndarray,
) -> tuple[Any, Any, Any]:
    """
    Apply a Sim(3) transform (R_align, s_align, t_align) to 3DGS Gaussian
    centers, linear scales, and SciPy-convention (xyzw) rotations.

    Preserves input type (PyTorch Tensor vs NumPy ndarray).
    """
    is_torch = _is_torch_tensor(means)
    R_np = np.asarray(R_align, dtype=np.float32)
    t_np = np.asarray(t_align, dtype=np.float32)

    means_np = _to_numpy(means)
    scales_np = _to_numpy(scales)
    quats_np = _to_numpy(rotations_xyzw)

    new_means = (float(s_align) * (means_np @ R_np.T) + t_np).astype(np.float32)
    new_scales = (scales_np * float(s_align)).astype(np.float32)
    rot_mats = Rotation.from_quat(quats_np).as_matrix()
    new_quats = Rotation.from_matrix(R_np @ rot_mats).as_quat().astype(np.float32)

    if is_torch:
        import torch

        dev = means.device
        return (
            torch.from_numpy(new_means).to(device=dev, dtype=means.dtype),
            torch.from_numpy(new_scales).to(device=dev, dtype=scales.dtype),
            torch.from_numpy(new_quats).to(device=dev, dtype=rotations_xyzw.dtype),
        )
    return new_means, new_scales, new_quats


def install_anysplat_shims(chunk_size: int = 512) -> None:
    """
    Register pure-PyTorch shims for custom CUDA wheels (xformers, torch_scatter)
    and guard F.scaled_dot_product_attention against O(N^2) math-kernel OOMs
    on pre-Ampere GPUs (e.g., Tesla T4 sm_75). Idempotent.
    """
    import torch
    import torch.nn.functional as F

    # Guard long unmasked inference attention against PyTorch's O(N^2) math fallback.
    if not getattr(F.scaled_dot_product_attention, "_anysplat_safe", False):
        orig_sdpa = F.scaled_dot_product_attention

        def _safe_sdpa(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            attn_mask: torch.Tensor | None = None,
            dropout_p: float = 0.0,
            is_causal: bool = False,
            scale: float | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            if (
                q.is_cuda
                and q.shape[-2] > 2048
                and attn_mask is None
                and not is_causal
                and dropout_p == 0.0
            ):
                try:
                    from torch.nn.attention import SDPBackend, sdpa_kernel

                    with sdpa_kernel(
                        [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
                    ):
                        return orig_sdpa(
                            q,
                            k,
                            v,
                            attn_mask=attn_mask,
                            dropout_p=dropout_p,
                            is_causal=is_causal,
                            scale=scale,
                            **kwargs,
                        )
                except RuntimeError:
                    parts = [
                        orig_sdpa(q[:, :, i : i + chunk_size], k, v, scale=scale, **kwargs)
                        for i in range(0, q.shape[-2], chunk_size)
                    ]
                    return torch.cat(parts, dim=-2)
            return orig_sdpa(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                **kwargs,
            )

        _safe_sdpa._anysplat_safe = True  # type: ignore[attr-defined]
        F.scaled_dot_product_attention = _safe_sdpa

    if "xformers" not in sys.modules:

        def _sdpa_mea(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            attn_bias: torch.Tensor | None = None,
            p: float = 0.0,
            op: Any = None,
            scale: float | None = None,
        ) -> torch.Tensor:
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=attn_bias,
                dropout_p=p,
                scale=scale,
            )
            return out.transpose(1, 2).contiguous()

        xformers_mod = types.ModuleType("xformers")
        xops_mod = types.ModuleType("xformers.ops")
        fmha_mod = types.ModuleType("xformers.ops.fmha")
        flash_mod = types.ModuleType("xformers.ops.fmha.flash")
        flash_mod.FwOp = None  # type: ignore[attr-defined]
        flash_mod.BwOp = None  # type: ignore[attr-defined]
        fmha_mod.flash = flash_mod  # type: ignore[attr-defined]
        xops_mod.fmha = fmha_mod  # type: ignore[attr-defined]
        xops_mod.memory_efficient_attention = _sdpa_mea  # type: ignore[attr-defined]
        xformers_mod.ops = xops_mod  # type: ignore[attr-defined]
        sys.modules["xformers"] = xformers_mod
        sys.modules["xformers.ops"] = xops_mod
        sys.modules["xformers.ops.fmha"] = fmha_mod
        sys.modules["xformers.ops.fmha.flash"] = flash_mod

    try:
        import torch_scatter  # noqa: F401
    except ImportError:

        def _scatter_add(
            src: torch.Tensor,
            index: torch.Tensor,
            dim: int = 0,
            out: torch.Tensor | None = None,
            dim_size: int | None = None,
        ) -> torch.Tensor:
            n = int(index.max().item()) + 1 if dim_size is None else dim_size
            shape = list(src.shape)
            shape[dim] = n
            res = src.new_zeros(shape)
            idx = (
                index.view(-1, *([1] * (src.ndim - 1))).expand_as(src)
                if src.ndim > 1 and index.ndim == 1
                else index
            )
            return res.scatter_add(dim, idx, src)

        def _scatter_max(
            src: torch.Tensor,
            index: torch.Tensor,
            dim: int = 0,
            out: torch.Tensor | None = None,
            dim_size: int | None = None,
        ) -> tuple[torch.Tensor, None]:
            n = int(index.max().item()) + 1 if dim_size is None else dim_size
            shape = list(src.shape)
            shape[dim] = n
            res = src.new_full(shape, float("-inf"))
            idx = (
                index.view(-1, *([1] * (src.ndim - 1))).expand_as(src)
                if src.ndim > 1 and index.ndim == 1
                else index
            )
            res = res.scatter_reduce(dim, idx, src, reduce="amax", include_self=True)
            return res, None

        ts_mod = types.ModuleType("torch_scatter")
        ts_mod.scatter_add = _scatter_add  # type: ignore[attr-defined]
        ts_mod.scatter_max = _scatter_max  # type: ignore[attr-defined]
        sys.modules["torch_scatter"] = ts_mod


def patch_anysplat_for_t4(anysplat_root: str | Path, model: Any = None) -> bool:
    """
    Replace hardcoded torch.bfloat16 with torch.float16 on pre-Ampere (< sm_80)
    CUDA GPUs (e.g., Tesla T4), and optionally wrap an already-loaded model's
    aggregator to run in float16 while returning float32 tokens to heads.

    Returns True if pre-Ampere FP16 patching was applied.
    """
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] >= 8:
        return False

    enc_py = Path(anysplat_root) / "src" / "model" / "encoder" / "anysplat.py"
    if enc_py.exists():
        txt = enc_py.read_text()
        if "torch.bfloat16" in txt:
            enc_py.write_text(txt.replace("torch.bfloat16", "torch.float16"))

    if model is not None and hasattr(model, "encoder") and hasattr(model.encoder, "aggregator"):
        agg = model.encoder.aggregator
        if next(agg.parameters()).dtype == torch.bfloat16:
            model.encoder.aggregator = agg.to(torch.float16)
        if not getattr(model.encoder.aggregator.forward, "_t4_fp16_wrapped", False):
            orig_agg_fwd = model.encoder.aggregator.forward

            def _fp16_agg_fwd(images: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                with torch.amp.autocast("cuda", enabled=True, dtype=torch.float16):
                    out_list, patch_start_idx = orig_agg_fwd(
                        images.to(torch.float16), *args, **kwargs
                    )
                return [t.float() for t in out_list], patch_start_idx

            _fp16_agg_fwd._t4_fp16_wrapped = True  # type: ignore[attr-defined]
            model.encoder.aggregator.forward = _fp16_agg_fwd
        torch.cuda.empty_cache()

    return True


def import_anysplat(anysplat_root: str | Path) -> tuple[Any, Callable[..., Any], Callable[..., Any]]:
    """
    Import (AnySplat, export_ply, process_image) from an OpenRobotLab/AnySplat
    checkout without colliding with diffusion-time-machine's regular `src` package.
    """
    root_str = str(Path(anysplat_root).resolve())
    # diffusion-time-machine defines regular packages `src/__init__.py` &
    # `src/model/__init__.py`, which PEP 420 prioritizes over AnySplat's namespace
    # packages whenever CWD ("") or our repo is on sys.path.
    os.chdir(root_str)
    sys.path[:] = [
        p for p in sys.path if p not in ("", ".") and "diffusion-time-machine" not in p
    ]
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    for mod_name in list(sys.modules):
        if mod_name == "src" or mod_name.startswith("src."):
            del sys.modules[mod_name]

    from src.model.model.anysplat import AnySplat
    from src.model.ply_export import export_ply
    from src.utils.image import process_image

    return AnySplat, export_ply, process_image


def export_anysplat_workspace(
    ws_dir: str | Path,
    gaussians: Any,
    c2w_src: Any,
    K_norm_ref: Any,
    frame_paths: Sequence[str | Path],
    export_ply_fn: Callable[..., Any],
    align_to_c2w: Any | None = None,
    c2w_ref_for_meta: Any | None = None,
    image_size: tuple[int, int] = (512, 512),
    save_sh_dc_only: bool = True,
) -> Path:
    """
    Align (optional), convert opacity to logits, export `scene_3dgs.ply`, copy
    input frames, and write `transforms.json` for `src/viz/viewer.py`.

    Returns the written PLY path.
    """
    import torch

    ws = Path(ws_dir)
    ws.mkdir(parents=True, exist_ok=True)

    means = gaussians.means[0].detach().cpu().float()
    scales = gaussians.scales[0].detach().cpu().float()
    quats_xyzw = gaussians.rotations[0].detach().cpu().float()
    harmonics = gaussians.harmonics[0].detach().cpu().float()
    opacities_prob = gaussians.opacities[0].detach().cpu().float()

    if align_to_c2w is not None:
        R_align, s_align, t_align = estimate_sim3_from_poses(c2w_src, align_to_c2w)
        means, scales, quats_xyzw = transform_gaussians_sim3(
            means, scales, quats_xyzw, R_align, s_align, t_align
        )

    opacities_logit = prob_opacity_to_logit(opacities_prob)
    ply_path = ws / "scene_3dgs.ply"
    export_ply_fn(
        means,
        scales,
        quats_xyzw,
        harmonics,
        opacities_logit,
        ply_path,
        save_sh_dc_only=save_sh_dc_only,
    )

    c2w_meta = _to_numpy(
        c2w_ref_for_meta
        if c2w_ref_for_meta is not None
        else (align_to_c2w if align_to_c2w is not None else c2w_src)
    )
    K_np = _to_numpy(K_norm_ref)
    w, h = int(image_size[0]), int(image_size[1])

    img_dir = ws / "images"
    img_dir.mkdir(exist_ok=True)
    frames_meta = []
    for i, raw_p in enumerate(frame_paths):
        src_p = Path(raw_p)
        dst_p = img_dir / src_p.name
        shutil.copy2(src_p, dst_p)
        frames_meta.append(
            {
                "file_path": f"images/{src_p.name}",
                "fl_x": float(K_np[i, 0, 0] * w),
                "fl_y": float(K_np[i, 1, 1] * h),
                "cx": float(K_np[i, 0, 2] * w),
                "cy": float(K_np[i, 1, 2] * h),
                "w": w,
                "h": h,
                "transform_matrix": c2w_meta[i].tolist(),
            }
        )

    (ws / "transforms.json").write_text(
        json.dumps({"camera_model": "OPENCV", "frames": frames_meta}, indent=2)
    )
    return ply_path


__all__ = [
    "estimate_sim3_from_poses",
    "export_anysplat_workspace",
    "import_anysplat",
    "install_anysplat_shims",
    "patch_anysplat_for_t4",
    "prob_opacity_to_logit",
    "transform_gaussians_sim3",
]
