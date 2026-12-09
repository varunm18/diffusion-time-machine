"""
3D Scene Reconstruction, Gaussian Splatting, and 4D Rerun Visualization Module.

Exports are lazily loaded via PEP 562 ``__getattr__`` so lightweight CPU tools
(such as the Rerun viewer or AnySplat Sim(3) utilities) do not require optional
heavy dependencies like ``mini_dust3r``, ``trimesh``, or ``torch`` unless used.

Example usage:
    from src.viz import DUST3R, MSplat, visualize_timeline

    dust3r = DUST3R()
    dust3r.run("data/sample_images/riverview", "workspace/riverview")
    MSplat().train("workspace/riverview")
    visualize_timeline([(2016, "ws_2016"), (2021, "ws_2021")], show_diff=True)
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .anysplat import (
        estimate_sim3_from_poses,
        export_anysplat_workspace,
        import_anysplat,
        install_anysplat_shims,
        patch_anysplat_for_t4,
        prob_opacity_to_logit,
        transform_gaussians_sim3,
    )
    from .reconstruction import DUST3R
    from .splat import GSplat, MSplat
    from .viewer import compute_temporal_diff, visualize, visualize_splats, visualize_timeline

# Map public symbols to (submodule, attribute) for loose coupling / lazy imports
_EXPORTS: dict[str, tuple[str, str]] = {
    "DUST3R": (".reconstruction", "DUST3R"),
    "MSplat": (".splat", "MSplat"),
    "GSplat": (".splat", "GSplat"),
    "visualize": (".viewer", "visualize"),
    "visualize_splats": (".viewer", "visualize_splats"),
    "visualize_timeline": (".viewer", "visualize_timeline"),
    "compute_temporal_diff": (".viewer", "compute_temporal_diff"),
    "estimate_sim3_from_poses": (".anysplat", "estimate_sim3_from_poses"),
    "export_anysplat_workspace": (".anysplat", "export_anysplat_workspace"),
    "import_anysplat": (".anysplat", "import_anysplat"),
    "install_anysplat_shims": (".anysplat", "install_anysplat_shims"),
    "patch_anysplat_for_t4": (".anysplat", "patch_anysplat_for_t4"),
    "prob_opacity_to_logit": (".anysplat", "prob_opacity_to_logit"),
    "transform_gaussians_sim3": (".anysplat", "transform_gaussians_sim3"),
}


def __getattr__(name: str) -> Any:
    """Lazily resolve exported visualization classes and helpers on first access."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    submod_name, attr_name = _EXPORTS[name]
    mod = importlib.import_module(submod_name, package=__name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


__all__ = list(_EXPORTS.keys())
