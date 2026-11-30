"""Pose a photo in a COLMAP model by matching it to posed anchor photos and solving PnP on their 3D points.

For a query photo (typically an old photograph COLMAP did not register) and a few anchors (photos posed in the
model, retrieved as the most similar views):

1. dense matches between the query and every anchor (LoFTR, outdoor weights, through kornia);
2. each matched anchor pixel is lifted to the COLMAP 3D point observed at that pixel (the anchor's 2D keypoints and
   their point ids, from ``images.bin``), within ``lift_radius`` pixels;
3. the query's pose is solved from the resulting 2D-3D pairs with PnP-RANSAC; the focal length is unknown for old
   photos, so it is searched over a grid (principal point at the image centre, no distortion) and refined.

The inlier 2D-3D pairs are real observations of the model's points: a posed query gets ``sparse_points`` entries,
shared-point co-visibility and a depth scale like a COLMAP view (``docs/multiscene_plan``, pipeline section 2).

Needs ``cv2`` (opencv-python-headless) and ``kornia``; imported lazily so the rest of the package does not.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

_IMAGE_HEADER = struct.Struct("<I7dI")          # image_id, qw, qx, qy, qz, tx, ty, tz, camera_id
_UINT64 = struct.Struct("<Q")
_POINT2D = np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")])


@dataclass
class Observations:
    """The 2D keypoints of one registered image that observe a 3D point (COLMAP pixel coordinates)."""

    xy: np.ndarray      # float64 [N, 2]
    pid: np.ndarray     # int64 [N], the 3D point ids


def read_observations(images_bin: bytes, names: set[str] | None = None) -> dict[str, Observations]:
    """Keypoints with a 3D point of the images ``names`` (all if None) of a COLMAP ``images.bin``."""
    (count,) = _UINT64.unpack_from(images_bin, 0)
    offset, out = _UINT64.size, {}
    for _ in range(count):
        offset += _IMAGE_HEADER.size
        end = images_bin.index(b"\x00", offset)
        name = images_bin[offset:end].decode("utf-8")
        offset = end + 1
        (n_points,) = _UINT64.unpack_from(images_bin, offset)
        offset += _UINT64.size
        if names is None or name in names:
            points = np.frombuffer(images_bin, dtype=_POINT2D, count=n_points, offset=offset)
            seen = points["pid"] >= 0
            out[name] = Observations(np.stack([points["x"][seen], points["y"][seen]], axis=1), points["pid"][seen].copy())
        offset += _POINT2D.itemsize * n_points
    return out


def lift(anchor_xy: np.ndarray, observations: Observations, radius: float) -> np.ndarray:
    """The 3D point id observed within ``radius`` pixels of each anchor pixel (nearest keypoint), or -1."""
    from scipy.spatial import cKDTree
    if len(observations.pid) == 0 or len(anchor_xy) == 0:
        return np.full(len(anchor_xy), -1, dtype=np.int64)
    dist, idx = cKDTree(observations.xy).query(anchor_xy, k=1, distance_upper_bound=radius)
    found = np.isfinite(dist)
    out = np.full(len(anchor_xy), -1, dtype=np.int64)
    out[found] = observations.pid[idx[found]]
    return out


class LoFTRMatcher:
    """Dense matches between two RGB images with LoFTR (outdoor), at ``size`` px on the longest side."""

    def __init__(self, device: str = "cuda", size: int = 640, min_confidence: float = 0.5):
        import kornia.feature as KF
        import torch
        self.torch, self.device, self.size, self.min_confidence = torch, device, size, min_confidence
        self.model = KF.LoFTR(pretrained="outdoor").eval().to(device)

    def _prepare(self, image: np.ndarray):
        """Gray tensor [1, 1, h, w] (sides multiples of 8) and the factor back to the input's pixels."""
        import cv2
        h, w = image.shape[:2]
        scale = self.size / max(h, w)
        nh, nw = max(8, int(round(h * scale / 8)) * 8), max(8, int(round(w * scale / 8)) * 8)
        gray = cv2.cvtColor(cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        tensor = self.torch.from_numpy(gray).float()[None, None].to(self.device) / 255.0
        return tensor, np.array([w / nw, h / nh])

    def __call__(self, image0: np.ndarray, image1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Matched pixels in ``image0`` and ``image1`` (float64 [M, 2], input pixel coordinates) and confidences."""
        t0, s0 = self._prepare(image0)
        t1, s1 = self._prepare(image1)
        with self.torch.no_grad():
            out = self.model({"image0": t0, "image1": t1})
        conf = out["confidence"].cpu().numpy()
        keep = conf >= self.min_confidence
        k0 = out["keypoints0"].cpu().numpy()[keep] * s0
        k1 = out["keypoints1"].cpu().numpy()[keep] * s1
        return k0.astype(np.float64), k1.astype(np.float64), conf[keep]


@dataclass
class PnPConfig:
    lift_radius: float = 4.0          # anchor pixel -> keypoint with a 3D point, in COLMAP pixels
    reprojection: float = 0.012       # RANSAC threshold, as a fraction of the query's longest side
    focal_factors: tuple[float, ...] = (0.5, 0.65, 0.8, 1.0, 1.2, 1.45, 1.75, 2.1, 2.6, 3.2)  # x longest side
    min_inliers: int = 40             # accept a pose with at least this many inlier 2D-3D pairs...
    min_inlier_anchors: int = 2       # ...coming from at least this many anchors
    min_inlier_ratio: float = 0.15
    iterations: int = 3000
    focal_rounds: int = 2             # joint focal + pose refinement rounds after RANSAC


@dataclass
class PoseResult:
    """A query's pose in the model (COLMAP world-to-camera), or why there is none."""

    ok: bool
    reason: str = ""
    focal: float = float("nan")
    qvec: np.ndarray = field(default_factory=lambda: np.full(4, np.nan))   # w, x, y, z
    tvec: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    n_pairs: int = 0
    n_inliers: int = 0
    inlier_anchors: int = 0
    median_error: float = float("nan")  # inlier reprojection error, pixels
    inlier_index: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))  # into the pairs
    inlier_pids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))   # unique point ids


def rotation_to_qvec(R: np.ndarray) -> np.ndarray:
    """COLMAP quaternion (w, x, y, z) of a rotation matrix."""
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


def _ransac(pts3d: np.ndarray, pts2d: np.ndarray, K: np.ndarray, threshold: float, iterations: int):
    import cv2
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(pts3d, pts2d, K, None, iterationsCount=iterations,
                                                     reprojectionError=threshold, confidence=0.999,
                                                     flags=cv2.SOLVEPNP_SQPNP)
    except cv2.error:                   # degenerate pairs (e.g. all on one 3D point): no pose
        return 0, None, None, np.empty(0, dtype=int)
    if not ok or inliers is None:
        return 0, None, None, np.empty(0, dtype=int)
    return len(inliers), rvec, tvec, inliers[:, 0]


def refine_focal(pts3d: np.ndarray, pts2d: np.ndarray, width: int, height: int, focal: float, rvec: np.ndarray,
                 tvec: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Joint least-squares refinement of one focal length and the pose (principal point at the centre, square
    pixels, no distortion), starting from ``focal`` and the given pose."""
    import cv2
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float64)
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
             | cv2.CALIB_USE_EXTRINSIC_GUESS)
    try:
        _, K, _, rvecs, tvecs = cv2.calibrateCamera([pts3d.astype(np.float32)], [pts2d.astype(np.float32)],
                                                    (width, height), K, np.zeros(5), [rvec], [tvec], flags=flags)
    except cv2.error:
        return focal, rvec, tvec
    new_focal = float(K[0, 0])
    if not np.isfinite(new_focal) or not 0.2 * focal < new_focal < 5 * focal:
        return focal, rvec, tvec
    return new_focal, rvecs[0], tvecs[0]


def solve_pose(pts2d: np.ndarray, pts3d: np.ndarray, anchor_of_pair: np.ndarray, width: int, height: int,
               cfg: PnPConfig) -> PoseResult:
    """PnP-RANSAC with an unknown focal length (grid, then a finer search around the best), refined on the inliers."""
    import cv2
    n = len(pts2d)
    if n < cfg.min_inliers:
        return PoseResult(False, f"{n} 2D-3D pairs", n_pairs=n)
    side = max(width, height)
    threshold = cfg.reprojection * side
    pts2d, pts3d = pts2d.astype(np.float64), pts3d.astype(np.float64)

    def K_of(f):
        return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float64)

    trials = [(f, *_ransac(pts3d, pts2d, K_of(f), threshold, cfg.iterations)) for f in np.array(cfg.focal_factors) * side]
    best = max(trials, key=lambda t: t[1])
    for f in best[0] * np.array([0.88, 0.94, 1.06, 1.12]):            # finer search around the best focal
        trial = (f, *_ransac(pts3d, pts2d, K_of(f), threshold, cfg.iterations))
        if trial[1] > best[1]:
            best = trial
    f, count, rvec, tvec, inliers = best
    if count == 0:
        return PoseResult(False, "RANSAC found no pose", n_pairs=n)
    # The inlier count barely changes with the focal (a longer focal from farther away projects almost the same),
    # so refine focal and pose jointly on the inliers, then take the inliers again at the refined focal.
    for _ in range(cfg.focal_rounds):
        f, rvec, tvec = refine_focal(pts3d[inliers], pts2d[inliers], width, height, f, rvec, tvec)
        count, r2, t2, in2 = _ransac(pts3d, pts2d, K_of(f), threshold, cfg.iterations)
        if count < cfg.min_inliers:
            break
        rvec, tvec, inliers = r2, t2, in2
    K = K_of(f)
    rvec, tvec = cv2.solvePnPRefineLM(pts3d[inliers], pts2d[inliers], K, None, rvec, tvec)
    projected, _ = cv2.projectPoints(pts3d[inliers], rvec, tvec, K, None)
    error = np.linalg.norm(projected[:, 0] - pts2d[inliers], axis=1)
    R = cv2.Rodrigues(rvec)[0]
    in_front = (pts3d[inliers] @ R.T + tvec[:, 0])[:, 2] > 0
    inliers = inliers[in_front & (error <= threshold)]
    anchors = len(np.unique(anchor_of_pair[inliers]))
    result = PoseResult(True, "", float(f), rotation_to_qvec(R), tvec[:, 0].copy(), n, len(inliers), anchors,
                        float(np.median(error)) if len(error) else float("nan"), inliers.astype(np.int64))
    if len(inliers) < cfg.min_inliers:
        result.ok, result.reason = False, f"{len(inliers)} inliers"
    elif anchors < cfg.min_inlier_anchors:
        result.ok, result.reason = False, f"inliers from {anchors} anchor(s)"
    elif len(inliers) / n < cfg.min_inlier_ratio:
        result.ok, result.reason = False, f"inlier ratio {len(inliers) / n:.2f}"
    return result


def pose_query(query: np.ndarray, anchors: list[tuple[np.ndarray, Observations, tuple[int, int]]],
               matcher: LoFTRMatcher, p3d_ids: np.ndarray, p3d_xyz: np.ndarray, cfg: PnPConfig) -> PoseResult:
    """Pose one query image (RGB array) from anchors: (RGB array, its observations, its COLMAP (width, height)).

    Anchor images may be downscaled copies: matched pixels are rescaled to the COLMAP camera's resolution before
    they are lifted to 3D points. ``p3d_ids`` (sorted) and ``p3d_xyz`` are the model's points.
    """
    pts2d, pids, anchor_of_pair = [], [], []
    for a, (image, obs, (cw, ch)) in enumerate(anchors):
        q_xy, a_xy, _ = matcher(query, image)
        a_xy = a_xy * np.array([cw / image.shape[1], ch / image.shape[0]])
        pid = lift(a_xy, obs, cfg.lift_radius)
        keep = pid >= 0
        pts2d.append(q_xy[keep])
        pids.append(pid[keep])
        anchor_of_pair.append(np.full(int(keep.sum()), a))
    pts2d = np.concatenate(pts2d) if pts2d else np.empty((0, 2))
    pids = np.concatenate(pids) if pids else np.empty(0, dtype=np.int64)
    anchor_of_pair = np.concatenate(anchor_of_pair) if anchor_of_pair else np.empty(0, dtype=int)
    rows = np.searchsorted(p3d_ids, pids)
    valid = (rows < len(p3d_ids)) & (p3d_ids[np.minimum(rows, len(p3d_ids) - 1)] == pids)
    pts2d, pids, anchor_of_pair, rows = pts2d[valid], pids[valid], anchor_of_pair[valid], rows[valid]
    h, w = query.shape[:2]
    result = solve_pose(pts2d, p3d_xyz[rows], anchor_of_pair, w, h, cfg)
    result.inlier_pids = np.unique(pids[result.inlier_index])
    return result
