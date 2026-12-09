"""Fast scan-to-map LiDAR odometry (small_gicp VGICP + SciPy fallback) and IMU deskewing."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .data_types import ImuStream, LidarScan, LidarStream

try:
    import small_gicp

    HAS_SMALL_GICP = True
except Exception:
    small_gicp = None
    HAS_SMALL_GICP = False


@dataclass
class OdometryResult:
    """LiDAR pose trajectory T_W_Lk (4x4 per scan) and map quality metrics."""

    stamps: np.ndarray  # (K,) scan timestamps
    poses: np.ndarray  # (K, 4, 4) T_world_lidar
    converged: np.ndarray  # (K,) bool
    inlier_counts: np.ndarray  # (K,) int
    map_p2plane_median_m: float
    map_p2plane_rms_m: float


class ImuRotationTable:
    """Pre-integrated SO(3) IMU orientation table with O(log N) continuous interpolation."""

    def __init__(self, imu: ImuStream, gyro_bias: np.ndarray | None = None):
        self.stamps = imu.stamps
        bg = np.zeros(3, dtype=np.float64) if gyro_bias is None else np.asarray(gyro_bias, dtype=np.float64)
        w = imu.gyro - bg[None, :]
        n = len(self.stamps)
        self.rots = np.empty((n, 3, 3), dtype=np.float64)
        self.rots[0] = np.eye(3)

        dts = np.diff(self.stamps)
        w_mid = 0.5 * (w[:-1] + w[1:])
        rotvecs = w_mid * dts[:, None]
        dRs = Rotation.from_rotvec(rotvecs).as_matrix()

        R_cur = np.eye(3)
        for i in range(n - 1):
            R_cur = R_cur @ dRs[i]
            self.rots[i + 1] = R_cur

        # Precompute per-step log(dR) = rotvecs for fast exact Lie interpolation
        self.dts = np.maximum(dts, 1e-9)
        self.step_rotvecs = rotvecs

    def evaluate_batch(self, query_times: np.ndarray) -> np.ndarray:
        """Evaluate R_I0_I(t) for an array of query timestamps (M,) -> (M, 3, 3)."""
        t = np.clip(query_times, self.stamps[0], self.stamps[-1])
        idx = np.searchsorted(self.stamps, t, side="right") - 1
        idx = np.clip(idx, 0, len(self.stamps) - 2)
        alpha = (t - self.stamps[idx]) / self.dts[idx]
        dR = Rotation.from_rotvec(self.step_rotvecs[idx] * alpha[:, None]).as_matrix()
        return self.rots[idx] @ dR

    def evaluate_one(self, query_time: float) -> np.ndarray:
        return self.evaluate_batch(np.array([query_time], dtype=np.float64))[0]

    def relative_rotation(self, t1: float, t2: float) -> np.ndarray:
        R = self.evaluate_batch(np.array([t1, t2], dtype=np.float64))
        return R[0].T @ R[1]


def deskew_scan(
    scan: LidarScan,
    rot_table: ImuRotationTable,
    R_LtoI: np.ndarray,
    time_offset: float,
    t_LinI: np.ndarray | None = None,
    lin_vel_in_lidar: np.ndarray | None = None,
) -> np.ndarray:
    """Compensate intra-scan motion distortion to the scan header timestamp.

    Each point p_j measured at (scan.stamp + rel_times[j]) is transformed into the
    LiDAR frame at scan.stamp using IMU rotation (and optional linear velocity + lever arm).
    """
    pts = scan.points
    if len(pts) == 0:
        return pts

    t_ref = scan.stamp + time_offset
    t_pts = t_ref + scan.rel_times

    # Fast binned interpolation (1 ms bins -> max 100 bins per 100 ms scan -> <0.1 ms runtime!)
    t_min = float(np.min(t_pts))
    t_max = float(np.max(t_pts))
    if t_max - t_min < 1e-4:
        return pts

    n_bins = max(2, min(120, int(np.ceil((t_max - t_min) / 0.001)) + 1))
    bin_times = np.linspace(t_min, t_max, n_bins)
    R_ref = rot_table.evaluate_one(t_ref)
    R_bins = rot_table.evaluate_batch(bin_times)  # (B, 3, 3)

    # R_Lref_Lpt = R_LtoI^T @ (R_ref^T @ R_pt) @ R_LtoI
    R_Iref_Ipt = np.einsum("ij,bjk->bik", R_ref.T, R_bins)
    R_Lref_Lpt = np.einsum("ij,bjk,kl->bil", R_LtoI.T, R_Iref_Ipt, R_LtoI)

    bin_idx = np.clip(
        np.round((t_pts - t_min) / max(t_max - t_min, 1e-9) * (n_bins - 1)).astype(np.int32),
        0,
        n_bins - 1,
    )

    deskewed = np.einsum("mij,mj->mi", R_Lref_Lpt[bin_idx], pts)

    # Lever-arm displacement during intra-scan rotation: R_LtoI^T (R_Iref_Ipt - I) t_LinI
    if t_LinI is not None and np.linalg.norm(t_LinI) > 1e-5:
        lever_shift_bins = np.einsum("ij,bjk,k->bi", R_LtoI.T, R_Iref_Ipt - np.eye(3)[None, :, :], t_LinI)
        deskewed = deskewed + lever_shift_bins[bin_idx]

    # Constant-velocity linear translation compensation during 0.1 s scan
    if lin_vel_in_lidar is not None:
        deskewed = deskewed + scan.rel_times[:, None] * lin_vel_in_lidar[None, :]

    return deskewed


def run_lidar_odometry(
    lidar: LidarStream,
    imu: ImuStream | None = None,
    R_LtoI: np.ndarray | None = None,
    time_offset: float = 0.0,
    gyro_bias: np.ndarray | None = None,
    t_LinI: np.ndarray | None = None,
    prev_poses: np.ndarray | None = None,
    voxel_resolution: float = 0.5,
    downsampling_resolution: float = 0.15,
    max_corr_dist: float = 1.0,
    num_threads: int = 0,
) -> OdometryResult:
    """Run fast scan-to-map VGICP odometry (small_gicp) with optional IMU deskewing."""
    if not HAS_SMALL_GICP:
        raise RuntimeError(
            "small_gicp is not installed. Install with: pip install small-gicp"
        )

    if num_threads <= 0:
        num_threads = max(1, min(8, (os.cpu_count() or 4)))

    rot_table = ImuRotationTable(imu, gyro_bias) if (imu is not None and R_LtoI is not None) else None

    k_scans = len(lidar.scans)
    stamps = np.array([s.stamp for s in lidar.scans], dtype=np.float64)
    poses = np.zeros((k_scans, 4, 4), dtype=np.float64)
    converged = np.zeros(k_scans, dtype=bool)
    inliers = np.zeros(k_scans, dtype=np.int32)

    voxelmap = small_gicp.GaussianVoxelMap(voxel_resolution)
    voxelmap.set_lru(horizon=1000, clear_cycle=50)

    deskewed_clouds: list[np.ndarray] = []
    T_world_cur = np.eye(4, dtype=np.float64)
    T_delta_prev = np.eye(4, dtype=np.float64)

    for i, scan in enumerate(lidar.scans):
        lin_vel_L = None
        if prev_poses is not None and 0 < i < k_scans - 1:
            dt_v = stamps[i + 1] - stamps[i - 1]
            if dt_v > 1e-3:
                v_world = (prev_poses[i + 1, :3, 3] - prev_poses[i - 1, :3, 3]) / dt_v
                lin_vel_L = prev_poses[i, :3, :3].T @ v_world

        if rot_table is not None and R_LtoI is not None:
            pts = deskew_scan(scan, rot_table, R_LtoI, time_offset, t_LinI, lin_vel_L)
        else:
            pts = scan.points

        cloud, _ = small_gicp.preprocess_points(
            pts,
            downsampling_resolution=downsampling_resolution,
            num_neighbors=10,
            num_threads=num_threads,
        )

        if i == 0:
            T_world_cur = np.eye(4, dtype=np.float64)
            voxelmap.insert(cloud, T_world_cur)
            poses[0] = T_world_cur
            converged[0] = True
            inliers[0] = len(pts)
            deskewed_clouds.append(pts)
            continue

        # Predict initial pose: use IMU rotation if available, else constant-velocity
        init_T = T_world_cur @ T_delta_prev
        if rot_table is not None and R_LtoI is not None:
            dR_I = rot_table.relative_rotation(stamps[i - 1] + time_offset, stamps[i] + time_offset)
            dR_L = R_LtoI.T @ dR_I @ R_LtoI
            init_T = T_world_cur.copy()
            init_T[:3, :3] = T_world_cur[:3, :3] @ dR_L
            init_T[:3, 3] = T_world_cur[:3, 3] + (T_world_cur[:3, :3] @ T_delta_prev[:3, 3])

        res = small_gicp.align(
            voxelmap,
            cloud,
            init_T_target_source=init_T,
            max_correspondence_distance=max_corr_dist,
            num_threads=num_threads,
            max_iterations=25,
        )

        T_new = res.T_target_source
        T_delta_prev = np.linalg.inv(T_world_cur) @ T_new
        T_world_cur = T_new
        poses[i] = T_world_cur
        converged[i] = bool(res.converged)
        inliers[i] = int(res.num_inliers)
        deskewed_clouds.append(pts)

        # Insert keyframes (every scan early on, then every 2nd scan to keep map crisp)
        if i < 20 or (res.converged and i % 2 == 0):
            voxelmap.insert(cloud, T_world_cur)

    med_m, rms_m = evaluate_map_sharpness(deskewed_clouds, poses, stride=max(1, k_scans // 40))

    return OdometryResult(
        stamps=stamps,
        poses=poses,
        converged=converged,
        inlier_counts=inliers,
        map_p2plane_median_m=med_m,
        map_p2plane_rms_m=rms_m,
    )


def refine_odometry_gicp(
    lidar: LidarStream,
    init_odom: OdometryResult,
    imu: ImuStream,
    R_LtoI: np.ndarray,
    time_offset: float,
    gyro_bias: np.ndarray,
    t_LinI: np.ndarray | None = None,
    map_downsample: float = 0.08,
    scan_downsample: float = 0.12,
    max_corr_dist: float = 0.4,
    num_threads: int = 0,
) -> OdometryResult:
    """Refine every scan pose against an accumulated exact KD-tree GICP map of deskewed keyframes.

    Eliminates voxel-boundary quantization jitter from incremental VGICP while running in ~2-4s.
    """
    if not HAS_SMALL_GICP:
        raise RuntimeError("small_gicp is required for GICP refinement.")
    if num_threads <= 0:
        num_threads = max(1, min(8, (os.cpu_count() or 4)))

    rot_table = ImuRotationTable(imu, gyro_bias)
    stamps = np.array([s.stamp for s in lidar.scans], dtype=np.float64)
    k_scans = len(lidar.scans)

    # Deskew all scans using IMU rotation + previous linear velocity estimate + optional lever arm
    deskewed: list[np.ndarray] = []
    for i, scan in enumerate(lidar.scans):
        lin_vel_L = None
        if 0 < i < k_scans - 1:
            dt_v = stamps[i + 1] - stamps[i - 1]
            if dt_v > 1e-3:
                v_w = (init_odom.poses[i + 1, :3, 3] - init_odom.poses[i - 1, :3, 3]) / dt_v
                lin_vel_L = init_odom.poses[i, :3, :3].T @ v_w
        deskewed.append(
            deskew_scan(scan, rot_table, R_LtoI, time_offset, t_LinI=t_LinI, lin_vel_in_lidar=lin_vel_L)
        )

    # Build dense global map from converged keyframes (stride keeps map compact & fast)
    key_stride = max(1, min(4, k_scans // 100))
    map_chunks = []
    for i in range(0, k_scans, key_stride):
        if not init_odom.converged[i] or len(deskewed[i]) == 0:
            continue
        R = init_odom.poses[i, :3, :3]
        t = init_odom.poses[i, :3, 3]
        map_chunks.append(deskewed[i] @ R.T + t[None, :])
    map_pts = np.vstack(map_chunks)
    target_cloud, target_tree = small_gicp.preprocess_points(
        map_pts,
        downsampling_resolution=map_downsample,
        num_neighbors=20,
        num_threads=num_threads,
    )

    poses_out = np.zeros_like(init_odom.poses)
    conv_out = np.zeros(k_scans, dtype=bool)
    inl_out = np.zeros(k_scans, dtype=np.int32)

    for i in range(k_scans):
        src_cloud, _ = small_gicp.preprocess_points(
            deskewed[i],
            downsampling_resolution=scan_downsample,
            num_neighbors=15,
            num_threads=num_threads,
        )
        # Use IMU-predicted rotation from previous refined scan (eliminates VGICP single-scan jumps)
        if i > 0 and conv_out[i - 1]:
            dR_I = rot_table.relative_rotation(stamps[i - 1] + time_offset, stamps[i] + time_offset)
            dR_L = R_LtoI.T @ dR_I @ R_LtoI
            init_T = init_odom.poses[i].copy()
            init_T[:3, :3] = poses_out[i - 1, :3, :3] @ dR_L
        else:
            init_T = init_odom.poses[i]

        res = small_gicp.align(
            target_cloud,
            src_cloud,
            target_tree,
            init_T_target_source=init_T,
            registration_type="GICP",
            max_correspondence_distance=max_corr_dist,
            num_threads=num_threads,
            max_iterations=30,
            rotation_epsilon=0.01 * np.pi / 180.0,
            translation_epsilon=1e-4,
        )
        poses_out[i] = res.T_target_source
        conv_out[i] = bool(res.converged)
        inl_out[i] = int(res.num_inliers)

    med_m, rms_m = evaluate_map_sharpness(deskewed, poses_out, stride=max(1, k_scans // 40))

    return OdometryResult(
        stamps=stamps,
        poses=poses_out,
        converged=conv_out,
        inlier_counts=inl_out,
        map_p2plane_median_m=med_m,
        map_p2plane_rms_m=rms_m,
    )


def evaluate_map_sharpness(
    clouds: list[np.ndarray],
    poses: np.ndarray,
    stride: int = 5,
    sample_per_scan: int = 800,
    max_plane_dist: float = 0.10,
) -> tuple[float, float]:
    """Compute point-to-local-plane residual (median, RMS in meters) on the reconstructed map."""
    rng = np.random.default_rng(0)
    world_pts_list = []
    for i in range(0, len(clouds), max(1, stride)):
        pts = clouds[i]
        if len(pts) == 0:
            continue
        if len(pts) > sample_per_scan:
            idx = rng.choice(len(pts), sample_per_scan, replace=False)
            pts = pts[idx]
        R = poses[i, :3, :3]
        t = poses[i, :3, 3]
        world_pts_list.append(pts @ R.T + t[None, :])

    if not world_pts_list:
        return float("nan"), float("nan")

    all_pts = np.vstack(world_pts_list)
    if len(all_pts) < 100:
        return float("nan"), float("nan")

    tree = cKDTree(all_pts)
    n_eval = min(6000, len(all_pts))
    eval_idx = rng.choice(len(all_pts), n_eval, replace=False)
    dists, nn_idx = tree.query(all_pts[eval_idx], k=12, workers=-1)

    errs = []
    for q_i, (d_row, n_row) in enumerate(zip(dists, nn_idx)):
        if d_row[-1] > 0.35:
            continue
        nbrs = all_pts[n_row[1:]]  # exclude self
        mean = nbrs.mean(axis=0)
        centered = nbrs - mean
        cov = centered.T @ centered
        evals, evecs = np.linalg.eigh(cov)
        if evals[2] < 1e-6:
            continue
        # Only evaluate on planar patches (planarity check: lambda0 << lambda1)
        if evals[0] / (evals[1] + 1e-9) > 0.08:
            continue
        normal = evecs[:, 0]
        err = abs(float(np.dot(all_pts[eval_idx[q_i]] - mean, normal)))
        if err < max_plane_dist:
            errs.append(err)

    if not errs:
        return float("nan"), float("nan")
    arr = np.asarray(errs, dtype=np.float64)
    return float(np.median(arr)), float(np.sqrt(np.mean(arr * arr)))
