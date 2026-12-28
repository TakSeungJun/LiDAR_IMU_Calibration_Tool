"""Lab-robust LiDAR-IMU spatiotemporal calibration solver.

Pipeline:
  1. Pass 1 VGICP odometry on raw scans -> global coarse + robust multi-lag Hand-Eye
     estimation of (R_LtoI, time_offset, gyro_bias).
  2. Automatic anomaly / flex / slip segment detection via sliding-window rotation
     residual MAD + gyro/LiDAR angular-rate scale consistency.
  3. Pass 2 IMU-deskewed VGICP odometry -> refined Hand-Eye on clean segments with
     formal 1-sigma covariance.
  4. Velocity-eliminated double-window IMU preintegration for (t_LinI, gravity, accel_bias)
     with robust Huber/soft-L1 loss, optional --prior-t / --fix-t, and per-axis
     observability/SNR diagnostics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .data_types import AnomalySegment, CalibResult, ImuStream, LidarStream, QualityReport
from .odometry import ImuRotationTable, OdometryResult, refine_odometry_gicp, run_lidar_odometry


def _rot_to_euler_zyx_deg(R: np.ndarray) -> np.ndarray:
    sy = max(-1.0, min(1.0, -float(R[2, 0])))
    pitch = math.degrees(math.asin(sy))
    roll = math.degrees(math.atan2(float(R[2, 1]), float(R[2, 2])))
    yaw = math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0])))
    return np.array([roll, pitch, yaw], dtype=np.float64)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def _kabsch_so3(src_vecs: np.ndarray, dst_vecs: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Solve R in SO(3) maximizing sum_i w_i * dst_i^T R src_i (i.e. dst ~ R @ src)."""
    if weights is None:
        H = src_vecs.T @ dst_vecs
    else:
        H = (src_vecs * weights[:, None]).T @ dst_vecs
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    return R


def _median_scan_dt(stamps: np.ndarray) -> float:
    """Estimate typical inter-scan period (seconds), clamped to [0.01, 0.5]."""
    if len(stamps) < 2:
        return 0.1
    dts = np.diff(stamps)
    pos = dts[dts > 1e-4]
    if len(pos) == 0:
        return 0.1
    return float(np.clip(np.median(pos), 0.01, 0.5))


def _resolve_rotation_lags(stamps: np.ndarray, lags: tuple[int, ...] | None) -> tuple[int, ...]:
    """Return scan-index lags targeting (0.10 s, 0.20 s, 0.40 s) plus lag 1 for any LiDAR Hz."""
    if lags is not None:
        return lags
    dt_med = _median_scan_dt(stamps)
    chosen = {1}
    for target_s in (0.10, 0.20, 0.40):
        chosen.add(max(1, int(round(target_s / dt_med))))
    return tuple(sorted(chosen))


def _resolve_preint_window_steps(
    stamps: np.ndarray,
    window_steps: tuple[int, ...] | None,
    window_durations_s: tuple[float, ...] = (0.3, 0.5, 0.8),
) -> tuple[int, ...]:
    """Return scan-index half-windows targeting physical durations (s) independent of LiDAR Hz."""
    if window_steps is not None:
        return window_steps
    dt_med = _median_scan_dt(stamps)
    return tuple(sorted({max(1, int(round(dur / dt_med))) for dur in window_durations_s}))


def _extract_rotation_pairs(
    odom: OdometryResult,
    imu: ImuStream,
    lags: tuple[int, ...] | None = None,
    valid_scan_mask: np.ndarray | None = None,
    min_rot_rad: float = 0.015,
    max_time_margin: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build multi-lag LiDAR rotation pairs (t1, t2, dR_L, phi_L)."""
    stamps = odom.stamps
    poses = odom.poses
    k_scans = len(stamps)
    dt_med = _median_scan_dt(stamps)
    use_lags = _resolve_rotation_lags(stamps, lags)
    t_lo = imu.stamps[0] + max_time_margin
    t_hi = imu.stamps[-1] - max_time_margin

    if valid_scan_mask is None:
        valid_scan_mask = odom.converged.copy()
    else:
        valid_scan_mask = valid_scan_mask & odom.converged

    t1_list, t2_list, dR_list, phi_list = [], [], [], []
    for lag in use_lags:
        max_dt = lag * max(dt_med * 2.5, 0.12) + 0.15
        for i in range(k_scans - lag):
            j = i + lag
            if not (valid_scan_mask[i] and valid_scan_mask[j]):
                continue
            if not np.all(valid_scan_mask[i : j + 1]):
                continue
            if stamps[i] < t_lo or stamps[j] > t_hi:
                continue
            dt = stamps[j] - stamps[i]
            if dt <= 0.005 or dt > max_dt:
                continue
            dR = poses[i, :3, :3].T @ poses[j, :3, :3]
            phi = Rotation.from_matrix(dR).as_rotvec()
            if np.linalg.norm(phi) < min_rot_rad:
                continue
            t1_list.append(stamps[i])
            t2_list.append(stamps[j])
            dR_list.append(dR)
            phi_list.append(phi)

    if len(t1_list) < 10:
        raise RuntimeError(
            f"Insufficient rotational excitation: only {len(t1_list)} valid rotation pairs found. "
            "Rotate the sensor rig across Roll, Pitch, and Yaw."
        )
    return (
        np.asarray(t1_list, dtype=np.float64),
        np.asarray(t2_list, dtype=np.float64),
        np.asarray(dR_list, dtype=np.float64),
        np.asarray(phi_list, dtype=np.float64),
    )


def solve_rotation_and_time_offset(
    odom: OdometryResult,
    imu: ImuStream,
    valid_scan_mask: np.ndarray | None = None,
    max_time_offset: float = 0.25,
    init_R: np.ndarray | None = None,
    init_to: float | None = None,
    init_bg: np.ndarray | None = None,
) -> dict:
    """Coarse global sweep + robust nonlinear SO(3) refinement of (R_LtoI, time_offset, gyro_bias)."""
    t1, t2, dR_L, phi_L = _extract_rotation_pairs(
        odom,
        imu,
        lags=None,
        valid_scan_mask=valid_scan_mask,
        max_time_margin=max_time_offset + 0.05,
    )
    bg0 = (
        np.zeros(3, dtype=np.float64)
        if init_bg is None
        else np.asarray(init_bg, dtype=np.float64)
    )
    if init_bg is None and imu.static_gyro_bias is not None:
        bg0 = imu.static_gyro_bias.copy()

    # Step 1: Global coarse sweep over time offset using trimmed Kabsch SVD
    sweep_offsets_ms: list[float] | None = None
    sweep_costs_deg: list[float] | None = None
    if init_R is None or init_to is None:
        rot_table0 = ImuRotationTable(imu, bg0)
        best_cost = float("inf")
        best_R = np.eye(3)
        best_to = 0.0
        sweep_offsets_ms = []
        sweep_costs_deg = []
        for cand_to in np.linspace(-max_time_offset, max_time_offset, 51):
            R1 = rot_table0.evaluate_batch(t1 + cand_to)
            R2 = rot_table0.evaluate_batch(t2 + cand_to)
            dR_I = np.einsum("nji,njk->nik", R1, R2)
            phi_I = Rotation.from_matrix(dR_I).as_rotvec()

            # 2-step IRLS Huber Kabsch so outlier segments do not skew global init
            R_est = _kabsch_so3(phi_L, phi_I)
            for _ in range(2):
                err = np.linalg.norm((phi_L @ R_est.T) - phi_I, axis=1)
                med = max(float(np.median(err)), 1e-3)
                w = np.minimum(1.0, (2.0 * med) / np.maximum(err, 1e-9))
                R_est = _kabsch_so3(phi_L, phi_I, weights=w)

            err = np.linalg.norm((phi_L @ R_est.T) - phi_I, axis=1)
            # Trimmed median + lower-70% mean cost for global outlier immunity
            k70 = max(5, int(0.7 * len(err)))
            cost = float(np.mean(np.partition(err, k70)[:k70]))
            sweep_offsets_ms.append(round(float(cand_to) * 1000.0, 3))
            sweep_costs_deg.append(round(math.degrees(cost), 4))
            if cost < best_cost:
                best_cost = cost
                best_R = R_est
                best_to = float(cand_to)
        R0 = best_R
        to0 = best_to
    else:
        R0 = init_R.copy()
        to0 = float(init_to)

    # Pre-split lag weights: weight inversely by sqrt(dt) so 0.1s and 0.4s pairs balance well
    pair_dts = t2 - t1
    pair_weights = 1.0 / np.sqrt(np.maximum(pair_dts, 0.05))

    # Step 2: Nonlinear joint optimization of [delta_rotvec(3), time_offset(1), gyro_bias(3)]
    # Uses exact integrated IMU rotations; fast enough (<0.3s total) with vectorized evaluation.
    def residuals_fn(params: np.ndarray) -> np.ndarray:
        dtheta = params[0:3]
        to = float(params[3])
        bg = params[4:7]

        R_LI = R0 @ Rotation.from_rotvec(dtheta).as_matrix()
        rot_tab = ImuRotationTable(imu, bg)
        R1 = rot_tab.evaluate_batch(t1 + to)
        R2 = rot_tab.evaluate_batch(t2 + to)
        dR_I = np.einsum("nji,njk->nik", R1, R2)

        # Predicted IMU delta rotation from LiDAR: R_LI @ dR_L @ R_LI^T
        dR_pred = np.einsum("ij,njk,lk->nil", R_LI, dR_L, R_LI)
        # Geodesic SO(3) residual: log(dR_I^T @ dR_pred)
        dR_err = np.einsum("nji,njk->nik", dR_I, dR_pred)
        r_vec = Rotation.from_matrix(dR_err).as_rotvec()
        return (r_vec * pair_weights[:, None]).ravel()

    x0 = np.array([0.0, 0.0, 0.0, to0, bg0[0], bg0[1], bg0[2]], dtype=np.float64)
    lb = np.array([-np.pi, -np.pi, -np.pi, -max_time_offset, -0.2, -0.2, -0.2], dtype=np.float64)
    ub = np.array([np.pi, np.pi, np.pi, max_time_offset, 0.2, 0.2, 0.2], dtype=np.float64)

    sol = least_squares(
        residuals_fn,
        x0,
        bounds=(lb, ub),
        loss="soft_l1",
        f_scale=0.015,
        xtol=1e-9,
        ftol=1e-9,
        max_nfev=80,
    )

    R_opt = R0 @ Rotation.from_rotvec(sol.x[0:3]).as_matrix()
    to_opt = float(sol.x[3])
    bg_opt = sol.x[4:7].copy()

    # Compute formal 1-sigma covariance from Jacobian at optimum
    J = sol.jac
    res_unweighted = residuals_fn(sol.x).reshape(-1, 3) / pair_weights[:, None]
    err_deg = np.degrees(np.linalg.norm(res_unweighted, axis=1))
    # Robust residual scale estimate (MAD)
    sigma_res = 1.4826 * float(np.median(np.abs(sol.fun)))
    dof = max(1, len(sol.fun) - len(sol.x))
    try:
        JTJ = J.T @ J
        cov = np.linalg.pinv(JTJ) * (sigma_res ** 2)
        rot_std_deg = np.degrees(np.sqrt(np.maximum(np.diag(cov[:3, :3]), 0.0)))
        to_std_ms = float(math.sqrt(max(cov[3, 3], 0.0)) * 1000.0)
    except Exception:
        rot_std_deg = np.array([float("nan")] * 3)
        to_std_ms = float("nan")

    # Compute lag-1 consecutive scan residuals for reporting & anomaly detection
    dt_med = _median_scan_dt(odom.stamps)
    lag1_mask = pair_dts < 1.6 * dt_med
    if np.any(lag1_mask):
        lag1_deg = err_deg[lag1_mask]
    else:
        lag1_deg = err_deg

    return {
        "R_LtoI": R_opt,
        "time_offset": to_opt,
        "gyro_bias": bg_opt,
        "rot_rms_deg": float(np.sqrt(np.mean(lag1_deg ** 2))),
        "rot_median_deg": float(np.median(lag1_deg)),
        "rot_std_deg": rot_std_deg,
        "time_offset_std_ms": to_std_ms,
        "num_pairs": len(t1),
        "sweep_offsets_ms": sweep_offsets_ms,
        "sweep_costs_deg": sweep_costs_deg,
    }


def compute_diagnostic_traces(
    odom: OdometryResult,
    imu: ImuStream,
    R_LtoI: np.ndarray,
    time_offset: float,
    gyro_bias: np.ndarray,
    valid_scan_mask: np.ndarray,
    max_time_offset: float = 0.25,
    sweep_pass1: dict | None = None,
    max_trace_points: int = 1200,
) -> dict:
    """Compute lightweight diagnostic traces (<20 ms) for HTML visual inspection.

    Produces:
      - ``gyro_trace``: per-step LiDAR angular velocity vs calibrated IMU angular velocity
        ``R_LtoI^T (omega_IMU - b_g)`` evaluated at ``t + dt``, plus geodesic rotation residual (deg).
      - ``sweep_refined``: global time-offset cost curve evaluated on the refined deskewed trajectory.
      - ``sweep_pass1``: optional Pass 1 coarse Kabsch sweep curve for comparison.
    """
    rot_tab = ImuRotationTable(imu, gyro_bias)
    stamps = odom.stamps
    poses = odom.poses
    k_scans = len(stamps)

    t_lo = float(imu.stamps[0]) + abs(time_offset) + 0.02
    t_hi = float(imu.stamps[-1]) - abs(time_offset) - 0.02
    dt_med = _median_scan_dt(stamps)
    max_step_dt = max(0.35, 3.0 * dt_med)

    idx_list: list[int] = []
    for i in range(k_scans - 1):
        if not (odom.converged[i] and odom.converged[i + 1]):
            continue
        if stamps[i] < t_lo or stamps[i + 1] > t_hi:
            continue
        dt = float(stamps[i + 1] - stamps[i])
        if 0.005 < dt <= max_step_dt:
            idx_list.append(i)

    gyro_trace: dict = {
        "t_s": [],
        "lidar_wx": [],
        "lidar_wy": [],
        "lidar_wz": [],
        "imu_wx": [],
        "imu_wy": [],
        "imu_wz": [],
        "rot_err_deg": [],
        "used": [],
    }

    if idx_list:
        idx = np.asarray(idx_list, dtype=np.int32)
        t_a = stamps[idx]
        t_b = stamps[idx + 1]
        dts = t_b - t_a
        t_mid = 0.5 * (t_a + t_b)

        dR_L = np.einsum("nji,njk->nik", poses[idx, :3, :3], poses[idx + 1, :3, :3])
        R1 = rot_tab.evaluate_batch(t_a + time_offset)
        R2 = rot_tab.evaluate_batch(t_b + time_offset)
        dR_I = np.einsum("nji,njk->nik", R1, R2)

        phi_L = Rotation.from_matrix(dR_L).as_rotvec()
        phi_I = Rotation.from_matrix(dR_I).as_rotvec()

        w_L = phi_L / dts[:, None]
        # R_LtoI^T @ (omega_IMU - b_g) for row vectors is w_I @ R_LtoI
        w_I_in_L = (phi_I / dts[:, None]) @ R_LtoI

        dR_pred = np.einsum("ij,njk,lk->nil", R_LtoI, dR_L, R_LtoI)
        dR_err = np.einsum("nji,njk->nik", dR_I, dR_pred)
        rot_err_deg = np.degrees(np.linalg.norm(Rotation.from_matrix(dR_err).as_rotvec(), axis=1))
        used = valid_scan_mask[idx] & valid_scan_mask[idx + 1]

        stride = max(1, int(math.ceil(len(t_mid) / max(1, max_trace_points))))
        sl = slice(None, None, stride)
        gyro_trace = {
            "t_s": np.round(t_mid[sl], 4).tolist(),
            "lidar_wx": np.round(w_L[sl, 0], 5).tolist(),
            "lidar_wy": np.round(w_L[sl, 1], 5).tolist(),
            "lidar_wz": np.round(w_L[sl, 2], 5).tolist(),
            "imu_wx": np.round(w_I_in_L[sl, 0], 5).tolist(),
            "imu_wy": np.round(w_I_in_L[sl, 1], 5).tolist(),
            "imu_wz": np.round(w_I_in_L[sl, 2], 5).tolist(),
            "rot_err_deg": np.round(rot_err_deg[sl], 4).tolist(),
            "used": [bool(v) for v in used[sl]],
        }

    # Evaluate fast refined time-offset sweep curve across [-max_time_offset, +max_time_offset]
    sweep_refined: dict | None = None
    try:
        t1, t2, _dR_L_pairs, phi_L_pairs = _extract_rotation_pairs(
            odom,
            imu,
            lags=None,
            valid_scan_mask=valid_scan_mask,
            max_time_margin=max_time_offset + 0.05,
        )
        grid = np.linspace(-max_time_offset, max_time_offset, 61)
        if not np.any(np.isclose(grid, time_offset, atol=1e-4)):
            grid = np.sort(np.append(grid, time_offset))

        phi_L_in_I = phi_L_pairs @ R_LtoI.T
        k70 = max(5, int(0.7 * len(phi_L_pairs)))
        offsets_ms = []
        costs_deg = []
        for cand_to in grid:
            R1_s = rot_tab.evaluate_batch(t1 + float(cand_to))
            R2_s = rot_tab.evaluate_batch(t2 + float(cand_to))
            dR_I_s = np.einsum("nji,njk->nik", R1_s, R2_s)
            phi_I_s = Rotation.from_matrix(dR_I_s).as_rotvec()
            err = np.linalg.norm(phi_L_in_I - phi_I_s, axis=1)
            cost_rad = float(np.mean(np.partition(err, k70)[:k70]))
            offsets_ms.append(round(float(cand_to) * 1000.0, 3))
            costs_deg.append(round(math.degrees(cost_rad), 4))
        sweep_refined = {"offsets_ms": offsets_ms, "costs_deg": costs_deg}
    except Exception:
        sweep_refined = None

    out: dict = {
        "gyro_trace": gyro_trace,
        "sweep_refined": sweep_refined,
    }
    if sweep_pass1 is not None:
        out["sweep_pass1"] = sweep_pass1
    return out


def detect_anomalous_segments(
    odom: OdometryResult,
    imu: ImuStream,
    R_LtoI: np.ndarray,
    time_offset: float,
    gyro_bias: np.ndarray,
    window_s: float = 2.0,
    pad_s: float = 0.5,
) -> tuple[np.ndarray, list[AnomalySegment]]:
    """Detect non-rigid / mount-flex / odometry-slip segments via sliding-window diagnostics.

    Returns:
        valid_scan_mask: (K,) bool mask of clean scans
        anomalies: list of merged AnomalySegment summaries
    """
    stamps = odom.stamps
    poses = odom.poses
    k_scans = len(stamps)
    rot_tab = ImuRotationTable(imu, gyro_bias)

    t_lo = imu.stamps[0] + abs(time_offset) + 0.05
    t_hi = imu.stamps[-1] - abs(time_offset) - 0.05
    dt_med = _median_scan_dt(stamps)
    max_step_dt = max(0.35, 3.0 * dt_med)

    scan_err_deg = np.full(k_scans, np.nan, dtype=np.float64)
    w_lidar_norm = np.zeros(k_scans, dtype=np.float64)
    w_imu_norm = np.zeros(k_scans, dtype=np.float64)

    for i in range(k_scans - 1):
        if not (odom.converged[i] and odom.converged[i + 1]):
            continue
        if stamps[i] < t_lo or stamps[i + 1] > t_hi:
            continue
        dt = stamps[i + 1] - stamps[i]
        if dt <= 0.005 or dt > max_step_dt:
            continue
        dR_L = poses[i, :3, :3].T @ poses[i + 1, :3, :3]
        dR_I = rot_tab.relative_rotation(stamps[i] + time_offset, stamps[i + 1] + time_offset)
        dR_pred = R_LtoI @ dR_L @ R_LtoI.T
        err = np.linalg.norm(Rotation.from_matrix(dR_I.T @ dR_pred).as_rotvec())
        scan_err_deg[i] = math.degrees(err)
        w_lidar_norm[i] = float(np.linalg.norm(Rotation.from_matrix(dR_L).as_rotvec()) / dt)
        w_imu_norm[i] = float(np.linalg.norm(Rotation.from_matrix(dR_I).as_rotvec()) / dt)

    # Evaluate sliding 2-second windows (step 1.0s)
    t_start_all = float(stamps[0])
    t_end_all = float(stamps[-1])
    win_records = []
    cur = t_start_all
    while cur + 0.5 * window_s < t_end_all:
        w_end = min(t_end_all, cur + window_s)
        idx = np.where((stamps >= cur) & (stamps < w_end) & np.isfinite(scan_err_deg))[0]
        if len(idx) >= 5:
            rms_deg = float(np.sqrt(np.mean(scan_err_deg[idx] ** 2)))
            # Scale mismatch on active-rotation steps (|w_lidar| > 0.25 rad/s)
            act = idx[w_lidar_norm[idx] > 0.25]
            if len(act) >= 4:
                scale = float(
                    np.dot(w_lidar_norm[act], w_imu_norm[act])
                    / max(float(np.dot(w_lidar_norm[act], w_lidar_norm[act])), 1e-9)
                )
                scale_mismatch_pct = (scale - 1.0) * 100.0
            else:
                scale_mismatch_pct = 0.0
            win_records.append((cur, w_end, rms_deg, scale_mismatch_pct))
        cur += window_s * 0.5

    if len(win_records) < 4:
        return odom.converged.copy(), []

    all_rms = np.array([w[2] for w in win_records], dtype=np.float64)
    med_rms = float(np.median(all_rms))
    mad_rms = 1.4826 * float(np.median(np.abs(all_rms - med_rms)))
    rms_thresh = max(0.35, med_rms + 3.5 * max(mad_rms, 0.03), 2.3 * med_rms)

    flagged = []
    for ws, we, rms_deg, sm_pct in win_records:
        reasons = []
        if rms_deg > rms_thresh:
            reasons.append(f"rot_rms={rms_deg:.2f}deg > {rms_thresh:.2f}deg")
        if abs(sm_pct) > 4.5 and rms_deg > max(0.25, 1.5 * med_rms):
            reasons.append(f"gyro/lidar scale={sm_pct:+.1f}%")
        if reasons:
            flagged.append((ws, we, rms_deg, sm_pct, "; ".join(reasons)))

    # Merge overlapping / contiguous flagged windows
    merged: list[AnomalySegment] = []
    for ws, we, rms_deg, sm_pct, reason in flagged:
        if merged and ws <= merged[-1].t_end + 1.0:
            prev = merged[-1]
            prev.t_end = max(prev.t_end, we)
            if rms_deg > prev.rot_rms_deg:
                prev.rot_rms_deg = rms_deg
                prev.reason = reason
            if abs(sm_pct) > abs(prev.scale_mismatch_pct):
                prev.scale_mismatch_pct = sm_pct
        else:
            merged.append(
                AnomalySegment(
                    t_start=ws,
                    t_end=we,
                    rot_rms_deg=rms_deg,
                    median_rot_rms_deg=med_rms,
                    scale_mismatch_pct=sm_pct,
                    reason=reason,
                )
            )

    valid_mask = odom.converged.copy()
    for seg in merged:
        bad = (stamps >= seg.t_start - pad_s) & (stamps <= seg.t_end + pad_s)
        valid_mask[bad] = False

    # Safety guard: never drop more than 60% of converged scans
    if valid_mask.sum() < 0.4 * max(1, int(odom.converged.sum())):
        return odom.converged.copy(), []

    return valid_mask, merged


def _preintegrate_interval_world(
    imu: ImuStream,
    rot_tab: ImuRotationTable,
    t_a: float,
    t_b: float,
    R_W_Ia: np.ndarray,
    time_offset: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate R_W_I(tau) * a_raw(tau) over [t_a, t_b] using trapezoidal/midpoint rule.

    Returns: (alpha, beta, J_alpha, J_beta) where:
        p_I(t_b) = p_I(t_a) + v_I(t_a)*T + 0.5*g_W*T^2 + alpha - J_alpha @ b_a
        v_I(t_b) = v_I(t_a) + g_W*T + beta - J_beta @ b_a
    """
    ta_imu = t_a + time_offset
    tb_imu = t_b + time_offset

    # Gather IMU timestamps strictly inside (ta_imu, tb_imu) plus exact endpoints
    i0 = int(np.searchsorted(imu.stamps, ta_imu, side="right"))
    i1 = int(np.searchsorted(imu.stamps, tb_imu, side="left"))

    t_grid = np.concatenate([[ta_imu], imu.stamps[i0:i1], [tb_imu]])
    # Linearly interpolate accel at exact endpoints
    a_grid = np.empty((len(t_grid), 3), dtype=np.float64)
    for ax in range(3):
        a_grid[:, ax] = np.interp(t_grid, imu.stamps, imu.accel[:, ax])

    # Evaluate R_W_I(tau) = R_W_Ia @ R_tab(ta_imu)^T @ R_tab(tau)
    R_tab_grid = rot_tab.evaluate_batch(t_grid)
    R_anchor = R_W_Ia @ R_tab_grid[0].T
    R_W_grid = np.einsum("ij,njk->nik", R_anchor, R_tab_grid)

    dts = np.diff(t_grid)
    alpha = np.zeros(3, dtype=np.float64)
    beta = np.zeros(3, dtype=np.float64)
    J_alpha = np.zeros((3, 3), dtype=np.float64)
    J_beta = np.zeros((3, 3), dtype=np.float64)

    for k in range(len(dts)):
        dt = float(dts[k])
        if dt <= 0.0:
            continue
        R_mid = 0.5 * (R_W_grid[k] + R_W_grid[k + 1])
        a_W_mid = 0.5 * (R_W_grid[k] @ a_grid[k] + R_W_grid[k + 1] @ a_grid[k + 1])
        alpha += beta * dt + 0.5 * a_W_mid * (dt * dt)
        beta += a_W_mid * dt
        J_alpha += J_beta * dt + 0.5 * R_mid * (dt * dt)
        J_beta += R_mid * dt

    return alpha, beta, J_alpha, J_beta


def _gravity_basis(g_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal tangent basis (b1, b2) orthogonal to unit vector g_hat."""
    g_hat = g_vec / max(float(np.linalg.norm(g_vec)), 1e-9)
    ref = np.array([1.0, 0.0, 0.0]) if abs(g_hat[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    b1 = np.cross(g_hat, ref)
    b1 /= np.linalg.norm(b1)
    b2 = np.cross(g_hat, b1)
    return b1, b2


def solve_translation_gravity_bias(
    odom: OdometryResult,
    imu: ImuStream,
    R_LtoI: np.ndarray,
    time_offset: float,
    gyro_bias: np.ndarray,
    valid_scan_mask: np.ndarray,
    gravity_norm: float = 9.81,
    prior_t: np.ndarray | None = None,
    prior_t_sigma: float = 0.03,
    fix_t: np.ndarray | None = None,
    window_steps: tuple[int, ...] | None = None,
    window_durations_s: tuple[float, ...] = (0.3, 0.5, 0.8),
) -> dict:
    """Solve (t_LinI, gravity_W, accel_bias) via velocity-eliminated double-window preintegration."""
    stamps = odom.stamps
    poses = odom.poses
    k_scans = len(stamps)
    dt_med = _median_scan_dt(stamps)
    use_window_steps = _resolve_preint_window_steps(stamps, window_steps, window_durations_s)
    rot_tab = ImuRotationTable(imu, gyro_bias)

    t_lo = imu.stamps[0] + abs(time_offset) + 0.05
    t_hi = imu.stamps[-1] - abs(time_offset) - 0.05

    # Build linear velocity-eliminated equations:
    #   A_p @ t_LinI + A_g @ g_W + A_ba @ b_a = rhs
    # where A_p = -((R_b - R_m)/T2 - (R_m - R_a)/T1)
    #       A_g = -0.5*(T1 + T2)*I
    #       A_ba = J_alpha2/T2 + J_beta1 - J_alpha1/T1
    #       rhs = (alpha2/T2 + beta1 - alpha1/T1) - ((p_Lb - p_Lm)/T2 - (p_Lm - p_La)/T1)
    A_p_list, A_g_list, A_ba_list, rhs_list, weight_list = [], [], [], [], []
    lever_accel_signals = []

    for step in use_window_steps:
        stride = max(1, step // 2)
        for i in range(0, k_scans - 2 * step, stride):
            m = i + step
            j = i + 2 * step
            if not np.all(valid_scan_mask[i : j + 1]):
                continue
            ta, tm, tb = float(stamps[i]), float(stamps[m]), float(stamps[j])
            if ta < t_lo or tb > t_hi:
                continue
            T1 = tm - ta
            T2 = tb - tm
            if T1 < 0.15 or T2 < 0.15 or T1 > 1.5 or T2 > 1.5:
                continue

            R_W_Ia = poses[i, :3, :3] @ R_LtoI.T
            R_W_Im = poses[m, :3, :3] @ R_LtoI.T
            R_W_Ib = poses[j, :3, :3] @ R_LtoI.T
            p_La = poses[i, :3, 3]
            p_Lm = poses[m, :3, 3]
            p_Lb = poses[j, :3, 3]

            alpha1, beta1, J_a1, J_b1 = _preintegrate_interval_world(
                imu, rot_tab, ta, tm, R_W_Ia, time_offset
            )
            alpha2, beta2, J_a2, J_b2 = _preintegrate_interval_world(
                imu, rot_tab, tm, tb, R_W_Im, time_offset
            )

            A_p = -((R_W_Ib - R_W_Im) / T2 - (R_W_Im - R_W_Ia) / T1)
            A_g = -0.5 * (T1 + T2) * np.eye(3)
            A_ba = (J_a2 / T2) + J_b1 - (J_a1 / T1)
            rhs = (
                ((alpha2 / T2) + beta1 - (alpha1 / T1))
                - ((p_Lb - p_Lm) / T2 - (p_Lm - p_La) / T1)
            )

            # Convert from velocity residual (m/s) to equivalent acceleration residual (m/s^2)
            # by dividing by 0.5*(T1 + T2) so all window widths share uniform m/s^2 units!
            T_eff = 0.5 * (T1 + T2)
            A_p_list.append(A_p / T_eff)
            A_g_list.append(A_g / T_eff)
            A_ba_list.append(A_ba / T_eff)
            rhs_list.append(rhs / T_eff)
            weight_list.append(1.0)
            # Track how much acceleration excitation per unit lever arm exists along each IMU axis
            lever_accel_signals.append(np.linalg.norm(A_p / T_eff, axis=0))

    if len(rhs_list) < 10:
        raise RuntimeError(
            f"Too few clean double-window intervals ({len(rhs_list)}) for translation/gravity solve."
        )

    A_p_all = np.vstack(A_p_list)  # (3M, 3)
    A_g_all = np.vstack(A_g_list)  # (3M, 3)
    A_ba_all = np.vstack(A_ba_list)  # (3M, 3)
    rhs_all = np.concatenate(rhs_list)  # (3M,)

    # Initial rough gravity direction from unconstrained linear LS (with t=0, b_a=0)
    g0, _, _, _ = np.linalg.lstsq(A_g_all, rhs_all, rcond=None)
    g0_norm = float(np.linalg.norm(g0))
    if g0_norm < 1.0:
        g0 = np.array([0.0, 0.0, -gravity_norm])
    else:
        g0 = g0 * (gravity_norm / g0_norm)

    # First estimate data noise sigma_a via robust unconstrained fit (fixed g_norm)
    b1_0, b2_0 = _gravity_basis(g0)

    def _unpack_g(g_ang: np.ndarray, g_ref: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
        rotvec = g_ang[0] * b1 + g_ang[1] * b2
        return Rotation.from_rotvec(rotvec).as_matrix() @ g_ref

    # First pass unconstrained (or prior-free) to measure data residual scale & true data observability
    def res_free(x: np.ndarray) -> np.ndarray:
        t_est = x[0:3]
        g_W = _unpack_g(x[3:5], g0, b1_0, b2_0)
        b_a = x[5:8]
        return A_p_all @ t_est + A_g_all @ g_W + A_ba_all @ b_a - rhs_all

    x_init = np.zeros(8, dtype=np.float64)
    if prior_t is not None:
        x_init[0:3] = prior_t
    elif fix_t is not None:
        x_init[0:3] = fix_t

    sol_free = least_squares(res_free, x_init, loss="soft_l1", f_scale=0.15, xtol=1e-10, ftol=1e-10)
    r_free = sol_free.fun
    # Robust m/s^2 residual scale (MAD)
    sigma_acc = max(1.4826 * float(np.median(np.abs(r_free))), 0.03)
    acc_rms = float(np.sqrt(np.mean(r_free ** 2)))

    # Data-only formal 1-sigma uncertainty for translation (always computed on unconstrained data J!)
    # Account for overlapping multi-window correlation (~1 independent interval per 0.5 s)
    n_unique_scans = max(1, int(valid_scan_mask.sum()))
    n_indep = max(n_unique_scans * dt_med / 0.5, 1.0)
    overlap_factor = max(1.0, len(rhs_list) / n_indep)
    try:
        J_free = sol_free.jac
        cov_free = np.linalg.pinv(J_free.T @ J_free) * (sigma_acc ** 2) * overlap_factor
        trans_std_m = np.sqrt(np.maximum(np.diag(cov_free[:3, :3]), 0.0))
    except Exception:
        trans_std_m = np.array([float("nan")] * 3)

    # Lever-arm SNR proxy for a typical 5 cm lever arm: (RMS_lever_accel * 0.05 m) / sigma_acc
    lever_rms_per_m = np.sqrt(np.mean(np.square(np.asarray(lever_accel_signals)), axis=0))
    trans_snr = (lever_rms_per_m * 0.05) / max(sigma_acc, 1e-6)

    # Now solve final mode: "fixed", "prior", or "free"
    if fix_t is not None:
        trans_mode = "fixed"
        t_fixed = np.asarray(fix_t, dtype=np.float64)

        def res_fixed(x: np.ndarray) -> np.ndarray:
            g_W = _unpack_g(x[0:2], g0, b1_0, b2_0)
            b_a = x[2:5]
            return A_p_all @ t_fixed + A_g_all @ g_W + A_ba_all @ b_a - rhs_all

        sol = least_squares(res_fixed, sol_free.x[3:8], loss="soft_l1", f_scale=2.0 * sigma_acc)
        t_opt = t_fixed
        g_opt = _unpack_g(sol.x[0:2], g0, b1_0, b2_0)
        ba_opt = sol.x[2:5].copy()
        acc_rms = float(np.sqrt(np.mean(sol.fun ** 2)))
    elif prior_t is not None:
        trans_mode = "prior"
        p_prior = np.asarray(prior_t, dtype=np.float64)
        # Scale prior weight by sqrt(overlap_factor) * sigma_acc / prior_t_sigma
        w_prior = math.sqrt(overlap_factor) * sigma_acc / max(prior_t_sigma, 1e-4)

        def res_prior(x: np.ndarray) -> np.ndarray:
            t_est = x[0:3]
            g_W = _unpack_g(x[3:5], g0, b1_0, b2_0)
            b_a = x[5:8]
            data_r = A_p_all @ t_est + A_g_all @ g_W + A_ba_all @ b_a - rhs_all
            prior_r = w_prior * (t_est - p_prior)
            return np.concatenate([data_r, prior_r])

        sol = least_squares(res_prior, sol_free.x, loss="soft_l1", f_scale=2.0 * sigma_acc)
        t_opt = sol.x[0:3].copy()
        g_opt = _unpack_g(sol.x[3:5], g0, b1_0, b2_0)
        ba_opt = sol.x[5:8].copy()
        data_res = res_free(sol.x)
        acc_rms = float(np.sqrt(np.mean(data_res ** 2)))
    else:
        trans_mode = "free"
        sol = least_squares(res_free, sol_free.x, loss="soft_l1", f_scale=2.0 * sigma_acc)
        t_opt = sol.x[0:3].copy()
        g_opt = _unpack_g(sol.x[3:5], g0, b1_0, b2_0)
        ba_opt = sol.x[5:8].copy()
        acc_rms = float(np.sqrt(np.mean(sol.fun ** 2)))

    return {
        "t_LinI": t_opt,
        "gravity_W": g_opt,
        "accel_bias": ba_opt,
        "trans_std_cm": trans_std_m * 100.0,
        "trans_snr": trans_snr,
        "trans_mode": trans_mode,
        "accel_rms": acc_rms,
        "t_free_estimate": sol_free.x[0:3].copy(),
        "num_windows": len(rhs_list),
    }


def calibrate_lidar_imu(
    lidar: LidarStream,
    imu: ImuStream,
    lidar_topic: str = "/velodyne_points",
    imu_topic: str = "/imu",
    voxel_resolution: float = 0.5,
    downsampling_resolution: float = 0.15,
    max_time_offset: float = 0.25,
    gravity_norm: float = 9.81,
    prior_t: np.ndarray | None = None,
    prior_t_sigma: float = 0.03,
    fix_t: np.ndarray | None = None,
    auto_reject_anomalies: bool = True,
    verbose: bool = True,
) -> CalibResult:
    """Full end-to-end lab-robust LiDAR-IMU spatiotemporal calibration."""
    log = print if verbose else (lambda *args, **kwargs: None)

    # Guard for direct Python API callers passing raw g-unit IMU streams without clean_imu_samples()
    if not imu.accel_unit_scaled and len(imu.accel) > 0:
        med_acc_norm = float(np.median(np.linalg.norm(imu.accel, axis=1)))
        if 0.5 <= med_acc_norm <= 2.0:
            imu = replace(
                imu,
                accel=imu.accel * float(gravity_norm),
                accel_unit_scaled=True,
                accel_scale_factor=float(gravity_norm),
            )
            log(
                f"[WARN] Detected g-unit IMU acceleration (median |a|={med_acc_norm:.3f} g); "
                f"scaled by {gravity_norm:.2f} to m/s^2."
            )

    total_dur = float(lidar.scans[-1].stamp - lidar.scans[0].stamp)
    mean_rel_time = float(
        np.mean([float(np.mean(s.rel_times)) for s in lidar.scans if len(s.rel_times) > 0])
    )

    log(
        f"[1/4] Running Pass 1 VGICP LiDAR odometry ({len(lidar.scans)} scans, {total_dur:.1f}s)..."
    )
    odom1 = run_lidar_odometry(
        lidar,
        voxel_resolution=voxel_resolution,
        downsampling_resolution=downsampling_resolution,
    )
    log(
        f"      Pass 1 map sharpness: median={odom1.map_p2plane_median_m*100:.2f} cm, "
        f"RMS={odom1.map_p2plane_rms_m*100:.2f} cm"
    )

    log("[2/4] Global Hand-Eye rotation & time-offset initialization (midpoint-corrected)...")
    # Raw (undeskewed) scan poses correspond to the scan midpoint (stamp + mean_rel_time)
    odom1_mid = OdometryResult(
        stamps=odom1.stamps + mean_rel_time,
        poses=odom1.poses,
        converged=odom1.converged,
        inlier_counts=odom1.inlier_counts,
        map_p2plane_median_m=odom1.map_p2plane_median_m,
        map_p2plane_rms_m=odom1.map_p2plane_rms_m,
    )
    rot1 = solve_rotation_and_time_offset(odom1_mid, imu, max_time_offset=max_time_offset)
    eul1 = _rot_to_euler_zyx_deg(rot1["R_LtoI"])
    log(
        f"      Pass 1 RPY=({eul1[0]:+.2f}, {eul1[1]:+.2f}, {eul1[2]:+.2f}) deg, "
        f"time_offset={rot1['time_offset']*1000:+.2f} ms (mid_shift={mean_rel_time*1000:+.1f} ms), "
        f"rot_rms={rot1['rot_rms_deg']:.3f} deg"
    )

    log("[3/4] Running Pass 2 IMU-deskewed VGICP + exact KD-tree GICP refinement...")
    odom_vg2 = run_lidar_odometry(
        lidar,
        imu=imu,
        R_LtoI=rot1["R_LtoI"],
        time_offset=rot1["time_offset"],
        gyro_bias=rot1["gyro_bias"],
        prev_poses=odom1.poses,
        voxel_resolution=voxel_resolution,
        downsampling_resolution=max(0.10, downsampling_resolution * 0.8),
    )
    odom2 = refine_odometry_gicp(
        lidar,
        init_odom=odom_vg2,
        imu=imu,
        R_LtoI=rot1["R_LtoI"],
        time_offset=rot1["time_offset"],
        gyro_bias=rot1["gyro_bias"],
        scan_downsample=max(0.10, downsampling_resolution * 0.8),
    )
    log(
        f"      Pass 2 deskewed GICP map: median={odom2.map_p2plane_median_m*100:.2f} cm, "
        f"RMS={odom2.map_p2plane_rms_m*100:.2f} cm"
    )

    # First solve robust (soft_l1) Hand-Eye on all converged deskewed scans,
    # THEN detect anomalous/flex windows using that exact deskewed alignment!
    rot2_pre = solve_rotation_and_time_offset(
        odom2,
        imu,
        valid_scan_mask=odom2.converged,
        max_time_offset=max_time_offset,
        init_R=rot1["R_LtoI"],
        init_to=rot1["time_offset"],
        init_bg=rot1["gyro_bias"],
    )

    anomalies: list[AnomalySegment] = []
    valid_mask = odom2.converged.copy()
    if auto_reject_anomalies:
        valid_mask, anomalies = detect_anomalous_segments(
            odom2,
            imu,
            rot2_pre["R_LtoI"],
            rot2_pre["time_offset"],
            rot2_pre["gyro_bias"],
        )
        if anomalies:
            for seg in anomalies:
                log(
                    f"      [ANOMALY REJECTED] [{seg.t_start:.1f}s - {seg.t_end:.1f}s]: {seg.reason}"
                )
        else:
            log("      No anomalous/flex segments detected.")

    if anomalies:
        rot2 = solve_rotation_and_time_offset(
            odom2,
            imu,
            valid_scan_mask=valid_mask,
            max_time_offset=max_time_offset,
            init_R=rot2_pre["R_LtoI"],
            init_to=rot2_pre["time_offset"],
            init_bg=rot2_pre["gyro_bias"],
        )
    else:
        rot2 = rot2_pre

    eul2 = _rot_to_euler_zyx_deg(rot2["R_LtoI"])
    log(
        f"      Refined RPY=({eul2[0]:+.2f}, {eul2[1]:+.2f}, {eul2[2]:+.2f}) deg "
        f"(±{rot2['rot_std_deg'].max():.2f} deg), "
        f"time_offset={rot2['time_offset']*1000:+.2f} ± {rot2['time_offset_std_ms']:.2f} ms, "
        f"rot_med={rot2['rot_median_deg']:.3f} deg, rot_rms={rot2['rot_rms_deg']:.3f} deg"
    )

    log("[4/4] Solving translation, gravity & accel bias (velocity-eliminated preintegration)...")
    trans = solve_translation_gravity_bias(
        odom2,
        imu,
        R_LtoI=rot2["R_LtoI"],
        time_offset=rot2["time_offset"],
        gyro_bias=rot2["gyro_bias"],
        valid_scan_mask=valid_mask,
        gravity_norm=gravity_norm,
        prior_t=prior_t,
        prior_t_sigma=prior_t_sigma,
        fix_t=fix_t,
    )

    # Assemble quality warnings
    warnings: list[str] = []
    if anomalies:
        tot_bad = sum(s.t_end - s.t_start for s in anomalies)
        warnings.append(
            f"Excluded {len(anomalies)} anomalous segment(s) totaling {tot_bad:.1f}s "
            "(likely mount flex, slip, or high-rate IMU mismatch). Check rigid mounting."
        )
    if imu.burst_merged_count > 0:
        warnings.append(
            f"Merged {imu.burst_merged_count} near-duplicate USB burst IMU packets (dt < 0.5 ms)."
        )
    if imu.accel_unit_scaled:
        warnings.append(
            f"Detected g-unit IMU acceleration (e.g., Livox Mid-360 built-in IMU); "
            f"automatically scaled by {imu.accel_scale_factor:.2f} to m/s^2."
        )
    if abs(rot2["time_offset"]) > 0.85 * max_time_offset:
        warnings.append(
            f"Estimated time offset ({rot2['time_offset']*1000:.1f} ms) is close to search bound "
            f"(±{max_time_offset*1000:.0f} ms). Increase --max-time-offset."
        )
    if float(np.max(rot2["rot_std_deg"])) > 0.5:
        warnings.append(
            f"Rotation uncertainty is elevated (max ±{np.max(rot2['rot_std_deg']):.2f} deg). "
            "Record stronger 3-axis rotations."
        )
    if trans["trans_mode"] == "free":
        low_snr_axes = []
        for ax_idx, ax_name in enumerate(("X", "Y", "Z")):
            std_cm = float(trans["trans_std_cm"][ax_idx])
            snr = float(trans["trans_snr"][ax_idx])
            if np.isfinite(std_cm) and std_cm > 3.0:
                warnings.append(
                    f"Translation {ax_name} observability is weak (formal ±{std_cm:.1f} cm, "
                    f"5cm-lever SNR={snr:.2f}). "
                    "Verify with tape measurement or pass --prior-t / --fix-t."
                )
            elif snr < 0.7:
                low_snr_axes.append(f"{ax_name}({snr:.2f})")
        if low_snr_axes:
            warnings.append(
                f"Low 5cm lever-arm SNR on {', '.join(low_snr_axes)} (noisy accel vs short lever arm). "
                "For sub-cm translation accuracy, cross-check with tape measurement or pass --prior-t."
            )
        if np.linalg.norm(trans["t_LinI"]) > 0.5:
            warnings.append(
                f"Estimated translation magnitude is large ({np.linalg.norm(trans['t_LinI'])*100:.1f} cm). "
                "Verify physical mounting or use --prior-t."
            )

    used_scans = int(valid_mask.sum())
    used_dur = used_scans / max(lidar.hz, 1.0)
    quat_xyzw = Rotation.from_matrix(rot2["R_LtoI"]).as_quat()  # [qx, qy, qz, qw]

    sweep_pass1 = (
        {"offsets_ms": rot1["sweep_offsets_ms"], "costs_deg": rot1["sweep_costs_deg"]}
        if rot1.get("sweep_offsets_ms") is not None
        else None
    )
    traces = compute_diagnostic_traces(
        odom=odom2,
        imu=imu,
        R_LtoI=rot2["R_LtoI"],
        time_offset=rot2["time_offset"],
        gyro_bias=rot2["gyro_bias"],
        valid_scan_mask=valid_mask,
        max_time_offset=max_time_offset,
        sweep_pass1=sweep_pass1,
    )

    extra = {
        "t_free_estimate_m": trans["t_free_estimate"].tolist(),
        "pass1_map_median_cm": float(odom1.map_p2plane_median_m * 100.0),
        "pass1_map_rms_cm": float(odom1.map_p2plane_rms_m * 100.0),
        "lidar_frame_id": lidar.frame_id,
        "imu_frame_id": imu.frame_id,
        "lidar_msg_type": lidar.msg_type,
        "lidar_time_field": lidar.time_field_name,
        "max_time_offset_s": float(max_time_offset),
        **traces,
    }

    report = QualityReport(
        total_duration_s=total_dur,
        used_duration_s=used_dur,
        num_scans_total=len(lidar.scans),
        num_scans_used=used_scans,
        imu_hz=imu.hz,
        lidar_hz=lidar.hz,
        imu_burst_merged=imu.burst_merged_count,
        rot_residual_rms_deg=rot2["rot_rms_deg"],
        rot_residual_median_deg=rot2["rot_median_deg"],
        rot_std_deg=rot2["rot_std_deg"],
        time_offset_std_ms=rot2["time_offset_std_ms"],
        trans_std_cm=trans["trans_std_cm"],
        trans_snr=trans["trans_snr"],
        trans_mode=trans["trans_mode"],
        accel_residual_rms=trans["accel_rms"],
        map_point_to_plane_median_cm=odom2.map_p2plane_median_m * 100.0,
        map_point_to_plane_rms_cm=odom2.map_p2plane_rms_m * 100.0,
        anomalies=anomalies,
        warnings=warnings,
        extra=extra,
    )

    return CalibResult(
        R_LtoI=rot2["R_LtoI"],
        t_LinI=trans["t_LinI"],
        quat_xyzw=quat_xyzw,
        euler_zyx_deg=eul2,
        time_offset=rot2["time_offset"],
        gyro_bias=rot2["gyro_bias"],
        accel_bias=trans["accel_bias"],
        gravity_in_world=trans["gravity_W"],
        lidar_topic=lidar_topic,
        imu_topic=imu_topic,
        report=report,
    )
