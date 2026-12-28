"""Core data structures for lab LiDAR-IMU calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ImuStream:
    """Cleaned, strictly monotonic IMU measurement stream."""

    stamps: np.ndarray  # (N,) float64 seconds (relative or epoch)
    gyro: np.ndarray  # (N, 3) float64 rad/s
    accel: np.ndarray  # (N, 3) float64 m/s^2
    t0_epoch: float  # epoch offset subtracted from stamps (0.0 if already epoch)
    raw_count: int = 0
    burst_merged_count: int = 0
    accel_unit_scaled: bool = False
    accel_scale_factor: float = 1.0
    hz: float = 0.0
    max_gap: float = 0.0
    frame_id: str = ""
    topic: str = ""
    static_accel_std: np.ndarray | None = None
    static_gyro_std: np.ndarray | None = None
    static_gyro_bias: np.ndarray | None = None
    static_accel_norm: float | None = None


@dataclass
class LidarScan:
    """Single LiDAR scan with per-point relative timestamps."""

    stamp: float  # header timestamp in same clock base as ImuStream.stamps
    points: np.ndarray  # (M, 3) float64 XYZ in LiDAR frame
    rel_times: np.ndarray  # (M,) float64 seconds offset from scan header stamp


@dataclass
class LidarStream:
    """Loaded sequence of LiDAR scans."""

    scans: list[LidarScan]
    t0_epoch: float
    hz: float = 0.0
    max_gap: float = 0.0
    frame_id: str = ""
    topic: str = ""
    msg_type: str = ""
    time_field_name: str | None = None
    time_offset_range: tuple[float, float] = (0.0, 0.0)


@dataclass
class AnomalySegment:
    """Detected anomalous time window (e.g., mount flex, slip, or harsh shock)."""

    t_start: float
    t_end: float
    rot_rms_deg: float
    median_rot_rms_deg: float
    scale_mismatch_pct: float
    reason: str


@dataclass
class QualityReport:
    """Quantitative diagnostics and confidence warnings for a calibration run."""

    total_duration_s: float
    used_duration_s: float
    num_scans_total: int
    num_scans_used: int
    imu_hz: float
    lidar_hz: float
    imu_burst_merged: int
    rot_residual_rms_deg: float
    rot_residual_median_deg: float
    rot_std_deg: np.ndarray  # (3,) 1-sigma formal uncertainty in deg
    time_offset_std_ms: float  # 1-sigma formal uncertainty in ms
    trans_std_cm: np.ndarray  # (3,) 1-sigma formal uncertainty in cm
    trans_snr: np.ndarray  # (3,) rough lever-arm signal-to-noise proxy per axis
    trans_mode: str  # "free", "prior", or "fixed"
    accel_residual_rms: float  # m/s^2
    map_point_to_plane_median_cm: float
    map_point_to_plane_rms_cm: float
    anomalies: list[AnomalySegment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class CalibResult:
    """Final LiDAR -> IMU spatiotemporal calibration result.

    Convention (matches iKalibr and FAST-LIVO2):
        p_imu = R_LtoI @ p_lidar + t_LinI
        t_imu = t_lidar + time_offset_lidar_to_imu
        (FAST-LIVO2: imu_time_offset = +time_offset_lidar_to_imu)
    """

    R_LtoI: np.ndarray  # (3, 3) SO(3)
    t_LinI: np.ndarray  # (3,) meters
    quat_xyzw: np.ndarray  # (4,) [qx, qy, qz, qw]
    euler_zyx_deg: np.ndarray  # (3,) [roll, pitch, yaw] degrees
    time_offset: float  # seconds (t_imu = t_lidar + time_offset)
    gyro_bias: np.ndarray  # (3,) rad/s
    accel_bias: np.ndarray  # (3,) m/s^2
    gravity_in_world: np.ndarray  # (3,) m/s^2
    lidar_topic: str
    imu_topic: str
    report: QualityReport
