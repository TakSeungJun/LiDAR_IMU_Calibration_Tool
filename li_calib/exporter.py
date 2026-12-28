"""YAML / config snippet exporters and formatted summary printer for calibration results."""

from __future__ import annotations

import re
from pathlib import Path

from scipy.spatial.transform import Rotation

from .data_types import CalibResult


def _resolve_frame_ids(res: CalibResult) -> tuple[str, str]:
    """Return clean (imu_frame_id, lidar_frame_id) without leading slashes."""
    extra = res.report.extra if isinstance(res.report.extra, dict) else {}
    imu_frame = str(extra.get("imu_frame_id") or "").strip().lstrip("/") or "imu_link"
    lidar_frame = str(extra.get("lidar_frame_id") or "").strip().lstrip("/") or "lidar_link"
    return imu_frame, lidar_frame


def format_summary(res: CalibResult) -> str:
    """Create a human-readable terminal report."""
    r = res.report
    R = res.R_LtoI
    t = res.t_LinI
    eul = res.euler_zyx_deg

    lines = [
        "",
        "=" * 72,
        "  LiDAR-IMU Calibration Result (LiDAR -> IMU)",
        "=" * 72,
        f"  Topics      : LiDAR={res.lidar_topic} ({r.lidar_hz:.1f} Hz), IMU={res.imu_topic} ({r.imu_hz:.1f} Hz)",
        f"  Data used   : {r.num_scans_used}/{r.num_scans_total} scans ({r.used_duration_s:.1f}s / {r.total_duration_s:.1f}s)",
        "",
        f"  Euler ZYX   : Roll={eul[0]:+8.3f} deg, Pitch={eul[1]:+8.3f} deg, Yaw={eul[2]:+8.3f} deg",
        f"  Rot 1-sigma : ±({r.rot_std_deg[0]:.3f}, {r.rot_std_deg[1]:.3f}, {r.rot_std_deg[2]:.3f}) deg  "
        f"(rot residual: median={r.rot_residual_median_deg:.3f} deg, RMS={r.rot_residual_rms_deg:.3f} deg)",
        "  extrinsic_R :",
        f"    [{R[0,0]:11.8f}, {R[0,1]:11.8f}, {R[0,2]:11.8f},",
        f"     {R[1,0]:11.8f}, {R[1,1]:11.8f}, {R[1,2]:11.8f},",
        f"     {R[2,0]:11.8f}, {R[2,1]:11.8f}, {R[2,2]:11.8f}]",
        "",
        f"  extrinsic_T : [{t[0]:+.6f}, {t[1]:+.6f}, {t[2]:+.6f}] m   (mode: {r.trans_mode})",
        f"  Trans 1-sig : ±({r.trans_std_cm[0]:.2f}, {r.trans_std_cm[1]:.2f}, {r.trans_std_cm[2]:.2f}) cm  "
        f"(5cm-lever SNR: {r.trans_snr[0]:.2f}, {r.trans_snr[1]:.2f}, {r.trans_snr[2]:.2f})",
        f"  Time offset : {res.time_offset*1000:+.3f} ± {r.time_offset_std_ms:.3f} ms  "
        f"(FAST-LIVO2 imu_time_offset: {res.time_offset:.8f})",
        "",
        f"  IMU bias    : gyro=({res.gyro_bias[0]:+.5f}, {res.gyro_bias[1]:+.5f}, {res.gyro_bias[2]:+.5f}) rad/s",
        f"                accel=({res.accel_bias[0]:+.4f}, {res.accel_bias[1]:+.4f}, {res.accel_bias[2]:+.4f}) m/s^2 "
        f"(fit RMS={r.accel_residual_rms:.3f} m/s^2)",
        f"  Map quality : point-to-plane median={r.map_point_to_plane_median_cm:.2f} cm, "
        f"RMS={r.map_point_to_plane_rms_cm:.2f} cm",
    ]

    if r.anomalies:
        lines.append("")
        lines.append("  Rejected anomalous segments:")
        for seg in r.anomalies:
            lines.append(f"    - [{seg.t_start:5.1f}s - {seg.t_end:5.1f}s] {seg.reason}")

    if r.warnings:
        lines.append("")
        lines.append("  Warnings:")
        for w in r.warnings:
            lines.append(f"    [WARN] {w}")

    lines.append("=" * 72)
    return "\n".join(lines)


def format_extrinsic_yaml(res: CalibResult) -> str:
    """Render standalone lidar_imu_extrinsic.yaml content."""
    R = res.R_LtoI
    t = res.t_LinI
    q = res.quat_xyzw
    eul = res.euler_zyx_deg
    r = res.report

    return (
        "# LiDAR -> IMU extrinsic & temporal calibration (lidar-imu-calib, ROS 2-native)\n"
        f"# Data used: {r.num_scans_used}/{r.num_scans_total} scans ({r.used_duration_s:.1f}s), "
        f"map point-to-plane median={r.map_point_to_plane_median_cm:.2f} cm, RMS={r.map_point_to_plane_rms_cm:.2f} cm\n"
        "# Convention: p_imu = rotation_matrix * p_lidar + translation\n"
        f"#             t_imu = t_lidar + time_offset_lidar_to_imu  (FAST-LIVO2: imu_time_offset = {res.time_offset:+.8f})\n"
        "\n"
        f'lidar_topic: "{res.lidar_topic}"\n'
        f'imu_topic: "{res.imu_topic}"\n'
        "\n"
        "rotation_matrix:\n"
        f"  - {R[0,0]: .8f}\n"
        f"  - {R[0,1]: .8f}\n"
        f"  - {R[0,2]: .8f}\n"
        f"  - {R[1,0]: .8f}\n"
        f"  - {R[1,1]: .8f}\n"
        f"  - {R[1,2]: .8f}\n"
        f"  - {R[2,0]: .8f}\n"
        f"  - {R[2,1]: .8f}\n"
        f"  - {R[2,2]: .8f}\n"
        "\n"
        "translation:\n"
        f"  - {t[0]: .8f}\n"
        f"  - {t[1]: .8f}\n"
        f"  - {t[2]: .8f}\n"
        "\n"
        "quaternion_xyzw:\n"
        f"  qx: {q[0]: .12f}\n"
        f"  qy: {q[1]: .12f}\n"
        f"  qz: {q[2]: .12f}\n"
        f"  qw: {q[3]: .12f}\n"
        "\n"
        "euler_zyx_deg:\n"
        f"  roll:  {eul[0]: .4f}\n"
        f"  pitch: {eul[1]: .4f}\n"
        f"  yaw:   {eul[2]: .4f}\n"
        "\n"
        f"time_offset_lidar_to_imu: {res.time_offset:.8f}\n"
        "\n"
        "imu_bias_estimated:\n"
        f"  accel: [{res.accel_bias[0]:.8f}, {res.accel_bias[1]:.8f}, {res.accel_bias[2]:.8f}]\n"
        f"  gyro:  [{res.gyro_bias[0]:.8f}, {res.gyro_bias[1]:.8f}, {res.gyro_bias[2]:.8f}]\n"
        "\n"
        "diagnostics:\n"
        f'  translation_mode: "{r.trans_mode}"\n'
        f"  rot_residual_median_deg: {r.rot_residual_median_deg:.4f}\n"
        f"  rot_residual_rms_deg: {r.rot_residual_rms_deg:.4f}\n"
        f"  rot_std_deg: [{r.rot_std_deg[0]:.4f}, {r.rot_std_deg[1]:.4f}, {r.rot_std_deg[2]:.4f}]\n"
        f"  time_offset_std_ms: {r.time_offset_std_ms:.4f}\n"
        f"  trans_std_cm: [{r.trans_std_cm[0]:.3f}, {r.trans_std_cm[1]:.3f}, {r.trans_std_cm[2]:.3f}]\n"
        f"  map_point_to_plane_median_cm: {r.map_point_to_plane_median_cm:.3f}\n"
        f"  map_point_to_plane_rms_cm: {r.map_point_to_plane_rms_cm:.3f}\n"
        f"  rejected_anomaly_segments: {len(r.anomalies)}\n"
    )


def format_fastlio2_snippet(res: CalibResult) -> str:
    """Render ready-to-paste FAST-LIO2 YAML snippet."""
    R = res.R_LtoI
    t = res.t_LinI
    return (
        "# FAST-LIO2 configuration snippet\n"
        "# Convention: p_imu = extrinsic_R * p_lidar + extrinsic_T\n"
        "#             t_imu = t_lidar + time_offset_lidar_to_imu\n"
        "common:\n"
        f'  lid_topic: "{res.lidar_topic}"\n'
        f'  imu_topic: "{res.imu_topic}"\n'
        "  time_sync_en: false\n"
        f"  time_offset_lidar_to_imu: {res.time_offset:.8f}\n"
        "\n"
        "mapping:\n"
        "  extrinsic_est_en: false\n"
        f"  extrinsic_T: [{t[0]:.8f}, {t[1]:.8f}, {t[2]:.8f}]\n"
        f"  extrinsic_R: [{R[0,0]:11.8f}, {R[0,1]:11.8f}, {R[0,2]:11.8f},\n"
        f"                {R[1,0]:11.8f}, {R[1,1]:11.8f}, {R[1,2]:11.8f},\n"
        f"                {R[2,0]:11.8f}, {R[2,1]:11.8f}, {R[2,2]:11.8f}]\n"
    )


def format_fastlivo2_snippet(res: CalibResult) -> str:
    """Render ready-to-paste FAST-LIVO2 YAML snippet."""
    R = res.R_LtoI
    t = res.t_LinI
    return (
        "# FAST-LIVO2 configuration snippet\n"
        "# Convention: p_imu = extrinsic_R * p_lidar + extrinsic_T\n"
        "#             t_imu = t_lidar + imu_time_offset\n"
        "extrin_calib:\n"
        f"  extrinsic_T: [{t[0]:.8f}, {t[1]:.8f}, {t[2]:.8f}]\n"
        f"  extrinsic_R: [{R[0,0]:11.8f}, {R[0,1]:11.8f}, {R[0,2]:11.8f},\n"
        f"                {R[1,0]:11.8f}, {R[1,1]:11.8f}, {R[1,2]:11.8f},\n"
        f"                {R[2,0]:11.8f}, {R[2,1]:11.8f}, {R[2,2]:11.8f}]\n"
        "\n"
        "time_offset:\n"
        f"  imu_time_offset: {res.time_offset:.8f}\n"
    )


def format_ros2_static_tf_command(res: CalibResult) -> str:
    """Render one-line ROS 2 tf2_ros static_transform_publisher command (parent=IMU, child=LiDAR)."""
    imu_frame, lidar_frame = _resolve_frame_ids(res)
    t = res.t_LinI
    q = res.quat_xyzw
    return (
        "ros2 run tf2_ros static_transform_publisher "
        f"--x {t[0]:.6f} --y {t[1]:.6f} --z {t[2]:.6f} "
        f"--qx {q[0]:.8f} --qy {q[1]:.8f} --qz {q[2]:.8f} --qw {q[3]:.8f} "
        f"--frame-id {imu_frame} --child-frame-id {lidar_frame}"
    )


def format_urdf_joint_snippet(res: CalibResult) -> str:
    """Render URDF fixed <joint> from IMU (parent) to LiDAR (child), with rpy in radians."""
    imu_frame, lidar_frame = _resolve_frame_ids(res)
    t = res.t_LinI
    # URDF rpy="roll pitch yaw" is extrinsic XYZ = Rz(yaw) @ Ry(pitch) @ Rx(roll) in radians
    roll_rad, pitch_rad, yaw_rad = Rotation.from_matrix(res.R_LtoI).as_euler("xyz", degrees=False)
    joint_name = f"{imu_frame}_to_{lidar_frame}_joint"
    return (
        f"<!-- Parent: {imu_frame} -> Child: {lidar_frame} (p_imu = R_LtoI * p_lidar + t_LinI; rpy in rad) -->\n"
        f'<joint name="{joint_name}" type="fixed">\n'
        f'  <parent link="{imu_frame}"/>\n'
        f'  <child link="{lidar_frame}"/>\n'
        f'  <origin xyz="{t[0]:.6f} {t[1]:.6f} {t[2]:.6f}" '
        f'rpy="{roll_rad:.6f} {pitch_rad:.6f} {yaw_rad:.6f}"/>\n'
        "</joint>\n"
    )


def save_extrinsic_yaml(res: CalibResult, out_path: Path) -> None:
    """Write standalone lidar_imu_extrinsic.yaml matching repo format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(format_extrinsic_yaml(res), encoding="utf-8")


def save_fastlivo_yaml(res: CalibResult, template_path: Path, out_path: Path) -> None:
    """Create a separate FAST-LIVO2 config YAML from template without modifying template."""
    text = template_path.read_text(encoding="utf-8")
    R = res.R_LtoI
    t = res.t_LinI

    t_str = f"extrinsic_T: [{t[0]:.8f}, {t[1]:.8f}, {t[2]:.8f}]"
    r_str = (
        f"extrinsic_R: [{R[0,0]:11.8f}, {R[0,1]:11.8f}, {R[0,2]:11.8f},\n"
        f"                    {R[1,0]:11.8f}, {R[1,1]:11.8f}, {R[1,2]:11.8f},\n"
        f"                    {R[2,0]:11.8f}, {R[2,1]:11.8f}, {R[2,2]:11.8f}]"
    )
    to_str = f"imu_time_offset: {res.time_offset:.8f}"

    text = re.sub(r"extrinsic_T:\s*\[[^\]]*\]", t_str, text, count=1)
    text = re.sub(r"extrinsic_R:\s*\[[^\]]*\]", r_str, text, count=1, flags=re.DOTALL)
    text = re.sub(r"imu_time_offset:\s*[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?", to_str, text, count=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
