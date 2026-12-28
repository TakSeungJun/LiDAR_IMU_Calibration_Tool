"""Live ROS 2 guided recorder with static warmup + real-time 3-axis excitation HUD."""

from __future__ import annotations

import importlib
import math
import sys
import time
from pathlib import Path

import numpy as np

from .bag_io import (
    IMU_MSG_TYPES,
    LIDAR_MSG_TYPES,
    build_typestore,
    clean_imu_samples,
    extract_lidar_stamp,
    is_livox_msgtype,
    parse_livox_custom_msg,
    parse_pointcloud2,
    resolve_topics,
)
from .data_types import ImuStream, LidarScan, LidarStream


def _bar(frac: float, width: int = 18) -> str:
    f = max(0.0, min(1.0, frac))
    filled = int(round(f * width))
    return "#" * filled + "-" * (width - filled)


def _import_ros2_lidar_msg_cls(msgtype: str):
    """Import ROS 2 message class for PointCloud2 or Livox CustomMsg."""
    if msgtype == "livox_ros_driver2/msg/CustomMsg":
        try:
            return importlib.import_module("livox_ros_driver2.msg").CustomMsg
        except ImportError as exc:
            raise RuntimeError(
                "Detected live topic of type 'livox_ros_driver2/msg/CustomMsg', but "
                "Python module 'livox_ros_driver2.msg' is not available. "
                "Source your livox_ros_driver2 ROS 2 workspace first."
            ) from exc
    if msgtype == "livox_ros_driver/msg/CustomMsg":
        try:
            return importlib.import_module("livox_ros_driver.msg").CustomMsg
        except ImportError as exc:
            raise RuntimeError(
                "Detected live topic of type 'livox_ros_driver/msg/CustomMsg', but "
                "Python module 'livox_ros_driver.msg' is not available. "
                "Source your livox_ros_driver ROS 2 workspace first."
            ) from exc

    from sensor_msgs.msg import PointCloud2

    return PointCloud2


def _open_rosbag2_writer(save_bag_dir: Path):
    """Open rosbags rosbag2 Writer across rosbags 0.9 and 0.10+/0.11+ APIs."""
    from rosbags.rosbag2 import Writer

    try:
        writer = Writer(save_bag_dir, version=9)
    except TypeError:
        writer = Writer(save_bag_dir)
    writer.open()
    return writer


def _discover_live_topics(
    node,
    lidar_topic: str,
    imu_topic: str,
    discovery_timeout_s: float = 5.0,
) -> tuple[str, str, str]:
    """Query ROS 2 DDS graph to auto-detect topics and identify LiDAR message type."""
    import rclpy

    req_lidar = (lidar_topic or "auto").strip()
    req_imu = (imu_topic or "auto").strip()
    lidar_auto = req_lidar.lower() == "auto"
    imu_auto = req_imu.lower() == "auto"

    available: dict[str, str] = {}
    deadline = time.monotonic() + discovery_timeout_s
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        available = {}
        for topic_name, types in node.get_topic_names_and_types():
            # Prefer a recognized LiDAR/IMU type if multiple types appear on the graph
            chosen = types[0] if types else ""
            for t in types:
                if t in LIDAR_MSG_TYPES or t in IMU_MSG_TYPES:
                    chosen = t
                    break
            if chosen:
                available[topic_name] = chosen

        lidar_ready = (
            any(mt in LIDAR_MSG_TYPES for mt in available.values())
            if lidar_auto
            else (req_lidar in available)
        )
        imu_ready = (
            any(mt in IMU_MSG_TYPES for mt in available.values())
            if imu_auto
            else (req_imu in available)
        )
        if lidar_ready and imu_ready:
            # Give DDS graph a brief moment to settle in case sibling topics are still advertising
            if lidar_auto or imu_auto:
                time.sleep(0.3)
                rclpy.spin_once(node, timeout_sec=0.05)
                for topic_name, types in node.get_topic_names_and_types():
                    for t in types:
                        if t in LIDAR_MSG_TYPES or t in IMU_MSG_TYPES:
                            available[topic_name] = t
                            break
            break

    if not lidar_auto and not imu_auto and req_lidar not in available and req_imu not in available:
        # Allow waiting for late-starting explicit publishers with default PointCloud2
        return req_lidar, req_imu, "sensor_msgs/msg/PointCloud2"

    resolved_lidar, resolved_imu = resolve_topics(
        available=available,
        lidar_topic=req_lidar,
        imu_topic=req_imu,
        log_fn=print,
    )
    lidar_msgtype = available.get(resolved_lidar, "sensor_msgs/msg/PointCloud2")
    return resolved_lidar, resolved_imu, lidar_msgtype


def capture_live_ros2(
    lidar_topic: str = "auto",
    imu_topic: str = "auto",
    static_seconds: float = 3.0,
    min_motion_seconds: float = 20.0,
    max_motion_seconds: float = 60.0,
    target_axis_travel_deg: float = 180.0,
    min_range: float = 0.6,
    max_range: float = 40.0,
    gravity_norm: float = 9.81,
    save_bag_dir: Path | None = None,
) -> tuple[LidarStream, ImuStream]:
    """Subscribe to live ROS 2 LiDAR (PointCloud2 or Livox CustomMsg) + IMU topics.

    Phase 1: Hold still for `static_seconds` to verify topics and measure baseline IMU noise/bias.
    Phase 2: Move smoothly across Roll, Pitch, Yaw + translation until all 3 axes hit target
             (or user presses Ctrl+C once enough data is collected).
    Optionally persists raw messages to a ROS 2 bag (`save_bag_dir`) for later re-runs.
    """
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import Imu
    except ImportError as exc:
        raise RuntimeError(
            "Live mode requires ROS 2 Python packages (rclpy, sensor_msgs). "
            "Source /opt/ros/<distro>/setup.bash first, or use --bag <path> for offline calibration."
        ) from exc

    bag_writer = None
    bag_conns = {}
    typestore = None

    imu_stamps: list[float] = []
    imu_gyro: list[list[float]] = []
    imu_accel: list[list[float]] = []
    raw_scans: list[tuple[float, np.ndarray, np.ndarray]] = []
    imu_frame = ""
    lidar_frame = ""
    time_field_name: str | None = None

    # Live excitation trackers
    axis_travel_rad = np.zeros(3, dtype=np.float64)
    axis_peak_dps = np.zeros(3, dtype=np.float64)
    last_imu_t: list[float | None] = [None]
    phase = ["WAIT"]  # WAIT -> STATIC -> EXCITE

    qos_sensor = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=50,
    )

    rclpy.init()
    node = Node("lab_li_calib_recorder")

    try:
        resolved_lidar, resolved_imu, lidar_msgtype = _discover_live_topics(
            node, lidar_topic=lidar_topic, imu_topic=imu_topic
        )
        lidar_is_livox = is_livox_msgtype(lidar_msgtype)
        lidar_msg_cls = _import_ros2_lidar_msg_cls(lidar_msgtype)

        if save_bag_dir is not None:
            save_bag_dir = Path(save_bag_dir)
            if save_bag_dir.exists():
                raise FileExistsError(f"Save bag directory already exists: {save_bag_dir}")
            typestore = build_typestore("ros2_dir")
            bag_writer = _open_rosbag2_writer(save_bag_dir)
            bag_conns["imu"] = bag_writer.add_connection(
                resolved_imu, "sensor_msgs/msg/Imu", typestore=typestore
            )
            bag_conns["lidar"] = bag_writer.add_connection(
                resolved_lidar, lidar_msgtype, typestore=typestore
            )

        def _write_bag(key: str, msg, st: float):
            from rclpy.serialization import serialize_message

            bag_writer.write(bag_conns[key], int(st * 1e9), serialize_message(msg))

        def _imu_cb(msg: Imu):
            nonlocal imu_frame
            st = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            if not imu_frame:
                imu_frame = str(msg.header.frame_id)
            gx, gy, gz = (
                float(msg.angular_velocity.x),
                float(msg.angular_velocity.y),
                float(msg.angular_velocity.z),
            )
            ax, ay, az = (
                float(msg.linear_acceleration.x),
                float(msg.linear_acceleration.y),
                float(msg.linear_acceleration.z),
            )
            if phase[0] != "WAIT":
                imu_stamps.append(st)
                imu_gyro.append([gx, gy, gz])
                imu_accel.append([ax, ay, az])
                if bag_writer is not None and typestore is not None:
                    _write_bag("imu", msg, st)
                if phase[0] == "EXCITE" and last_imu_t[0] is not None:
                    dt = st - last_imu_t[0]
                    if 0.0 < dt < 0.1:
                        w = np.array([abs(gx), abs(gy), abs(gz)])
                        axis_travel_rad[:] += w * dt
                        axis_peak_dps[:] = np.maximum(axis_peak_dps, np.degrees(w))
            last_imu_t[0] = st

        def _lidar_cb(msg):
            nonlocal lidar_frame, time_field_name
            st = extract_lidar_stamp(msg, is_livox=lidar_is_livox)
            if not lidar_frame:
                lidar_frame = str(msg.header.frame_id)
            if phase[0] != "WAIT":
                if lidar_is_livox:
                    xyz, rel_t, tf = parse_livox_custom_msg(
                        msg, min_range=min_range, max_range=max_range
                    )
                else:
                    xyz, rel_t, tf = parse_pointcloud2(
                        msg, min_range=min_range, max_range=max_range
                    )
                if time_field_name is None and tf is not None:
                    time_field_name = tf
                if len(xyz) >= 100:
                    raw_scans.append((st, xyz, rel_t))
                if bag_writer is not None and typestore is not None:
                    _write_bag("lidar", msg, st)

        # BEST_EFFORT matches both RELIABLE and BEST_EFFORT publishers in ROS 2 DDS
        node.create_subscription(Imu, resolved_imu, _imu_cb, qos_sensor)
        node.create_subscription(lidar_msg_cls, resolved_lidar, _lidar_cb, qos_sensor)
        print(f"[LIVE] Waiting for '{resolved_lidar}' ({lidar_msgtype}) and '{resolved_imu}'...")

        wait_deadline = time.monotonic() + 15.0
        while time.monotonic() < wait_deadline and (not imu_frame or not lidar_frame):
            rclpy.spin_once(node, timeout_sec=0.1)

        if not imu_frame or not lidar_frame:
            missing = []
            if not lidar_frame:
                missing.append(resolved_lidar)
            if not imu_frame:
                missing.append(resolved_imu)
            raise RuntimeError(f"Timed out waiting for live topic(s): {', '.join(missing)}")

        # Phase 1: Static warmup
        phase[0] = "STATIC"
        print(f"\n[Phase 1/2] Keep the sensor rig STILL for {static_seconds:.1f}s (measuring baseline noise)...")
        t_static_start = time.monotonic()
        while time.monotonic() - t_static_start < static_seconds:
            rclpy.spin_once(node, timeout_sec=0.05)
            el = time.monotonic() - t_static_start
            sys.stdout.write(
                f"\r  Static warmup: [{_bar(el / static_seconds)}] {el:4.1f}/{static_seconds:.1f}s "
                f"(IMU={len(imu_stamps)}, LiDAR={len(raw_scans)})"
            )
            sys.stdout.flush()
        print("")

        if len(imu_stamps) >= 20:
            a_arr = np.asarray(imu_accel, dtype=np.float64)
            g_arr = np.asarray(imu_gyro, dtype=np.float64)
            print(
                f"  Static check: |accel|={np.mean(np.linalg.norm(a_arr, axis=1)):.3f} m/s^2, "
                f"accel_std={np.std(a_arr, axis=0).round(4)}, gyro_std={np.std(g_arr, axis=0).round(5)}"
            )

        # Phase 2: Guided 3-axis motion
        phase[0] = "EXCITE"
        print(
            f"\n[Phase 2/2] Move smoothly across ALL 3 axes (Roll, Pitch, Yaw + translation).\n"
            f"            Target: {target_axis_travel_deg:.0f} deg travel per axis (min {min_motion_seconds:.0f}s, max {max_motion_seconds:.0f}s).\n"
            f"            Avoid violent jerks if IMU is tape-mounted. Press Ctrl+C early to finish."
        )
        t_ex_start = time.monotonic()
        target_rad = math.radians(target_axis_travel_deg)
        last_draw = 0.0

        try:
            while True:
                rclpy.spin_once(node, timeout_sec=0.02)
                el = time.monotonic() - t_ex_start
                now = time.monotonic()
                if now - last_draw >= 0.15:
                    last_draw = now
                    deg = np.degrees(axis_travel_rad)
                    ok = axis_travel_rad >= target_rad
                    r_tag = "OK" if ok[0] else ".."
                    p_tag = "OK" if ok[1] else ".."
                    y_tag = "OK" if ok[2] else ".."
                    sys.stdout.write(
                        f"\r  t={el:4.1f}s | "
                        f"Roll[{_bar(axis_travel_rad[0]/target_rad, 8)}]{deg[0]:4.0f}d({r_tag}) "
                        f"Pitch[{_bar(axis_travel_rad[1]/target_rad, 8)}]{deg[1]:4.0f}d({p_tag}) "
                        f"Yaw[{_bar(axis_travel_rad[2]/target_rad, 8)}]{deg[2]:4.0f}d({y_tag}) "
                        f"scans={len(raw_scans)}"
                    )
                    sys.stdout.flush()

                if el >= min_motion_seconds and np.all(axis_travel_rad >= target_rad):
                    print("\n  All 3 axes reached target excitation! Stopping capture.")
                    break
                if el >= max_motion_seconds:
                    print("\n  Reached max recording duration. Stopping capture.")
                    break
        except KeyboardInterrupt:
            print("\n  Capture stopped by user (Ctrl+C).")

    finally:
        node.destroy_node()
        rclpy.shutdown()
        if bag_writer is not None:
            bag_writer.close()
            print(f"[LIVE] Saved raw ROS 2 bag to: {save_bag_dir}")

    if len(imu_stamps) < 50 or len(raw_scans) < 20:
        raise RuntimeError(
            f"Insufficient captured data: IMU={len(imu_stamps)}, LiDAR={len(raw_scans)} scans."
        )

    raw_scans.sort(key=lambda item: item[0])
    t0_epoch = min(min(imu_stamps), raw_scans[0][0])

    imu_stream = clean_imu_samples(
        stamps=np.asarray(imu_stamps, dtype=np.float64) - t0_epoch,
        gyro=np.asarray(imu_gyro, dtype=np.float64),
        accel=np.asarray(imu_accel, dtype=np.float64),
        t0_epoch=t0_epoch,
        frame_id=imu_frame,
        topic=resolved_imu,
        gravity_norm=gravity_norm,
    )
    scans = [LidarScan(stamp=st - t0_epoch, points=xyz, rel_times=rt) for st, xyz, rt in raw_scans]
    scan_stamps = np.array([s.stamp for s in scans], dtype=np.float64)
    dts = np.diff(scan_stamps)
    span = float(scan_stamps[-1] - scan_stamps[0])
    tmin = float(min(np.min(s.rel_times) for s in scans if len(s.rel_times) > 0))
    tmax = float(max(np.max(s.rel_times) for s in scans if len(s.rel_times) > 0))

    lidar_stream = LidarStream(
        scans=scans,
        t0_epoch=t0_epoch,
        hz=(len(scans) - 1) / span if span > 0 else 0.0,
        max_gap=float(np.max(dts)) if len(dts) > 0 else 0.0,
        frame_id=lidar_frame,
        topic=resolved_lidar,
        msg_type=lidar_msgtype,
        time_field_name=time_field_name,
        time_offset_range=(tmin, tmax),
    )
    return lidar_stream, imu_stream
