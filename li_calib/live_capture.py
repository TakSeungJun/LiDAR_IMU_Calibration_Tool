"""Live ROS 2 guided recorder with static warmup + real-time 3-axis excitation HUD."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

from .bag_io import clean_imu_samples, parse_pointcloud2
from .data_types import ImuStream, LidarScan, LidarStream


def _bar(frac: float, width: int = 18) -> str:
    f = max(0.0, min(1.0, frac))
    filled = int(round(f * width))
    return "#" * filled + "-" * (width - filled)


def capture_live_ros2(
    lidar_topic: str = "/velodyne_points",
    imu_topic: str = "/imu",
    static_seconds: float = 3.0,
    min_motion_seconds: float = 20.0,
    max_motion_seconds: float = 60.0,
    target_axis_travel_deg: float = 180.0,
    min_range: float = 0.6,
    max_range: float = 40.0,
    save_bag_dir: Path | None = None,
) -> tuple[LidarStream, ImuStream]:
    """Subscribe to live ROS 2 LiDAR + IMU topics, guide 3-axis excitation, return streams.

    Phase 1: Hold still for `static_seconds` to verify topics and measure baseline IMU noise/bias.
    Phase 2: Move smoothly across Roll, Pitch, Yaw + translation until all 3 axes hit target
             (or user presses Ctrl+C once enough data is collected).
    Optionally persists raw messages to a ROS 2 bag (`save_bag_dir`) for later re-runs.
    """
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        from sensor_msgs.msg import Imu, PointCloud2
    except ImportError as exc:
        raise RuntimeError(
            "Live mode requires ROS 2 Python packages (rclpy, sensor_msgs). "
            "Source /opt/ros/<distro>/setup.bash first, or use --bag <path> for offline calibration."
        ) from exc

    bag_writer = None
    bag_conns = {}
    typestore = None
    if save_bag_dir is not None:
        from rosbags.rosbag2 import Writer
        from rosbags.typesys import Stores, get_typestore

        save_bag_dir = Path(save_bag_dir)
        if save_bag_dir.exists():
            raise FileExistsError(f"Save bag directory already exists: {save_bag_dir}")
        typestore = get_typestore(Stores.ROS2_HUMBLE)
        bag_writer = Writer(save_bag_dir)
        bag_writer.open()
        bag_conns["imu"] = bag_writer.add_connection(imu_topic, "sensor_msgs/msg/Imu", typestore=typestore)
        bag_conns["lidar"] = bag_writer.add_connection(
            lidar_topic, "sensor_msgs/msg/PointCloud2", typestore=typestore
        )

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
    qos_reliable = QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        history=HistoryPolicy.KEEP_LAST,
        depth=20,
    )

    rclpy.init()

    class GuidedCalibNode(Node):
        def __init__(self):
            super().__init__("lab_li_calib_recorder")
            # BEST_EFFORT matches both RELIABLE and BEST_EFFORT publishers in ROS 2 DDS
            self.create_subscription(Imu, imu_topic, self._imu_cb, qos_sensor)
            self.create_subscription(PointCloud2, lidar_topic, self._lidar_cb, qos_sensor)

        def _imu_cb(self, msg: Imu):
            nonlocal imu_frame
            st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if not imu_frame:
                imu_frame = str(msg.header.frame_id)
            gx, gy, gz = float(msg.angular_velocity.x), float(msg.angular_velocity.y), float(msg.angular_velocity.z)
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
                    self._write_imu(msg, st)
                if phase[0] == "EXCITE" and last_imu_t[0] is not None:
                    dt = st - last_imu_t[0]
                    if 0.0 < dt < 0.1:
                        w = np.array([abs(gx), abs(gy), abs(gz)])
                        axis_travel_rad[:] += w * dt
                        axis_peak_dps[:] = np.maximum(axis_peak_dps, np.degrees(w))
            last_imu_t[0] = st

        def _lidar_cb(self, msg: PointCloud2):
            nonlocal lidar_frame, time_field_name
            st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if not lidar_frame:
                lidar_frame = str(msg.header.frame_id)
            if phase[0] != "WAIT":
                xyz, rel_t, tf = parse_pointcloud2(msg, min_range=min_range, max_range=max_range)
                if time_field_name is None and tf is not None:
                    time_field_name = tf
                if len(xyz) >= 100:
                    raw_scans.append((st, xyz, rel_t))
                if bag_writer is not None and typestore is not None:
                    self._write_lidar(msg, st)

        def _write_imu(self, msg: Imu, st: float):
            ts_ns = int(st * 1e9)
            from rclpy.serialization import serialize_message

            bag_writer.write(bag_conns["imu"], ts_ns, serialize_message(msg))

        def _write_lidar(self, msg: PointCloud2, st: float):
            ts_ns = int(st * 1e9)
            from rclpy.serialization import serialize_message

            bag_writer.write(bag_conns["lidar"], ts_ns, serialize_message(msg))

    node = GuidedCalibNode()
    print(f"[LIVE] Waiting for topics '{lidar_topic}' and '{imu_topic}'...")

    try:
        wait_deadline = time.monotonic() + 15.0
        while time.monotonic() < wait_deadline and (not imu_frame or not lidar_frame):
            rclpy.spin_once(node, timeout_sec=0.1)

        if not imu_frame or not lidar_frame:
            missing = []
            if not lidar_frame:
                missing.append(lidar_topic)
            if not imu_frame:
                missing.append(imu_topic)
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
        time_field_name=time_field_name,
        time_offset_range=(tmin, tmax),
    )
    return lidar_stream, imu_stream
