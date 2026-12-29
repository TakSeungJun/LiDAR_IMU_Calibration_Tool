"""Unit and synthetic rigid-body tests for LiDAR-IMU calibration, bag I/O, and HTML reporting."""

from __future__ import annotations

import json
import math
import re
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from li_calib.bag_io import (
    _normalize_point_times,
    build_typestore,
    clean_imu_samples,
    detect_bag_format,
    load_bag,
    parse_livox_custom_msg,
    parse_pointcloud2,
    resolve_topics,
)
from li_calib.cli import parse_args
from li_calib.data_types import CalibResult, ImuStream, LidarScan, LidarStream, QualityReport
from li_calib.exporter import format_extrinsic_yaml, format_urdf_joint_snippet
from li_calib.odometry import OdometryResult
from li_calib.quality import assess_quality
from li_calib.report import generate_html_report, save_html_report
from li_calib.solver import (
    _resolve_preint_window_steps,
    _resolve_rotation_lags,
    calibrate_lidar_imu,
    compute_diagnostic_traces,
    detect_anomalous_segments,
    evaluate_segment_consistency,
    solve_rotation_and_time_offset,
    solve_translation_gravity_bias,
)


def _make_synthetic_dataset(
    R_LtoI_true: np.ndarray,
    t_LinI_true: np.ndarray,
    time_offset_true: float,
    gyro_bias_true: np.ndarray,
    accel_bias_true: np.ndarray,
    duration_s: float = 20.0,
    imu_hz: float = 200.0,
    lidar_hz: float = 10.0,
    noise_scale: float = 0.0,
) -> tuple[OdometryResult, ImuStream]:
    """Generate exact continuous rigid-body kinematics for LiDAR + IMU verification."""
    rng = np.random.default_rng(1234)
    g_W = np.array([0.0, 0.0, -9.81], dtype=np.float64)

    # Smooth 3-axis analytic trajectory of IMU frame in world W
    def euler_xyz(t: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                0.45 * np.sin(1.3 * t) + 0.15 * np.cos(2.7 * t),
                0.38 * np.sin(1.7 * t + 0.6) + 0.12 * np.sin(3.1 * t),
                0.60 * np.sin(0.9 * t + 1.2) + 0.20 * np.cos(2.1 * t),
            ]
        )

    def pos_imu_w(t: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                0.40 * np.sin(1.1 * t),
                0.35 * np.cos(1.4 * t),
                0.25 * np.sin(1.9 * t + 0.3),
            ]
        )

    def rot_w_i(t: np.ndarray) -> np.ndarray:
        return Rotation.from_euler("xyz", euler_xyz(t)).as_matrix()

    # IMU timestamps cover [0, duration_s]
    imu_t = np.arange(0.0, duration_s, 1.0 / imu_hz)
    eps = 1e-5
    R_p = rot_w_i(imu_t + eps)
    R_m = rot_w_i(imu_t - eps)
    R_0 = rot_w_i(imu_t)

    # Body-frame angular velocity from exact centered finite difference on SO(3)
    dR = np.einsum("nji,njk->nik", R_m, R_p)
    gyro_true = Rotation.from_matrix(dR).as_rotvec() / (2.0 * eps)

    # World-frame linear acceleration of IMU origin
    acc_w = (pos_imu_w(imu_t + eps) - 2.0 * pos_imu_w(imu_t) + pos_imu_w(imu_t - eps)) / (eps ** 2)
    accel_true = np.einsum("nji,nj->ni", R_0, acc_w - g_W[None, :])

    gyro_meas = gyro_true + gyro_bias_true[None, :]
    accel_meas = accel_true + accel_bias_true[None, :]
    if noise_scale > 0.0:
        gyro_meas += rng.normal(0.0, 0.002 * noise_scale, gyro_meas.shape)
        accel_meas += rng.normal(0.0, 0.02 * noise_scale, accel_meas.shape)

    imu = ImuStream(
        stamps=imu_t,
        gyro=gyro_meas,
        accel=accel_meas,
        t0_epoch=0.0,
        raw_count=len(imu_t),
        hz=imu_hz,
        frame_id="imu_link",
        topic="/imu/data",
    )

    # LiDAR scan timestamps t_L satisfy t_imu = t_L + time_offset_true
    lid_t = np.arange(0.5, duration_s - 0.5, 1.0 / lidar_hz)
    t_eval = lid_t + time_offset_true
    R_W_I_l = rot_w_i(t_eval)
    p_W_I_l = pos_imu_w(t_eval)

    # LiDAR pose in W: R_W_L = R_W_I @ R_LtoI,  p_W_L = p_W_I + R_W_I @ t_LinI
    poses = np.repeat(np.eye(4)[None, :, :], len(lid_t), axis=0)
    poses[:, :3, :3] = np.einsum("nij,jk->nik", R_W_I_l, R_LtoI_true)
    poses[:, :3, 3] = p_W_I_l + np.einsum("nij,j->ni", R_W_I_l, t_LinI_true)

    odom = OdometryResult(
        stamps=lid_t,
        poses=poses,
        converged=np.ones(len(lid_t), dtype=bool),
        inlier_counts=np.full(len(lid_t), 2000, dtype=np.int32),
        map_p2plane_median_m=0.005,
        map_p2plane_rms_m=0.010,
    )
    return odom, imu


class TestSyntheticRecovery(unittest.TestCase):
    def test_exact_noiseless_recovery(self) -> None:
        R_true = Rotation.from_euler("ZYX", [-93.5, -1.2, 2.4], degrees=True).as_matrix()
        t_true = np.array([0.04, -0.02, -0.07], dtype=np.float64)
        to_true = 0.024
        bg_true = np.array([0.002, -0.003, 0.004], dtype=np.float64)
        ba_true = np.array([0.15, -0.10, 0.06], dtype=np.float64)

        odom, imu = _make_synthetic_dataset(R_true, t_true, to_true, bg_true, ba_true, noise_scale=0.0)

        rot_res = solve_rotation_and_time_offset(odom, imu, max_time_offset=0.15)
        rot_err_deg = np.degrees(
            np.linalg.norm(Rotation.from_matrix(R_true.T @ rot_res["R_LtoI"]).as_rotvec())
        )
        self.assertLess(rot_err_deg, 0.05)
        self.assertAlmostEqual(rot_res["time_offset"], to_true, delta=5e-4)
        np.testing.assert_allclose(rot_res["gyro_bias"], bg_true, atol=5e-4)
        self.assertIsNotNone(rot_res["sweep_offsets_ms"])
        self.assertEqual(len(rot_res["sweep_offsets_ms"]), 51)

        trans_res = solve_translation_gravity_bias(
            odom,
            imu,
            R_LtoI=rot_res["R_LtoI"],
            time_offset=rot_res["time_offset"],
            gyro_bias=rot_res["gyro_bias"],
            valid_scan_mask=odom.converged,
        )
        np.testing.assert_allclose(trans_res["t_LinI"], t_true, atol=2e-3)
        np.testing.assert_allclose(trans_res["accel_bias"], ba_true, atol=1e-2)

    def test_prior_and_fixed_translation_modes(self) -> None:
        R_true = Rotation.from_euler("ZYX", [45.0, 5.0, -3.0], degrees=True).as_matrix()
        t_true = np.array([0.03, 0.01, -0.06], dtype=np.float64)
        to_true = -0.015
        bg_true = np.array([0.001, 0.001, -0.002], dtype=np.float64)
        ba_true = np.array([0.10, 0.05, -0.04], dtype=np.float64)

        odom, imu = _make_synthetic_dataset(R_true, t_true, to_true, bg_true, ba_true, noise_scale=1.0)
        rot_res = solve_rotation_and_time_offset(odom, imu, max_time_offset=0.15)

        fixed_res = solve_translation_gravity_bias(
            odom,
            imu,
            R_LtoI=rot_res["R_LtoI"],
            time_offset=rot_res["time_offset"],
            gyro_bias=rot_res["gyro_bias"],
            valid_scan_mask=odom.converged,
            fix_t=t_true,
        )
        self.assertEqual(fixed_res["trans_mode"], "fixed")
        np.testing.assert_allclose(fixed_res["t_LinI"], t_true, atol=1e-12)

        prior_res = solve_translation_gravity_bias(
            odom,
            imu,
            R_LtoI=rot_res["R_LtoI"],
            time_offset=rot_res["time_offset"],
            gyro_bias=rot_res["gyro_bias"],
            valid_scan_mask=odom.converged,
            prior_t=t_true + np.array([0.01, -0.01, 0.01]),
            prior_t_sigma=0.03,
        )
        self.assertEqual(prior_res["trans_mode"], "prior")
        np.testing.assert_allclose(prior_res["t_LinI"], t_true, atol=1.5e-2)


class TestBagFormatLivoxAndAutoTopics(unittest.TestCase):
    def test_detect_bag_format(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bag_dir = root / "ros2_recording"
            bag_dir.mkdir()
            mcap_file = root / "recording.mcap"
            db3_file = root / "recording.db3"
            ros1_file = root / "legacy.bag"
            bad_file = root / "notes.txt"
            for f in (mcap_file, db3_file, ros1_file, bad_file):
                f.write_bytes(b"")

            self.assertEqual(detect_bag_format(bag_dir), "ros2_dir")
            self.assertEqual(detect_bag_format(mcap_file), "ros2_mcap")
            self.assertEqual(detect_bag_format(db3_file), "ros2_db3")
            self.assertEqual(detect_bag_format(ros1_file), "ros1_bag")
            with self.assertRaises(ValueError):
                detect_bag_format(bad_file)
            with self.assertRaises(FileNotFoundError):
                detect_bag_format(root / "does_not_exist.mcap")

    def test_parse_livox_custom_msg_v1_and_v2(self) -> None:
        ts2 = build_typestore("ros2_mcap")
        CP2 = ts2.types["livox_ros_driver2/msg/CustomPoint"]
        CM2 = ts2.types["livox_ros_driver2/msg/CustomMsg"]
        Header2 = ts2.types["std_msgs/msg/Header"]
        Time2 = ts2.types["builtin_interfaces/msg/Time"]

        # Header stamp = 100.000s, timebase = 100.002s (+2 ms shift)
        pts = [
            CP2(offset_time=0, x=0.0, y=0.0, z=0.0, reflectivity=0, tag=0, line=0),  # filtered (min_range)
            CP2(offset_time=10_000_000, x=2.0, y=0.0, z=0.0, reflectivity=100, tag=0, line=0),
            CP2(offset_time=50_000_000, x=3.0, y=4.0, z=0.0, reflectivity=120, tag=16, line=1),
            CP2(offset_time=90_000_000, x=50.0, y=0.0, z=0.0, reflectivity=80, tag=0, line=2),  # filtered (max_range)
            CP2(offset_time=95_000_000, x=float("nan"), y=1.0, z=1.0, reflectivity=0, tag=0, line=3),
        ]
        msg2 = CM2(
            header=Header2(stamp=Time2(sec=100, nanosec=0), frame_id="livox_frame"),
            timebase=100_002_000_000,
            point_num=len(pts),
            lidar_id=1,
            rsvd=np.zeros(3, dtype=np.uint8),
            points=pts,
        )
        raw_cdr = ts2.serialize_cdr(msg2, "livox_ros_driver2/msg/CustomMsg")
        dec2 = ts2.deserialize_cdr(raw_cdr, "livox_ros_driver2/msg/CustomMsg")
        xyz, rel_t, tf_name = parse_livox_custom_msg(dec2, min_range=0.5, max_range=40.0)
        self.assertEqual(tf_name, "offset_time")
        self.assertEqual(xyz.shape, (2, 3))
        np.testing.assert_allclose(rel_t, [0.012, 0.052], atol=1e-9)

        # Also verify driver v1 ROS 1 serialization roundtrip
        ts1 = build_typestore("ros1_bag")
        CP1 = ts1.types["livox_ros_driver/msg/CustomPoint"]
        CM1 = ts1.types["livox_ros_driver/msg/CustomMsg"]
        Header1 = ts1.types["std_msgs/msg/Header"]
        Time1 = ts1.types["builtin_interfaces/msg/Time"]
        msg1 = CM1(
            header=Header1(seq=1, stamp=Time1(sec=20, nanosec=0), frame_id="livox_avia"),
            timebase=0,
            point_num=1,
            lidar_id=0,
            rsvd=np.zeros(3, dtype=np.uint8),
            points=[CP1(offset_time=35_000_000, x=5.0, y=1.0, z=0.5, reflectivity=90, tag=0, line=0)],
        )
        raw_ros1 = ts1.serialize_ros1(msg1, "livox_ros_driver/msg/CustomMsg")
        dec1 = ts1.deserialize_ros1(raw_ros1, "livox_ros_driver/msg/CustomMsg")
        xyz1, rel_t1, _ = parse_livox_custom_msg(dec1, min_range=0.5, max_range=40.0)
        self.assertEqual(xyz1.shape, (1, 3))
        np.testing.assert_allclose(rel_t1, [0.035], atol=1e-9)

    def test_load_single_mcap_and_db3_files_with_livox_and_auto_topics(self) -> None:
        from rosbags.rosbag2 import StoragePlugin, Writer

        ts = build_typestore("ros2_mcap")
        CP = ts.types["livox_ros_driver2/msg/CustomPoint"]
        CM = ts.types["livox_ros_driver2/msg/CustomMsg"]
        ImuMsg = ts.types["sensor_msgs/msg/Imu"]
        Header = ts.types["std_msgs/msg/Header"]
        Time = ts.types["builtin_interfaces/msg/Time"]
        Quat = ts.types["geometry_msgs/msg/Quaternion"]
        Vec3 = ts.types["geometry_msgs/msg/Vector3"]

        cov9 = np.zeros(9, dtype=np.float64)
        base_sec = 1_700_000_000

        with tempfile.TemporaryDirectory() as td:
            for plugin, ext in ((StoragePlugin.MCAP, ".mcap"), (StoragePlugin.SQLITE3, ".db3")):
                bag_dir = Path(td) / f"livox_{ext[1:]}"
                with Writer(bag_dir, version=9, storage_plugin=plugin) as writer:
                    c_lid = writer.add_connection(
                        "/livox/lidar", "livox_ros_driver2/msg/CustomMsg", typestore=ts
                    )
                    c_imu = writer.add_connection("/livox/imu", "sensor_msgs/msg/Imu", typestore=ts)

                    # 200 IMU messages at 100 Hz over 2.0 s
                    for k in range(200):
                        t_ns = base_sec * 1_000_000_000 + k * 10_000_000
                        sec, nsec = divmod(t_ns, 1_000_000_000)
                        imu_m = ImuMsg(
                            header=Header(stamp=Time(sec=sec, nanosec=nsec), frame_id="livox_imu"),
                            orientation=Quat(x=0.0, y=0.0, z=0.0, w=1.0),
                            orientation_covariance=cov9,
                            angular_velocity=Vec3(x=0.01, y=-0.02, z=0.03),
                            angular_velocity_covariance=cov9,
                            linear_acceleration=Vec3(x=0.0, y=0.0, z=9.81),
                            linear_acceleration_covariance=cov9,
                        )
                        writer.write(c_imu, t_ns, ts.serialize_cdr(imu_m, "sensor_msgs/msg/Imu"))

                    # 15 LiDAR scans at 10 Hz with 120 points each
                    for s_i in range(15):
                        t_ns = base_sec * 1_000_000_000 + s_i * 100_000_000
                        sec, nsec = divmod(t_ns, 1_000_000_000)
                        pts = [
                            CP(
                                offset_time=p_i * 800_000,
                                x=2.0 + 0.05 * p_i,
                                y=0.5 * np.sin(p_i),
                                z=0.2 * np.cos(p_i),
                                reflectivity=100,
                                tag=0,
                                line=p_i % 4,
                            )
                            for p_i in range(120)
                        ]
                        cm = CM(
                            header=Header(stamp=Time(sec=sec, nanosec=nsec), frame_id="livox_frame"),
                            timebase=t_ns,
                            point_num=len(pts),
                            lidar_id=1,
                            rsvd=np.zeros(3, dtype=np.uint8),
                            points=pts,
                        )
                        writer.write(
                            c_lid, t_ns, ts.serialize_cdr(cm, "livox_ros_driver2/msg/CustomMsg")
                        )

                single_file = next(bag_dir.glob(f"*{ext}"))
                lidar_stream, imu_stream = load_bag(
                    single_file, lidar_topic="auto", imu_topic="auto", verbose=False
                )
                self.assertEqual(lidar_stream.topic, "/livox/lidar")
                self.assertEqual(lidar_stream.msg_type, "livox_ros_driver2/msg/CustomMsg")
                self.assertEqual(lidar_stream.time_field_name, "offset_time")
                self.assertEqual(lidar_stream.frame_id, "livox_frame")
                self.assertEqual(len(lidar_stream.scans), 15)
                self.assertAlmostEqual(lidar_stream.time_offset_range[0], 0.0, places=6)
                self.assertAlmostEqual(lidar_stream.time_offset_range[1], 119 * 0.0008, places=6)

                self.assertEqual(imu_stream.topic, "/livox/imu")
                self.assertEqual(imu_stream.frame_id, "livox_imu")
                self.assertEqual(len(imu_stream.stamps), 200)

    def test_topic_auto_detection_rules(self) -> None:
        logs: list[str] = []
        avail = {
            "/livox/lidar": "livox_ros_driver2/msg/CustomMsg",
            "/livox/imu": "sensor_msgs/msg/Imu",
            "/tf": "tf2_msgs/msg/TFMessage",
        }
        lid, imu = resolve_topics(avail, "auto", "auto", log_fn=logs.append)
        self.assertEqual((lid, imu), ("/livox/lidar", "/livox/imu"))
        self.assertEqual(len(logs), 2)

        # Multiple LiDAR topics where only one has messages -> auto picks non-empty one
        avail_multi = {
            "/velodyne_points": "sensor_msgs/msg/PointCloud2",
            "/livox/lidar": "livox_ros_driver2/msg/CustomMsg",
            "/imu": "sensor_msgs/msg/Imu",
        }
        lid2, imu2 = resolve_topics(
            avail_multi,
            "auto",
            "auto",
            msg_counts={"/velodyne_points": 0, "/livox/lidar": 150, "/imu": 3000},
        )
        self.assertEqual((lid2, imu2), ("/livox/lidar", "/imu"))

        # Multiple active LiDAR topics -> clean ambiguity error listing both
        with self.assertRaises(ValueError) as ctx:
            resolve_topics(
                avail_multi,
                "auto",
                "auto",
                msg_counts={"/velodyne_points": 120, "/livox/lidar": 150, "/imu": 3000},
            )
        err_msg = str(ctx.exception)
        self.assertIn("/velodyne_points", err_msg)
        self.assertIn("/livox/lidar", err_msg)
        self.assertIn("--lidar-topic", err_msg)

        # Missing explicit topic -> error lists matching candidates
        with self.assertRaises(ValueError) as ctx2:
            resolve_topics(avail, "/wrong_lidar", "/livox/imu")
        self.assertIn("/livox/lidar", str(ctx2.exception))


class TestAnomalyRejectionAndHtmlReport(unittest.TestCase):
    def test_anomaly_mount_flex_detection_and_recovery(self) -> None:
        R_true = Rotation.from_euler("ZYX", [-88.0, 2.5, -1.5], degrees=True).as_matrix()
        t_true = np.array([0.045, -0.015, -0.065], dtype=np.float64)
        to_true = 0.018
        bg_true = np.array([0.002, -0.001, 0.003], dtype=np.float64)
        ba_true = np.array([0.12, -0.08, 0.05], dtype=np.float64)

        odom, imu = _make_synthetic_dataset(
            R_true, t_true, to_true, bg_true, ba_true, duration_s=24.0, noise_scale=0.5
        )

        # Inject a 3-second mount-flex / odometry-slip anomaly on [10.0s, 13.0s]
        corrupted_poses = odom.poses.copy()
        rng = np.random.default_rng(77)
        for i, st in enumerate(odom.stamps):
            if 10.0 <= st <= 13.0:
                pert = Rotation.from_rotvec(rng.normal(0.0, np.radians(2.8), size=3)).as_matrix()
                corrupted_poses[i, :3, :3] = corrupted_poses[i, :3, :3] @ pert

        odom_anom = OdometryResult(
            stamps=odom.stamps,
            poses=corrupted_poses,
            converged=odom.converged.copy(),
            inlier_counts=odom.inlier_counts.copy(),
            map_p2plane_median_m=0.008,
            map_p2plane_rms_m=0.016,
        )

        rot_pre = solve_rotation_and_time_offset(odom_anom, imu, max_time_offset=0.15)
        valid_mask, anomalies = detect_anomalous_segments(
            odom_anom, imu, rot_pre["R_LtoI"], rot_pre["time_offset"], rot_pre["gyro_bias"]
        )

        self.assertGreaterEqual(len(anomalies), 1)
        # Injected window [10.5, 12.5] should be masked out, while clean ends stay True
        mid_bad = (odom_anom.stamps >= 10.5) & (odom_anom.stamps <= 12.5)
        clean_early = (odom_anom.stamps >= 2.0) & (odom_anom.stamps <= 7.5)
        clean_late = (odom_anom.stamps >= 16.0) & (odom_anom.stamps <= 21.5)
        self.assertFalse(np.any(valid_mask[mid_bad]))
        self.assertTrue(np.all(valid_mask[clean_early]))
        self.assertTrue(np.all(valid_mask[clean_late]))

        rot_clean = solve_rotation_and_time_offset(
            odom_anom,
            imu,
            valid_scan_mask=valid_mask,
            max_time_offset=0.15,
            init_R=rot_pre["R_LtoI"],
            init_to=rot_pre["time_offset"],
            init_bg=rot_pre["gyro_bias"],
        )
        rot_err_deg = np.degrees(
            np.linalg.norm(Rotation.from_matrix(R_true.T @ rot_clean["R_LtoI"]).as_rotvec())
        )
        self.assertLess(rot_err_deg, 0.15)

    def test_html_report_generation_and_urdf_convention(self) -> None:
        R_true = Rotation.from_euler("ZYX", [-91.2, 3.4, -2.1], degrees=True).as_matrix()
        t_true = np.array([0.05, -0.02, -0.06], dtype=np.float64)
        to_true = 0.021
        bg_true = np.array([0.002, -0.002, 0.001], dtype=np.float64)
        ba_true = np.array([0.11, -0.07, 0.04], dtype=np.float64)

        odom, imu = _make_synthetic_dataset(
            R_true, t_true, to_true, bg_true, ba_true, duration_s=20.0, noise_scale=0.5
        )
        rot = solve_rotation_and_time_offset(odom, imu, max_time_offset=0.15)
        trans = solve_translation_gravity_bias(
            odom,
            imu,
            R_LtoI=rot["R_LtoI"],
            time_offset=rot["time_offset"],
            gyro_bias=rot["gyro_bias"],
            valid_scan_mask=odom.converged,
        )
        traces = compute_diagnostic_traces(
            odom=odom,
            imu=imu,
            R_LtoI=rot["R_LtoI"],
            time_offset=rot["time_offset"],
            gyro_bias=rot["gyro_bias"],
            valid_scan_mask=odom.converged,
            max_time_offset=0.15,
            sweep_pass1={
                "offsets_ms": rot["sweep_offsets_ms"],
                "costs_deg": rot["sweep_costs_deg"],
            },
        )
        q_xyzw = Rotation.from_matrix(rot["R_LtoI"]).as_quat()
        eul_deg = Rotation.from_matrix(rot["R_LtoI"]).as_euler("xyz", degrees=True)
        report = QualityReport(
            total_duration_s=19.0,
            used_duration_s=19.0,
            num_scans_total=len(odom.stamps),
            num_scans_used=len(odom.stamps),
            imu_hz=imu.hz,
            lidar_hz=10.0,
            imu_burst_merged=0,
            rot_residual_rms_deg=rot["rot_rms_deg"],
            rot_residual_median_deg=rot["rot_median_deg"],
            rot_std_deg=rot["rot_std_deg"],
            time_offset_std_ms=rot["time_offset_std_ms"],
            trans_std_cm=trans["trans_std_cm"],
            trans_snr=trans["trans_snr"],
            trans_mode=trans["trans_mode"],
            accel_residual_rms=trans["accel_rms"],
            map_point_to_plane_median_cm=0.85,
            map_point_to_plane_rms_cm=1.42,
            anomalies=[],
            warnings=[],
            extra={
                "t_free_estimate_m": trans["t_free_estimate"].tolist(),
                "pass1_map_median_cm": 1.65,
                "pass1_map_rms_cm": 2.90,
                "lidar_frame_id": "livox_frame",
                "imu_frame_id": "imu_link",
                "lidar_msg_type": "livox_ros_driver2/msg/CustomMsg",
                "lidar_time_field": "offset_time",
                "max_time_offset_s": 0.15,
                **traces,
            },
        )
        calib_res = CalibResult(
            R_LtoI=rot["R_LtoI"],
            t_LinI=trans["t_LinI"],
            quat_xyzw=q_xyzw,
            euler_zyx_deg=eul_deg,
            time_offset=rot["time_offset"],
            gyro_bias=rot["gyro_bias"],
            accel_bias=trans["accel_bias"],
            gravity_in_world=trans["gravity_W"],
            lidar_topic="/livox/lidar",
            imu_topic="/livox/imu",
            report=report,
        )

        # Verify URDF rpy convention reconstructs R_LtoI exactly
        urdf = format_urdf_joint_snippet(calib_res)
        m_rpy = re.search(r'rpy="([^"]+)"', urdf)
        self.assertIsNotNone(m_rpy)
        rpy_vals = [float(x) for x in m_rpy.group(1).split()]
        R_reconstructed = Rotation.from_euler("xyz", rpy_vals, degrees=False).as_matrix()
        np.testing.assert_allclose(R_reconstructed, calib_res.R_LtoI, atol=1e-5)

        with tempfile.TemporaryDirectory() as td:
            out_html = Path(td) / "calib_report.html"
            save_html_report(calib_res, out_html, source_label="synthetic.mcap")
            doc = out_html.read_text(encoding="utf-8")

        self.assertTrue(doc.startswith("<!DOCTYPE html>"))
        # Zero external script/stylesheet links
        self.assertNotRegex(doc, r"<(script|link)[^>]+https?://")
        for expected_id in ("gyroX", "gyroY", "gyroZ", "sweepPlot", "resPlot", "snrPlot", "stdPlot"):
            self.assertIn(f'id="{expected_id}"', doc)
        for expected_tab in (
            "Standalone YAML",
            "FAST-LIO2",
            "FAST-LIVO2",
            "ROS 2 static_transform_publisher",
            "ros2 run tf2_ros static_transform_publisher",
            "&lt;joint",
        ):
            self.assertIn(expected_tab, doc)

        # Embedded DATA payload must parse under strict JSON (no NaN/Infinity)
        m_data = re.search(r"const DATA = (\{.*?\});", doc, flags=re.DOTALL)
        self.assertIsNotNone(m_data)
        parsed = json.loads(m_data.group(1))
        self.assertGreater(len(parsed["gyro_trace"]["t_s"]), 50)
        self.assertGreater(len(parsed["sweep_refined"]["offsets_ms"]), 50)

    def test_cli_parse_args_defaults(self) -> None:
        args = parse_args(["--bag", "demo.mcap"])
        self.assertEqual(args.lidar_topic, "auto")
        self.assertEqual(args.imu_topic, "auto")
        self.assertIsNone(args.report)
        self.assertFalse(args.no_report)

        args2 = parse_args(["--bag", "demo.mcap", "--no-report", "--report", "out.html"])
        self.assertTrue(args2.no_report)
        self.assertEqual(args2.report, Path("out.html"))


class TestMultiSensorEdgeCases(unittest.TestCase):
    def test_normalize_point_times_all_units(self) -> None:
        header_s = 1_700_000_123.5

        # 1) Relative seconds (Velodyne)
        rel_s = np.array([-0.10, -0.05, 0.0], dtype=np.float64)
        np.testing.assert_allclose(_normalize_point_times(rel_s, header_s), rel_s, atol=1e-9)

        # 2) UNIX epoch nanoseconds (Livox livox_ros_driver2 PointCloud2 float64 ~1.7e18)
        epoch_ns = header_s * 1e9 + np.array([0.0, 4.5e7, 9.8e7], dtype=np.float64)
        np.testing.assert_allclose(
            _normalize_point_times(epoch_ns, header_s), [0.0, 0.045, 0.098], atol=1e-5
        )
        # Epoch ns with mismatched header clock falls back to scan-start zeroing
        np.testing.assert_allclose(
            _normalize_point_times(epoch_ns, 0.0), [0.0, 0.045, 0.098], atol=1e-5
        )

        # 3) UNIX epoch microseconds & milliseconds
        epoch_us = header_s * 1e6 + np.array([0.0, 5.0e4, 9.5e4], dtype=np.float64)
        np.testing.assert_allclose(
            _normalize_point_times(epoch_us, header_s), [0.0, 0.050, 0.095], atol=1e-6
        )
        epoch_ms = header_s * 1e3 + np.array([0.0, 50.0, 95.0], dtype=np.float64)
        np.testing.assert_allclose(
            _normalize_point_times(epoch_ms, header_s), [0.0, 0.050, 0.095], atol=1e-6
        )

        # 4) UNIX epoch seconds (Hesai / RoboSense)
        epoch_s = header_s + np.array([0.0, 0.05, 0.099], dtype=np.float64)
        np.testing.assert_allclose(
            _normalize_point_times(epoch_s, header_s), [0.0, 0.05, 0.099], atol=1e-6
        )

        # 5) Relative nanoseconds (Ouster uint32 't'), microseconds, milliseconds
        np.testing.assert_allclose(
            _normalize_point_times(np.array([0.0, 5e7, 9.9e7]), header_s),
            [0.0, 0.05, 0.099],
            atol=1e-9,
        )
        np.testing.assert_allclose(
            _normalize_point_times(np.array([0.0, 5e4, 9.9e4]), header_s),
            [0.0, 0.05, 0.099],
            atol=1e-9,
        )
        np.testing.assert_allclose(
            _normalize_point_times(np.array([0.0, 50.0, 99.0]), header_s),
            [0.0, 0.05, 0.099],
            atol=1e-9,
        )

    def test_g_unit_imu_auto_scaling_and_translation_recovery(self) -> None:
        R_true = Rotation.from_euler("ZYX", [-90.0, 3.0, -2.0], degrees=True).as_matrix()
        t_true = np.array([0.04, -0.025, -0.06], dtype=np.float64)
        to_true = 0.015
        bg_true = np.array([0.001, -0.002, 0.002], dtype=np.float64)
        ba_true = np.array([0.12, -0.08, 0.05], dtype=np.float64)

        odom, imu_si = _make_synthetic_dataset(
            R_true, t_true, to_true, bg_true, ba_true, duration_s=20.0, noise_scale=0.0
        )

        # Simulate Livox Mid-360 built-in IMU publishing linear_acceleration in g (~1.0)
        imu_g_cleaned = clean_imu_samples(
            stamps=imu_si.stamps,
            gyro=imu_si.gyro,
            accel=imu_si.accel / 9.81,
            t0_epoch=0.0,
            gravity_norm=9.81,
        )
        self.assertTrue(imu_g_cleaned.accel_unit_scaled)
        self.assertAlmostEqual(imu_g_cleaned.accel_scale_factor, 9.81, places=6)
        self.assertGreater(float(np.median(np.linalg.norm(imu_g_cleaned.accel, axis=1))), 8.0)

        # Normal SI m/s^2 IMU must remain untouched
        imu_si_cleaned = clean_imu_samples(
            stamps=imu_si.stamps,
            gyro=imu_si.gyro,
            accel=imu_si.accel,
            t0_epoch=0.0,
            gravity_norm=9.81,
        )
        self.assertFalse(imu_si_cleaned.accel_unit_scaled)

        rot_res = solve_rotation_and_time_offset(odom, imu_g_cleaned, max_time_offset=0.15)
        trans_res = solve_translation_gravity_bias(
            odom,
            imu_g_cleaned,
            R_LtoI=rot_res["R_LtoI"],
            time_offset=rot_res["time_offset"],
            gyro_bias=rot_res["gyro_bias"],
            valid_scan_mask=odom.converged,
        )
        np.testing.assert_allclose(trans_res["t_LinI"], t_true, atol=2e-3)
        np.testing.assert_allclose(trans_res["accel_bias"], ba_true, atol=1e-2)

    def test_hz_independent_solver_at_20hz_and_5hz(self) -> None:
        self.assertEqual(_resolve_rotation_lags(np.arange(0.0, 5.0, 0.1), None), (1, 2, 4))
        self.assertEqual(_resolve_rotation_lags(np.arange(0.0, 5.0, 0.05), None), (1, 2, 4, 8))
        self.assertEqual(_resolve_rotation_lags(np.arange(0.0, 5.0, 0.2), None), (1, 2))

        self.assertEqual(_resolve_preint_window_steps(np.arange(0.0, 5.0, 0.1), None), (3, 5, 8))
        self.assertEqual(_resolve_preint_window_steps(np.arange(0.0, 5.0, 0.05), None), (6, 10, 16))
        self.assertEqual(_resolve_preint_window_steps(np.arange(0.0, 5.0, 0.2), None), (1, 2, 4))

        R_true = Rotation.from_euler("ZYX", [125.0, -4.0, 2.5], degrees=True).as_matrix()
        t_true = np.array([-0.03, 0.05, -0.08], dtype=np.float64)
        to_true = -0.018
        bg_true = np.array([0.002, 0.001, -0.003], dtype=np.float64)
        ba_true = np.array([-0.09, 0.11, 0.04], dtype=np.float64)

        for hz in (20.0, 5.0):
            odom, imu = _make_synthetic_dataset(
                R_true,
                t_true,
                to_true,
                bg_true,
                ba_true,
                duration_s=20.0,
                lidar_hz=hz,
                noise_scale=0.0,
            )
            rot_res = solve_rotation_and_time_offset(odom, imu, max_time_offset=0.15)
            rot_err_deg = np.degrees(
                np.linalg.norm(Rotation.from_matrix(R_true.T @ rot_res["R_LtoI"]).as_rotvec())
            )
            self.assertLess(rot_err_deg, 0.05)
            self.assertAlmostEqual(rot_res["time_offset"], to_true, delta=5e-4)

            trans_res = solve_translation_gravity_bias(
                odom,
                imu,
                R_LtoI=rot_res["R_LtoI"],
                time_offset=rot_res["time_offset"],
                gyro_bias=rot_res["gyro_bias"],
                valid_scan_mask=odom.converged,
            )
            np.testing.assert_allclose(trans_res["t_LinI"], t_true, atol=3e-3)


class TestObservabilityAndReliability(unittest.TestCase):
    def test_missing_per_point_time_has_zero_ramp_and_never_passes(self) -> None:
        # Construct an XYZ-only PointCloud2 with NO per-point timestamp field
        pts_in = np.array([[2.0, 0.0, 0.0], [3.0, 1.0, 0.0], [4.0, -1.0, 0.5]], dtype=np.float32)
        raw_bytes = pts_in.tobytes()
        pf = lambda name, off: SimpleNamespace(name=name, offset=off, datatype=7, count=1)
        pc2 = SimpleNamespace(
            header=SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=0), frame_id="lidar"),
            height=1,
            width=len(pts_in),
            fields=[pf("x", 0), pf("y", 4), pf("z", 8)],
            is_bigendian=False,
            point_step=12,
            data=raw_bytes,
        )
        xyz, rel_t, tf_name = parse_pointcloud2(pc2, min_range=0.5, max_range=40.0)
        self.assertIsNone(tf_name)
        self.assertEqual(xyz.shape, (3, 3))
        # Must NOT fabricate [-0.1, 0.0] ramp
        np.testing.assert_allclose(rel_t, np.zeros(3), atol=1e-12)

        # Even with tiny residuals and clean uncertainties, missing per-point time must NOT yield PASS
        R_id = np.eye(3)
        rep = QualityReport(
            total_duration_s=20.0,
            used_duration_s=20.0,
            num_scans_total=200,
            num_scans_used=200,
            imu_hz=200.0,
            lidar_hz=10.0,
            imu_burst_merged=0,
            rot_residual_rms_deg=0.05,
            rot_residual_median_deg=0.04,
            rot_std_deg=np.array([0.02, 0.02, 0.02]),
            time_offset_std_ms=0.05,
            trans_std_cm=np.array([0.5, 0.5, 0.5]),
            trans_snr=np.array([2.0, 2.0, 2.0]),
            trans_mode="free",
            accel_residual_rms=0.05,
            map_point_to_plane_median_cm=0.5,
            map_point_to_plane_rms_cm=0.8,
            warnings=[],
            extra={
                "has_per_point_time": False,
                "rot_observability": {"min_sv": 5.0, "cond": 1.5, "observable": True},
                "trans_observability": {"min_sv": 10.0, "cond": 1.5, "observable": True},
            },
        )
        res = CalibResult(
            R_LtoI=R_id,
            t_LinI=np.array([0.05, 0.0, 0.0]),
            quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            euler_zyx_deg=np.zeros(3),
            time_offset=0.02,
            gyro_bias=np.zeros(3),
            accel_bias=np.zeros(3),
            gravity_in_world=np.array([0.0, 0.0, -9.81]),
            lidar_topic="/lidar",
            imu_topic="/imu",
            report=rep,
        )
        qual = assess_quality(res)
        self.assertNotEqual(qual["status"], "PASS")
        self.assertEqual(qual["status"], "CHECK_WARNINGS")

    def test_degenerate_one_axis_rotation_and_planar_translation_flagged_unobservable(self) -> None:
        # Reproduce exact 1-axis Yaw degeneracy (true Yaw = 60 deg) AND arbitrary tilted 1-axis
        R_true = Rotation.from_euler("ZYX", [60.0, 0.0, 0.0], degrees=True).as_matrix()
        t_true = np.array([0.05, -0.03, -0.07], dtype=np.float64)
        to_true = 0.020
        g_W = np.array([0.0, 0.0, -9.81], dtype=np.float64)

        for axis_name, axis in (
            ("pure_z", np.array([0.0, 0.0, 1.0])),
            ("tilted_111", np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)),
        ):
            imu_t = np.arange(0.0, 20.0, 1.0 / 200.0)
            theta = 0.8 * np.sin(1.2 * imu_t) + 0.3 * np.sin(2.5 * imu_t)
            omega_s = 0.8 * 1.2 * np.cos(1.2 * imu_t) + 0.3 * 2.5 * np.cos(2.5 * imu_t)

            R_W_I = Rotation.from_rotvec(theta[:, None] * axis[None, :]).as_matrix()
            gyro = omega_s[:, None] * axis[None, :]
            # Planar XY motion (z = 0)
            px = 0.4 * np.sin(1.1 * imu_t)
            py = 0.35 * np.cos(1.4 * imu_t)
            ax_w = -0.4 * (1.1 ** 2) * np.sin(1.1 * imu_t)
            ay_w = -0.35 * (1.4 ** 2) * np.cos(1.4 * imu_t)
            acc_w = np.column_stack([ax_w, ay_w, np.zeros_like(imu_t)])
            accel = np.einsum("nji,nj->ni", R_W_I, acc_w - g_W[None, :])

            imu = ImuStream(stamps=imu_t, gyro=gyro, accel=accel, t0_epoch=0.0, raw_count=len(imu_t), hz=200.0)

            lid_t = np.arange(0.5, 19.5, 0.1)
            t_ev = lid_t + to_true
            th_l = 0.8 * np.sin(1.2 * t_ev) + 0.3 * np.sin(2.5 * t_ev)
            R_W_I_l = Rotation.from_rotvec(th_l[:, None] * axis[None, :]).as_matrix()
            p_W_I_l = np.column_stack([0.4 * np.sin(1.1 * t_ev), 0.35 * np.cos(1.4 * t_ev), np.zeros_like(t_ev)])
            poses = np.repeat(np.eye(4)[None, :, :], len(lid_t), axis=0)
            poses[:, :3, :3] = np.einsum("nij,jk->nik", R_W_I_l, R_true)
            poses[:, :3, 3] = p_W_I_l + np.einsum("nij,j->ni", R_W_I_l, t_true)
            odom = OdometryResult(
                stamps=lid_t,
                poses=poses,
                converged=np.ones(len(lid_t), dtype=bool),
                inlier_counts=np.full(len(lid_t), 2000, dtype=np.int32),
                map_p2plane_median_m=0.005,
                map_p2plane_rms_m=0.010,
            )

            rot_res = solve_rotation_and_time_offset(odom, imu, max_time_offset=0.15)
            with self.subTest(axis=axis_name):
                self.assertFalse(rot_res["rot_observability"]["observable"])
                # Unobservable direction must report +inf, NEVER 0.0 via pinv
                self.assertFalse(np.all(np.isfinite(rot_res["rot_std_deg"])))
                self.assertTrue(any(math.isinf(float(v)) for v in rot_res["rot_std_deg"]))

                trans_res = solve_translation_gravity_bias(
                    odom,
                    imu,
                    R_LtoI=R_true,
                    time_offset=to_true,
                    gyro_bias=np.zeros(3),
                    valid_scan_mask=odom.converged,
                )
                self.assertFalse(trans_res["trans_observability"]["observable"])
                self.assertFalse(np.all(np.isfinite(trans_res["trans_std_cm"])))

                rep = QualityReport(
                    total_duration_s=19.0,
                    used_duration_s=19.0,
                    num_scans_total=len(lid_t),
                    num_scans_used=len(lid_t),
                    imu_hz=200.0,
                    lidar_hz=10.0,
                    imu_burst_merged=0,
                    rot_residual_rms_deg=rot_res["rot_rms_deg"],
                    rot_residual_median_deg=rot_res["rot_median_deg"],
                    rot_std_deg=rot_res["rot_std_deg"],
                    time_offset_std_ms=rot_res["time_offset_std_ms"],
                    trans_std_cm=trans_res["trans_std_cm"],
                    trans_snr=trans_res["trans_snr"],
                    trans_mode="free",
                    accel_residual_rms=trans_res["accel_rms"],
                    map_point_to_plane_median_cm=0.5,
                    map_point_to_plane_rms_cm=1.0,
                    warnings=["Degenerate rotational excitation detected"],
                    extra={
                        "has_per_point_time": True,
                        "rot_observability": rot_res["rot_observability"],
                        "trans_observability": trans_res["trans_observability"],
                    },
                )
                res = CalibResult(
                    R_LtoI=rot_res["R_LtoI"],
                    t_LinI=trans_res["t_LinI"],
                    quat_xyzw=Rotation.from_matrix(rot_res["R_LtoI"]).as_quat(),
                    euler_zyx_deg=Rotation.from_matrix(rot_res["R_LtoI"]).as_euler("xyz", degrees=True),
                    time_offset=rot_res["time_offset"],
                    gyro_bias=rot_res["gyro_bias"],
                    accel_bias=trans_res["accel_bias"],
                    gravity_in_world=trans_res["gravity_W"],
                    lidar_topic="/lidar",
                    imu_topic="/imu",
                    report=rep,
                )
                self.assertEqual(assess_quality(res)["status"], "LOW_CONFIDENCE")

                # YAML must remain strictly parseable with .inf for unobservable axes
                parsed_yaml = yaml.safe_load(format_extrinsic_yaml(res))
                self.assertEqual(parsed_yaml["diagnostics"]["quality_status"], "LOW_CONFIDENCE")
                self.assertFalse(parsed_yaml["diagnostics"]["rot_observability"]["observable"])
                self.assertTrue(any(math.isinf(v) for v in parsed_yaml["diagnostics"]["rot_std_deg"]))
                self.assertGreaterEqual(len(parsed_yaml["diagnostics"]["warnings"]), 1)

    def test_segment_consistency_clean_vs_drifted_and_yaml_diagnostics(self) -> None:
        R_true = Rotation.from_euler("ZYX", [-92.0, 2.0, -1.5], degrees=True).as_matrix()
        t_true = np.array([0.04, -0.02, -0.06], dtype=np.float64)
        to_true = 0.020
        bg_true = np.array([0.001, -0.002, 0.002], dtype=np.float64)
        ba_true = np.array([0.10, -0.08, 0.05], dtype=np.float64)

        odom, imu = _make_synthetic_dataset(
            R_true, t_true, to_true, bg_true, ba_true, duration_s=24.0, noise_scale=0.0
        )
        rot = solve_rotation_and_time_offset(odom, imu, max_time_offset=0.15)
        trans = solve_translation_gravity_bias(
            odom,
            imu,
            R_LtoI=rot["R_LtoI"],
            time_offset=rot["time_offset"],
            gyro_bias=rot["gyro_bias"],
            valid_scan_mask=odom.converged,
        )
        cons_clean = evaluate_segment_consistency(
            odom=odom,
            imu=imu,
            valid_scan_mask=odom.converged,
            R_init=rot["R_LtoI"],
            time_offset_init=rot["time_offset"],
            gyro_bias_init=rot["gyro_bias"],
            max_time_offset=0.15,
        )
        self.assertTrue(cons_clean["available"])
        self.assertLess(cons_clean["max_rot_diff_deg"], 0.15)
        self.assertLess(cons_clean["max_time_offset_diff_ms"], 1.0)
        self.assertLess(cons_clean["max_trans_diff_cm"], 1.0)

        # Simulate a 4-degree permanent mount slip halfway through the recording
        R_slip = Rotation.from_euler("z", 4.0, degrees=True).as_matrix()
        slipped_poses = odom.poses.copy()
        half = len(odom.stamps) // 2
        slipped_poses[half:, :3, :3] = np.einsum("nij,jk->nik", slipped_poses[half:, :3, :3], R_slip)
        odom_slip = OdometryResult(
            stamps=odom.stamps,
            poses=slipped_poses,
            converged=odom.converged.copy(),
            inlier_counts=odom.inlier_counts.copy(),
            map_p2plane_median_m=0.006,
            map_p2plane_rms_m=0.012,
        )
        cons_slip = evaluate_segment_consistency(
            odom=odom_slip,
            imu=imu,
            valid_scan_mask=odom_slip.converged,
            R_init=rot["R_LtoI"],
            time_offset_init=rot["time_offset"],
            gyro_bias_init=rot["gyro_bias"],
            max_time_offset=0.15,
        )
        self.assertTrue(cons_slip["available"])
        self.assertGreater(cons_slip["max_rot_diff_deg"], 3.0)

        # Verify YAML persists segment_consistency & PASS status on clean data
        rep_clean = QualityReport(
            total_duration_s=23.0,
            used_duration_s=23.0,
            num_scans_total=len(odom.stamps),
            num_scans_used=len(odom.stamps),
            imu_hz=200.0,
            lidar_hz=10.0,
            imu_burst_merged=0,
            rot_residual_rms_deg=rot["rot_rms_deg"],
            rot_residual_median_deg=rot["rot_median_deg"],
            rot_std_deg=rot["rot_std_deg"],
            time_offset_std_ms=rot["time_offset_std_ms"],
            trans_std_cm=trans["trans_std_cm"],
            trans_snr=trans["trans_snr"],
            trans_mode="free",
            accel_residual_rms=trans["accel_rms"],
            map_point_to_plane_median_cm=0.5,
            map_point_to_plane_rms_cm=0.9,
            warnings=[],
            extra={
                "has_per_point_time": True,
                "rot_observability": rot["rot_observability"],
                "trans_observability": trans["trans_observability"],
                "segment_consistency": cons_clean,
            },
        )
        res_clean = CalibResult(
            R_LtoI=rot["R_LtoI"],
            t_LinI=trans["t_LinI"],
            quat_xyzw=Rotation.from_matrix(rot["R_LtoI"]).as_quat(),
            euler_zyx_deg=Rotation.from_matrix(rot["R_LtoI"]).as_euler("xyz", degrees=True),
            time_offset=rot["time_offset"],
            gyro_bias=rot["gyro_bias"],
            accel_bias=trans["accel_bias"],
            gravity_in_world=trans["gravity_W"],
            lidar_topic="/lidar",
            imu_topic="/imu",
            report=rep_clean,
        )
        self.assertEqual(assess_quality(res_clean)["status"], "PASS")
        parsed_clean = yaml.safe_load(format_extrinsic_yaml(res_clean))
        self.assertEqual(parsed_clean["diagnostics"]["quality_status"], "PASS")
        self.assertTrue(parsed_clean["diagnostics"]["has_per_point_time"])
        self.assertEqual(parsed_clean["diagnostics"]["warnings"], [])
        self.assertIn("segment_consistency", parsed_clean["diagnostics"])
        self.assertLess(parsed_clean["diagnostics"]["segment_consistency"]["max_rot_diff_deg"], 0.15)


if __name__ == "__main__":
    unittest.main()
