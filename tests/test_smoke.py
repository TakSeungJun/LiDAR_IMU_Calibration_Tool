"""Synthetic rigid-body smoke tests for rotation, time-offset, and translation solvers."""

from __future__ import annotations

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from li_calib.data_types import ImuStream
from li_calib.odometry import OdometryResult
from li_calib.solver import solve_rotation_and_time_offset, solve_translation_gravity_bias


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


if __name__ == "__main__":
    unittest.main()
