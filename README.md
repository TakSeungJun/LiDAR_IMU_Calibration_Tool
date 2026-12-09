# lidar-imu-calib

Fast, targetless, **ROS 2-native** LiDAR–IMU extrinsic and time-offset calibration tool built for real lab rigs (no Docker, no ROS 1 bag conversion).

## Why this tool?
Full research calibration suites (like iKalibr) often require ROS 1 Docker setups, multi-minute batch runs, and strict rigid/low-noise sensor assumptions. In everyday lab setups—especially with consumer MEMS IMUs, USB timestamp bursts, or temporary tape/bracket mounts—short lever arms (~5–10 cm) can easily diverge.

`lidar-imu-calib` solves this in **~5–15 seconds** directly from ROS 2 bags or live ROS 2 topics:
- **Zero Docker / Zero ROS 1 conversion**: reads ROS 2 (`sqlite3`/`mcap`) bags, ROS 1 `.bag` files, or live ROS 2 topics directly.
- **Live guided capture (`--live`)**: 3 s static baseline warmup + real-time terminal HUD showing `Roll / Pitch / Yaw` excitation progress bars.
- **Two-pass deskewed KD-tree GICP odometry**: midpoint-corrected Pass 1 initialization followed by per-point IMU deskewing and exact KD-tree GICP scan-to-map refinement.
- **Automatic lab safeguards**:
  - Merges USB burst near-duplicate IMU timestamps (`dt < 0.5 ms`).
  - Automatically detects and excludes anomalous / mount-flex time segments.
  - Reports formal per-axis `1-sigma` uncertainty and 5 cm lever-arm SNR warnings.
  - Supports tape-measured soft Gaussian prior (`--prior-t`) or fixed translation (`--fix-t`).
- **Ready-to-use YAML export**: outputs a clean `lidar_imu_extrinsic.yaml` and optionally clones a FAST-LIVO2 config YAML without modifying your original template.

---

## Installation

```bash
pip3 install -r requirements.txt
# Optional: install `lidar-imu-calib` CLI command in editable mode
pip3 install -e . --no-build-isolation --no-deps
```

*Note: Offline `--bag` mode works even without ROS 2 installed. Live `--live` mode uses your sourced ROS 2 Python environment (`rclpy`, `sensor_msgs`).*

---

## Usage

### 1. Live ROS 2 Guided Capture + Calibration
```bash
source /opt/ros/humble/setup.bash
python3 calibrate_lidar_imu.py --live \
  --lidar-topic /velodyne_points \
  --imu-topic /imu \
  --save-bag bags/calib_run1 \
  --output lidar_imu_extrinsic.yaml
```
1. **Phase 1 (3 s)**: Hold the rig still to verify topics and measure baseline IMU noise.
2. **Phase 2 (20–60 s)**: Smoothly rotate across Roll, Pitch, Yaw and translate in a structured indoor/outdoor area until all 3 axes hit target (or press `Ctrl+C`).

### 2. Offline Calibration from ROS 2 Bag (or ROS 1 `.bag`)
```bash
# Unconstrained calibration
python3 calibrate_lidar_imu.py \
  --bag /path/to/ros2_bag_dir \
  --lidar-topic /velodyne_points \
  --imu-topic /imu \
  --output lidar_imu_extrinsic.yaml

# With tape-measured translation prior (+/- 3 cm)
python3 calibrate_lidar_imu.py \
  --bag /path/to/ros2_bag_dir \
  --prior-t 0.03 0.00 -0.06 --prior-t-sigma 0.03 \
  --output lidar_imu_extrinsic.yaml

# Fix translation to CAD / tape measurement (solves R, time offset, gravity, IMU bias)
python3 calibrate_lidar_imu.py \
  --bag /path/to/ros2_bag_dir \
  --fix-t 0.03 0.00 -0.06 \
  --output lidar_imu_extrinsic.yaml
```

### 3. Export a Separate FAST-LIVO2 Config YAML
```bash
python3 calibrate_lidar_imu.py \
  --bag /path/to/ros2_bag_dir \
  --output lidar_imu_extrinsic.yaml \
  --fastlivo-template /path/to/base_config.yaml \
  --fastlivo-out /path/to/calibrated_config.yaml
```

---

## Method Overview

1. **Pass 1 VGICP Odometry & Global Hand-Eye Init**: Runs fast scan-to-map VGICP (`small_gicp`) on raw scans, shifts scan timestamps to the scan midpoint (`header.stamp + mean(rel_times)`), and performs a global time-offset sweep + trimmed SVD Kabsch + robust `SO(3)` refinement to obtain initial `(R_LtoI, time_offset, gyro_bias)`.
2. **Pass 2 IMU Deskewing & KD-Tree GICP Refinement**: Deskews every LiDAR point using continuous-time IMU rotation, refines every scan pose against a dense KD-tree GICP map with IMU-predicted initial rotation, and rejects sliding windows with anomalous rotation residuals or gyro/LiDAR angular-rate scale mismatches.
3. **Velocity-Eliminated Preintegration for Translation, Gravity & Accel Bias**: Eliminates linear velocity variables algebraically across overlapping double-window intervals, solves `(t_LinI, g_W, b_a)` with exact norm-constrained gravity and Huber/soft-L1 loss, and computes formal `1-sigma` covariance and lever-arm SNR per axis.

---

## Coordinate & Time Convention

Matches **iKalibr**, **FAST-LIO2**, and **FAST-LIVO2**:
- **Spatial**: `p_imu = R_LtoI @ p_lidar + t_LinI` (`t_LinI` is the LiDAR origin expressed in the IMU frame)
- **Temporal**: `t_imu = t_lidar + time_offset_lidar_to_imu` (for FAST-LIVO2, set `imu_time_offset: +time_offset_lidar_to_imu`)

---

## Running Unit Tests

```bash
python3 -m unittest discover -s tests -v
```
