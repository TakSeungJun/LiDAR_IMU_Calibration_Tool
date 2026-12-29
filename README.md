# lidar-imu-calib

Targetless LiDAR-IMU extrinsic and time-offset calibration directly from ROS 2 bags (`.mcap`, `.db3`, or bag directories), ROS 1 `.bag` files, or live ROS 2 topics, with a self-contained HTML diagnostic report.

Runs in 5 to 15 seconds on typical 20 to 60 second recordings with pure Python and `small_gicp`, with no Docker container, no ROS 1 bag conversion, and no `matplotlib` dependency.

## Real lab example (VLP-32C + 100 Hz MEMS IMU, 89.5 s ROS 2 bag)

Running `lidar-imu-calib --bag bags/lab_vlp32c_imu` on an 89.5 s handheld indoor recording (894 scans, 8,976 IMU samples) auto-detects `/velodyne_points` and `/imu`, merges 70 USB burst IMU packets (`dt < 0.5 ms`), excludes two 2 s mount-flex segments (`gyro/lidar scale -5.1%` and `-4.7%`), and converges in ~20 s. Formal model 1-sigma precision is `±0.05 deg` and `+21.26 ± 0.19 ms` (`rot min_sv=4.58`, `cond=1.7`), while automatic 3-chunk cross-segment repeatability reports `max ΔR = 1.08 deg`, `max Δto = 1.59 ms`, and `max Δt = 8.81 cm` in free mode (triggering a `CHECK WARNINGS` notice to verify short-lever translation with `--prior-t` or `--fix-t`). Formal 1-sigma values reflect optimizer model precision rather than absolute ground-truth error.

![CLI run on 89.5 s VLP-32C + IMU ROS 2 bag](https://raw.githubusercontent.com/TakSeungJun/LiDAR_IMU_Calibration_Tool/main/docs/assets/demo_cli_live.gif)

### Pass 1 raw map vs Pass 2 deskewed map

Per-point IMU deskewing and KD-tree GICP refinement tighten wall sharpness across the room from `0.81 cm` median (`1.74 cm` RMS) down to `0.69 cm` median (`1.45 cm` RMS), removing motion-skew smearing on corners and 12 m walls.

![Pass 1 raw VGICP vs Pass 2 IMU-deskewed KD-tree GICP](https://raw.githubusercontent.com/TakSeungJun/LiDAR_IMU_Calibration_Tool/main/docs/assets/map_before_after.png)

### Self-contained HTML diagnostic report

Every run writes `calib_report.html` with synchronized X/Y/Z angular-velocity overlays (`r = 0.976 / 0.993 / 0.9998` on this bag), shaded anomaly windows, the global time-offset sweep valley, per-step rotation residuals, 5 cm lever-arm SNR and 1-sigma observability bars, and one-click copy tabs for YAML, FAST-LIO2, FAST-LIVO2, ROS 2 `static_transform_publisher`, and URDF.

![Self-contained HTML diagnostic report](https://raw.githubusercontent.com/TakSeungJun/LiDAR_IMU_Calibration_Tool/main/docs/assets/report_overview.png)

## 30-second quickstart

### Install

```bash
pip install lidar-imu-calib
```

Or install from source:

```bash
git clone https://github.com/TakSeungJun/LiDAR_IMU_Calibration_Tool.git
cd LiDAR_IMU_Calibration_Tool
pip3 install -e .
```

If you prefer not to install the package entry point, install the dependencies and invoke the script directly:

```bash
pip3 install -r requirements.txt
python3 calibrate_lidar_imu.py --help
```

Offline `--bag` mode works without ROS 2 installed. Live `--live` mode uses your sourced ROS 2 Python environment (`rclpy`, `sensor_msgs`, and `livox_ros_driver2` if subscribing to live Livox `CustomMsg`).

### Run on a bag (auto-detects format and topics)

```bash
# Works with a ROS 2 bag directory, a single .mcap or .db3 file, or a ROS 1 .bag file.
# Automatically selects the LiDAR (PointCloud2 or Livox CustomMsg) and IMU topics when unambiguous.
lidar-imu-calib --bag /path/to/recording.mcap
```

This writes two files in the current directory:

- `lidar_imu_extrinsic.yaml`: standalone calibration result and diagnostics
- `calib_report.html`: interactive offline report with plots and one-click copy snippets (pass `--report path/to/report.html` to choose the path, or `--no-report` to skip it)

### Common workflows

Explicit topic selection (required when a bag contains multiple LiDAR or IMU topics):

```bash
lidar-imu-calib \
  --bag /path/to/ros2_bag_dir \
  --lidar-topic /livox/lidar \
  --imu-topic /livox/imu \
  --output lidar_imu_extrinsic.yaml
```

Short lever arms (5 to 10 cm) on noisy MEMS IMUs with a tape-measured soft prior (`+/- 3 cm`) or fixed CAD translation:

```bash
# Soft Gaussian prior on t_LinI
lidar-imu-calib --bag /path/to/recording.mcap \
  --prior-t 0.03 0.00 -0.06 --prior-t-sigma 0.03

# Fix translation to CAD/tape value and solve R, time offset, gravity, and IMU biases
lidar-imu-calib --bag /path/to/recording.mcap \
  --fix-t 0.03 0.00 -0.06
```

Live ROS 2 guided capture (3 s static noise baseline followed by a live Roll/Pitch/Yaw excitation progress bar):

```bash
source /opt/ros/humble/setup.bash
lidar-imu-calib --live \
  --save-bag bags/calib_run1 \
  --output lidar_imu_extrinsic.yaml
```

Clone a FAST-LIVO2 config YAML with calibrated extrinsics and `imu_time_offset` (leaves the original template untouched):

```bash
lidar-imu-calib --bag /path/to/recording.mcap \
  --fastlivo-template /path/to/base_config.yaml \
  --fastlivo-out /path/to/calibrated_config.yaml
```

## Comparison with existing tools

| Feature | `lidar-imu-calib` | `iKalibr` | `LI-Init` | `lidar_align` |
| --- | --- | --- | --- | --- |
| ROS 2 / `.mcap` / `.db3` native | Yes (plus ROS 1 `.bag`) | ROS 1 / ROS 2 (Docker typical) | ROS 1 (`catkin`) | ROS 1 (`catkin`) |
| Livox `CustomMsg` + `PointCloud2` | Both (v1 & v2 `CustomMsg`) | Yes | Yes (Livox/Ouster/VLP) | `PointCloud2` |
| Time-offset estimation | Yes (global sweep + refinement) | Yes (continuous-time) | Yes | Yes (1D sweep) |
| Typical setup & run time | `pip install`, 5-15 s | Heavy C++ / Docker, minutes | C++ build, 1-3 min | C++ build, 1-5 min |
| Mount-flex / anomaly rejection | Automatic sliding-window MAD | No (assumes rigid body) | No | No |
| Translation prior / fix (`--prior-t`, `--fix-t`) | Built-in CLI flags | Config-level | No | No |
| Visual verification | Self-contained HTML report | Plots / RViz | RViz | Trajectory dump |
| Multi-camera / radar / IMU intrinsics | No (LiDAR-IMU only) | Yes | No | No |

When to use something else: if you need joint camera-LiDAR-IMU-radar calibration, IMU intrinsic calibration, or continuous-time B-spline calibration on a rigidly machined rig with sub-millimeter targets, use [iKalibr](https://github.com/Unsigned-Long/iKalibr). If you only need LiDAR-IMU rotation, translation, and time offset from a ROS 2 bag or live rig in under a minute, or if you are calibrating a temporary/tape-mounted lab rig with a consumer MEMS IMU, this tool is built for that workflow.

## Supported inputs and HTML diagnostic report

Inputs supported out of the box:

- Bag formats: ROS 2 bag directories, standalone `.mcap` files, standalone `.db3` files, and ROS 1 `.bag` files
- LiDAR messages: `sensor_msgs/msg/PointCloud2` (auto-normalizes per-point `time`, `t`, `offset_time`, `timestamp`, `time_offset` across relative s/ms/us/ns and epoch s/ms/us/ns, including Livox `PointCloud2` float64 epoch ns) and Livox `livox_ros_driver2/msg/CustomMsg` or `livox_ros_driver/msg/CustomMsg` (per-point `offset_time` in ns)
- Topic discovery: `--lidar-topic auto` and `--imu-topic auto` (the defaults) auto-select unique matching topics and print a candidate list if multiple sensors exist in the bag

The generated `calib_report.html` has zero external JS/CSS/font dependencies and opens directly in any local browser. It includes:

1. Summary cards for Euler RPY (+/- 1-sigma), `t_LinI` (+/- 1-sigma and mode), `time_offset` (+/- 1-sigma), Pass 1 vs Pass 2 map point-to-plane sharpness (cm), and an overall status badge (`PASS`, `CHECK WARNINGS`, or `LOW CONFIDENCE`)
2. Synchronized X/Y/Z angular velocity overlays comparing LiDAR `omega_L(t)` against calibrated IMU `R_LtoI^T (omega_IMU - b_g)` at `t + dt`, with excluded anomaly/mount-flex intervals shaded in red
3. Global time-offset sweep cost curve (Pass 1 coarse vs Pass 2 refined) and per-step geodesic rotation residual over time (deg)
4. Per-axis 5 cm lever-arm SNR and formal 1-sigma translation uncertainty (cm) bar charts with warning threshold lines
5. One-click copy tabs for Standalone YAML, `FAST-LIO2`, `FAST-LIVO2`, a one-line `ros2 run tf2_ros static_transform_publisher` command, and a `URDF <joint>` block

## Method overview

1. Pass 1 VGICP odometry and global Hand-Eye init: runs scan-to-map VGICP (`small_gicp`) on raw scans, shifts scan timestamps to the scan midpoint (`header.stamp + mean(rel_times)`), sweeps `time_offset` globally with trimmed IRLS Kabsch SVD, and refines `(R_LtoI, time_offset, gyro_bias)` on `SO(3)` with `soft_l1` loss.
2. Pass 2 IMU deskewing and KD-tree GICP refinement: deskews every LiDAR point with continuous-time IMU rotation and linear velocity, refines each scan against a dense KD-tree GICP map using IMU-predicted initial rotation, and rejects sliding windows with elevated rotation residual MAD or gyro/LiDAR angular-rate scale mismatch.
3. Velocity-eliminated double-window preintegration: eliminates linear velocity algebraically across overlapping double-window intervals and solves `(t_LinI, g_W, b_a)` with exact gravity norm constraint, `soft_l1` loss, optional `--prior-t` / `--fix-t`, formal 1-sigma covariance, and per-axis 5 cm lever-arm SNR.
4. Lab safeguards and reliability checks: merges USB burst near-duplicate IMU packets (`dt < 0.5 ms`), auto-scales `g`-unit IMU acceleration (such as Livox Mid-360 built-in IMUs) to `m/s^2`, adapts rotation lags and preintegration windows to any LiDAR scan rate (5-20+ Hz), checks Jacobian SVD observability (flagging rank-deficient 1-axis or planar motion as `LOW CONFIDENCE` instead of reporting zero uncertainty via `pinv`), blocks `PASS` when per-point timestamps are absent (avoiding synthetic deskew bias), runs an automatic 2-3 chunk cross-segment repeatability check, and writes `quality_status`, observability metrics, repeatability, and warnings into both `lidar_imu_extrinsic.yaml` and `calib_report.html`.

## Coordinate and time convention

The spatial and temporal definitions match iKalibr, FAST-LIO2, and FAST-LIVO2:

- Spatial: `p_imu = R_LtoI @ p_lidar + t_LinI` (`t_LinI` is the LiDAR origin expressed in the IMU frame)
- Temporal: `t_imu = t_lidar + time_offset_lidar_to_imu`

| Target | Parameter mapping |
| --- | --- |
| `FAST-LIO2` | `mapping.extrinsic_R = R_LtoI`, `mapping.extrinsic_T = t_LinI`, `common.time_offset_lidar_to_imu = +time_offset` |
| `FAST-LIVO2` | `extrin_calib.extrinsic_R = R_LtoI`, `extrin_calib.extrinsic_T = t_LinI`, `time_offset.imu_time_offset = +time_offset` |
| `ROS 2 TF2` | `--frame-id <imu_frame> --child-frame-id <lidar_frame>` with `t_LinI` and `quat_xyzw` |
| `URDF <joint>` | `<parent link="<imu_frame>"/>`, `<child link="<lidar_frame>"/>`, `xyz = t_LinI`, `rpy` in radians (extrinsic XYZ = `Rz(yaw) Ry(pitch) Rx(roll)`) |

## Running unit tests

```bash
python3 -m unittest discover -s tests -v
```

## Citation

If you use `lidar-imu-calib` in a research project or technical report, see [CITATION.cff](https://github.com/TakSeungJun/LiDAR_IMU_Calibration_Tool/blob/main/CITATION.cff) or use the GitHub "Cite this repository" button.

## License

MIT License. See [LICENSE](https://github.com/TakSeungJun/LiDAR_IMU_Calibration_Tool/blob/main/LICENSE).
