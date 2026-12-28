"""Command-line interface for ROS 2-native LiDAR-IMU spatiotemporal calibration."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .bag_io import load_bag
from .exporter import format_summary, save_extrinsic_yaml, save_fastlivo_yaml
from .live_capture import capture_live_ros2
from .report import save_html_report
from .solver import calibrate_lidar_imu


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="lidar-imu-calib",
        description="ROS 2-native lab LiDAR-IMU extrinsic & time-offset calibration (no Docker).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--bag",
        type=Path,
        help="Path to a ROS 2 bag directory, single .mcap/.db3 file, or ROS 1 .bag file.",
    )
    src.add_argument(
        "--live",
        action="store_true",
        help="Capture live ROS 2 topics with guided 3-axis excitation HUD, then calibrate.",
    )

    parser.add_argument(
        "--lidar-topic",
        default="auto",
        help="LiDAR topic (PointCloud2 or Livox CustomMsg), or 'auto' to auto-detect",
    )
    parser.add_argument(
        "--imu-topic",
        default="auto",
        help="IMU topic (sensor_msgs/Imu), or 'auto' to auto-detect",
    )
    parser.add_argument("--begin-time", type=float, default=0.0, help="Bag start offset in seconds")
    parser.add_argument(
        "--duration",
        type=float,
        default=-1.0,
        help="Duration in seconds to use from bag (<0 uses full bag)",
    )
    parser.add_argument("--min-range", type=float, default=0.6, help="Min LiDAR point range (m)")
    parser.add_argument("--max-range", type=float, default=40.0, help="Max LiDAR point range (m)")

    # Odometry & solver tuning
    parser.add_argument(
        "--voxel-resolution",
        type=float,
        default=0.5,
        help="VGICP voxel map resolution (m): 0.5 indoor, 1.0 outdoor",
    )
    parser.add_argument(
        "--downsample",
        type=float,
        default=0.15,
        help="Per-scan voxel downsampling resolution (m)",
    )
    parser.add_argument(
        "--max-time-offset",
        type=float,
        default=0.25,
        help="Time offset search bound +/- seconds",
    )
    parser.add_argument("--gravity", type=float, default=9.81, help="Local gravity magnitude (m/s^2)")
    parser.add_argument(
        "--no-anomaly-reject",
        action="store_true",
        help="Disable automatic rejection of anomalous / mount-flex segments",
    )

    # Lab-friendly translation prior / fix
    trans = parser.add_mutually_exclusive_group()
    trans.add_argument(
        "--prior-t",
        type=float,
        nargs=3,
        metavar=("TX", "TY", "TZ"),
        help="Soft Gaussian prior for t_LinI (LiDAR origin in IMU frame, meters)",
    )
    trans.add_argument(
        "--fix-t",
        type=float,
        nargs=3,
        metavar=("TX", "TY", "TZ"),
        help="Fix t_LinI (LiDAR origin in IMU frame, meters) and solve R, time offset, gravity, bias",
    )
    parser.add_argument(
        "--prior-t-sigma",
        type=float,
        default=0.03,
        help="1-sigma uncertainty (m) for --prior-t",
    )

    # Live mode options
    parser.add_argument("--static-seconds", type=float, default=3.0, help="Live static warmup (s)")
    parser.add_argument("--min-motion-seconds", type=float, default=20.0, help="Live min motion (s)")
    parser.add_argument("--max-motion-seconds", type=float, default=60.0, help="Live max motion (s)")
    parser.add_argument(
        "--target-travel-deg",
        type=float,
        default=180.0,
        help="Target cumulative rotation travel per axis (deg) in live mode",
    )
    parser.add_argument(
        "--save-bag",
        type=Path,
        default=None,
        help="Optional ROS 2 bag output directory when running --live",
    )

    # Output options
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("lidar_imu_extrinsic.yaml"),
        help="Output YAML path for standalone calibration result",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Output path for self-contained HTML diagnostic report (default: <output_dir>/calib_report.html)",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Disable automatic HTML diagnostic report generation",
    )
    parser.add_argument(
        "--fastlivo-template",
        type=Path,
        default=None,
        help="Optional FAST-LIVO2 template YAML to clone with calibrated values",
    )
    parser.add_argument(
        "--fastlivo-out",
        type=Path,
        default=None,
        help="Output path for the cloned FAST-LIVO2 YAML (never overwrites template unless identical)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_wall0 = time.perf_counter()

    if args.live:
        source_label = "live ROS 2"
        lidar, imu = capture_live_ros2(
            lidar_topic=args.lidar_topic,
            imu_topic=args.imu_topic,
            static_seconds=args.static_seconds,
            min_motion_seconds=args.min_motion_seconds,
            max_motion_seconds=args.max_motion_seconds,
            target_axis_travel_deg=args.target_travel_deg,
            min_range=args.min_range,
            max_range=args.max_range,
            gravity_norm=args.gravity,
            save_bag_dir=args.save_bag,
        )
    else:
        source_label = str(args.bag)
        print(f"[LOAD] Reading bag: {args.bag}")
        lidar, imu = load_bag(
            args.bag,
            lidar_topic=args.lidar_topic,
            imu_topic=args.imu_topic,
            begin_time=args.begin_time,
            duration=args.duration,
            min_range=args.min_range,
            max_range=args.max_range,
            gravity_norm=args.gravity,
        )
        msg_type_note = f", type={lidar.msg_type}" if lidar.msg_type else ""
        print(
            f"       LiDAR: {len(lidar.scans)} scans ({lidar.hz:.2f} Hz, max_gap={lidar.max_gap:.3f}s"
            f"{msg_type_note}, time_field={lidar.time_field_name}, "
            f"offset=[{lidar.time_offset_range[0]:+.4f}, {lidar.time_offset_range[1]:+.4f}]s)"
        )
        scale_note = (
            f", accel_scaled=x{imu.accel_scale_factor:.2f} (g->m/s^2)"
            if imu.accel_unit_scaled
            else ""
        )
        print(
            f"       IMU  : {len(imu.stamps)} samples ({imu.hz:.2f} Hz, max_gap={imu.max_gap:.4f}s, "
            f"burst_merged={imu.burst_merged_count}{scale_note})"
        )
        if imu.static_accel_std is not None and imu.static_gyro_std is not None:
            print(
                f"       Noise: accel_std={np.round(imu.static_accel_std, 4)} m/s^2, "
                f"gyro_std={np.round(imu.static_gyro_std, 5)} rad/s, "
                f"|accel|={imu.static_accel_norm:.3f} m/s^2"
            )

    resolved_lidar_topic = lidar.topic or args.lidar_topic
    resolved_imu_topic = imu.topic or args.imu_topic

    prior_t = np.asarray(args.prior_t, dtype=np.float64) if args.prior_t is not None else None
    fix_t = np.asarray(args.fix_t, dtype=np.float64) if args.fix_t is not None else None

    result = calibrate_lidar_imu(
        lidar=lidar,
        imu=imu,
        lidar_topic=resolved_lidar_topic,
        imu_topic=resolved_imu_topic,
        voxel_resolution=args.voxel_resolution,
        downsampling_resolution=args.downsample,
        max_time_offset=args.max_time_offset,
        gravity_norm=args.gravity,
        prior_t=prior_t,
        prior_t_sigma=args.prior_t_sigma,
        fix_t=fix_t,
        auto_reject_anomalies=not args.no_anomaly_reject,
        verbose=True,
    )

    elapsed = time.perf_counter() - t_wall0
    print(format_summary(result))
    print(f"Total runtime: {elapsed:.2f} s")

    save_extrinsic_yaml(result, args.output)
    print(f"[SAVED] Extrinsic YAML: {args.output}")

    if not args.no_report:
        report_path = args.report if args.report is not None else args.output.parent / "calib_report.html"
        save_html_report(result, report_path, source_label=source_label)
        print(f"[SAVED] HTML diagnostic report: {report_path}")

    if args.fastlivo_template is not None and args.fastlivo_out is not None:
        save_fastlivo_yaml(result, args.fastlivo_template, args.fastlivo_out)
        print(f"[SAVED] FAST-LIVO2 YAML: {args.fastlivo_out}")
    elif args.fastlivo_template is not None or args.fastlivo_out is not None:
        print("[WARN] Both --fastlivo-template and --fastlivo-out must be provided to export FAST-LIVO2 YAML.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
