"""Lab-grade ROS 2-native LiDAR-IMU spatiotemporal calibration package."""

from .bag_io import (
    detect_bag_format,
    load_bag,
    parse_livox_custom_msg,
    parse_pointcloud2,
    resolve_topics,
)
from .data_types import AnomalySegment, CalibResult, ImuStream, LidarScan, LidarStream, QualityReport
from .exporter import (
    format_extrinsic_yaml,
    format_fastlio2_snippet,
    format_fastlivo2_snippet,
    format_ros2_static_tf_command,
    format_summary,
    format_urdf_joint_snippet,
    save_extrinsic_yaml,
    save_fastlivo_yaml,
)
from .live_capture import capture_live_ros2
from .quality import assess_quality
from .report import generate_html_report, save_html_report
from .solver import calibrate_lidar_imu, evaluate_segment_consistency

__all__ = [
    "AnomalySegment",
    "CalibResult",
    "ImuStream",
    "LidarScan",
    "LidarStream",
    "QualityReport",
    "assess_quality",
    "calibrate_lidar_imu",
    "capture_live_ros2",
    "detect_bag_format",
    "evaluate_segment_consistency",
    "format_extrinsic_yaml",
    "format_fastlio2_snippet",
    "format_fastlivo2_snippet",
    "format_ros2_static_tf_command",
    "format_summary",
    "format_urdf_joint_snippet",
    "generate_html_report",
    "load_bag",
    "parse_livox_custom_msg",
    "parse_pointcloud2",
    "resolve_topics",
    "save_extrinsic_yaml",
    "save_fastlivo_yaml",
    "save_html_report",
]
