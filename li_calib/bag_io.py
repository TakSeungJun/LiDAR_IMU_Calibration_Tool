"""Native ROS 2 (directory / .mcap / .db3) and ROS 1 (.bag) reader + PointCloud2 / Livox CustomMsg parsers."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from .data_types import ImuStream, LidarScan, LidarStream

# ROS sensor_msgs/PointField datatype codes -> numpy little-endian dtypes
_PF_DTYPE = {
    1: ("<i1", 1),
    2: ("<u1", 1),
    3: ("<i2", 2),
    4: ("<u2", 2),
    5: ("<i4", 4),
    6: ("<u4", 4),
    7: ("<f4", 4),
    8: ("<f8", 8),
}

_TIME_FIELD_CANDIDATES = ("time", "t", "offset_time", "timestamp", "time_offset")

LIDAR_POINTCLOUD2_TYPES: tuple[str, ...] = (
    "sensor_msgs/msg/PointCloud2",
    "sensor_msgs/PointCloud2",
)
LIVOX_CUSTOM_MSG_TYPES: tuple[str, ...] = (
    "livox_ros_driver2/msg/CustomMsg",
    "livox_ros_driver/msg/CustomMsg",
    "livox_ros_driver2/CustomMsg",
    "livox_ros_driver/CustomMsg",
)
LIDAR_MSG_TYPES: tuple[str, ...] = LIDAR_POINTCLOUD2_TYPES + LIVOX_CUSTOM_MSG_TYPES
IMU_MSG_TYPES: tuple[str, ...] = (
    "sensor_msgs/msg/Imu",
    "sensor_msgs/Imu",
)

_LIVOX_CUSTOM_POINT_MSG = """\
uint32 offset_time
float32 x
float32 y
float32 z
uint8 reflectivity
uint8 tag
uint8 line
"""

_LIVOX_CUSTOM_MSG = """\
std_msgs/Header header
uint64 timebase
uint32 point_num
uint8 lidar_id
uint8[3] rsvd
CustomPoint[] points
"""


def is_livox_msgtype(msgtype: str) -> bool:
    """Return True if msgtype corresponds to Livox CustomMsg (driver v1 or v2)."""
    return msgtype in LIVOX_CUSTOM_MSG_TYPES


def detect_bag_format(bag_path: Path | str) -> str:
    """Detect bag storage format from a filesystem path.

    Returns one of: ``'ros2_dir'``, ``'ros2_mcap'``, ``'ros2_db3'``, ``'ros1_bag'``.
    """
    path = Path(bag_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Bag path not found: {path}")

    if path.is_dir():
        return "ros2_dir"

    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".mcap":
            return "ros2_mcap"
        if suffix == ".db3":
            return "ros2_db3"
        if suffix == ".bag":
            return "ros1_bag"
        raise ValueError(
            f"Unsupported bag file extension '{path.suffix}' for {path}. "
            "Expected a ROS 2 bag directory, a .mcap/.db3 file, or a ROS 1 .bag file."
        )

    raise ValueError(f"Unsupported bag path (neither file nor directory): {path}")


def register_livox_types(typestore, fallback_typestore=None) -> None:
    """Register Livox CustomPoint / CustomMsg definitions (v1 and v2) on a rosbags typestore."""
    from rosbags.typesys import get_types_from_msg

    # If the target typestore came from partial embedded bag definitions, make sure
    # Header / Time exist before registering CustomMsg which references std_msgs/Header.
    if fallback_typestore is not None:
        base_needed = {}
        for dep in ("builtin_interfaces/msg/Time", "std_msgs/msg/Header"):
            if dep not in typestore.fielddefs and dep in fallback_typestore.fielddefs:
                base_needed[dep] = fallback_typestore.fielddefs[dep]
        if base_needed:
            typestore.register(base_needed)

    to_register = {}
    for pkg in ("livox_ros_driver2", "livox_ros_driver"):
        pt_type = f"{pkg}/msg/CustomPoint"
        msg_type = f"{pkg}/msg/CustomMsg"
        if pt_type not in typestore.fielddefs:
            to_register.update(get_types_from_msg(_LIVOX_CUSTOM_POINT_MSG, pt_type))
        if msg_type not in typestore.fielddefs:
            to_register.update(get_types_from_msg(_LIVOX_CUSTOM_MSG, msg_type))

    if to_register:
        typestore.register(to_register)


def build_typestore(bag_format: str):
    """Build the default rosbags typestore for the detected bag format with Livox types registered."""
    from rosbags.typesys import Stores, get_typestore

    store = Stores.ROS1_NOETIC if bag_format == "ros1_bag" else Stores.ROS2_HUMBLE
    typestore = get_typestore(store)
    register_livox_types(typestore)
    return typestore


def _format_topic_list(
    topics: list[tuple[str, str]],
    msg_counts: dict[str, int] | None = None,
) -> str:
    lines = []
    for topic, msgtype in topics:
        if msg_counts is not None and topic in msg_counts:
            lines.append(f"  - {topic} ({msgtype}, {msg_counts[topic]} msgs)")
        else:
            lines.append(f"  - {topic} ({msgtype})")
    return "\n".join(lines)


def _resolve_single_topic(
    role: str,
    requested: str,
    available: dict[str, str],
    supported_types: tuple[str, ...],
    flag_name: str,
    msg_counts: dict[str, int] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> str:
    candidates = sorted((t, mt) for t, mt in available.items() if mt in supported_types)
    req = (requested or "auto").strip()
    is_auto = req.lower() == "auto"

    if not is_auto:
        if req in available:
            return req
        msg_lines = [f"{role} topic '{req}' not found."]
        if candidates:
            msg_lines.append(f"Matching {role} candidates (pass {flag_name} <topic> or '{flag_name} auto'):")
            msg_lines.append(_format_topic_list(candidates, msg_counts))
        else:
            msg_lines.append("Available topics:")
            msg_lines.append(_format_topic_list(sorted(available.items()), msg_counts))
        raise ValueError("\n".join(msg_lines))

    # Prefer non-empty candidates when counts are known and at least one topic has messages
    effective = candidates
    if msg_counts is not None and len(candidates) > 1:
        non_empty = [(t, mt) for t, mt in candidates if msg_counts.get(t, 0) > 0]
        if non_empty:
            effective = non_empty

    if len(effective) == 1:
        chosen_topic, chosen_type = effective[0]
        if log_fn is not None:
            count_note = ""
            if msg_counts is not None and chosen_topic in msg_counts:
                count_note = f", {msg_counts[chosen_topic]} msgs"
            log_fn(f"[AUTO] Selected {role} topic: {chosen_topic} ({chosen_type}{count_note})")
        return chosen_topic

    if len(effective) == 0:
        avail_str = _format_topic_list(sorted(available.items()), msg_counts) if available else "  (none)"
        raise ValueError(
            f"No {role} topic found matching {list(supported_types)}.\nAvailable topics:\n{avail_str}"
        )

    raise ValueError(
        f"Multiple {role} topics found; specify one with {flag_name} <topic>:\n"
        f"{_format_topic_list(effective, msg_counts)}"
    )


def resolve_topics(
    available: dict[str, str],
    lidar_topic: str = "auto",
    imu_topic: str = "auto",
    *,
    msg_counts: dict[str, int] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[str, str]:
    """Resolve LiDAR and IMU topics, supporting 'auto' selection and clean ambiguity errors."""
    resolved_lidar = _resolve_single_topic(
        role="LiDAR",
        requested=lidar_topic,
        available=available,
        supported_types=LIDAR_MSG_TYPES,
        flag_name="--lidar-topic",
        msg_counts=msg_counts,
        log_fn=log_fn,
    )
    resolved_imu = _resolve_single_topic(
        role="IMU",
        requested=imu_topic,
        available=available,
        supported_types=IMU_MSG_TYPES,
        flag_name="--imu-topic",
        msg_counts=msg_counts,
        log_fn=log_fn,
    )
    return resolved_lidar, resolved_imu


def parse_pointcloud2(
    msg,
    min_range: float = 0.5,
    max_range: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Extract valid (N, 3) XYZ points and (N,) per-point relative times (seconds)."""
    npts = int(msg.height) * int(msg.width)
    if npts == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64), None

    fields = {f.name: f for f in msg.fields}
    for req in ("x", "y", "z"):
        if req not in fields:
            raise ValueError(f"PointCloud2 missing required field '{req}'")

    step = int(msg.point_step)
    buf = bytes(msg.data)
    if len(buf) < npts * step:
        npts = len(buf) // step

    # Build structured dtype for vectorized zero-copy extraction
    endian = ">" if bool(getattr(msg, "is_bigendian", False)) else "<"
    names = ["x", "y", "z"]
    formats = [endian + _PF_DTYPE[fields[k].datatype][0][1:] for k in names]
    offsets = [int(fields[k].offset) for k in names]

    time_name = None
    for cand in _TIME_FIELD_CANDIDATES:
        if cand in fields and fields[cand].datatype in _PF_DTYPE:
            time_name = cand
            names.append("_t")
            formats.append(endian + _PF_DTYPE[fields[cand].datatype][0][1:])
            offsets.append(int(fields[cand].offset))
            break

    dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": step})
    arr = np.frombuffer(buf, dtype=dtype, count=npts)

    xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64, copy=False)
    finite = np.all(np.isfinite(xyz), axis=1)
    r2 = np.sum(xyz * xyz, axis=1)
    valid = finite & (r2 >= min_range * min_range) & (r2 <= max_range * max_range)
    xyz = xyz[valid]

    if time_name is not None:
        raw_t = arr["_t"][valid].astype(np.float64, copy=False)
        raw_t = np.where(np.isfinite(raw_t), raw_t, 0.0)
        rel_t = _normalize_point_times(raw_t, msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
    else:
        # No per-point timestamp field: do NOT fabricate a synthetic [-0.1, 0.0] ramp,
        # which would silently shift time_offset by ~1 scan period on scan-start sensors.
        rel_t = np.zeros(len(xyz), dtype=np.float64)

    return xyz, rel_t, time_name


def parse_livox_custom_msg(
    msg,
    min_range: float = 0.5,
    max_range: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Extract valid (N, 3) XYZ points and (N,) per-point relative times (s) from Livox CustomMsg.

    Supports both ``livox_ros_driver2/msg/CustomMsg`` and ``livox_ros_driver/msg/CustomMsg``.
    Per-point ``offset_time`` is uint32 nanoseconds relative to ``timebase``.
    """
    pts_list = getattr(msg, "points", None)
    if not pts_list:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64), "offset_time"

    data = np.array(
        [(p.x, p.y, p.z, p.offset_time) for p in pts_list],
        dtype=np.float64,
    )
    xyz = data[:, :3]
    finite = np.all(np.isfinite(xyz), axis=1)
    r2 = np.sum(xyz * xyz, axis=1)
    valid = finite & (r2 >= min_range * min_range) & (r2 <= max_range * max_range)
    xyz = xyz[valid]

    # Align timebase (ns) against header.stamp when both share the same epoch clock.
    header_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
    timebase_ns = int(getattr(msg, "timebase", 0))
    if header_ns > 0 and timebase_ns > 0 and abs(timebase_ns - header_ns) < 500_000_000:
        base_shift_s = (timebase_ns - header_ns) * 1e-9
    else:
        base_shift_s = 0.0

    rel_t = base_shift_s + data[valid, 3] * 1e-9
    return xyz, rel_t, "offset_time"


def extract_lidar_stamp(msg, is_livox: bool = False) -> float:
    """Return scan header timestamp in seconds (falling back to timebase for Livox if header is 0)."""
    stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
    if is_livox and stamp <= 0.0:
        timebase_ns = int(getattr(msg, "timebase", 0))
        if timebase_ns > 0:
            stamp = timebase_ns * 1e-9
    return stamp


def _normalize_point_times(raw_t: np.ndarray, header_stamp: float) -> np.ndarray:
    """Convert raw per-point time field to seconds relative to header_stamp.

    Handles:
      - Relative seconds (e.g., Velodyne [-0.1, 0.0] or [0.0, 0.1])
      - Absolute UNIX epoch nanoseconds (e.g., Livox PointCloud2 float64 ~1.7e18)
      - Absolute UNIX epoch microseconds (~1.7e15) and milliseconds (~1.7e12)
      - Absolute UNIX epoch seconds (e.g., Hesai / RoboSense float64 ~1.7e9)
      - Relative nanosecond offsets (e.g., Ouster uint32 't' or Livox 'offset_time': 0..1e8)
      - Relative microsecond offsets (0..1e5) and millisecond offsets (0..100)
    """
    if len(raw_t) == 0:
        return raw_t
    tmin = float(np.min(raw_t))
    tmax = float(np.max(raw_t))
    span = tmax - tmin

    # Case 1: Already relative seconds (e.g., Velodyne [-0.1, 0.0] or [0.0, 0.1])
    if abs(tmin) < 1.0 and abs(tmax) < 1.0:
        return raw_t

    # Case 2: Absolute UNIX epoch nanoseconds (e.g., Livox livox_ros_driver2 PointCloud2 ~1.7e18)
    if tmin > 1e16:
        if header_stamp > 1e8 and abs(tmin * 1e-9 - header_stamp) < 5.0:
            return (raw_t - header_stamp * 1e9) * 1e-9
        return (raw_t - tmin) * 1e-9

    # Case 3: Absolute UNIX epoch microseconds (~1.7e15)
    if tmin > 1e13:
        if header_stamp > 1e8 and abs(tmin * 1e-6 - header_stamp) < 5.0:
            return (raw_t - header_stamp * 1e6) * 1e-6
        return (raw_t - tmin) * 1e-6

    # Case 4: Absolute UNIX epoch milliseconds (~1.7e12)
    if tmin > 1e11:
        if header_stamp > 1e8 and abs(tmin * 1e-3 - header_stamp) < 5.0:
            return (raw_t - header_stamp * 1e3) * 1e-3
        return (raw_t - tmin) * 1e-3

    # Case 5: Absolute UNIX epoch seconds (e.g., Hesai / RoboSense double timestamp ~1.7e9)
    if tmin > 1e8:
        if abs(tmin - header_stamp) < 5.0:
            return raw_t - header_stamp
        if span < 2.0:
            return raw_t - tmin

    # Case 6: Relative nanoseconds offset (e.g., Ouster uint32 't' or Livox 'offset_time': 0..1e8)
    if 1e6 < span < 1e10 and tmin >= 0.0 and tmax < 1e10:
        return raw_t * 1e-9

    # Case 7: Relative microseconds offset (e.g., 0..1e5 us)
    if 1e3 < span <= 1e6 and tmin >= 0.0 and tmax <= 2e6:
        return raw_t * 1e-6

    # Case 8: Relative milliseconds offset (e.g., 0..100 ms)
    if 1.0 <= span <= 1000.0 and abs(tmin) < 1000.0 and abs(tmax) <= 1000.0:
        return raw_t * 1e-3

    return raw_t


def clean_imu_samples(
    stamps: np.ndarray,
    gyro: np.ndarray,
    accel: np.ndarray,
    t0_epoch: float,
    frame_id: str = "",
    topic: str = "",
    burst_dt_threshold: float = 5e-4,
    gravity_norm: float = 9.81,
) -> ImuStream:
    """Sort, merge USB burst duplicate timestamps, scale g-unit accel, and estimate static noise."""
    raw_count = len(stamps)
    if raw_count < 20:
        raise ValueError(f"Too few IMU samples ({raw_count}); need at least 20.")

    order = np.argsort(stamps, kind="mergesort")
    stamps = stamps[order]
    gyro = gyro[order]
    accel = accel[order]

    # Merge near-duplicate USB burst packets (e.g., dt = 7 us) so timestamps are strictly increasing
    out_t = [stamps[0]]
    out_g = [gyro[0].copy()]
    out_a = [accel[0].copy()]
    burst_merged = 0

    i = 1
    while i < len(stamps):
        if stamps[i] - out_t[-1] < burst_dt_threshold:
            # Average into current bucket
            j = i
            g_sum = out_g[-1].copy()
            a_sum = out_a[-1].copy()
            t_sum = out_t[-1]
            cnt = 1
            while j < len(stamps) and (stamps[j] - out_t[-1]) < burst_dt_threshold:
                t_sum += stamps[j]
                g_sum += gyro[j]
                a_sum += accel[j]
                cnt += 1
                j += 1
            out_t[-1] = t_sum / cnt
            out_g[-1] = g_sum / cnt
            out_a[-1] = a_sum / cnt
            burst_merged += cnt - 1
            i = j
        else:
            out_t.append(stamps[i])
            out_g.append(gyro[i].copy())
            out_a.append(accel[i].copy())
            i += 1

    stamps_c = np.asarray(out_t, dtype=np.float64)
    gyro_c = np.asarray(out_g, dtype=np.float64)
    accel_c = np.asarray(out_a, dtype=np.float64)

    # Auto-detect g-unit IMU acceleration (e.g., Livox Mid-360 built-in IMU publishes |a| ~ 1.0 g)
    med_accel_norm = float(np.median(np.linalg.norm(accel_c, axis=1)))
    accel_unit_scaled = False
    accel_scale_factor = 1.0
    if 0.5 <= med_accel_norm <= 2.0:
        accel_c = accel_c * float(gravity_norm)
        accel_unit_scaled = True
        accel_scale_factor = float(gravity_norm)

    dts = np.diff(stamps_c)
    span = float(stamps_c[-1] - stamps_c[0])
    hz = (len(stamps_c) - 1) / span if span > 0 else 0.0
    max_gap = float(np.max(dts)) if len(dts) > 0 else 0.0

    # Auto-detect quietest 1-second stationary window for noise & initial bias stats
    static_stats = estimate_static_imu_stats(stamps_c, gyro_c, accel_c)

    return ImuStream(
        stamps=stamps_c,
        gyro=gyro_c,
        accel=accel_c,
        t0_epoch=t0_epoch,
        raw_count=raw_count,
        burst_merged_count=burst_merged,
        accel_unit_scaled=accel_unit_scaled,
        accel_scale_factor=accel_scale_factor,
        hz=hz,
        max_gap=max_gap,
        frame_id=frame_id,
        topic=topic,
        static_accel_std=static_stats["accel_std"],
        static_gyro_std=static_stats["gyro_std"],
        static_gyro_bias=static_stats["gyro_bias"],
        static_accel_norm=static_stats["accel_norm"],
    )


def estimate_static_imu_stats(
    stamps: np.ndarray,
    gyro: np.ndarray,
    accel: np.ndarray,
    window_s: float = 1.0,
) -> dict:
    """Find quietest contiguous window (or low-motion samples) to estimate IMU noise."""
    n = len(stamps)
    dt_med = float(np.median(np.diff(stamps))) if n > 1 else 0.01
    win_n = max(20, int(round(window_s / max(dt_med, 1e-4))))

    best_score = float("inf")
    best_slice = None
    step = max(1, win_n // 4)
    for start in range(0, max(1, n - win_n + 1), step):
        end = min(n, start + win_n)
        if end - start < 20:
            continue
        g_seg = gyro[start:end]
        a_seg = accel[start:end]
        g_rms = float(np.sqrt(np.mean(np.sum(g_seg * g_seg, axis=1))))
        a_std = float(np.linalg.norm(np.std(a_seg, axis=0)))
        score = g_rms + 0.2 * a_std
        if score < best_score:
            best_score = score
            best_slice = (start, end)

    if best_slice is not None and best_score < 0.08:
        s, e = best_slice
        g_seg = gyro[s:e]
        a_seg = accel[s:e]
        return {
            "accel_std": np.std(a_seg, axis=0),
            "gyro_std": np.std(g_seg, axis=0),
            "gyro_bias": np.mean(g_seg, axis=0),
            "accel_norm": float(np.mean(np.linalg.norm(a_seg, axis=1))),
        }

    # Fallback: estimate high-frequency noise from first-difference / sqrt(2)
    dg = np.diff(gyro, axis=0) / np.sqrt(2.0)
    da = np.diff(accel, axis=0) / np.sqrt(2.0)
    # Use MAD for outlier-resistant noise floor
    g_std = 1.4826 * np.median(np.abs(dg - np.median(dg, axis=0)), axis=0)
    a_std = 1.4826 * np.median(np.abs(da - np.median(da, axis=0)), axis=0)
    return {
        "accel_std": np.maximum(a_std, 1e-3),
        "gyro_std": np.maximum(g_std, 1e-4),
        "gyro_bias": None,
        "accel_norm": float(np.median(np.linalg.norm(accel, axis=1))),
    }


def load_bag(
    bag_path: Path | str,
    lidar_topic: str = "auto",
    imu_topic: str = "auto",
    begin_time: float = 0.0,
    duration: float = -1.0,
    min_range: float = 0.6,
    max_range: float = 40.0,
    gravity_norm: float = 9.81,
    verbose: bool = True,
) -> tuple[LidarStream, ImuStream]:
    """Load LiDAR (PointCloud2 or Livox CustomMsg) and IMU topics from ROS 2 dir/.mcap/.db3 or ROS 1 .bag."""
    from rosbags.highlevel import AnyReader

    path = Path(bag_path).expanduser().resolve()
    bag_format = detect_bag_format(path)
    typestore = build_typestore(bag_format)

    imu_stamps: list[float] = []
    imu_gyro: list[list[float]] = []
    imu_accel: list[list[float]] = []
    imu_frame_id = ""

    raw_scans: list[tuple[float, np.ndarray, np.ndarray]] = []
    lidar_frame_id = ""
    time_field_name: str | None = None

    with AnyReader([path], default_typestore=typestore) as reader:
        available: dict[str, str] = {}
        msg_counts: dict[str, int] = {}
        for c in reader.connections:
            available[c.topic] = c.msgtype
            cnt = getattr(c, "msgcount", None)
            if cnt is not None:
                msg_counts[c.topic] = msg_counts.get(c.topic, 0) + int(cnt)

        resolved_lidar, resolved_imu = resolve_topics(
            available=available,
            lidar_topic=lidar_topic,
            imu_topic=imu_topic,
            msg_counts=msg_counts if msg_counts else None,
            log_fn=print if verbose else None,
        )
        lidar_msgtype = available[resolved_lidar]
        lidar_is_livox = is_livox_msgtype(lidar_msgtype)

        # Ensure Livox CustomMsg definitions are present even if the bag embedded
        # definitions for standard topics only.
        if lidar_is_livox:
            register_livox_types(reader.typestore, fallback_typestore=typestore)

        bag_start_ns = reader.start_time
        start_ns = bag_start_ns + int(max(0.0, begin_time) * 1e9)
        stop_ns = start_ns + int(duration * 1e9) if duration > 0 else None

        conns = [c for c in reader.connections if c.topic in (resolved_lidar, resolved_imu)]
        for conn, _ts_ns, rawdata in reader.messages(connections=conns, start=start_ns, stop=stop_ns):
            msg = reader.deserialize(rawdata, conn.msgtype)
            if conn.topic == resolved_imu:
                stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
                if not imu_frame_id:
                    imu_frame_id = str(msg.header.frame_id)
                imu_stamps.append(stamp)
                g = msg.angular_velocity
                a = msg.linear_acceleration
                imu_gyro.append([float(g.x), float(g.y), float(g.z)])
                imu_accel.append([float(a.x), float(a.y), float(a.z)])
            elif conn.topic == resolved_lidar:
                stamp = extract_lidar_stamp(msg, is_livox=lidar_is_livox)
                if not lidar_frame_id:
                    lidar_frame_id = str(msg.header.frame_id)
                if lidar_is_livox:
                    xyz, rel_t, tf_name = parse_livox_custom_msg(
                        msg, min_range=min_range, max_range=max_range
                    )
                else:
                    xyz, rel_t, tf_name = parse_pointcloud2(
                        msg, min_range=min_range, max_range=max_range
                    )
                if time_field_name is None and tf_name is not None:
                    time_field_name = tf_name
                if len(xyz) >= 100:
                    raw_scans.append((stamp, xyz, rel_t))

    if not imu_stamps:
        raise ValueError(f"No messages decoded on IMU topic '{resolved_imu}'.")
    if len(raw_scans) < 10:
        raise ValueError(f"Too few LiDAR scans ({len(raw_scans)}) on topic '{resolved_lidar}'.")

    raw_scans.sort(key=lambda item: item[0])
    t0_epoch = min(min(imu_stamps), raw_scans[0][0])

    imu_stream = clean_imu_samples(
        stamps=np.asarray(imu_stamps, dtype=np.float64) - t0_epoch,
        gyro=np.asarray(imu_gyro, dtype=np.float64),
        accel=np.asarray(imu_accel, dtype=np.float64),
        t0_epoch=t0_epoch,
        frame_id=imu_frame_id,
        topic=resolved_imu,
        gravity_norm=gravity_norm,
    )

    scans = [
        LidarScan(stamp=st - t0_epoch, points=xyz, rel_times=rt)
        for st, xyz, rt in raw_scans
    ]
    scan_stamps = np.array([s.stamp for s in scans], dtype=np.float64)
    dts = np.diff(scan_stamps)
    span = float(scan_stamps[-1] - scan_stamps[0])
    lidar_hz = (len(scans) - 1) / span if span > 0 else 0.0
    lidar_max_gap = float(np.max(dts)) if len(dts) > 0 else 0.0

    tmin = float(min(np.min(s.rel_times) for s in scans if len(s.rel_times) > 0))
    tmax = float(max(np.max(s.rel_times) for s in scans if len(s.rel_times) > 0))

    lidar_stream = LidarStream(
        scans=scans,
        t0_epoch=t0_epoch,
        hz=lidar_hz,
        max_gap=lidar_max_gap,
        frame_id=lidar_frame_id,
        topic=resolved_lidar,
        msg_type=lidar_msgtype,
        time_field_name=time_field_name,
        time_offset_range=(tmin, tmax),
    )
    return lidar_stream, imu_stream
