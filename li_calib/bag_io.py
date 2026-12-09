"""Native ROS 2 (sqlite3/mcap) and ROS 1 (.bag) reader + PointCloud2 parser."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterable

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
    names = ["x", "y", "z"]
    formats = [_PF_DTYPE[fields[k].datatype][0] for k in names]
    offsets = [int(fields[k].offset) for k in names]

    time_name = None
    for cand in _TIME_FIELD_CANDIDATES:
        if cand in fields and fields[cand].datatype in _PF_DTYPE:
            time_name = cand
            names.append("_t")
            formats.append(_PF_DTYPE[fields[cand].datatype][0])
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
        # Fallback: linear ramp across scan assuming 10 Hz if no per-point time field
        rel_t = np.linspace(-0.1, 0.0, len(xyz), dtype=np.float64) if len(xyz) > 0 else np.zeros((0,))

    return xyz, rel_t, time_name


def _normalize_point_times(raw_t: np.ndarray, header_stamp: float) -> np.ndarray:
    """Convert raw per-point time field to seconds relative to header_stamp."""
    if len(raw_t) == 0:
        return raw_t
    tmin = float(np.min(raw_t))
    tmax = float(np.max(raw_t))
    span = tmax - tmin

    # Case 1: Already relative seconds (e.g., Velodyne [-0.1, 0.0] or [0.0, 0.1])
    if abs(tmin) < 1.0 and abs(tmax) < 1.0:
        return raw_t

    # Case 2: Nanoseconds offset (e.g., Ouster uint32 't' or Livox 'offset_time' in ns: 0 .. 1e8)
    if 1e5 < span < 1e10 and tmin >= 0.0 and tmax < 1e10:
        return raw_t * 1e-9

    # Case 3: Milliseconds offset (e.g., 0 .. 100 ms)
    if 1.0 <= span < 1000.0 and abs(tmin) < 1000.0 and abs(tmax) < 1000.0:
        return raw_t * 1e-3

    # Case 4: Absolute UNIX epoch seconds (e.g., Hesai / RoboSense double timestamp)
    if tmin > 1e8 and abs(tmin - header_stamp) < 5.0:
        return raw_t - header_stamp

    return raw_t


def clean_imu_samples(
    stamps: np.ndarray,
    gyro: np.ndarray,
    accel: np.ndarray,
    t0_epoch: float,
    frame_id: str = "",
    burst_dt_threshold: float = 5e-4,
) -> ImuStream:
    """Sort, merge USB burst duplicate timestamps, and estimate static noise/bias."""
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
        hz=hz,
        max_gap=max_gap,
        frame_id=frame_id,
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
    lidar_topic: str = "/velodyne_points",
    imu_topic: str = "/imu",
    begin_time: float = 0.0,
    duration: float = -1.0,
    min_range: float = 0.6,
    max_range: float = 40.0,
) -> tuple[LidarStream, ImuStream]:
    """Load LiDAR PointCloud2 and IMU topics natively from a ROS 2 directory or ROS 1 .bag."""
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore

    path = Path(bag_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Bag path not found: {path}")

    typestore = get_typestore(Stores.ROS2_HUMBLE if path.is_dir() else Stores.ROS1_NOETIC)

    imu_stamps: list[float] = []
    imu_gyro: list[list[float]] = []
    imu_accel: list[list[float]] = []
    imu_frame_id = ""

    raw_scans: list[tuple[float, np.ndarray, np.ndarray]] = []
    lidar_frame_id = ""
    time_field_name: str | None = None

    with AnyReader([path], default_typestore=typestore) as reader:
        available = {c.topic: c.msgtype for c in reader.connections}
        if lidar_topic not in available:
            raise ValueError(f"LiDAR topic '{lidar_topic}' not in bag. Available: {sorted(available)}")
        if imu_topic not in available:
            raise ValueError(f"IMU topic '{imu_topic}' not in bag. Available: {sorted(available)}")

        bag_start_ns = reader.start_time
        start_ns = bag_start_ns + int(max(0.0, begin_time) * 1e9)
        stop_ns = start_ns + int(duration * 1e9) if duration > 0 else None

        conns = [c for c in reader.connections if c.topic in (lidar_topic, imu_topic)]
        for conn, ts_ns, rawdata in reader.messages(connections=conns, start=start_ns, stop=stop_ns):
            msg = reader.deserialize(rawdata, conn.msgtype)
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if conn.topic == imu_topic:
                if not imu_frame_id:
                    imu_frame_id = str(msg.header.frame_id)
                imu_stamps.append(stamp)
                g = msg.angular_velocity
                a = msg.linear_acceleration
                imu_gyro.append([float(g.x), float(g.y), float(g.z)])
                imu_accel.append([float(a.x), float(a.y), float(a.z)])
            elif conn.topic == lidar_topic:
                if not lidar_frame_id:
                    lidar_frame_id = str(msg.header.frame_id)
                xyz, rel_t, tf_name = parse_pointcloud2(msg, min_range=min_range, max_range=max_range)
                if time_field_name is None and tf_name is not None:
                    time_field_name = tf_name
                if len(xyz) >= 100:
                    raw_scans.append((stamp, xyz, rel_t))

    if not imu_stamps:
        raise ValueError(f"No messages decoded on IMU topic '{imu_topic}'.")
    if len(raw_scans) < 10:
        raise ValueError(f"Too few LiDAR scans ({len(raw_scans)}) on topic '{lidar_topic}'.")

    raw_scans.sort(key=lambda item: item[0])
    t0_epoch = min(min(imu_stamps), raw_scans[0][0])

    imu_stream = clean_imu_samples(
        stamps=np.asarray(imu_stamps, dtype=np.float64) - t0_epoch,
        gyro=np.asarray(imu_gyro, dtype=np.float64),
        accel=np.asarray(imu_accel, dtype=np.float64),
        t0_epoch=t0_epoch,
        frame_id=imu_frame_id,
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
        time_field_name=time_field_name,
        time_offset_range=(tmin, tmax),
    )
    return lidar_stream, imu_stream
