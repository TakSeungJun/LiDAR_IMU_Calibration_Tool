"""Self-contained interactive HTML diagnostic report generator (zero external dependencies)."""

from __future__ import annotations

import html
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .data_types import CalibResult
from .exporter import (
    format_extrinsic_yaml,
    format_fastlio2_snippet,
    format_fastlivo2_snippet,
    format_ros2_static_tf_command,
    format_urdf_joint_snippet,
)
from .quality import assess_quality


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace non-finite floats with None for strict JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def _safe_json_for_script(obj: Any) -> str:
    """Serialize sanitized JSON safely for embedding inside an HTML <script> tag."""
    raw = json.dumps(_sanitize_json(obj), allow_nan=False, separators=(",", ":"))
    return raw.replace("</", "<\\/")


def _fmt_num(val: float | None, fmt: str = ".3f", fallback: str = "N/A") -> str:
    if val is None:
        return fallback
    try:
        f = float(val)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(f):
        return fallback
    return format(f, fmt)


def _assess_quality(res: CalibResult) -> tuple[str, str, str]:
    """Return (status_code, label, badge_class) using shared quality rules."""
    q = assess_quality(res)
    return (q["status"], q["label"], q["badge_class"])


def _axis_stats(lidar_w: list[float], imu_w: list[float], used: list[bool]) -> tuple[float | None, float | None]:
    """Compute Pearson correlation r and RMS diff (rad/s) on used samples."""
    if not lidar_w or len(lidar_w) != len(imu_w):
        return None, None
    a = np.asarray(lidar_w, dtype=np.float64)
    b = np.asarray(imu_w, dtype=np.float64)
    if used and len(used) == len(a) and any(used):
        mask = np.asarray(used, dtype=bool)
        a = a[mask]
        b = b[mask]
    if len(a) < 3:
        return None, None
    rms = float(np.sqrt(np.mean((a - b) ** 2)))
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-9 or sb < 1e-9:
        return None, rms
    r = float(np.corrcoef(a, b)[0, 1])
    return (r if math.isfinite(r) else None), rms


def generate_html_report(res: CalibResult, source_label: str = "") -> str:
    """Build a self-contained single-file HTML diagnostic report for a CalibResult."""
    r = res.report
    extra = r.extra if isinstance(r.extra, dict) else {}
    status_code, status_label, status_cls = _assess_quality(res)

    eul = res.euler_zyx_deg
    t = res.t_LinI
    rot_std = r.rot_std_deg
    trans_std = r.trans_std_cm
    trans_snr = r.trans_snr

    p1_med = extra.get("pass1_map_median_cm")
    p1_rms = extra.get("pass1_map_rms_cm")
    p2_med = r.map_point_to_plane_median_cm
    p2_rms = r.map_point_to_plane_rms_cm

    med_delta_html = ""
    if (
        p1_med is not None
        and math.isfinite(float(p1_med))
        and float(p1_med) > 1e-6
        and math.isfinite(float(p2_med))
    ):
        pct = (float(p2_med) - float(p1_med)) / float(p1_med) * 100.0
        cls = "delta-good" if pct <= 0.0 else "delta-bad"
        med_delta_html = f'<span class="delta-pill {cls}">{pct:+.1f}%</span>'

    gyro_trace = extra.get("gyro_trace") or {}
    used_flags = gyro_trace.get("used") or []
    axis_meta = {}
    for ax in ("x", "y", "z"):
        corr, rms_rad = _axis_stats(
            gyro_trace.get(f"lidar_w{ax}") or [],
            gyro_trace.get(f"imu_w{ax}") or [],
            used_flags,
        )
        axis_meta[ax] = {
            "corr": corr,
            "rms_rad": rms_rad,
            "rms_deg": math.degrees(rms_rad) if rms_rad is not None else None,
        }

    anomalies_payload = [
        {
            "t_start": round(float(seg.t_start), 3),
            "t_end": round(float(seg.t_end), 3),
            "rot_rms_deg": round(float(seg.rot_rms_deg), 3),
            "median_rot_rms_deg": round(float(seg.median_rot_rms_deg), 3),
            "scale_mismatch_pct": round(float(seg.scale_mismatch_pct), 2),
            "reason": seg.reason,
        }
        for seg in r.anomalies
    ]

    payload = {
        "status": status_code,
        "time_offset_ms": float(res.time_offset * 1000.0),
        "time_offset_std_ms": float(r.time_offset_std_ms),
        "rot_median_deg": float(r.rot_residual_median_deg),
        "rot_rms_deg": float(r.rot_residual_rms_deg),
        "trans_mode": r.trans_mode,
        "trans_snr": [float(v) for v in trans_snr],
        "trans_std_cm": [float(v) for v in trans_std],
        "t_free_estimate_m": extra.get("t_free_estimate_m"),
        "anomalies": anomalies_payload,
        "gyro_trace": gyro_trace,
        "sweep_pass1": extra.get("sweep_pass1"),
        "sweep_refined": extra.get("sweep_refined"),
    }
    payload_json = _safe_json_for_script(payload)

    # Pre-rendered one-click copy config snippets
    snippets = [
        ("yaml", "Standalone YAML", format_extrinsic_yaml(res)),
        ("fastlio2", "FAST-LIO2", format_fastlio2_snippet(res)),
        ("fastlivo2", "FAST-LIVO2", format_fastlivo2_snippet(res)),
        ("ros2_tf", "ROS 2 static_transform_publisher", format_ros2_static_tf_command(res)),
        ("urdf", "URDF <joint>", format_urdf_joint_snippet(res)),
    ]

    tab_buttons_html = "\n".join(
        f'<button type="button" class="tab-btn{" active" if i == 0 else ""}" data-tab="{key}">{html.escape(label)}</button>'
        for i, (key, label, _body) in enumerate(snippets)
    )
    tab_panels_html = "\n".join(
        f'<div class="tab-panel{" active" if i == 0 else ""}" id="panel-{key}">'
        f'<div class="code-toolbar"><span class="code-label">{html.escape(label)}</span>'
        f'<button type="button" class="copy-btn" data-copy-target="code-{key}">Copy</button></div>'
        f'<pre class="code-box"><code id="code-{key}">{html.escape(body)}</code></pre>'
        f"</div>"
        for i, (key, label, body) in enumerate(snippets)
    )

    # Warnings & anomaly section HTML
    warn_badges_html = ""
    if r.warnings:
        items = "".join(
            f'<li class="warn-item"><span class="warn-tag">WARN</span><span>{html.escape(w)}</span></li>'
            for w in r.warnings
        )
        warn_badges_html = f'<ul class="warn-list">{items}</ul>'
    else:
        warn_badges_html = (
            '<div class="clean-note"><span class="ok-dot"></span>'
            "No quality warnings triggered across rotation, timing, or translation diagnostics.</div>"
        )

    anomaly_table_html = ""
    if r.anomalies:
        rows = "".join(
            "<tr>"
            f'<td class="mono">{seg.t_start:6.2f}s &ndash; {seg.t_end:6.2f}s</td>'
            f'<td class="mono">{seg.t_end - seg.t_start:5.2f}s</td>'
            f'<td class="mono">{seg.rot_rms_deg:.2f}&deg; (med {seg.median_rot_rms_deg:.2f}&deg;)</td>'
            f'<td class="mono">{seg.scale_mismatch_pct:+.1f}%</td>'
            f"<td>{html.escape(seg.reason)}</td>"
            "</tr>"
            for seg in r.anomalies
        )
        anomaly_table_html = (
            '<div class="sub-section-title">Rejected Anomalous / Mount-Flex Segments '
            f"({len(r.anomalies)})</div>"
            '<div class="table-wrap"><table class="diag-table">'
            "<thead><tr><th>Window</th><th>Duration</th><th>Rot RMS</th><th>Scale Mismatch</th><th>Trigger</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
        )

    # Observability strip & cross-segment repeatability table
    rot_obs = extra.get("rot_observability") or {}
    trans_obs = extra.get("trans_observability") or {}
    has_ppt = extra.get("has_per_point_time", True)
    obs_pills = []
    obs_pills.append(
        f'<span class="obs-pill {"obs-ok" if has_ppt else "obs-warn"}">'
        f'Per-point time: {"YES" if has_ppt else "MISSING"}</span>'
    )
    if rot_obs:
        r_ok = bool(rot_obs.get("observable"))
        obs_pills.append(
            f'<span class="obs-pill {"obs-ok" if r_ok else "obs-err"}">'
            f'Rot SVD: min_sv={_fmt_num(rot_obs.get("min_sv"), ".2f", "0")}, '
            f'cond={_fmt_num(rot_obs.get("cond"), ".1f", "inf")}</span>'
        )
    if trans_obs:
        t_ok = bool(trans_obs.get("observable"))
        obs_pills.append(
            f'<span class="obs-pill {"obs-ok" if t_ok else "obs-warn"}">'
            f'Trans SVD: min_sv={_fmt_num(trans_obs.get("min_sv"), ".2f", "0")}, '
            f'cond={_fmt_num(trans_obs.get("cond"), ".1f", "inf")}</span>'
        )
    obs_strip_html = f'<div class="obs-strip mono">{"".join(obs_pills)}</div>'

    seg_cons = extra.get("segment_consistency") or {}
    seg_table_html = ""
    if seg_cons.get("available"):
        s_rows = []
        for seg in seg_cons.get("segments") or []:
            rpy_v = seg.get("rpy_deg")
            rpy_s = (
                f"({rpy_v[0]:+.2f}, {rpy_v[1]:+.2f}, {rpy_v[2]:+.2f})&deg;"
                if isinstance(rpy_v, list) and len(rpy_v) == 3
                else "N/A"
            )
            t_v = seg.get("t_LinI_cm")
            t_s = (
                f"({t_v[0]:+.1f}, {t_v[1]:+.1f}, {t_v[2]:+.1f}) cm"
                if isinstance(t_v, list) and len(t_v) == 3
                else "N/A"
            )
            obs_lbl = "OK" if seg.get("observable") else "DEGEN"
            s_rows.append(
                "<tr>"
                f'<td class="mono">#{seg["index"]} ({seg["t_start"]:.1f}s &ndash; {seg["t_end"]:.1f}s)</td>'
                f'<td class="mono">{rpy_s}</td>'
                f'<td class="mono">{_fmt_num(seg.get("time_offset_ms"), "+.2f")} ms</td>'
                f'<td class="mono">{t_s}</td>'
                f'<td class="mono">{_fmt_num(seg.get("rot_cond"), ".1f", "inf")} ({obs_lbl})</td>'
                "</tr>"
            )
        t_spread = (
            f" &middot; max &Delta;t = {_fmt_num(seg_cons.get('max_trans_diff_cm'), '.2f')} cm"
            if seg_cons.get("max_trans_diff_cm") is not None
            else ""
        )
        seg_table_html = (
            '<div class="sub-section-title">Cross-Segment Repeatability '
            f'({seg_cons["num_observable"]}/{seg_cons["num_segments"]} chunks: '
            f'max &Delta;R = {_fmt_num(seg_cons.get("max_rot_diff_deg"), ".2f")}&deg; &middot; '
            f'max &Delta;to = {_fmt_num(seg_cons.get("max_time_offset_diff_ms"), ".2f")} ms{t_spread})</div>'
            '<div class="table-wrap"><table class="diag-table">'
            "<thead><tr><th>Chunk</th><th>Euler ZYX</th><th>Time Offset</th><th>t_LinI</th><th>Rot Cond</th></tr></thead>"
            f'<tbody>{"".join(s_rows)}</tbody></table></div>'
        )

    t_free = extra.get("t_free_estimate_m")
    free_note_html = ""
    if r.trans_mode in ("prior", "fixed") and isinstance(t_free, (list, tuple)) and len(t_free) == 3:
        free_note_html = (
            '<div class="card-sub mono">'
            f"Unconstrained free est: [{_fmt_num(t_free[0], '+.4f')}, "
            f"{_fmt_num(t_free[1], '+.4f')}, {_fmt_num(t_free[2], '+.4f')}] m"
            "</div>"
        )

    lidar_type = str(extra.get("lidar_msg_type") or "PointCloud2")
    time_field = str(extra.get("lidar_time_field") or "fallback")
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    source_meta = f"<span>Source: <b>{html.escape(source_label)}</b></span>" if source_label else ""

    def _axis_stat_pill(ax: str) -> str:
        st = axis_meta[ax]
        c_str = _fmt_num(st["corr"], ".4f")
        r_str = _fmt_num(st["rms_rad"], ".4f")
        d_str = _fmt_num(st["rms_deg"], ".2f")
        return f"r = {c_str} &middot; RMS diff = {r_str} rad/s ({d_str}&deg;/s)"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>lidar-imu-calib Diagnostic Report</title>
<style>
:root {{
  --bg: #f6f8fa;
  --surface: #ffffff;
  --surface-2: #f1f5f9;
  --border: #d8dee4;
  --text: #1f2328;
  --muted: #59636e;
  --accent: #0969da;
  --lidar: #2563eb;
  --imu: #ea580c;
  --ok: #1a7f37;
  --ok-bg: #dafbe1;
  --warn: #9a6700;
  --warn-bg: #fff8c5;
  --err: #cf222e;
  --err-bg: #ffebe9;
  --anom-fill: rgba(220, 38, 38, 0.13);
  --anom-stroke: rgba(220, 38, 38, 0.55);
  --grid: #e5e9f0;
  --code-bg: #0f172a;
  --code-text: #e2e8f0;
  --shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
  --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans", sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
}}
[data-theme="dark"] {{
  --bg: #0d1117;
  --surface: #161b22;
  --surface-2: #1f2630;
  --border: #30363d;
  --text: #e6edf3;
  --muted: #8b949e;
  --accent: #58a6ff;
  --lidar: #60a5fa;
  --imu: #fb923c;
  --ok: #3fb950;
  --ok-bg: rgba(46, 160, 67, 0.18);
  --warn: #d29922;
  --warn-bg: rgba(187, 128, 9, 0.22);
  --err: #f85149;
  --err-bg: rgba(248, 81, 73, 0.18);
  --anom-fill: rgba(248, 81, 73, 0.18);
  --anom-stroke: rgba(248, 81, 73, 0.65);
  --grid: #262c36;
  --code-bg: #090d13;
  --code-text: #e6edf3;
  --shadow: 0 1px 3px rgba(0, 0, 0, 0.35);
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: var(--font-sans);
  font-size: 14px;
  line-height: 1.45;
}}
.mono {{ font-family: var(--font-mono); }}
.wrap {{
  max-width: 1320px;
  margin: 0 auto;
  padding: 20px 24px 48px;
}}
header.top {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding-bottom: 14px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 18px;
}}
.title-block h1 {{
  margin: 0;
  font-size: 20px;
  font-weight: 700;
  letter-spacing: -0.01em;
}}
.meta-strip {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px 16px;
  margin-top: 5px;
  font-size: 12.5px;
  color: var(--muted);
}}
.meta-strip b {{ color: var(--text); font-weight: 600; }}
.header-actions {{
  display: flex;
  align-items: center;
  gap: 10px;
}}
.badge {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 11px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.03em;
}}
.badge-ok {{ background: var(--ok-bg); color: var(--ok); border: 1px solid var(--ok); }}
.badge-warn {{ background: var(--warn-bg); color: var(--warn); border: 1px solid var(--warn); }}
.badge-err {{ background: var(--err-bg); color: var(--err); border: 1px solid var(--err); }}
.mode-pill {{
  display: inline-block;
  padding: 1px 7px;
  border-radius: 4px;
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  background: var(--surface-2);
  border: 1px solid var(--border);
  color: var(--muted);
  vertical-align: middle;
}}
.delta-pill {{
  display: inline-block;
  padding: 1px 6px;
  border-radius: 4px;
  font-size: 11.5px;
  font-weight: 700;
  margin-left: 6px;
}}
.delta-good {{ background: var(--ok-bg); color: var(--ok); }}
.delta-bad {{ background: var(--err-bg); color: var(--err); }}
.theme-btn {{
  padding: 5px 11px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}}
.theme-btn:hover {{ border-color: var(--accent); }}

.grid-4 {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 14px;
  margin-bottom: 16px;
}}
.grid-2 {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
  margin-bottom: 16px;
}}
@media (max-width: 1080px) {{
  .grid-4 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
@media (max-width: 760px) {{
  .grid-4, .grid-2 {{ grid-template-columns: 1fr; }}
}}

.card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px 16px;
  box-shadow: var(--shadow);
}}
.section-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 16px 18px;
  box-shadow: var(--shadow);
  margin-bottom: 16px;
}}
.card-title {{
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
  margin: 0 0 10px 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}}
.section-head {{
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 10px;
}}
.section-head h2 {{
  margin: 0;
  font-size: 15px;
  font-weight: 700;
}}
.section-sub {{
  font-size: 12px;
  color: var(--muted);
}}
.kv-grid {{
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 4px 10px;
  font-size: 13px;
}}
.kv-k {{ color: var(--muted); font-weight: 600; }}
.kv-v {{ text-align: right; font-weight: 600; }}
.big-val {{
  font-size: 22px;
  font-weight: 700;
  letter-spacing: -0.02em;
  margin: 2px 0 6px;
}}
.card-sub {{
  margin-top: 8px;
  padding-top: 7px;
  border-top: 1px solid var(--border);
  font-size: 11.5px;
  color: var(--muted);
}}
.legend {{
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  font-size: 12px;
  color: var(--muted);
  align-items: center;
}}
.leg-item {{ display: inline-flex; align-items: center; gap: 6px; }}
.leg-line {{ width: 16px; height: 2.5px; display: inline-block; }}
.leg-dash {{ width: 16px; height: 0; border-top: 2.5px dashed var(--imu); display: inline-block; }}
.leg-box {{ width: 14px; height: 10px; background: var(--anom-fill); border: 1px solid var(--anom-stroke); display: inline-block; }}

.axis-panel {{ margin-top: 10px; }}
.axis-panel:first-of-type {{ margin-top: 4px; }}
.axis-bar {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 12px;
  margin-bottom: 3px;
}}
.axis-name {{ font-weight: 700; }}
.axis-stats {{ color: var(--muted); font-family: var(--font-mono); font-size: 11.5px; }}
.canvas-wrap {{
  position: relative;
  width: 100%;
}}
canvas.plot {{
  display: block;
  width: 100%;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--surface);
  cursor: crosshair;
}}
.tooltip {{
  position: absolute;
  pointer-events: none;
  display: none;
  z-index: 20;
  background: var(--surface);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 6px 9px;
  font-family: var(--font-mono);
  font-size: 11.5px;
  line-height: 1.4;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.16);
  white-space: nowrap;
}}

.warn-list {{
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 7px;
}}
.warn-item {{
  display: flex;
  align-items: flex-start;
  gap: 9px;
  padding: 7px 10px;
  border-radius: 6px;
  background: var(--warn-bg);
  font-size: 13px;
}}
.warn-tag {{
  flex: none;
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 4px;
  background: var(--warn);
  color: #fff;
}}
.clean-note {{
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  color: var(--ok);
  font-weight: 600;
}}
.ok-dot {{
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: var(--ok);
  display: inline-block;
}}
.sub-section-title {{
  margin: 14px 0 6px;
  font-size: 12.5px;
  font-weight: 700;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.03em;
}}
.obs-strip {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 10px;
}}
.obs-pill {{
  display: inline-block;
  padding: 3px 9px;
  border-radius: 5px;
  font-size: 11.5px;
  font-weight: 600;
  border: 1px solid var(--border);
}}
.obs-ok {{ background: var(--ok-bg); color: var(--ok); border-color: var(--ok); }}
.obs-warn {{ background: var(--warn-bg); color: var(--warn); border-color: var(--warn); }}
.obs-err {{ background: var(--err-bg); color: var(--err); border-color: var(--err); }}
.table-wrap {{ overflow-x: auto; }}
.diag-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}}
.diag-table th, .diag-table td {{
  text-align: left;
  padding: 6px 10px;
  border-bottom: 1px solid var(--border);
}}
.diag-table th {{
  background: var(--surface-2);
  color: var(--muted);
  font-weight: 700;
}}

.tab-bar {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 10px;
  margin-bottom: 12px;
}}
.tab-btn {{
  padding: 6px 12px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--text);
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
}}
.tab-btn.active {{
  background: var(--accent);
  color: #fff;
  border-color: var(--accent);
}}
.tab-panel {{ display: none; }}
.tab-panel.active {{ display: block; }}
.code-toolbar {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 6px;
}}
.code-label {{
  font-size: 12px;
  color: var(--muted);
  font-weight: 600;
}}
.copy-btn {{
  padding: 4px 12px;
  border-radius: 5px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}}
.copy-btn:hover {{ border-color: var(--accent); color: var(--accent); }}
.copy-btn.copied {{ background: var(--ok-bg); color: var(--ok); border-color: var(--ok); }}
pre.code-box {{
  margin: 0;
  padding: 12px 14px;
  border-radius: 6px;
  background: var(--code-bg);
  color: var(--code-text);
  font-family: var(--font-mono);
  font-size: 12.5px;
  line-height: 1.5;
  overflow-x: auto;
  white-space: pre;
}}
footer {{
  text-align: center;
  font-size: 12px;
  color: var(--muted);
  margin-top: 20px;
}}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div class="title-block">
      <h1>lidar-imu-calib &middot; Diagnostic Report</h1>
      <div class="meta-strip">
        {source_meta}
        <span>LiDAR: <b class="mono">{html.escape(res.lidar_topic)}</b> ({_fmt_num(r.lidar_hz, '.1f')} Hz, {html.escape(lidar_type)}, t={html.escape(time_field)})</span>
        <span>IMU: <b class="mono">{html.escape(res.imu_topic)}</b> ({_fmt_num(r.imu_hz, '.1f')} Hz, burst_merged={r.imu_burst_merged})</span>
        <span>Scans: <b>{r.num_scans_used}/{r.num_scans_total}</b> ({_fmt_num(r.used_duration_s, '.1f')}s / {_fmt_num(r.total_duration_s, '.1f')}s)</span>
      </div>
    </div>
    <div class="header-actions">
      <span class="badge {status_cls}">{status_label}</span>
      <button type="button" class="theme-btn" id="themeToggle">Dark Mode</button>
    </div>
  </header>

  <section class="grid-4">
    <div class="card">
      <div class="card-title"><span>Rotation (Euler ZYX)</span><span class="mono">LiDAR &rarr; IMU</span></div>
      <div class="kv-grid mono">
        <span class="kv-k">Roll</span><span class="kv-v">{_fmt_num(eul[0], '+.3f')}&deg; &plusmn; {_fmt_num(rot_std[0], '.3f', 'UNOBS')}&deg;</span>
        <span class="kv-k">Pitch</span><span class="kv-v">{_fmt_num(eul[1], '+.3f')}&deg; &plusmn; {_fmt_num(rot_std[1], '.3f', 'UNOBS')}&deg;</span>
        <span class="kv-k">Yaw</span><span class="kv-v">{_fmt_num(eul[2], '+.3f')}&deg; &plusmn; {_fmt_num(rot_std[2], '.3f', 'UNOBS')}&deg;</span>
      </div>
      <div class="card-sub mono">
        Formal 1&sigma; (model) &middot; res med {_fmt_num(r.rot_residual_median_deg, '.3f')}&deg; / RMS {_fmt_num(r.rot_residual_rms_deg, '.3f')}&deg;
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>Translation (t_LinI)</span><span class="mode-pill">{html.escape(r.trans_mode)}</span></div>
      <div class="kv-grid mono">
        <span class="kv-k">X</span><span class="kv-v">{_fmt_num(t[0], '+.4f')} m (&plusmn;{_fmt_num(trans_std[0], '.2f', 'UNOBS')} cm)</span>
        <span class="kv-k">Y</span><span class="kv-v">{_fmt_num(t[1], '+.4f')} m (&plusmn;{_fmt_num(trans_std[1], '.2f', 'UNOBS')} cm)</span>
        <span class="kv-k">Z</span><span class="kv-v">{_fmt_num(t[2], '+.4f')} m (&plusmn;{_fmt_num(trans_std[2], '.2f', 'UNOBS')} cm)</span>
      </div>
      {free_note_html if free_note_html else f'<div class="card-sub mono">Accel fit RMS: {_fmt_num(r.accel_residual_rms, ".3f")} m/s&sup2;</div>'}
    </div>

    <div class="card">
      <div class="card-title"><span>Time Offset (&Delta;t)</span><span class="mono">t_imu = t_L + &Delta;t</span></div>
      <div class="big-val mono">{_fmt_num(res.time_offset * 1000.0, '+.2f')} &plusmn; {_fmt_num(r.time_offset_std_ms, '.2f', 'UNOBS')} ms</div>
      <div class="kv-grid mono">
        <span class="kv-k">Seconds</span><span class="kv-v">{_fmt_num(res.time_offset, '+.6f')} s</span>
        <span class="kv-k">b_g</span><span class="kv-v" style="font-size:11.5px">({_fmt_num(res.gyro_bias[0], '+.4f')}, {_fmt_num(res.gyro_bias[1], '+.4f')}, {_fmt_num(res.gyro_bias[2], '+.4f')})</span>
      </div>
      <div class="card-sub mono">
        b_a: ({_fmt_num(res.accel_bias[0], '+.3f')}, {_fmt_num(res.accel_bias[1], '+.3f')}, {_fmt_num(res.accel_bias[2], '+.3f')}) m/s&sup2;
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>Map Point-to-Plane</span><span class="mono" style="white-space:nowrap">P1 &rarr; P2</span></div>
      <div class="kv-grid mono">
        <span class="kv-k">Pass 1 med</span><span class="kv-v">{_fmt_num(p1_med, '.2f')} cm (RMS {_fmt_num(p1_rms, '.2f')})</span>
        <span class="kv-k">Pass 2 med</span><span class="kv-v">{_fmt_num(p2_med, '.2f')} cm{med_delta_html}</span>
        <span class="kv-k">Pass 2 RMS</span><span class="kv-v">{_fmt_num(p2_rms, '.2f')} cm</span>
      </div>
      <div class="card-sub mono">
        Deskewed KD-tree GICP vs raw Pass 1 VGICP
      </div>
    </div>
  </section>

  <section class="section-card">
    <div class="section-head">
      <h2>Diagnostics &amp; Quality Checks</h2>
      <span class="section-sub">Observability SVD, cross-segment repeatability, and mount-flex rejection</span>
    </div>
    {obs_strip_html}
    {warn_badges_html}
    {anomaly_table_html}
    {seg_table_html}
  </section>

  <section class="section-card">
    <div class="section-head">
      <h2>Angular Velocity Alignment (LiDAR vs Calibrated IMU)</h2>
      <div class="legend">
        <span class="leg-item"><span class="leg-line" style="background:var(--lidar)"></span>LiDAR &omega;_L(t)</span>
        <span class="leg-item"><span class="leg-dash"></span>IMU R_LtoI&#7488;(&omega;_IMU &minus; b_g) @ t + &Delta;t</span>
        <span class="leg-item"><span class="leg-box"></span>Rejected anomaly / flex window</span>
      </div>
    </div>
    <div class="axis-panel">
      <div class="axis-bar"><span class="axis-name">X-Axis Angular Velocity (rad/s)</span><span class="axis-stats">{_axis_stat_pill('x')}</span></div>
      <div class="canvas-wrap"><canvas class="plot" id="gyroX" height="145"></canvas><div class="tooltip" id="tipGyroX"></div></div>
    </div>
    <div class="axis-panel">
      <div class="axis-bar"><span class="axis-name">Y-Axis Angular Velocity (rad/s)</span><span class="axis-stats">{_axis_stat_pill('y')}</span></div>
      <div class="canvas-wrap"><canvas class="plot" id="gyroY" height="145"></canvas><div class="tooltip" id="tipGyroY"></div></div>
    </div>
    <div class="axis-panel">
      <div class="axis-bar"><span class="axis-name">Z-Axis Angular Velocity (rad/s)</span><span class="axis-stats">{_axis_stat_pill('z')}</span></div>
      <div class="canvas-wrap"><canvas class="plot" id="gyroZ" height="145"></canvas><div class="tooltip" id="tipGyroZ"></div></div>
    </div>
  </section>

  <section class="grid-2">
    <div class="section-card" style="margin-bottom:0">
      <div class="section-head">
        <h2>Global Time-Offset Sweep Cost</h2>
        <div class="legend">
          <span class="leg-item"><span class="leg-line" style="background:var(--lidar)"></span>Refined (Pass 2)</span>
          <span class="leg-item"><span class="leg-line" style="background:var(--muted);opacity:0.75"></span>Coarse (Pass 1)</span>
        </div>
      </div>
      <div class="canvas-wrap"><canvas class="plot" id="sweepPlot" height="230"></canvas><div class="tooltip" id="tipSweep"></div></div>
    </div>

    <div class="section-card" style="margin-bottom:0">
      <div class="section-head">
        <h2>Rotation Residual Over Time (deg)</h2>
        <div class="legend">
          <span class="leg-item"><span class="leg-line" style="background:var(--lidar)"></span>Used steps</span>
          <span class="leg-item"><span class="leg-line" style="background:var(--err)"></span>Excluded</span>
        </div>
      </div>
      <div class="canvas-wrap"><canvas class="plot" id="resPlot" height="230"></canvas><div class="tooltip" id="tipRes"></div></div>
    </div>
  </section>

  <section class="grid-2" style="margin-top:16px">
    <div class="section-card" style="margin-bottom:0">
      <div class="section-head">
        <h2>5 cm Lever-Arm SNR by Axis</h2>
        <span class="section-sub">Dashed guide at 0.70 (weak lever-arm threshold)</span>
      </div>
      <div class="canvas-wrap"><canvas class="plot" id="snrPlot" height="205"></canvas></div>
    </div>

    <div class="section-card" style="margin-bottom:0">
      <div class="section-head">
        <h2>Translation 1&sigma; Uncertainty (cm)</h2>
        <span class="section-sub">Formal data-only observability (dashed guide at 3.0 cm)</span>
      </div>
      <div class="canvas-wrap"><canvas class="plot" id="stdPlot" height="205"></canvas></div>
    </div>
  </section>

  <section class="section-card" style="margin-top:16px">
    <div class="section-head">
      <h2>Export &amp; One-Click Copy</h2>
      <span class="section-sub">Convention: p_imu = R_LtoI &middot; p_lidar + t_LinI &nbsp;|&nbsp; t_imu = t_lidar + &Delta;t</span>
    </div>
    <div class="tab-bar">
      {tab_buttons_html}
    </div>
    {tab_panels_html}
  </section>

  <footer>Generated by lidar-imu-calib &middot; {generated_utc} &middot; Self-contained offline report</footer>
</div>

<script>
const DATA = {payload_json};

(function() {{
  function cssVar(name) {{
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }}

  function setupCanvas(canvas) {{
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(260, Math.floor(canvas.parentElement.clientWidth));
    const h = parseInt(canvas.getAttribute("height"), 10) || 180;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    canvas.style.width = w + "px";
    canvas.style.height = h + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return {{ ctx, w, h }};
  }}

  function drawEmpty(canvas, msg) {{
    const {{ ctx, w, h }} = setupCanvas(canvas);
    ctx.fillStyle = cssVar("--surface");
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = cssVar("--muted");
    ctx.font = "12px " + cssVar("--font-mono");
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(msg, w / 2, h / 2);
  }}

  function niceTicks(vmin, vmax, count) {{
    if (!Number.isFinite(vmin) || !Number.isFinite(vmax)) return [0, 1];
    if (Math.abs(vmax - vmin) < 1e-9) {{
      vmin -= 1; vmax += 1;
    }}
    const rawStep = (vmax - vmin) / Math.max(2, count);
    const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const norm = rawStep / mag;
    let step = mag;
    if (norm > 5) step = 10 * mag;
    else if (norm > 2) step = 5 * mag;
    else if (norm > 1) step = 2 * mag;
    const start = Math.ceil(vmin / step) * step;
    const out = [];
    for (let v = start; v <= vmax + step * 1e-6; v += step) {{
      out.push(Math.abs(v) < 1e-12 ? 0 : v);
    }}
    return out;
  }}

  function fmtTick(v) {{
    const av = Math.abs(v);
    if (av === 0) return "0";
    if (av >= 100) return v.toFixed(0);
    if (av >= 10) return v.toFixed(1);
    if (av >= 1) return v.toFixed(2).replace(/\\.?0+$/, "");
    return v.toFixed(3).replace(/\\.?0+$/, "");
  }}

  function drawAnomalyBands(ctx, pad, pw, ph, tmin, tmax, anomalies) {{
    if (!anomalies || !anomalies.length || tmax <= tmin) return;
    ctx.save();
    ctx.fillStyle = cssVar("--anom-fill");
    ctx.strokeStyle = cssVar("--anom-stroke");
    ctx.lineWidth = 1;
    for (const seg of anomalies) {{
      const x1 = pad.l + ((Math.max(tmin, seg.t_start) - tmin) / (tmax - tmin)) * pw;
      const x2 = pad.l + ((Math.min(tmax, seg.t_end) - tmin) / (tmax - tmin)) * pw;
      if (x2 <= x1) continue;
      ctx.fillRect(x1, pad.t, x2 - x1, ph);
      ctx.beginPath();
      ctx.setLineDash([3, 3]);
      ctx.moveTo(x1, pad.t); ctx.lineTo(x1, pad.t + ph);
      ctx.moveTo(x2, pad.t); ctx.lineTo(x2, pad.t + ph);
      ctx.stroke();
      ctx.setLineDash([]);
    }}
    ctx.restore();
  }}

  function drawGridAndAxes(ctx, w, h, pad, xmin, xmax, ymin, ymax, xUnit, yUnit) {{
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const gridCol = cssVar("--grid");
    const mutedCol = cssVar("--muted");
    const borderCol = cssVar("--border");

    ctx.fillStyle = cssVar("--surface");
    ctx.fillRect(0, 0, w, h);

    const xTicks = niceTicks(xmin, xmax, 6);
    const yTicks = niceTicks(ymin, ymax, 4);

    ctx.font = "11px " + cssVar("--font-mono");
    ctx.strokeStyle = gridCol;
    ctx.lineWidth = 1;

    for (const yv of yTicks) {{
      const py = pad.t + ph - ((yv - ymin) / (ymax - ymin)) * ph;
      ctx.beginPath();
      ctx.moveTo(pad.l, py);
      ctx.lineTo(pad.l + pw, py);
      ctx.stroke();
      ctx.fillStyle = mutedCol;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(fmtTick(yv), pad.l - 6, py);
    }}

    for (const xv of xTicks) {{
      const px = pad.l + ((xv - xmin) / (xmax - xmin)) * pw;
      ctx.beginPath();
      ctx.moveTo(px, pad.t);
      ctx.lineTo(px, pad.t + ph);
      ctx.stroke();
      ctx.fillStyle = mutedCol;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(fmtTick(xv) + (xUnit || ""), px, pad.t + ph + 5);
    }}

    // Zero line if visible
    if (ymin < 0 && ymax > 0) {{
      const y0 = pad.t + ph - ((0 - ymin) / (ymax - ymin)) * ph;
      ctx.strokeStyle = borderCol;
      ctx.beginPath();
      ctx.moveTo(pad.l, y0);
      ctx.lineTo(pad.l + pw, y0);
      ctx.stroke();
    }}

    ctx.strokeStyle = borderCol;
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    if (yUnit) {{
      ctx.fillStyle = mutedCol;
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";
      ctx.fillText(yUnit, pad.l + 4, pad.t - 3);
    }}
  }}

  function placeTooltip(tipEl, canvas, px, py, htmlContent) {{
    tipEl.innerHTML = htmlContent;
    tipEl.style.display = "block";
    const cw = canvas.clientWidth;
    const tw = tipEl.offsetWidth || 160;
    let left = px + 12;
    if (left + tw > cw - 6) left = Math.max(6, px - tw - 12);
    const top = Math.max(6, Math.min(canvas.clientHeight - (tipEl.offsetHeight || 50) - 6, py - 12));
    tipEl.style.left = left + "px";
    tipEl.style.top = top + "px";
  }}

  // --- Synchronized Gyro X/Y/Z Plots ---
  let syncedGyroIndex = -1;
  const gyroSpecs = [
    {{ id: "gyroX", tipId: "tipGyroX", lKey: "lidar_wx", iKey: "imu_wx", axis: "X" }},
    {{ id: "gyroY", tipId: "tipGyroY", lKey: "lidar_wy", iKey: "imu_wy", axis: "Y" }},
    {{ id: "gyroZ", tipId: "tipGyroZ", lKey: "lidar_wz", iKey: "imu_wz", axis: "Z" }},
  ];
  const gyroLayouts = {{}};

  function drawGyroPlot(spec) {{
    const canvas = document.getElementById(spec.id);
    const trace = DATA.gyro_trace || {{}};
    const ts = trace.t_s || [];
    const lw = trace[spec.lKey] || [];
    const iw = trace[spec.iKey] || [];
    if (!ts.length || lw.length !== ts.length || iw.length !== ts.length) {{
      drawEmpty(canvas, "No angular-velocity trace available");
      return;
    }}

    const {{ ctx, w, h }} = setupCanvas(canvas);
    const pad = {{ l: 54, r: 16, t: 16, b: 24 }};
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const tmin = ts[0], tmax = ts[ts.length - 1];
    let ymin = Infinity, ymax = -Infinity;
    for (let i = 0; i < ts.length; i++) {{
      if (lw[i] !== null) {{ ymin = Math.min(ymin, lw[i]); ymax = Math.max(ymax, lw[i]); }}
      if (iw[i] !== null) {{ ymin = Math.min(ymin, iw[i]); ymax = Math.max(ymax, iw[i]); }}
    }}
    const span = Math.max(ymax - ymin, 0.2);
    ymin -= span * 0.1;
    ymax += span * 0.1;

    gyroLayouts[spec.id] = {{ pad, pw, ph, tmin, tmax, ymin, ymax }};

    drawGridAndAxes(ctx, w, h, pad, tmin, tmax, ymin, ymax, "s", "");
    drawAnomalyBands(ctx, pad, pw, ph, tmin, tmax, DATA.anomalies);

    const xOf = (t) => pad.l + ((t - tmin) / Math.max(tmax - tmin, 1e-6)) * pw;
    const yOf = (v) => pad.t + ph - ((v - ymin) / (ymax - ymin)) * ph;

    // LiDAR solid
    ctx.save();
    ctx.strokeStyle = cssVar("--lidar");
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < ts.length; i++) {{
      if (lw[i] === null) {{ started = false; continue; }}
      const x = xOf(ts[i]), y = yOf(lw[i]);
      if (!started) {{ ctx.moveTo(x, y); started = true; }} else ctx.lineTo(x, y);
    }}
    ctx.stroke();

    // IMU dashed
    ctx.strokeStyle = cssVar("--imu");
    ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 3]);
    ctx.beginPath();
    started = false;
    for (let i = 0; i < ts.length; i++) {{
      if (iw[i] === null) {{ started = false; continue; }}
      const x = xOf(ts[i]), y = yOf(iw[i]);
      if (!started) {{ ctx.moveTo(x, y); started = true; }} else ctx.lineTo(x, y);
    }}
    ctx.stroke();
    ctx.setLineDash([]);

    // Hover crosshair
    if (syncedGyroIndex >= 0 && syncedGyroIndex < ts.length) {{
      const idx = syncedGyroIndex;
      const cx = xOf(ts[idx]);
      ctx.strokeStyle = cssVar("--muted");
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(cx, pad.t);
      ctx.lineTo(cx, pad.t + ph);
      ctx.stroke();
      ctx.setLineDash([]);

      if (lw[idx] !== null) {{
        ctx.fillStyle = cssVar("--lidar");
        ctx.beginPath(); ctx.arc(cx, yOf(lw[idx]), 3.5, 0, Math.PI * 2); ctx.fill();
      }}
      if (iw[idx] !== null) {{
        ctx.fillStyle = cssVar("--imu");
        ctx.beginPath(); ctx.arc(cx, yOf(iw[idx]), 3.5, 0, Math.PI * 2); ctx.fill();
      }}
    }}
    ctx.restore();
  }}

  function renderAllGyro() {{
    for (const s of gyroSpecs) drawGyroPlot(s);
  }}

  // --- Sweep Plot ---
  let sweepHoverIdx = -1;
  let sweepLayout = null;
  function drawSweepPlot() {{
    const canvas = document.getElementById("sweepPlot");
    const refined = DATA.sweep_refined;
    const pass1 = DATA.sweep_pass1;
    const primary = (refined && refined.offsets_ms && refined.offsets_ms.length) ? refined : pass1;
    if (!primary || !primary.offsets_ms || !primary.offsets_ms.length) {{
      drawEmpty(canvas, "No time-offset sweep curve available");
      return;
    }}

    const {{ ctx, w, h }} = setupCanvas(canvas);
    const pad = {{ l: 54, r: 16, t: 22, b: 28 }};
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const allX = [];
    const allY = [];
    for (const s of [pass1, refined]) {{
      if (s && s.offsets_ms && s.costs_deg) {{
        for (const x of s.offsets_ms) if (x !== null) allX.push(x);
        for (const y of s.costs_deg) if (y !== null) allY.push(y);
      }}
    }}
    const xmin = Math.min(...allX), xmax = Math.max(...allX);
    let ymin = 0;
    let ymax = Math.max(...allY) * 1.12;
    if (ymax <= 0.1) ymax = 1.0;

    sweepLayout = {{ pad, pw, ph, xmin, xmax, ymin, ymax, primary }};
    drawGridAndAxes(ctx, w, h, pad, xmin, xmax, ymin, ymax, "ms", "cost (deg)");

    const xOf = (v) => pad.l + ((v - xmin) / Math.max(xmax - xmin, 1e-6)) * pw;
    const yOf = (v) => pad.t + ph - ((v - ymin) / (ymax - ymin)) * ph;

    // Optimal time_offset vertical marker + 1-sigma band
    if (DATA.time_offset_ms !== null) {{
      const optX = xOf(DATA.time_offset_ms);
      if (DATA.time_offset_std_ms !== null && DATA.time_offset_std_ms > 0) {{
        const xL = xOf(DATA.time_offset_ms - DATA.time_offset_std_ms);
        const xR = xOf(DATA.time_offset_ms + DATA.time_offset_std_ms);
        ctx.fillStyle = "rgba(26, 127, 55, 0.14)";
        ctx.fillRect(Math.max(pad.l, xL), pad.t, Math.max(2, xR - xL), ph);
      }}
      ctx.save();
      ctx.strokeStyle = cssVar("--ok");
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(optX, pad.t);
      ctx.lineTo(optX, pad.t + ph);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = cssVar("--ok");
      ctx.font = "bold 11px " + cssVar("--font-mono");
      ctx.textAlign = optX > w * 0.65 ? "right" : "left";
      ctx.textBaseline = "top";
      ctx.fillText(
        "opt " + DATA.time_offset_ms.toFixed(2) + " ms",
        optX + (optX > w * 0.65 ? -5 : 5),
        pad.t + 4
      );
      ctx.restore();
    }}

    // Pass 1 coarse curve
    if (pass1 && pass1.offsets_ms && pass1.offsets_ms.length) {{
      ctx.save();
      ctx.strokeStyle = cssVar("--muted");
      ctx.globalAlpha = 0.72;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      pass1.offsets_ms.forEach((x, i) => {{
        const y = pass1.costs_deg[i];
        if (i === 0) ctx.moveTo(xOf(x), yOf(y)); else ctx.lineTo(xOf(x), yOf(y));
      }});
      ctx.stroke();
      ctx.restore();
    }}

    // Refined Pass 2 curve
    if (refined && refined.offsets_ms && refined.offsets_ms.length) {{
      ctx.save();
      ctx.strokeStyle = cssVar("--lidar");
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      refined.offsets_ms.forEach((x, i) => {{
        const y = refined.costs_deg[i];
        if (i === 0) ctx.moveTo(xOf(x), yOf(y)); else ctx.lineTo(xOf(x), yOf(y));
      }});
      ctx.stroke();
      ctx.restore();
    }}

    if (sweepHoverIdx >= 0 && sweepHoverIdx < primary.offsets_ms.length) {{
      const hx = xOf(primary.offsets_ms[sweepHoverIdx]);
      const hy = yOf(primary.costs_deg[sweepHoverIdx]);
      ctx.save();
      ctx.strokeStyle = cssVar("--muted");
      ctx.setLineDash([2, 2]);
      ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, pad.t + ph); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = cssVar("--lidar");
      ctx.beginPath(); ctx.arc(hx, hy, 4, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    }}
  }}

  // --- Residual Over Time Plot ---
  let resHoverIdx = -1;
  let resLayout = null;
  function drawResidualPlot() {{
    const canvas = document.getElementById("resPlot");
    const trace = DATA.gyro_trace || {{}};
    const ts = trace.t_s || [];
    const errs = trace.rot_err_deg || [];
    const used = trace.used || [];
    if (!ts.length || errs.length !== ts.length) {{
      drawEmpty(canvas, "No rotation residual trace available");
      return;
    }}

    const {{ ctx, w, h }} = setupCanvas(canvas);
    const pad = {{ l: 54, r: 16, t: 22, b: 28 }};
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const tmin = ts[0], tmax = ts[ts.length - 1];
    const finiteErrs = errs.filter((v) => v !== null);
    let ymax = Math.max(...finiteErrs, DATA.rot_rms_deg || 0, 0.25) * 1.15;
    const ymin = 0;

    resLayout = {{ pad, pw, ph, tmin, tmax, ymin, ymax }};
    drawGridAndAxes(ctx, w, h, pad, tmin, tmax, ymin, ymax, "s", "error (deg)");
    drawAnomalyBands(ctx, pad, pw, ph, tmin, tmax, DATA.anomalies);

    const xOf = (t) => pad.l + ((t - tmin) / Math.max(tmax - tmin, 1e-6)) * pw;
    const yOf = (v) => pad.t + ph - ((v - ymin) / (ymax - ymin)) * ph;

    // Guide lines: median and RMS (with clean text pill so labels stay crisp over traces)
    function drawGuideLabel(text, color, yPos) {{
      ctx.font = "bold 10.5px " + cssVar("--font-mono");
      const tw = ctx.measureText(text).width;
      const rx = pad.l + pw - tw - 10;
      const ry = yPos - 15;
      ctx.fillStyle = cssVar("--surface");
      ctx.globalAlpha = 0.88;
      ctx.fillRect(rx, ry, tw + 6, 13);
      ctx.globalAlpha = 1.0;
      ctx.fillStyle = color;
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText(text, pad.l + pw - 7, yPos - 3);
    }}
    ctx.save();
    if (DATA.rot_median_deg !== null && DATA.rot_median_deg <= ymax) {{
      const ym = yOf(DATA.rot_median_deg);
      ctx.strokeStyle = cssVar("--ok");
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(pad.l, ym); ctx.lineTo(pad.l + pw, ym); ctx.stroke();
      ctx.setLineDash([]);
      drawGuideLabel("med " + DATA.rot_median_deg.toFixed(3) + "\\u00b0", cssVar("--ok"), ym);
    }}
    if (DATA.rot_rms_deg !== null && DATA.rot_rms_deg <= ymax) {{
      const yr = yOf(DATA.rot_rms_deg);
      ctx.strokeStyle = cssVar("--warn");
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(pad.l, yr); ctx.lineTo(pad.l + pw, yr); ctx.stroke();
      ctx.setLineDash([]);
      drawGuideLabel("RMS " + DATA.rot_rms_deg.toFixed(3) + "\\u00b0", cssVar("--warn"), yr);
    }}
    ctx.setLineDash([]);

    // Continuous line in muted blue
    ctx.strokeStyle = cssVar("--lidar");
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < ts.length; i++) {{
      if (errs[i] === null) {{ started = false; continue; }}
      const x = xOf(ts[i]), y = yOf(errs[i]);
      if (!started) {{ ctx.moveTo(x, y); started = true; }} else ctx.lineTo(x, y);
    }}
    ctx.stroke();

    // Mark excluded points in red
    ctx.fillStyle = cssVar("--err");
    for (let i = 0; i < ts.length; i++) {{
      if (errs[i] !== null && used.length === ts.length && !used[i]) {{
        ctx.beginPath();
        ctx.arc(xOf(ts[i]), yOf(errs[i]), 3, 0, Math.PI * 2);
        ctx.fill();
      }}
    }}

    if (resHoverIdx >= 0 && resHoverIdx < ts.length && errs[resHoverIdx] !== null) {{
      const hx = xOf(ts[resHoverIdx]);
      const hy = yOf(errs[resHoverIdx]);
      ctx.strokeStyle = cssVar("--muted");
      ctx.setLineDash([2, 2]);
      ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, pad.t + ph); ctx.stroke();
      ctx.setLineDash([]);
      const isUsed = used.length !== ts.length || used[resHoverIdx];
      ctx.fillStyle = isUsed ? cssVar("--lidar") : cssVar("--err");
      ctx.beginPath(); ctx.arc(hx, hy, 4, 0, Math.PI * 2); ctx.fill();
    }}
    ctx.restore();
  }}

  // --- Bar Charts: Lever-arm SNR & 1-sigma Uncertainty ---
  function drawBarChart(canvasId, values, opts) {{
    const canvas = document.getElementById(canvasId);
    const axes = ["X", "Y", "Z"];
    const validVals = (values || []).map((v) => (v !== null && Number.isFinite(v) ? v : 0));
    const {{ ctx, w, h }} = setupCanvas(canvas);
    const pad = {{ l: 50, r: 18, t: 24, b: 30 }};
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const ymax = Math.max(...validVals, opts.threshold * 1.35, opts.minTop) * 1.18;
    const yTicks = niceTicks(0, ymax, 4);

    ctx.fillStyle = cssVar("--surface");
    ctx.fillRect(0, 0, w, h);

    ctx.font = "11px " + cssVar("--font-mono");
    for (const yv of yTicks) {{
      const py = pad.t + ph - (yv / ymax) * ph;
      ctx.strokeStyle = cssVar("--grid");
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
      ctx.fillStyle = cssVar("--muted");
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(fmtTick(yv), pad.l - 6, py);
    }}

    ctx.strokeStyle = cssVar("--border");
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    const slotW = pw / 3;
    const barW = Math.min(64, slotW * 0.46);
    for (let i = 0; i < 3; i++) {{
      const raw = values[i];
      const v = validVals[i];
      const cx = pad.l + slotW * (i + 0.5);
      const bh = (v / ymax) * ph;
      const bx = cx - barW / 2;
      const by = pad.t + ph - bh;

      let fill = cssVar("--ok");
      if (raw === null) {{
        fill = cssVar("--muted");
      }} else if (opts.higherIsBetter) {{
        if (raw < opts.threshold) fill = cssVar("--err");
        else if (raw < opts.goodThreshold) fill = cssVar("--warn");
      }} else {{
        if (raw > opts.threshold) fill = cssVar("--err");
        else if (raw > opts.goodThreshold) fill = cssVar("--warn");
      }}

      ctx.fillStyle = fill;
      ctx.globalAlpha = 0.85;
      ctx.fillRect(bx, by, barW, bh);
      ctx.globalAlpha = 1.0;

      // Value label (inside bar top if close to threshold line, else above bar)
      ctx.font = "bold 12px " + cssVar("--font-mono");
      ctx.textAlign = "center";
      const lbl = raw === null ? "N/A" : raw.toFixed(opts.decimals) + opts.unit;
      const threshY = pad.t + ph - (opts.threshold / ymax) * ph;
      const nearThresh = Math.abs(by - threshY) < 16 && bh > 22;
      if (nearThresh) {{
        ctx.fillStyle = "#ffffff";
        ctx.textBaseline = "top";
        ctx.fillText(lbl, cx, by + 5);
      }} else {{
        ctx.fillStyle = cssVar("--text");
        ctx.textBaseline = "bottom";
        ctx.fillText(lbl, cx, Math.max(pad.t + 12, by - 4));
      }}

      // Axis label
      ctx.fillStyle = cssVar("--text");
      ctx.font = "bold 12px " + cssVar("--font-sans");
      ctx.textBaseline = "top";
      ctx.fillText(axes[i] + " axis", cx, pad.t + ph + 8);
    }}

    // Threshold dashed guide
    const ty = pad.t + ph - (opts.threshold / ymax) * ph;
    ctx.save();
    ctx.strokeStyle = cssVar("--warn");
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(pad.l, ty); ctx.lineTo(pad.l + pw, ty); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = cssVar("--warn");
    ctx.font = "11px " + cssVar("--font-mono");
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillText(opts.thresholdLabel, pad.l + pw - 4, ty - 3);
    ctx.restore();
  }}

  function renderAll() {{
    renderAllGyro();
    drawSweepPlot();
    drawResidualPlot();
    drawBarChart("snrPlot", DATA.trans_snr || [null, null, null], {{
      threshold: 0.7,
      goodThreshold: 1.0,
      higherIsBetter: true,
      minTop: 1.5,
      decimals: 2,
      unit: "",
      thresholdLabel: "0.70 threshold",
    }});
    drawBarChart("stdPlot", DATA.trans_std_cm || [null, null, null], {{
      threshold: 3.0,
      goodThreshold: 1.5,
      higherIsBetter: false,
      minTop: 4.0,
      decimals: 2,
      unit: " cm",
      thresholdLabel: "3.0 cm threshold",
    }});
  }}

  // --- Hover Wiring ---
  function nearestIndex(arr, target) {{
    let lo = 0, hi = arr.length - 1;
    while (lo < hi) {{
      const mid = (lo + hi) >> 1;
      if (arr[mid] < target) lo = mid + 1;
      else hi = mid;
    }}
    if (lo > 0 && Math.abs(arr[lo - 1] - target) < Math.abs(arr[lo] - target)) return lo - 1;
    return lo;
  }}

  for (const spec of gyroSpecs) {{
    const canvas = document.getElementById(spec.id);
    const tip = document.getElementById(spec.tipId);
    canvas.addEventListener("mousemove", (ev) => {{
      const lay = gyroLayouts[spec.id];
      const trace = DATA.gyro_trace || {{}};
      const ts = trace.t_s || [];
      if (!lay || !ts.length) return;
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      if (mx < lay.pad.l || mx > lay.pad.l + lay.pw) {{
        syncedGyroIndex = -1;
        tip.style.display = "none";
        renderAllGyro();
        return;
      }}
      const tVal = lay.tmin + ((mx - lay.pad.l) / lay.pw) * (lay.tmax - lay.tmin);
      const idx = nearestIndex(ts, tVal);
      syncedGyroIndex = idx;
      renderAllGyro();

      const lw = trace[spec.lKey][idx];
      const iw = trace[spec.iKey][idx];
      const used = !trace.used || trace.used.length !== ts.length || trace.used[idx];
      const diff = (lw !== null && iw !== null) ? (lw - iw) : null;
      const statusTag = used ? "" : ' <span style="color:var(--err);font-weight:700">[EXCLUDED]</span>';
      placeTooltip(
        tip,
        canvas,
        mx,
        my,
        `<div><b>t = ${{ts[idx].toFixed(2)}} s</b> (${{spec.axis}})${{statusTag}}</div>` +
        `<div style="color:var(--lidar)">LiDAR: ${{lw !== null ? lw.toFixed(4) : "N/A"}} rad/s (${{lw !== null ? (lw * 57.2958).toFixed(1) : "N/A"}}&deg;/s)</div>` +
        `<div style="color:var(--imu)">IMU&nbsp;&nbsp;: ${{iw !== null ? iw.toFixed(4) : "N/A"}} rad/s (${{iw !== null ? (iw * 57.2958).toFixed(1) : "N/A"}}&deg;/s)</div>` +
        `<div>Diff&nbsp;: ${{diff !== null ? diff.toFixed(4) : "N/A"}} rad/s</div>`
      );
    }});
    canvas.addEventListener("mouseleave", () => {{
      syncedGyroIndex = -1;
      tip.style.display = "none";
      renderAllGyro();
    }});
  }}

  const sweepCanvas = document.getElementById("sweepPlot");
  const tipSweep = document.getElementById("tipSweep");
  sweepCanvas.addEventListener("mousemove", (ev) => {{
    if (!sweepLayout) return;
    const rect = sweepCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    if (mx < sweepLayout.pad.l || mx > sweepLayout.pad.l + sweepLayout.pw) {{
      sweepHoverIdx = -1;
      tipSweep.style.display = "none";
      drawSweepPlot();
      return;
    }}
    const xVal = sweepLayout.xmin + ((mx - sweepLayout.pad.l) / sweepLayout.pw) * (sweepLayout.xmax - sweepLayout.xmin);
    const idx = nearestIndex(sweepLayout.primary.offsets_ms, xVal);
    sweepHoverIdx = idx;
    drawSweepPlot();
    const off = sweepLayout.primary.offsets_ms[idx];
    const cost = sweepLayout.primary.costs_deg[idx];
    placeTooltip(
      tipSweep,
      sweepCanvas,
      mx,
      my,
      `<div><b>&Delta;t = ${{off.toFixed(2)}} ms</b></div><div>Cost = ${{cost.toFixed(3)}}&deg;</div>`
    );
  }});
  sweepCanvas.addEventListener("mouseleave", () => {{
    sweepHoverIdx = -1;
    tipSweep.style.display = "none";
    drawSweepPlot();
  }});

  const resCanvas = document.getElementById("resPlot");
  const tipRes = document.getElementById("tipRes");
  resCanvas.addEventListener("mousemove", (ev) => {{
    const trace = DATA.gyro_trace || {{}};
    const ts = trace.t_s || [];
    if (!resLayout || !ts.length) return;
    const rect = resCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    if (mx < resLayout.pad.l || mx > resLayout.pad.l + resLayout.pw) {{
      resHoverIdx = -1;
      tipRes.style.display = "none";
      drawResidualPlot();
      return;
    }}
    const tVal = resLayout.tmin + ((mx - resLayout.pad.l) / resLayout.pw) * (resLayout.tmax - resLayout.tmin);
    const idx = nearestIndex(ts, tVal);
    resHoverIdx = idx;
    drawResidualPlot();
    const err = trace.rot_err_deg[idx];
    const used = !trace.used || trace.used.length !== ts.length || trace.used[idx];
    const tag = used ? '<span style="color:var(--ok)">USED</span>' : '<span style="color:var(--err)">EXCLUDED</span>';
    placeTooltip(
      tipRes,
      resCanvas,
      mx,
      my,
      `<div><b>t = ${{ts[idx].toFixed(2)}} s</b> &middot; ${{tag}}</div><div>Rot err = ${{err !== null ? err.toFixed(3) : "N/A"}}&deg;</div>`
    );
  }});
  resCanvas.addEventListener("mouseleave", () => {{
    resHoverIdx = -1;
    tipRes.style.display = "none";
    drawResidualPlot();
  }});

  // --- Tabs & One-Click Copy ---
  document.querySelectorAll(".tab-btn").forEach((btn) => {{
    btn.addEventListener("click", () => {{
      const key = btn.getAttribute("data-tab");
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "panel-" + key));
    }});
  }});

  function fallbackCopy(text) {{
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    try {{ document.execCommand("copy"); }} finally {{ document.body.removeChild(ta); }}
  }}

  document.querySelectorAll(".copy-btn").forEach((btn) => {{
    btn.addEventListener("click", () => {{
      const codeEl = document.getElementById(btn.getAttribute("data-copy-target"));
      if (!codeEl) return;
      const text = codeEl.textContent || "";
      const done = () => {{
        btn.textContent = "Copied";
        btn.classList.add("copied");
        setTimeout(() => {{ btn.textContent = "Copy"; btn.classList.remove("copied"); }}, 1500);
      }};
      if (navigator.clipboard && navigator.clipboard.writeText) {{
        navigator.clipboard.writeText(text).then(done).catch(() => {{ fallbackCopy(text); done(); }});
      }} else {{
        fallbackCopy(text);
        done();
      }}
    }});
  }});

  // --- Theme Toggle ---
  const themeBtn = document.getElementById("themeToggle");
  themeBtn.addEventListener("click", () => {{
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    if (isDark) {{
      document.documentElement.removeAttribute("data-theme");
      themeBtn.textContent = "Dark Mode";
    }} else {{
      document.documentElement.setAttribute("data-theme", "dark");
      themeBtn.textContent = "Light Mode";
    }}
    renderAll();
  }});

  let resizeTimer = null;
  window.addEventListener("resize", () => {{
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(renderAll, 80);
  }});
  window.addEventListener("DOMContentLoaded", renderAll);
  if (document.readyState !== "loading") renderAll();
}})();
</script>
</body>
</html>
"""


def save_html_report(res: CalibResult, out_path: Path | str, source_label: str = "") -> Path:
    """Generate and write a self-contained HTML diagnostic report to disk."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(generate_html_report(res, source_label=source_label), encoding="utf-8")
    return path
