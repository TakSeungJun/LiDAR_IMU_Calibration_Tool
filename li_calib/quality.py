"""Shared quantitative quality assessment for CLI, YAML, and HTML diagnostics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .data_types import CalibResult

# Observability and consistency thresholds (shared single source of truth)
ROT_MIN_SV_SEVERE = 0.20
ROT_MIN_SV_WARN = 0.50
ROT_COND_SEVERE = 50.0
ROT_COND_WARN = 15.0

SEG_ROT_DIFF_WARN_DEG = 1.5
SEG_ROT_DIFF_SEVERE_DEG = 3.0
SEG_TO_DIFF_WARN_MS = 5.0
SEG_TO_DIFF_SEVERE_MS = 15.0
SEG_TRANS_DIFF_WARN_CM = 5.0


def assess_quality(res: CalibResult) -> dict[str, Any]:
    """Classify calibration confidence into PASS, CHECK_WARNINGS, or LOW_CONFIDENCE.

    Strict guarantees:
      - Unobservable / degenerate rotation or (in free mode) translation -> LOW_CONFIDENCE.
      - Non-finite formal uncertainties (inf/nan) -> LOW_CONFIDENCE.
      - Missing per-point timestamps -> never PASS (at best CHECK_WARNINGS).
      - Severe cross-segment inconsistency -> LOW_CONFIDENCE.
    """
    r = res.report
    extra = r.extra if isinstance(r.extra, dict) else {}
    max_to = float(extra.get("max_time_offset_s", 0.25) or 0.25)

    rot_std = np.asarray(r.rot_std_deg, dtype=np.float64)
    trans_std = np.asarray(r.trans_std_cm, dtype=np.float64)
    trans_snr = np.asarray(r.trans_snr, dtype=np.float64)

    rot_obs = extra.get("rot_observability") or {}
    trans_obs = extra.get("trans_observability") or {}
    seg_cons = extra.get("segment_consistency") or {}
    has_ppt = extra.get("has_per_point_time", True)

    severe_reasons: list[str] = []
    warn_reasons: list[str] = []

    # 1. Rotation observability & precision
    if len(rot_std) != 3 or not np.all(np.isfinite(rot_std)):
        severe_reasons.append("rotation has unobservable axis (non-finite 1-sigma)")
    else:
        max_rot_std = float(np.max(rot_std))
        if max_rot_std > 1.0:
            severe_reasons.append(f"high rotation 1-sigma ({max_rot_std:.2f} deg)")
        elif max_rot_std > 0.5:
            warn_reasons.append(f"elevated rotation 1-sigma ({max_rot_std:.2f} deg)")

    if rot_obs:
        if rot_obs.get("observable") is False:
            severe_reasons.append("degenerate rotational excitation (rank-deficient Jacobian)")
        min_sv = rot_obs.get("min_sv")
        cond = rot_obs.get("cond")
        if min_sv is not None and (not math.isfinite(float(min_sv)) or float(min_sv) < ROT_MIN_SV_SEVERE):
            severe_reasons.append(f"rotation min singular value too low ({min_sv})")
        elif min_sv is not None and float(min_sv) < ROT_MIN_SV_WARN:
            warn_reasons.append(f"weak rotation excitation (min_sv={float(min_sv):.2f})")
        if cond is not None and (not math.isfinite(float(cond)) or float(cond) > ROT_COND_SEVERE):
            severe_reasons.append(f"ill-conditioned rotation Jacobian (cond={cond})")
        elif cond is not None and float(cond) > ROT_COND_WARN:
            warn_reasons.append(f"elevated rotation Jacobian condition number (cond={float(cond):.1f})")

    # 2. Rotation residual
    if not math.isfinite(r.rot_residual_median_deg) or r.rot_residual_median_deg > 1.0:
        severe_reasons.append(f"high median rotation residual ({r.rot_residual_median_deg:.3f} deg)")
    elif r.rot_residual_median_deg > 0.35:
        warn_reasons.append(f"elevated median rotation residual ({r.rot_residual_median_deg:.3f} deg)")

    # 3. Time offset & per-point timestamp validity
    if not math.isfinite(r.time_offset_std_ms):
        severe_reasons.append("time offset is unobservable (non-finite 1-sigma)")
    if abs(res.time_offset) > 0.90 * max_to:
        severe_reasons.append("time offset hit search bound")
    if has_ppt is False:
        warn_reasons.append("missing per-point timestamps (unresolvable header-stamp ambiguity)")

    # 4. Translation observability (in free mode)
    t_norm = float(np.linalg.norm(res.t_LinI))
    if r.trans_mode == "free":
        if len(trans_std) != 3 or not np.all(np.isfinite(trans_std)):
            severe_reasons.append("free translation has unobservable axis (non-finite 1-sigma)")
        else:
            max_t_std = float(np.max(trans_std))
            if max_t_std > 3.0:
                warn_reasons.append(f"weak translation observability (max ±{max_t_std:.2f} cm)")
        if trans_obs and trans_obs.get("observable") is False:
            severe_reasons.append("degenerate translation Jacobian in free mode")
        if len(trans_snr) == 3 and np.all(np.isfinite(trans_snr)) and float(np.min(trans_snr)) < 0.7:
            warn_reasons.append(f"low 5cm lever-arm SNR (min {float(np.min(trans_snr)):.2f})")
        if t_norm > 0.5:
            severe_reasons.append(f"large unconstrained translation ({t_norm*100:.1f} cm)")

    # 5. Cross-segment repeatability
    if seg_cons.get("available"):
        r_diff = seg_cons.get("max_rot_diff_deg")
        to_diff = seg_cons.get("max_time_offset_diff_ms")
        t_diff = seg_cons.get("max_trans_diff_cm")
        if r_diff is not None and math.isfinite(float(r_diff)):
            if float(r_diff) > SEG_ROT_DIFF_SEVERE_DEG:
                severe_reasons.append(f"cross-segment rotation spread {float(r_diff):.2f} deg")
            elif float(r_diff) > SEG_ROT_DIFF_WARN_DEG:
                warn_reasons.append(f"cross-segment rotation spread {float(r_diff):.2f} deg")
        if to_diff is not None and math.isfinite(float(to_diff)):
            if float(to_diff) > SEG_TO_DIFF_SEVERE_MS:
                severe_reasons.append(f"cross-segment time-offset spread {float(to_diff):.2f} ms")
            elif float(to_diff) > SEG_TO_DIFF_WARN_MS:
                warn_reasons.append(f"cross-segment time-offset spread {float(to_diff):.2f} ms")
        if r.trans_mode == "free" and t_diff is not None and math.isfinite(float(t_diff)):
            if float(t_diff) > SEG_TRANS_DIFF_WARN_CM:
                warn_reasons.append(f"cross-segment translation spread {float(t_diff):.1f} cm")

    if r.warnings or r.anomalies:
        if not warn_reasons and not severe_reasons:
            warn_reasons.append("diagnostic warnings or rejected anomalies present")

    if severe_reasons:
        return {
            "status": "LOW_CONFIDENCE",
            "label": "LOW CONFIDENCE",
            "badge_class": "badge-err",
            "reasons": severe_reasons + warn_reasons,
        }
    if warn_reasons:
        return {
            "status": "CHECK_WARNINGS",
            "label": "CHECK WARNINGS",
            "badge_class": "badge-warn",
            "reasons": warn_reasons,
        }
    return {
        "status": "PASS",
        "label": "PASS",
        "badge_class": "badge-ok",
        "reasons": [],
    }
