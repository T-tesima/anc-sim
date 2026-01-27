# src/anc_sim/pipeline/rmt/schedule.py
from __future__ import annotations

from typing import List, Tuple, Dict
import numpy as np

from anc_sim.config_schema import ExperimentConfig
from anc_sim.pipeline.geometry_points import GeometryPoints
from anc_sim.pipeline.rmt.types import ErrorMicSchedule


def gp_with_error_mic(gp: GeometryPoints, err_xy: Tuple[float, float]) -> GeometryPoints:
    """GeometryPoints は frozen 想定なので作り直す"""
    return GeometryPoints(
        secondary_source=gp.secondary_source,
        primary_source=gp.primary_source,
        monitor1=gp.monitor1,
        monitor2=gp.monitor2,
        error_mic=np.array(err_xy, dtype=float),
        reference_mic=gp.reference_mic,
    )

def get_error_mic_schedule(cfg: ExperimentConfig, gp: GeometryPoints) -> ErrorMicSchedule:
    """
    新API:
      - mode: fixed / converged_plus
      - converged_plus用のパラメータも返す
    """
    sched = getattr(cfg.geometry, "error_mic_schedule", None)

    if sched is None or not getattr(sched, "enable", False):
        positions = [(float(gp.error_mic[0]), float(gp.error_mic[1]))]
        return ErrorMicSchedule(
            positions=positions,
            mode="fixed",
            dwell_seconds=float("inf"),
            conv_params={},
        )

    positions = list(getattr(sched, "positions", []) or [])
    if len(positions) == 0:
        positions = [(float(gp.error_mic[0]), float(gp.error_mic[1]))]
    else:
        positions = [(float(p[0]), float(p[1])) for p in positions]

    mode = str(getattr(sched, "mode", "fixed")).lower()
    if mode not in ("fixed", "converged_plus"):
        mode = "fixed"

    dwell = float(getattr(sched, "dwell_seconds", 20.0))
    if dwell <= 0:
        # fixedの時しか使わないが、設定ミス検出のためチェック
        dwell = 20.0

    # convergence(A) params
    conv_params: Dict[str, float] = {
        "rms_win_seconds": float(getattr(sched, "rms_win_seconds", 0.20)),
        "rms_hop_seconds": float(getattr(sched, "rms_hop_seconds", 0.02)),
        "tail_seconds": float(getattr(sched, "tail_seconds", 5.0)),
        "delta_db": float(getattr(sched, "delta_db", 1.0)),
        "hold_seconds": float(getattr(sched, "hold_seconds", 1.0)),
        "post_settle_seconds": float(getattr(sched, "post_settle_seconds", 10.0)),
    }

    # basic validation
    if conv_params["rms_win_seconds"] <= 0 or conv_params["rms_hop_seconds"] <= 0:
        raise ValueError("error_mic_schedule: rms_win_seconds/rms_hop_seconds must be > 0")
    if conv_params["tail_seconds"] <= 0:
        raise ValueError("error_mic_schedule: tail_seconds must be > 0")
    if conv_params["hold_seconds"] <= 0:
        raise ValueError("error_mic_schedule: hold_seconds must be > 0")
    if conv_params["post_settle_seconds"] < 0:
        raise ValueError("error_mic_schedule: post_settle_seconds must be >= 0")

    return ErrorMicSchedule(
        positions=positions,
        mode=mode,
        dwell_seconds=dwell,
        conv_params=conv_params,
    )
