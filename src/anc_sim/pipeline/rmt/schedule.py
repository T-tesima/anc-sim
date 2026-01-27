from __future__ import annotations

from typing import List, Tuple
import numpy as np

from anc_sim.config_schema import ExperimentConfig
from anc_sim.pipeline.geometry_points import GeometryPoints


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


def get_error_mic_positions(cfg: ExperimentConfig, gp: GeometryPoints) -> Tuple[List[Tuple[float, float]], float]:
    """
    Returns:
      positions: [(x,y), ...]
      dwell_seconds: enable=falseなら inf
    """
    sched = getattr(cfg.geometry, "error_mic_schedule", None)
    if sched is None or not getattr(sched, "enable", False):
        return [(float(gp.error_mic[0]), float(gp.error_mic[1]))], float("inf")

    positions = list(getattr(sched, "positions", []) or [])
    if len(positions) == 0:
        positions = [(float(gp.error_mic[0]), float(gp.error_mic[1]))]

    dwell = float(getattr(sched, "dwell_seconds", 20.0))
    if dwell <= 0:
        raise ValueError("geometry.error_mic_schedule.dwell_seconds must be > 0")

    return [(float(p[0]), float(p[1])) for p in positions], dwell
