from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from anc_sim.config_schema import ExperimentConfig


@dataclass(frozen=True)
class GeometryPoints:
    secondary_source: np.ndarray
    primary_source: np.ndarray
    monitor1: np.ndarray
    monitor2: np.ndarray
    error_mic: np.ndarray
    reference_mic: np.ndarray | None


def build_geometry_points(cfg: ExperimentConfig) -> GeometryPoints:
    geo = cfg.geometry

    sec = np.array(geo.secondary_source, dtype=float)
    pri = np.array(geo.primary_source, dtype=float)
    m1 = np.array(geo.monitor1, dtype=float)
    m2 = np.array(geo.monitor2, dtype=float)

    # 統一：制御・評価の点は error_mic のみ
    err = np.array(geo.error_mic, dtype=float)

    ref = None
    if getattr(geo, "reference_mic", None) is not None:
        ref = np.array(geo.reference_mic, dtype=float)

    return GeometryPoints(
        secondary_source=sec,
        primary_source=pri,
        monitor1=m1,
        monitor2=m2,
        error_mic=err,
        reference_mic=ref,
    )
