from __future__ import annotations

import numpy as np

from anc_sim.config_schema import ExperimentConfig
from anc_sim.paths.geometry import distance
from anc_sim.paths.air_path import make_air_path_ir
from anc_sim.dsp.reference import make_reference_signal
from anc_sim.pipeline.geometry_points import GeometryPoints


def build_reference_signal(
    x_source: np.ndarray,
    fs: int,
    cfg: ExperimentConfig,
    gp: GeometryPoints,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    非理想参照 x_ref を生成。
    enable=false なら x_source をそのまま返す。
    """
    meta: dict[str, np.ndarray] = {}

    ref_cfg = getattr(cfg.io, "reference", None)
    if ref_cfg is None or not getattr(ref_cfg, "enable", False):
        return x_source, meta

    if gp.reference_mic is None:
        raise ValueError("io.reference.enable=true but geometry.reference_mic is not set")

    P_ref = make_air_path_ir(
        distance(gp.primary_source, gp.reference_mic),
        fs,
        tail_ms=cfg.paths.primary.tail_ms,
        add_lp=True,
        reflections=cfg.paths.primary.reflections,
    )
    meta["P_ref"] = P_ref

    band = getattr(ref_cfg, "band", (30.0, 3000.0))
    x_ref = make_reference_signal(
        x_source=x_source,
        fs=fs,
        P_ref=P_ref,
        snr_db=float(getattr(ref_cfg, "snr_db", 25.0)),
        extra_delay_ms=float(getattr(ref_cfg, "extra_delay_ms", 0.0)),
        band=band,
        seed=int(cfg.io.seed) + 777,
    )
    return x_ref, meta
