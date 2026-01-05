from __future__ import annotations
import numpy as np
from anc_sim.paths.air_path import make_air_path_ir
from anc_sim.config_schema import PrimaryPathConfig

def make_primary_ir(fs: int, cfg: PrimaryPathConfig) -> np.ndarray:
    refl = cfg.reflections if cfg.reflections is not None else []
    return make_air_path_ir(
        distance_m=cfg.distance_m,
        fs=fs,
        tail_ms=cfg.tail_ms,
        add_lp=True,
        reflections=refl,
    )
