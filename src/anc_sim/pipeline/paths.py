from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from anc_sim.config_schema import ExperimentConfig
from anc_sim.paths.geometry import distance
from anc_sim.paths.air_path import make_air_path_ir
from anc_sim.pipeline.geometry_points import GeometryPoints


@dataclass(frozen=True)
class PrimaryPathsRMT:
    P_e: np.ndarray
    P_m1: np.ndarray
    P_m2: np.ndarray


@dataclass(frozen=True)
class SecondaryPathsRMT:
    G_e: np.ndarray
    G_m1: np.ndarray
    G_m2: np.ndarray


def secondary_ir_at_distance(dist_m: float, fs: int, cfg: ExperimentConfig) -> np.ndarray:
    """距離ベース二次経路 + impl_delay + ring + early reflections"""
    sec_reflections = cfg.paths.secondary.reflections or []
    s = make_air_path_ir(dist_m, fs, tail_ms=25, add_lp=True, reflections=sec_reflections)

    impl = int(round(cfg.paths.secondary.impl_delay_ms * 1e-3 * fs))
    if impl > 0:
        s = np.concatenate([np.zeros(impl), s])[: cfg.paths.secondary.L]

    if len(s) < cfg.paths.secondary.L:
        s = np.pad(s, (0, cfg.paths.secondary.L - len(s)))
    else:
        s = s[: cfg.paths.secondary.L]

    k0 = min(len(s) - 1, impl + cfg.paths.secondary.ring.offset_samples)
    if k0 + cfg.paths.secondary.ring.length < len(s):
        s[k0 : k0 + cfg.paths.secondary.ring.length] += (
            np.hanning(cfg.paths.secondary.ring.length) * cfg.paths.secondary.ring.gain
        )

    return 0.8 * s


def build_primary_paths_rmt(fs: int, cfg: ExperimentConfig, gp: GeometryPoints) -> PrimaryPathsRMT:
    P_e = make_air_path_ir(
        distance(gp.primary_source, gp.error_mic),
        fs,
        tail_ms=cfg.paths.primary.tail_ms,
        add_lp=True,
        reflections=cfg.paths.primary.reflections,
    )
    P_m1 = make_air_path_ir(
        distance(gp.primary_source, gp.monitor1),
        fs,
        tail_ms=cfg.paths.primary.tail_ms,
        add_lp=True,
        reflections=cfg.paths.primary.reflections,
    )
    P_m2 = make_air_path_ir(
        distance(gp.primary_source, gp.monitor2),
        fs,
        tail_ms=cfg.paths.primary.tail_ms,
        add_lp=True,
        reflections=cfg.paths.primary.reflections,
    )
    return PrimaryPathsRMT(P_e=P_e, P_m1=P_m1, P_m2=P_m2)


def build_secondary_paths_rmt(fs: int, cfg: ExperimentConfig, gp: GeometryPoints) -> SecondaryPathsRMT:
    G_e = secondary_ir_at_distance(distance(gp.secondary_source, gp.error_mic), fs, cfg)
    G_m1 = secondary_ir_at_distance(distance(gp.secondary_source, gp.monitor1), fs, cfg)
    G_m2 = secondary_ir_at_distance(distance(gp.secondary_source, gp.monitor2), fs, cfg)
    return SecondaryPathsRMT(G_e=G_e, G_m1=G_m1, G_m2=G_m2)


def build_baseline_paths_at_error_mic(fs: int, cfg: ExperimentConfig, gp: GeometryPoints) -> tuple[np.ndarray, np.ndarray]:
    """
    baselineでも幾何を反映したいので、error_mic に対する P/S を距離ベースで構築。
    Returns: (P_err, S_err)
    """
    P_err = make_air_path_ir(
        distance(gp.primary_source, gp.error_mic),
        fs,
        tail_ms=cfg.paths.primary.tail_ms,
        add_lp=True,
        reflections=cfg.paths.primary.reflections,
    )
    S_err = secondary_ir_at_distance(distance(gp.secondary_source, gp.error_mic), fs, cfg)
    return P_err, S_err
