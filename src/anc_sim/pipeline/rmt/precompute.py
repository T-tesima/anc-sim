from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from anc_sim.config_schema import ExperimentConfig
from anc_sim.identification.secondary_id import identify_secondary_path

from anc_sim.rmt.calibration import build_rmt_calibration_signals
from anc_sim.rmt.observation import fit_observation_filters_ridge

from anc_sim.analysis.rmt_plots import plot_rmt_observation_filters
from anc_sim.analysis.rmt_diagnostics import plot_rmt_de_reconstruction

from anc_sim.pipeline.common import call_with_optional_kwargs
from anc_sim.pipeline.geometry_points import GeometryPoints
from anc_sim.pipeline.paths import (
    build_primary_paths_rmt,
    build_secondary_paths_rmt,
    PrimaryPathsRMT,
    SecondaryPathsRMT,
)

from anc_sim.pipeline.rmt.types import ErrorMicModel, FixedMonitorPack, PrecomputeResult
from anc_sim.pipeline.rmt.schedule import gp_with_error_mic, get_error_mic_schedule


def _identify_secondary_once(true_s: np.ndarray, fs: int, cfg: ExperimentConfig, seed: int) -> np.ndarray:
    if cfg.secondary_id.enable:
        return identify_secondary_path(
            true_s=true_s,
            fs=fs,
            Lhat=cfg.secondary_id.Lhat,
            id_seconds=cfg.secondary_id.id_seconds,
            mu_id=cfg.secondary_id.mu_id,
            snr_db=cfg.secondary_id.snr_db,
            band=cfg.secondary_id.band,
            mild_nonlinear=cfg.secondary_id.mild_nonlinear,
            seed=seed,
        )
    return true_s.copy()


def precompute_error_mic_models(
    *,
    x: np.ndarray,
    x_ref: np.ndarray,
    fs: int,
    cfg: ExperimentConfig,
    gp: GeometryPoints,
) -> PrecomputeResult:
    """
    各 error_mic 位置について:
      - P_e, G_e, Ghat_e
      - calibration → o1,o2
    を事前計算する
    """
    # fixed monitor paths
    P_fixed: PrimaryPathsRMT = build_primary_paths_rmt(fs, cfg, gp)
    G_fixed: SecondaryPathsRMT = build_secondary_paths_rmt(fs, cfg, gp)

    P_m1, P_m2 = P_fixed.P_m1, P_fixed.P_m2
    G_m1, G_m2 = G_fixed.G_m1, G_fixed.G_m2

    # fixed monitor secondary estimates
    Ghat_m1 = _identify_secondary_once(G_m1, fs, cfg, seed=cfg.io.seed + 102)
    Ghat_m2 = _identify_secondary_once(G_m2, fs, cfg, seed=cfg.io.seed + 103)

    sched = get_error_mic_schedule(cfg, gp)
    positions = sched.positions
    dwell = sched.dwell_seconds

    models: List[ErrorMicModel] = []
    diag: Dict[str, Any] = {
        "error_mic_positions": np.array(positions, dtype=float),
        "error_mic_dwell_seconds": np.array([dwell], dtype=float),
    }

    model_delay_samp = int(round(cfg.rmt.model_delay_ms * 1e-3 * fs))

    for i, err_xy in enumerate(positions):
        gp_i = gp_with_error_mic(gp, err_xy)

        P_i = build_primary_paths_rmt(fs, cfg, gp_i)
        G_i = build_secondary_paths_rmt(fs, cfg, gp_i)

        # position-dependent secondary estimate at error mic
        Ghat_e = _identify_secondary_once(G_i.G_e, fs, cfg, seed=cfg.io.seed + 1000 + i)

        # calibration (o1,o2)
        cal = call_with_optional_kwargs(
            build_rmt_calibration_signals,
            required_kwargs=dict(
                x_ref=x_ref,
                fs=fs,
                P_e=P_i.P_e,
                P_m1=P_m1,
                P_m2=P_m2,
                G_e=G_i.G_e,
                G_m1=G_m1,
                G_m2=G_m2,
                Ghat_e=Ghat_e,
                Ghat_m1=Ghat_m1,
                Ghat_m2=Ghat_m2,
                calib_seconds=cfg.rmt.calib.seconds,
                u_band=cfg.rmt.calib.u_band,
                u_level=cfg.rmt.calib.u_level,
                seed=cfg.io.seed + 2000 + 10 * i,
            ),
            optional_kwargs=dict(x_drive=x),
        )

        o1, o2 = fit_observation_filters_ridge(
            dm1=cal["d_m1_hat_dist"],
            dm2=cal["d_m2_hat_dist"],
            de=cal["d_e_hat_dist"],
            J=cfg.rmt.J,
            beta=cfg.rmt.beta,
            model_delay_samples=model_delay_samp,
        )

        # optional plots
        if cfg.analysis.make_plots and getattr(cfg.analysis, "rmt_calib_plots", False):
            plot_rmt_observation_filters(o1, o2, fs, title=f"RMT O(f) pos{i} {err_xy} [{cfg.run.name}]")
            plot_rmt_de_reconstruction(
                de_teacher=cal["d_e_hat_dist"],
                dm1=cal["d_m1_hat_dist"],
                dm2=cal["d_m2_hat_dist"],
                o1=o1, o2=o2,
                fs=fs,
                title=f"RMT calib recon pos{i} {err_xy} [{cfg.run.name}]",
                show_seconds=1.0,
            )

        # keep heavy diag only when requested
        if getattr(cfg.analysis, "rmt_calib_plots", False):
            diag[f"pos{i}_cal_d_e_hat_dist"] = cal["d_e_hat_dist"]
            diag[f"pos{i}_o1"] = o1
            diag[f"pos{i}_o2"] = o2

        models.append(ErrorMicModel(
            err_xy=err_xy,
            P_e=P_i.P_e,
            G_e=G_i.G_e,
            Ghat_e=Ghat_e,
            o1=o1,
            o2=o2,
        ))

    fixed = FixedMonitorPack(
        P_m1=P_m1, P_m2=P_m2,
        G_m1=G_m1, G_m2=G_m2,
        Ghat_m1=Ghat_m1, Ghat_m2=Ghat_m2,
        model_delay_samp=model_delay_samp,
    )

    # also store fixed pack to diag if you like（軽いものだけ）
    diag["model_delay_samp"] = np.array([model_delay_samp], dtype=np.int64)

    return PrecomputeResult(models=models, fixed=fixed, diag=diag)
