from __future__ import annotations

from typing import Any, Dict
import numpy as np

from anc_sim.config_schema import ExperimentConfig
from anc_sim.identification.secondary_id import identify_secondary_path

from anc_sim.rmt.calibration import build_rmt_calibration_signals
from anc_sim.rmt.observation import fit_observation_filters_ridge
from anc_sim.adaptive.fxlms_rmt import fxlms_rmt_two_monitor_one_error

from anc_sim.analysis.plots import evaluate_and_plot
from anc_sim.analysis.rmt_plots import plot_rmt_observation_filters
from anc_sim.analysis.rmt_diagnostics import plot_rmt_de_reconstruction

from anc_sim.pipeline.common import call_with_optional_kwargs
from anc_sim.pipeline.geometry_points import GeometryPoints
from anc_sim.pipeline.paths import build_primary_paths_rmt, build_secondary_paths_rmt, PrimaryPathsRMT, SecondaryPathsRMT


def run_rmt_pipeline(
    *,
    x: np.ndarray,
    x_ref: np.ndarray,
    fs: int,
    cfg: ExperimentConfig,
    gp: GeometryPoints,
) -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Returns:
      evaluation, arrays_core, arrays_diag
    """
    P: PrimaryPathsRMT = build_primary_paths_rmt(fs, cfg, gp)
    G: SecondaryPathsRMT = build_secondary_paths_rmt(fs, cfg, gp)

    # identify secondary
    if cfg.secondary_id.enable:
        Ghat_e = identify_secondary_path(
            true_s=G.G_e, fs=fs,
            Lhat=cfg.secondary_id.Lhat,
            id_seconds=cfg.secondary_id.id_seconds,
            mu_id=cfg.secondary_id.mu_id,
            snr_db=cfg.secondary_id.snr_db,
            band=cfg.secondary_id.band,
            mild_nonlinear=cfg.secondary_id.mild_nonlinear,
            seed=cfg.io.seed + 101,
        )
        Ghat_m1 = identify_secondary_path(
            true_s=G.G_m1, fs=fs,
            Lhat=cfg.secondary_id.Lhat,
            id_seconds=cfg.secondary_id.id_seconds,
            mu_id=cfg.secondary_id.mu_id,
            snr_db=cfg.secondary_id.snr_db,
            band=cfg.secondary_id.band,
            mild_nonlinear=cfg.secondary_id.mild_nonlinear,
            seed=cfg.io.seed + 102,
        )
        Ghat_m2 = identify_secondary_path(
            true_s=G.G_m2, fs=fs,
            Lhat=cfg.secondary_id.Lhat,
            id_seconds=cfg.secondary_id.id_seconds,
            mu_id=cfg.secondary_id.mu_id,
            snr_db=cfg.secondary_id.snr_db,
            band=cfg.secondary_id.band,
            mild_nonlinear=cfg.secondary_id.mild_nonlinear,
            seed=cfg.io.seed + 103,
        )
    else:
        Ghat_e, Ghat_m1, Ghat_m2 = G.G_e.copy(), G.G_m1.copy(), G.G_m2.copy()

    # calibration for observation filters
    cal = call_with_optional_kwargs(
        build_rmt_calibration_signals,
        required_kwargs=dict(
            x_ref=x_ref,
            fs=fs,
            P_e=P.P_e,
            P_m1=P.P_m1,
            P_m2=P.P_m2,
            G_e=G.G_e,
            G_m1=G.G_m1,
            G_m2=G.G_m2,
            Ghat_e=Ghat_e,
            Ghat_m1=Ghat_m1,
            Ghat_m2=Ghat_m2,
            calib_seconds=cfg.rmt.calib.seconds,
            u_band=cfg.rmt.calib.u_band,
            u_level=cfg.rmt.calib.u_level,
            seed=cfg.io.seed + 2000,
        ),
        optional_kwargs=dict(x_drive=x),
    )

    model_delay_samp = int(round(cfg.rmt.model_delay_ms * 1e-3 * fs))
    o1, o2 = fit_observation_filters_ridge(
        dm1=cal["d_m1_hat_dist"],
        dm2=cal["d_m2_hat_dist"],
        de=cal["d_e_hat_dist"],
        J=cfg.rmt.J,
        beta=cfg.rmt.beta,
        model_delay_samples=model_delay_samp,
    )

    # optional plots (create figures; show is handled by runner)
    if cfg.analysis.make_plots and getattr(cfg.analysis, "rmt_calib_plots", False):
        plot_rmt_observation_filters(o1, o2, fs, title=f"RMT O(f) [{cfg.run.name}]")
        plot_rmt_de_reconstruction(
            de_teacher=cal["d_e_hat_dist"],
            dm1=cal["d_m1_hat_dist"],
            dm2=cal["d_m2_hat_dist"],
            o1=o1, o2=o2,
            fs=fs,
            title=f"RMT calibration d_e recon (error_mic) [{cfg.run.name}]",
            show_seconds=1.0,
        )

    # control
    fx = call_with_optional_kwargs(
        fxlms_rmt_two_monitor_one_error,
        required_kwargs=dict(
            x_ref=x_ref,
            P_e=P.P_e,
            P_m1=P.P_m1,
            P_m2=P.P_m2,
            G_e=G.G_e,
            G_m1=G.G_m1,
            G_m2=G.G_m2,
            Ghat_e=Ghat_e,
            Ghat_m1=Ghat_m1,
            Ghat_m2=Ghat_m2,
            o1=o1,
            o2=o2,
            Lw=cfg.fxlms.Lw,
            mu0=cfg.fxlms.mu0,
            eps=cfg.fxlms.eps,
            leak=cfg.fxlms.leak,
            clip_y=cfg.fxlms.clip_y,
            delta_max=cfg.fxlms.delta_max,
            model_delay_samples=model_delay_samp,
        ),
        optional_kwargs=dict(x_drive=x),
    )

    # evaluate at error_mic only
    d_err = fx["d_e"]
    e_true_err = fx["e_true"]
    e_hat_err = fx["e_hat"]

    evaluation: Dict[str, Any] = {}
    if cfg.analysis.make_plots:
        evaluation = evaluate_and_plot(d_err, e_true_err, fs, title_prefix=f"RMT-ANC ERROR_MIC [{cfg.run.name}]")

    arrays_core: Dict[str, Any] = {
        "x": x,
        "x_ref": x_ref,
        "y": fx["y"],
        "w": fx["w"],
        "d_error_mic": d_err,
        "e_true_error_mic": e_true_err,
        "e_hat_error_mic": e_hat_err,
        "P_error_mic": P.P_e,
        "G_error_mic": G.G_e,
        "Ghat_error_mic": Ghat_e,
    }

    arrays_diag: Dict[str, Any] = {
        "P_m1": P.P_m1,
        "P_m2": P.P_m2,
        "G_m1": G.G_m1,
        "G_m2": G.G_m2,
        "Ghat_m1": Ghat_m1,
        "Ghat_m2": Ghat_m2,
        "o1": o1,
        "o2": o2,
        "model_delay_samp": np.array([model_delay_samp], dtype=np.int64),
        # calib
        "cal_u": cal["u_cal"],
        "cal_p_e": cal["p_e"],
        "cal_p_m1": cal["p_m1"],
        "cal_p_m2": cal["p_m2"],
        "cal_d_e_hat_dist": cal["d_e_hat_dist"],
        "cal_d_m1_hat_dist": cal["d_m1_hat_dist"],
        "cal_d_m2_hat_dist": cal["d_m2_hat_dist"],
        "cal_N": np.array([cal["N"]], dtype=np.int64),
    }

    return evaluation, arrays_core, arrays_diag
