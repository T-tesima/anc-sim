from __future__ import annotations

from typing import Any, Dict
from pathlib import Path
import numpy as np

from anc_sim.config_schema import ExperimentConfig
from anc_sim.identification.secondary_id import identify_secondary_path
from anc_sim.adaptive.fxlms import fxlms_nlms_vector
from anc_sim.analysis.plots import evaluate_and_plot

from anc_sim.pipeline.common import call_with_optional_kwargs
from anc_sim.pipeline.geometry_points import GeometryPoints
from anc_sim.pipeline.paths import build_baseline_paths_at_error_mic


def run_baseline_pipeline(
    *,
    x: np.ndarray,
    x_ref: np.ndarray,
    fs: int,
    cfg: ExperimentConfig,
    gp: GeometryPoints,
    summary_path: Path | None = None,
) -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Returns:
      evaluation, arrays_core, arrays_diag
    """
    P_err, S_err = build_baseline_paths_at_error_mic(fs, cfg, gp)

    if cfg.secondary_id.enable:
        S_hat_err = identify_secondary_path(
            true_s=S_err,
            fs=fs,
            Lhat=cfg.secondary_id.Lhat,
            id_seconds=cfg.secondary_id.id_seconds,
            mu_id=cfg.secondary_id.mu_id,
            snr_db=cfg.secondary_id.snr_db,
            band=cfg.secondary_id.band,
            mild_nonlinear=cfg.secondary_id.mild_nonlinear,
            seed=cfg.io.seed + 1001,
        )
    else:
        S_hat_err = S_err.copy()

    fx = call_with_optional_kwargs(
        fxlms_nlms_vector,
        required_kwargs=dict(
            x_ref=x_ref,
            P=P_err,
            S_true=S_err,
            S_hat=S_hat_err,
            Lw=cfg.fxlms.Lw,
            mu0=cfg.fxlms.mu0,
            eps=cfg.fxlms.eps,
            leak=cfg.fxlms.leak,
            clip_y=cfg.fxlms.clip_y,
            delta_max=cfg.fxlms.delta_max,
        ),
        optional_kwargs=dict(x_drive=x),
    )

    y = fx["y"]
    d_err = fx["d"]
    e_true_err = fx["e"]
    w = fx["w"]

    evaluation: Dict[str, Any] = {}
    if cfg.analysis.make_plots:
        evaluation = evaluate_and_plot(
            d_err,
            e_true_err,
            fs,
            title_prefix=f"BASELINE ERROR_MIC [{cfg.run.name}]",
            summary_path=summary_path,
        )

    arrays_core: Dict[str, Any] = {
        "x": x,
        "x_ref": x_ref,
        "y": y,
        "w": w,
        "d_error_mic": d_err,
        "e_true_error_mic": e_true_err,
        "P_error_mic": P_err,
        "S_error_mic": S_err,
        "S_hat_error_mic": S_hat_err,
    }

    arrays_diag: Dict[str, Any] = {
        # baseline側は診断保存を最小限に（必要なら増やせます）
    }

    return evaluation, arrays_core, arrays_diag
