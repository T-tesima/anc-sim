# src/anc_sim/pipeline/rmt/pipeline.py
from __future__ import annotations

from typing import Any, Dict, Tuple
from pathlib import Path
import numpy as np

from anc_sim.config_schema import ExperimentConfig
from anc_sim.analysis.plots import evaluate_and_plot
from anc_sim.pipeline.geometry_points import GeometryPoints

from anc_sim.pipeline.rmt.schedule import get_error_mic_schedule
from anc_sim.pipeline.rmt.precompute import precompute_error_mic_models
from anc_sim.pipeline.rmt.control_loop import rmt_fxlms_switching_loop


def run_rmt_pipeline(
    *,
    x: np.ndarray,
    x_ref: np.ndarray,
    fs: int,
    cfg: ExperimentConfig,
    gp: GeometryPoints,
    summary_path: Path | None = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Returns:
      evaluation, arrays_core, arrays_diag
    """
    # schedule
    sched = get_error_mic_schedule(cfg, gp)

    # precompute models and fixed pack
    pre = precompute_error_mic_models(x=x, x_ref=x_ref, fs=fs, cfg=cfg, gp=gp)

    # control loop (fixed / converged_plus)
    fx = rmt_fxlms_switching_loop(
        x=x, x_ref=x_ref, fs=fs, cfg=cfg,
        models=pre.models,
        fixed=pre.fixed,
        dwell_seconds=sched.dwell_seconds,
        schedule_mode=sched.mode,
        conv_params=sched.conv_params,
    )

    # evaluation
    evaluation: Dict[str, Any] = {}
    if cfg.analysis.make_plots:
        evaluation = evaluate_and_plot(
            fx["d_e"], fx["e_true"], fs,
            title_prefix=f"RMT-ANC ERROR_MIC ({fx['schedule_mode']}) [{cfg.run.name}]",
            pos_index=fx["pos_index"],
            pos_list=fx["pos_list"],
            delta_db=cfg.geometry.error_mic_schedule.delta_db,
            hold_seconds=cfg.geometry.error_mic_schedule.hold_seconds,
            tail_seconds=cfg.geometry.error_mic_schedule.tail_seconds,
            summary_path=summary_path,
        )

    arrays_core: Dict[str, Any] = {
        "x": x,
        "x_ref": x_ref,
        "y": fx["y"],
        "d_error_mic": fx["d_e"],
        "e_true_error_mic": fx["e_true"],
        "e_hat_error_mic": fx["e_hat"],
        "pos_index": fx["pos_index"],
        "pos_list": fx["pos_list"],
        "w_final": fx["w_final"],

        # schedule logs
        "schedule_mode": np.array([fx["schedule_mode"]], dtype="U16"),
        "switch_samples": fx["switch_samples"],
        "converge_samples": fx["converge_samples"],
        "dwell_seconds": np.array([fx["dwell_seconds"]], dtype=float),
    }

    arrays_diag: Dict[str, Any] = dict(pre.diag)
    arrays_diag.update({
        "model_delay_samp": np.array([pre.fixed.model_delay_samp], dtype=np.int64),
        "error_mic_schedule_mode": np.array([sched.mode], dtype="U16"),
        "error_mic_positions": np.array(sched.positions, dtype=float),
        "error_mic_schedule_post_settle_seconds": np.array([sched.conv_params.get("post_settle_seconds", 10.0)], dtype=float),
    })

    return evaluation, arrays_core, arrays_diag
