from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

from anc_sim.config_schema import ExperimentConfig
from anc_sim.results import (
    make_run_dir, save_config_files, save_arrays_npz, save_wav, save_all_figures
)
from anc_sim.config_loader import config_to_dict

from anc_sim.pipeline.geometry_points import build_geometry_points
from anc_sim.pipeline.input_signal import build_input_signal
from anc_sim.pipeline.reference import build_reference_signal
from anc_sim.pipeline.rmt import run_rmt_pipeline
from anc_sim.pipeline.rmt.schedule import get_error_mic_schedule
from anc_sim.pipeline.baseline_pipeline import run_baseline_pipeline


def run_from_config(cfg: ExperimentConfig, config_path: Path) -> Dict[str, Any]:
    # geometry points (numpy arrays)
    gp = build_geometry_points(cfg)
    sched = get_error_mic_schedule(cfg, gp)

    # results dir
    run_dir = make_run_dir(
        cfg.run.results_root,
        cfg.run.name,
        cfg.io.seed,
        error_mic_positions=sched.positions,
    )
    save_config_files(run_dir, cfg, config_yaml_path=config_path)

    # input + reference
    x, fs = build_input_signal(cfg, config_path)
    x_ref, ref_meta = build_reference_signal(x_source=x, fs=fs, cfg=cfg, gp=gp)

    # run pipeline
    summary_path = run_dir / "summary.txt"
    if cfg.rmt.enable:
        evaluation, arrays_core, arrays_diag = run_rmt_pipeline(
            x=x,
            x_ref=x_ref,
            fs=fs,
            cfg=cfg,
            gp=gp,
            summary_path=summary_path,
        )
        prefix = "rmt"
    else:
        evaluation, arrays_core, arrays_diag = run_baseline_pipeline(
            x=x,
            x_ref=x_ref,
            fs=fs,
            cfg=cfg,
            gp=gp,
            summary_path=summary_path,
        )
        prefix = "baseline"

    # attach reference metadata (P_ref etc.)
    for k, v in ref_meta.items():
        arrays_core[k] = v

    # decide what to save
    arrays_to_save: Dict[str, Any] = dict(arrays_core)
    if getattr(cfg.analysis, "rmt_calib_plots", False):
        # 「診断が欲しいときだけ」保存物を増やす
        arrays_to_save.update(arrays_diag)

    save_arrays_npz(run_dir, arrays_to_save)

    # wav outputs (core only)
    if cfg.io.save_error_wav:
        save_wav(run_dir, "input_x.wav", arrays_core["x"], fs)
        save_wav(run_dir, "input_x_ref.wav", arrays_core["x_ref"], fs)
        save_wav(run_dir, "error_mic_true.wav", arrays_core["e_true_error_mic"], fs)
        if "e_hat_error_mic" in arrays_core:
            save_wav(run_dir, "error_mic_hat.wav", arrays_core["e_hat_error_mic"], fs)

    # plots: always save figures if make_plots
    if cfg.analysis.make_plots:
        save_all_figures(run_dir, prefix=prefix)
        import matplotlib.pyplot as plt
        plt.show()

    out = {
        "run_dir": str(run_dir),
        "fs": fs,
        "evaluation": evaluation,
        "config": config_to_dict(cfg),
    }
    print(f"Saved results to: {run_dir}")
    return out
