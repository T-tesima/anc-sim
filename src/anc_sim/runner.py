from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

import numpy as np

from anc_sim.config_schema import ExperimentConfig
from anc_sim.results import (
    make_run_dir, save_config_files, save_arrays_npz, save_wav, save_all_figures
)
from anc_sim.config_loader import config_to_dict

from anc_sim.utils.audio_io import load_wav
from anc_sim.dsp.preprocess import resample_to, dc_cut, peak_normalize

from anc_sim.paths.primary import make_primary_ir
from anc_sim.paths.secondary import make_secondary_ir
from anc_sim.identification.secondary_id import identify_secondary_path
from anc_sim.adaptive.fxlms import fxlms_nlms_vector
from anc_sim.analysis.plots import evaluate_and_plot


def run_from_config(cfg: ExperimentConfig, config_path: Path) -> Dict[str, Any]:
    # ---- results dir ----
    run_dir = make_run_dir(cfg.run.results_root, cfg.run.name, cfg.io.seed)
    save_config_files(run_dir, cfg, config_yaml_path=config_path)

    # ---- load wav (resolve relative to config.yaml dir) ----
    inputs_dir = (config_path.parent / "inputs").resolve()
    wav_path = (inputs_dir / cfg.io.input_wav).resolve()
    x, fs = load_wav(str(wav_path))

    # ---- trim ----
    if cfg.io.seconds is not None:
        x = x[: int(cfg.io.seconds * fs)]

    # ---- resample + dc cut + normalize ----
    x, fs = resample_to(x, fs, cfg.io.fs_target)
    x = dc_cut(x, fs)
    x = peak_normalize(x)

    # ---- build paths ----
    P = make_primary_ir(fs, cfg.paths.primary)
    S = make_secondary_ir(fs, cfg.paths.secondary)

    # ---- estimate secondary path ----
    if not cfg.secondary_id.enable:
        # 理想状態：推定二次経路 = 真の二次経路
        S_hat = S.copy()
    else:
        # NLMS同定
        S_hat = identify_secondary_path(
            true_s=S,
            fs=fs,
            Lhat=cfg.secondary_id.Lhat,
            id_seconds=cfg.secondary_id.id_seconds,
            mu_id=cfg.secondary_id.mu_id,
            eps=cfg.secondary_id.eps,
            leak=cfg.secondary_id.leak,
            snr_db=cfg.secondary_id.snr_db,
            band=cfg.secondary_id.band,
            mild_nonlinear=cfg.secondary_id.mild_nonlinear,
            seed=cfg.io.seed + 123,  # 再現性のため固定
        )

    # ---- FX-LMS ----
    fx = fxlms_nlms_vector(
        x_ref=x, P=P, S_true=S, S_hat=S_hat,
        Lw=cfg.fxlms.Lw, mu0=cfg.fxlms.mu0, eps=cfg.fxlms.eps, leak=cfg.fxlms.leak,
        clip_y=cfg.fxlms.clip_y, delta_max=cfg.fxlms.delta_max
    )
    y, e, d, w = fx["y"], fx["e"], fx["d"], fx["w"]

 # =====================================================
    # ★ 1. 先に「必ず残したいもの」を保存
    # =====================================================
    arrays = {
        "x": x,
        "d": d,
        "e": e,
        "y": y,
        "P": P,
        "S": S,
        "S_hat": S_hat,
        "w": w,
    }
    save_arrays_npz(run_dir, arrays)

    if cfg.io.save_error_wav:
        save_wav(run_dir, "error_at_mic.wav", e, fs)

    # =====================================================
    # ★ 2. プロット作成（表示しない）
    # =====================================================
    ev = {}
    if cfg.analysis.make_plots:
        ev = evaluate_and_plot(
            d, e, fs,
            title_prefix=f"ANC (FXLMS) [{cfg.run.name}]"
        )

        # ★ show より前に PNG 保存（確実）
        save_all_figures(run_dir, prefix="anc")

    # =====================================================
    # ★ 3. 最後に表示（ここで止まっても OK）
    # =====================================================
    if cfg.analysis.make_plots:
        import matplotlib.pyplot as plt
        plt.show()

    out = {
        "run_dir": str(run_dir),
        "fs": fs,
        "evaluation": ev,
        "config": config_to_dict(cfg),
    }
    print(f"Saved results to: {run_dir}")
    return out
