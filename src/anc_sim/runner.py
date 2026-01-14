from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np

from anc_sim.config_schema import ExperimentConfig
from anc_sim.results import (
    make_run_dir, save_config_files, save_arrays_npz, save_wav, save_all_figures
)
from anc_sim.config_loader import config_to_dict

from anc_sim.utils.audio_io import load_wav
from anc_sim.dsp.preprocess import resample_to, dc_cut, peak_normalize

# baseline（非RMT）用
from anc_sim.paths.primary import make_primary_ir
from anc_sim.paths.secondary import make_secondary_ir
from anc_sim.identification.secondary_id import identify_secondary_path
from anc_sim.adaptive.fxlms import fxlms_nlms_vector
from anc_sim.analysis.plots import evaluate_and_plot

# RMT用
from anc_sim.paths.geometry import distance
from anc_sim.paths.air_path import make_air_path_ir
from anc_sim.rmt.observation import fit_observation_filters_ridge
from anc_sim.adaptive.fxlms_rmt import fxlms_rmt_two_monitor_one_error
from anc_sim.rmt.calibration import build_rmt_calibration_signals
from anc_sim.analysis.rmt_plots import plot_rmt_observation_filters
from anc_sim.analysis.rmt_diagnostics import plot_rmt_de_reconstruction
from anc_sim.dsp.reference import make_reference_signal

# 追加：バンド制限ピンク
from anc_sim.dsp.noise import generate_band_limited_pink


def _secondary_ir_at_distance(dist_m: float, fs: int, cfg: ExperimentConfig) -> np.ndarray:
    """
    距離ベース二次経路 + impl_delay + ring
    ★ cfg.paths.secondary.reflections を使って early reflections を追加
    """
    # ★ここがポイント：ローカルで定義する
    sec_reflections = cfg.paths.secondary.reflections or []

    # base acoustic IR from distance (+ early reflections)
    s = make_air_path_ir(
        dist_m,
        fs,
        tail_ms=25,
        add_lp=True,
        reflections=sec_reflections,   # ★ここ
    )

    # add implementation delay
    impl = int(round(cfg.paths.secondary.impl_delay_ms * 1e-3 * fs))
    if impl > 0:
        s = np.concatenate([np.zeros(impl), s])[: cfg.paths.secondary.L]

    # truncate/pad to L
    if len(s) < cfg.paths.secondary.L:
        s = np.pad(s, (0, cfg.paths.secondary.L - len(s)))
    else:
        s = s[: cfg.paths.secondary.L]

    # tiny ring
    k0 = min(len(s) - 1, impl + cfg.paths.secondary.ring.offset_samples)
    if k0 + cfg.paths.secondary.ring.length < len(s):
        s[k0 : k0 + cfg.paths.secondary.ring.length] += (
            np.hanning(cfg.paths.secondary.ring.length) * cfg.paths.secondary.ring.gain
        )

    return 0.8 * s


def _convolve_N(x: np.ndarray, h: np.ndarray, N: int) -> np.ndarray:
    """length-N convolution (full then crop)"""
    return np.convolve(x, h, mode="full")[:N]


def _build_input_signal(cfg: ExperimentConfig, config_path: Path) -> tuple[np.ndarray, int]:
    """
    cfg.io.source に応じて入力信号を作る。
      - "wav": inputs/ から wav を読む
      - "pink": バンド制限ピンクを生成
    """
    src = getattr(cfg.io, "source", "wav")
    src = str(src).lower()

    if src == "pink":
        fs = int(cfg.io.fs_target)
        seconds = float(cfg.io.seconds) if cfg.io.seconds is not None else 60.0
        band = getattr(cfg.io, "pink_band", (30.0, 1500.0))
        level = float(getattr(cfg.io, "pink_level", 0.8))

        x = generate_band_limited_pink(
            fs=fs,
            seconds=seconds,
            band=band,
            seed=int(cfg.io.seed),
            level=level,
        )
        # 生成後も同じ前処理（安全側）
        x = dc_cut(x, fs)
        x = peak_normalize(x)
        return x, fs

    # --- wav ---
    inputs_dir = (config_path.parent / "inputs").resolve()
    wav_path = (inputs_dir / cfg.io.input_wav).resolve()
    x, fs = load_wav(str(wav_path))

    if cfg.io.seconds is not None:
        x = x[: int(cfg.io.seconds * fs)]

    x, fs = resample_to(x, fs, cfg.io.fs_target)
    x = dc_cut(x, fs)
    x = peak_normalize(x)
    return x, fs


def _build_reference_signal(
    x_source: np.ndarray,
    fs: int,
    cfg: ExperimentConfig,
    pri_pos: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Build non-ideal reference signal x_ref.

    Returns:
      x_ref: reference signal (length N)
      meta: dict of extra arrays to optionally save (e.g., P_ref)

    If cfg.io.reference.enable is False (or missing), returns x_source as-is.
    """
    meta: dict[str, np.ndarray] = {}

    ref_cfg = getattr(cfg.io, "reference", None)
    if ref_cfg is None or not getattr(ref_cfg, "enable", False):
        return x_source, meta

    geo = cfg.geometry
    ref_pos = getattr(geo, "reference_mic", None)
    if ref_pos is None:
        raise ValueError("io.reference.enable=true but geometry.reference_mic is not set")

    # Primary path: primary_source -> reference_mic
    P_ref = make_air_path_ir(
        distance(pri_pos, ref_pos),
        fs,
        tail_ms=cfg.paths.primary.tail_ms,
        add_lp=True,
        reflections=cfg.paths.primary.reflections,
    )
    meta["P_ref"] = P_ref

    # Optional band; allow disabling by setting band to None in schema/loader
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


def run_from_config(cfg: ExperimentConfig, config_path: Path) -> Dict[str, Any]:
    # ---- results dir ----
    run_dir = make_run_dir(cfg.run.results_root, cfg.run.name, cfg.io.seed)
    save_config_files(run_dir, cfg, config_yaml_path=config_path)

    # ---- input (wav/pink) ----
    x, fs = _build_input_signal(cfg, config_path)
    N = len(x)

    # ---- build (possibly non-ideal) reference signal ----
    # NOTE: for non-ideal reference we need primary_source position.
    pri_pos = cfg.geometry.primary_source
    x_ref, ref_meta = _build_reference_signal(x_source=x, fs=fs, cfg=cfg, pri_pos=pri_pos)

    # ---- RMT branch ----
    if cfg.rmt.enable:
        geo = cfg.geometry
        sec = geo.secondary_source
        m1 = geo.monitor1
        m2 = geo.monitor2

        # ★ 分離：remote_point（観測フィルタのターゲット）と error_mic（実マイク）
        rem = geo.remote_point      # 推定点（Oのターゲット）
        err = geo.error_mic         # 実誤差マイク
        pri = geo.primary_source

        # -------------------------
        # 1) Build primary paths
        # -------------------------
        P_rem = make_air_path_ir(
            distance(pri, rem), fs,
            tail_ms=cfg.paths.primary.tail_ms, add_lp=True,
            reflections=cfg.paths.primary.reflections
        )
        P_err = make_air_path_ir(
            distance(pri, err), fs,
            tail_ms=cfg.paths.primary.tail_ms, add_lp=True,
            reflections=cfg.paths.primary.reflections
        )
        P_m1 = make_air_path_ir(
            distance(pri, m1), fs,
            tail_ms=cfg.paths.primary.tail_ms, add_lp=True,
            reflections=cfg.paths.primary.reflections
        )
        P_m2 = make_air_path_ir(
            distance(pri, m2), fs,
            tail_ms=cfg.paths.primary.tail_ms, add_lp=True,
            reflections=cfg.paths.primary.reflections
        )

        # -------------------------
        # 2) Build true secondary paths
        # -------------------------
        G_rem = _secondary_ir_at_distance(distance(sec, rem), fs, cfg)
        G_err = _secondary_ir_at_distance(distance(sec, err), fs, cfg)
        G_m1 = _secondary_ir_at_distance(distance(sec, m1), fs, cfg)
        G_m2 = _secondary_ir_at_distance(distance(sec, m2), fs, cfg)

        # -------------------------
        # 3) Identify estimated secondary paths
        #   （観測フィルタ用は remote を使う）
        # -------------------------
        if cfg.secondary_id.enable:
            Ghat_rem = identify_secondary_path(
                true_s=G_rem, fs=fs,
                Lhat=cfg.secondary_id.Lhat,
                id_seconds=cfg.secondary_id.id_seconds,
                mu_id=cfg.secondary_id.mu_id,
                snr_db=cfg.secondary_id.snr_db,
                band=cfg.secondary_id.band,
                mild_nonlinear=cfg.secondary_id.mild_nonlinear,
                seed=cfg.io.seed + 101,
            )
            Ghat_m1 = identify_secondary_path(
                true_s=G_m1, fs=fs,
                Lhat=cfg.secondary_id.Lhat,
                id_seconds=cfg.secondary_id.id_seconds,
                mu_id=cfg.secondary_id.mu_id,
                snr_db=cfg.secondary_id.snr_db,
                band=cfg.secondary_id.band,
                mild_nonlinear=cfg.secondary_id.mild_nonlinear,
                seed=cfg.io.seed + 102,
            )
            Ghat_m2 = identify_secondary_path(
                true_s=G_m2, fs=fs,
                Lhat=cfg.secondary_id.Lhat,
                id_seconds=cfg.secondary_id.id_seconds,
                mu_id=cfg.secondary_id.mu_id,
                snr_db=cfg.secondary_id.snr_db,
                band=cfg.secondary_id.band,
                mild_nonlinear=cfg.secondary_id.mild_nonlinear,
                seed=cfg.io.seed + 103,
            )
        else:
            Ghat_rem = G_rem.copy()
            Ghat_m1 = G_m1.copy()
            Ghat_m2 = G_m2.copy()

        # -------------------------
        # 4) Calibration for observation filters (paper-like)
        #   d_hat = p - Ghat*u
        #   ★ teacher は remote_point 用
        # -------------------------
        cal = build_rmt_calibration_signals(
            x_drive=x,
            x_ref=x_ref, fs=fs,
            P_e=P_rem, P_m1=P_m1, P_m2=P_m2,
            G_e=G_rem, G_m1=G_m1, G_m2=G_m2,
            Ghat_e=Ghat_rem, Ghat_m1=Ghat_m1, Ghat_m2=Ghat_m2,
            calib_seconds=cfg.rmt.calib.seconds,
            u_band=cfg.rmt.calib.u_band,
            u_level=cfg.rmt.calib.u_level,
            seed=cfg.io.seed + 2000,
        )

        # -------------------------
        # 5) Fit observation filters O1,O2
        # -------------------------
        model_delay_samp = int(round(cfg.rmt.model_delay_ms * 1e-3 * fs))
        o1, o2 = fit_observation_filters_ridge(
            dm1=cal["d_m1_hat_dist"],
            dm2=cal["d_m2_hat_dist"],
            de=cal["d_e_hat_dist"],
            J=cfg.rmt.J,
            beta=cfg.rmt.beta,
            model_delay_samples=model_delay_samp,
        )

        # -------------------------
        # 6) Diagnostics plots (no show yet)
        # -------------------------
        if cfg.analysis.make_plots and getattr(cfg.analysis, "rmt_calib_plots", False):
            plot_rmt_observation_filters(o1, o2, fs, title=f"RMT O(f) [{cfg.run.name}]")
            plot_rmt_de_reconstruction(
                de_teacher=cal["d_e_hat_dist"],
                dm1=cal["d_m1_hat_dist"],
                dm2=cal["d_m2_hat_dist"],
                o1=o1, o2=o2,
                fs=fs,
                title=f"RMT calibration d_e recon (remote) [{cfg.run.name}]",
                show_seconds=1.0,
            )

        # -------------------------
        # 7) Control: RMT-FXLMS targeting remote_point
        # -------------------------
        fx = fxlms_rmt_two_monitor_one_error(
            x_drive=x,
            x_ref=x_ref,
            P_e=P_rem, P_m1=P_m1, P_m2=P_m2,
            G_e=G_rem, G_m1=G_m1, G_m2=G_m2,
            Ghat_e=Ghat_rem, Ghat_m1=Ghat_m1, Ghat_m2=Ghat_m2,
            o1=o1, o2=o2,
            Lw=cfg.fxlms.Lw, mu0=cfg.fxlms.mu0, eps=cfg.fxlms.eps, leak=cfg.fxlms.leak,
            clip_y=cfg.fxlms.clip_y, delta_max=cfg.fxlms.delta_max,
            model_delay_samples=model_delay_samp,
        )

        # -------------------------
        # 8) Evaluate BOTH points
        # -------------------------
        d_remote = fx["d_e"]
        e_true_remote = fx["e_true"]
        e_hat_remote = fx["e_hat"]

        y = fx["y"]
        d_err = _convolve_N(x, P_err, N)
        y_to_err = _convolve_N(y, G_err, N)
        e_true_err = d_err + y_to_err

        ev_err = {}
        if cfg.analysis.make_plots:
            ev_err = evaluate_and_plot(
                d_err,
                e_true_err,
                fs,
                title_prefix=f"RMT-ANC TRUE ERROR_MIC [{cfg.run.name}]"
            )


        # -------------------------
        # 9) Save arrays / wav / figures
        # -------------------------
        arrays = {
            "x": x,
            "x_ref": x_ref,

            "d_remote": d_remote,
            "e_true_remote": e_true_remote,
            "e_hat_remote": e_hat_remote,

            "d_error_mic": d_err,
            "e_true_error_mic": e_true_err,

            "d_m1": fx["d_m1"], "d_m2": fx["d_m2"],
            "p_m1": fx["p_m1"], "p_m2": fx["p_m2"],
            "dm1_hat": fx["dm1_hat"], "dm2_hat": fx["dm2_hat"],
            "d_remote_hat": fx["d_e_hat"],
            "d_remote_hat_aligned": fx["d_e_hat_aligned"],

            "P_remote": P_rem, "P_error_mic": P_err, "P_m1": P_m1, "P_m2": P_m2,
            "G_remote": G_rem, "G_error_mic": G_err, "G_m1": G_m1, "G_m2": G_m2,
            "Ghat_remote": Ghat_rem, "Ghat_m1": Ghat_m1, "Ghat_m2": Ghat_m2,

            "o1": o1, "o2": o2,
            "rmt_model_delay_samp": np.array([model_delay_samp], dtype=np.int64),

            "y": y, "w": fx["w"],
            "model_delay_samples": fx["model_delay_samples"],
        }

        # Save reference-path metadata if present
        for k, v in ref_meta.items():
            arrays[k] = v

        arrays.update({
            "cal_u": cal["u_cal"],
            "cal_p_remote": cal["p_e"],
            "cal_p_m1": cal["p_m1"],
            "cal_p_m2": cal["p_m2"],
            "cal_d_remote_hat_dist": cal["d_e_hat_dist"],
            "cal_d_m1_hat_dist": cal["d_m1_hat_dist"],
            "cal_d_m2_hat_dist": cal["d_m2_hat_dist"],
            "cal_N": np.array([cal["N"]], dtype=np.int64),
        })

        save_arrays_npz(run_dir, arrays)

        if cfg.io.save_error_wav:
            save_wav(run_dir, "input_x.wav", x, fs)
            save_wav(run_dir, "input_x_ref.wav", x_ref, fs)
            save_wav(run_dir, "remote_true.wav", e_true_remote, fs)
            save_wav(run_dir, "remote_hat.wav", e_hat_remote, fs)
            save_wav(run_dir, "error_mic_true.wav", e_true_err, fs)

        if cfg.analysis.make_plots:
            save_all_figures(run_dir, prefix="rmt")
            import matplotlib.pyplot as plt
            plt.show()

        out = {
            "run_dir": str(run_dir),
            "fs": fs,
            "evaluation": ev_err,
            "config": config_to_dict(cfg),
        }
        print(f"Saved results to: {run_dir}")
        return out

    # ---- Baseline (non-RMT) branch ----
    P = make_primary_ir(fs, cfg.paths.primary)
    S = make_secondary_ir(fs, cfg.paths.secondary)

    if cfg.secondary_id.enable:
        S_hat = identify_secondary_path(
            true_s=S, fs=fs,
            Lhat=cfg.secondary_id.Lhat,
            id_seconds=cfg.secondary_id.id_seconds,
            mu_id=cfg.secondary_id.mu_id,
            snr_db=cfg.secondary_id.snr_db,
            band=cfg.secondary_id.band,
            mild_nonlinear=cfg.secondary_id.mild_nonlinear,
            seed=cfg.io.seed + 1001,
        )
    else:
        S_hat = S.copy()

    fx = fxlms_nlms_vector(
        x_ref=x_ref,
        P=P,
        S_true=S,
        S_hat=S_hat,
        Lw=cfg.fxlms.Lw,
        mu0=cfg.fxlms.mu0,
        eps=cfg.fxlms.eps,
        leak=cfg.fxlms.leak,
        clip_y=cfg.fxlms.clip_y,
        delta_max=cfg.fxlms.delta_max,
    )
    y, e, d, w = fx["y"], fx["e"], fx["d"], fx["w"]

    arrays = {
        "x": x,
        "x_ref": x_ref,
        "d": d,
        "e": e,
        "y": y,
        "P": P,
        "S": S,
        "S_hat": S_hat,
        "w": w,
    }
    for k, v in ref_meta.items():
        arrays[k] = v

    save_arrays_npz(run_dir, arrays)

    if cfg.io.save_error_wav:
        save_wav(run_dir, "input_x.wav", x, fs)
        save_wav(run_dir, "input_x_ref.wav", x_ref, fs)
        save_wav(run_dir, "error_at_mic.wav", e, fs)

    if cfg.analysis.make_plots:
        save_all_figures(run_dir, prefix="anc")
        import matplotlib.pyplot as plt
        plt.show()

    out = {"run_dir": str(run_dir), "fs": fs, "evaluation": {}, "config": config_to_dict(cfg)}
    print(f"Saved results to: {run_dir}")
    return out
