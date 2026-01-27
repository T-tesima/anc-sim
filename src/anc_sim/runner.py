# src/anc_sim/runner.py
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

# baseline
from anc_sim.paths.primary import make_primary_ir
from anc_sim.paths.secondary import make_secondary_ir
from anc_sim.identification.secondary_id import identify_secondary_path
from anc_sim.adaptive.fxlms import fxlms_nlms_vector
from anc_sim.analysis.plots import evaluate_and_plot

# shared geometry/path tools
from anc_sim.paths.geometry import distance
from anc_sim.paths.air_path import make_air_path_ir

# RMT
from anc_sim.rmt.observation import fit_observation_filters_ridge
from anc_sim.adaptive.fxlms_rmt import fxlms_rmt_two_monitor_one_error
from anc_sim.rmt.calibration import build_rmt_calibration_signals
from anc_sim.analysis.rmt_plots import plot_rmt_observation_filters
from anc_sim.analysis.rmt_diagnostics import plot_rmt_de_reconstruction

# non-ideal reference
from anc_sim.dsp.reference import make_reference_signal

# band-limited noise
from anc_sim.dsp.noise import generate_band_limited_pink, generate_band_limited_white


def _secondary_ir_at_distance(dist_m: float, fs: int, cfg: ExperimentConfig) -> np.ndarray:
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


def _convolve_N(x: np.ndarray, h: np.ndarray, N: int) -> np.ndarray:
    return np.convolve(x, h, mode="full")[:N]


def _build_input_signal(cfg: ExperimentConfig, config_path: Path) -> tuple[np.ndarray, int]:
    src = str(getattr(cfg.io, "source", "wav")).lower()

    # pink
    if src == "pink":
        fs = int(cfg.io.fs_target)
        seconds = float(cfg.io.seconds) if cfg.io.seconds is not None else 60.0
        band = getattr(cfg.io, "pink_band", (30.0, 1500.0))
        level = float(getattr(cfg.io, "pink_level", 0.8))
        x = generate_band_limited_pink(fs=fs, seconds=seconds, band=band, seed=int(cfg.io.seed), level=level)
        x = dc_cut(x, fs)
        x = peak_normalize(x)
        return x, fs

    # white
    if src == "white":
        fs = int(cfg.io.fs_target)
        seconds = float(cfg.io.seconds) if cfg.io.seconds is not None else 60.0
        band = getattr(cfg.io, "white_band", (30.0, 3000.0))
        level = float(getattr(cfg.io, "white_level", 0.8))

        x = generate_band_limited_white(
            fs=fs, seconds=seconds, band=band,
            seed=int(cfg.io.seed), level=level,
        )
        x = dc_cut(x, fs)
        x = peak_normalize(x)
        return x, fs

    # wav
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
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    非理想参照 x_ref を生成。
    enable=false なら x_source をそのまま返す。
    """
    meta: dict[str, np.ndarray] = {}
    ref_cfg = getattr(cfg.io, "reference", None)
    if ref_cfg is None or not getattr(ref_cfg, "enable", False):
        return x_source, meta

    geo = cfg.geometry
    if geo.reference_mic is None:
        raise ValueError("io.reference.enable=true but geometry.reference_mic is not set")

    pri = np.array(geo.primary_source, dtype=float)
    ref = np.array(geo.reference_mic, dtype=float)

    P_ref = make_air_path_ir(
        distance(pri, ref),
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


def _call_with_optional_kwargs(fn, required_kwargs: dict, optional_kwargs: dict):
    """Call fn with required_kwargs plus any optional_kwargs that are accepted.

    This keeps runner compatible with older/newer versions of internal APIs.
    """
    try:
        import inspect
        sig = inspect.signature(fn)
        accepted = set(sig.parameters.keys())
        call_kwargs = dict(required_kwargs)
        for k, v in optional_kwargs.items():
            if k in accepted:
                call_kwargs[k] = v
        return fn(**call_kwargs)
    except Exception:
        # Fallback: try with all kwargs, then without optional
        try:
            call_kwargs = dict(required_kwargs)
            call_kwargs.update(optional_kwargs)
            return fn(**call_kwargs)
        except TypeError:
            return fn(**required_kwargs)


def run_from_config(cfg: ExperimentConfig, config_path: Path) -> Dict[str, Any]:
    run_dir = make_run_dir(cfg.run.results_root, cfg.run.name, cfg.io.seed)
    save_config_files(run_dir, cfg, config_yaml_path=config_path)

    # input + reference
    x, fs = _build_input_signal(cfg, config_path)
    N = len(x)
    x_ref, ref_meta = _build_reference_signal(x_source=x, fs=fs, cfg=cfg)

    geo = cfg.geometry
    sec = np.array(geo.secondary_source, dtype=float)
    pri = np.array(geo.primary_source, dtype=float)
    m1 = np.array(geo.monitor1, dtype=float)
    m2 = np.array(geo.monitor2, dtype=float)

    # ★誤差点（= 制御したい点）
    err_mic = np.array(geo.error_mic, dtype=float)

    # =========================================================
    # RMT branch
    # =========================================================
    if cfg.rmt.enable:
        # primary paths (error_mic + monitors)
        P_e = make_air_path_ir(
            distance(pri, err_mic),
            fs,
            tail_ms=cfg.paths.primary.tail_ms,
            add_lp=True,
            reflections=cfg.paths.primary.reflections,
        )
        P_m1 = make_air_path_ir(
            distance(pri, m1),
            fs,
            tail_ms=cfg.paths.primary.tail_ms,
            add_lp=True,
            reflections=cfg.paths.primary.reflections,
        )
        P_m2 = make_air_path_ir(
            distance(pri, m2),
            fs,
            tail_ms=cfg.paths.primary.tail_ms,
            add_lp=True,
            reflections=cfg.paths.primary.reflections,
        )

        # secondary paths (error_mic + monitors)
        G_e = _secondary_ir_at_distance(distance(sec, err_mic), fs, cfg)
        G_m1 = _secondary_ir_at_distance(distance(sec, m1), fs, cfg)
        G_m2 = _secondary_ir_at_distance(distance(sec, m2), fs, cfg)

        # identify secondary (teacher: err_mic)
        if cfg.secondary_id.enable:
            Ghat_e = identify_secondary_path(true_s=G_e, fs=fs, Lhat=cfg.secondary_id.Lhat,
                                             id_seconds=cfg.secondary_id.id_seconds, mu_id=cfg.secondary_id.mu_id,
                                             snr_db=cfg.secondary_id.snr_db, band=cfg.secondary_id.band,
                                             mild_nonlinear=cfg.secondary_id.mild_nonlinear, seed=cfg.io.seed + 101)
            Ghat_m1 = identify_secondary_path(true_s=G_m1, fs=fs, Lhat=cfg.secondary_id.Lhat,
                                              id_seconds=cfg.secondary_id.id_seconds, mu_id=cfg.secondary_id.mu_id,
                                              snr_db=cfg.secondary_id.snr_db, band=cfg.secondary_id.band,
                                              mild_nonlinear=cfg.secondary_id.mild_nonlinear, seed=cfg.io.seed + 102)
            Ghat_m2 = identify_secondary_path(true_s=G_m2, fs=fs, Lhat=cfg.secondary_id.Lhat,
                                              id_seconds=cfg.secondary_id.id_seconds, mu_id=cfg.secondary_id.mu_id,
                                              snr_db=cfg.secondary_id.snr_db, band=cfg.secondary_id.band,
                                              mild_nonlinear=cfg.secondary_id.mild_nonlinear, seed=cfg.io.seed + 103)
        else:
            Ghat_e, Ghat_m1, Ghat_m2 = G_e.copy(), G_m1.copy(), G_m2.copy()

        # calibration for observation filters (teacher: error mic point)
        cal = _call_with_optional_kwargs(
            build_rmt_calibration_signals,
            required_kwargs=dict(
                x_ref=x_ref,
                fs=fs,
                P_e=P_e,
                P_m1=P_m1,
                P_m2=P_m2,
                G_e=G_e,
                G_m1=G_m1,
                G_m2=G_m2,
                Ghat_e=Ghat_e,
                Ghat_m1=Ghat_m1,
                Ghat_m2=Ghat_m2,
                calib_seconds=cfg.rmt.calib.seconds,
                u_band=cfg.rmt.calib.u_band,
                u_level=cfg.rmt.calib.u_level,
                seed=cfg.io.seed + 2000,
            ),
            optional_kwargs=dict(
                x_drive=x,
            ),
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

        if cfg.analysis.make_plots and cfg.analysis.rmt_calib_plots:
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

        # CONTROL: update at error_mic (RMT estimated error)
        fx = _call_with_optional_kwargs(
            fxlms_rmt_two_monitor_one_error,
            required_kwargs=dict(
                x_ref=x_ref,
                P_e=P_e,
                P_m1=P_m1,
                P_m2=P_m2,
                G_e=G_e,
                G_m1=G_m1,
                G_m2=G_m2,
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
            optional_kwargs=dict(
                x_drive=x,
            ),
        )

        # evaluate at error_mic only
        y = fx["y"]
        d_err = fx["d_e"]
        e_true_err = fx["e_true"]
        e_hat_err = fx["e_hat"]

        ev = {}
        if cfg.analysis.make_plots:
            ev = evaluate_and_plot(d_err, e_true_err, fs, title_prefix=f"RMT-ANC ERROR_MIC [{cfg.run.name}]")

        arrays: Dict[str, Any] = {
            "x": x,
            "x_ref": x_ref,
            "y": y,
            "w": fx["w"],

            "d_error_mic": d_err,
            "e_true_error_mic": e_true_err,
            "e_hat_error_mic": e_hat_err,

            "P_error_mic": P_e,
            "P_m1": P_m1,
            "P_m2": P_m2,

            "G_error_mic": G_e,
            "G_m1": G_m1,
            "G_m2": G_m2,

            "Ghat_error_mic": Ghat_e,
            "Ghat_m1": Ghat_m1,
            "Ghat_m2": Ghat_m2,

            "o1": o1,
            "o2": o2,
            "model_delay_samp": np.array([model_delay_samp], dtype=np.int64),
        }

        for k, v in ref_meta.items():
            arrays[k] = v

        save_arrays_npz(run_dir, arrays)

        if cfg.io.save_error_wav:
            save_wav(run_dir, "input_x.wav", x, fs)
            save_wav(run_dir, "input_x_ref.wav", x_ref, fs)
            save_wav(run_dir, "error_mic_true.wav", e_true_err, fs)
            save_wav(run_dir, "error_mic_hat.wav", e_hat_err, fs)

        if cfg.analysis.make_plots:
            save_all_figures(run_dir, prefix="rmt")
            import matplotlib.pyplot as plt
            plt.show()

        out = {"run_dir": str(run_dir), "fs": fs, "evaluation": ev, "config": config_to_dict(cfg)}
        print(f"Saved results to: {run_dir}")
        return out

    # =========================================================
    # Baseline (non-RMT) branch
    #   update at error_mic, evaluate at target_point
    # =========================================================
    # baseline paths (simple single-point P/S still available)
    # ただし「更新点/評価点の分離」をしたいので、距離ベースで構築します。
    P_err = make_air_path_ir(
        distance(pri, err_mic),
        fs,
        tail_ms=cfg.paths.primary.tail_ms,
        add_lp=True,
        reflections=cfg.paths.primary.reflections,
    )
    S_err = _secondary_ir_at_distance(distance(sec, err_mic), fs, cfg)

    # estimate secondary for update point
    if cfg.secondary_id.enable:
        S_hat_err = identify_secondary_path(
            true_s=S_err, fs=fs,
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

    # run FXLMS updating at error_mic
    fx = _call_with_optional_kwargs(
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
        optional_kwargs=dict(
            x_drive=x,
        ),
    )

    y = fx["y"]
    d_err = fx["d"]
    e_true_err = fx["e"]
    w = fx["w"]

    ev = {}
    if cfg.analysis.make_plots:
        ev = evaluate_and_plot(d_err, e_true_err, fs, title_prefix=f"BASELINE ERROR_MIC [{cfg.run.name}]")

    arrays: Dict[str, Any] = {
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
    for k, v in ref_meta.items():
        arrays[k] = v

    save_arrays_npz(run_dir, arrays)

    if cfg.io.save_error_wav:
        save_wav(run_dir, "input_x.wav", x, fs)
        save_wav(run_dir, "input_x_ref.wav", x_ref, fs)
        save_wav(run_dir, "error_mic_true.wav", e_true_err, fs)

    if cfg.analysis.make_plots:
        save_all_figures(run_dir, prefix="baseline")
        import matplotlib.pyplot as plt
        plt.show()

    out = {"run_dir": str(run_dir), "fs": fs, "evaluation": ev, "config": config_to_dict(cfg)}
    print(f"Saved results to: {run_dir}")
    return out
