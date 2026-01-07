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


def _secondary_ir_at_distance(dist_m: float, fs: int, cfg: ExperimentConfig) -> np.ndarray:
    """
    「secondary.py の make_secondary_ir」を距離ベースにした簡易版。
    実機らしさ（impl_delay / 小さなring）だけ保持し、距離で遅延が変わるようにする。
    """
    # base acoustic IR from distance
    s = make_air_path_ir(dist_m, fs, tail_ms=25, add_lp=True, reflections=None)

    # add implementation delay
    impl = int(round(cfg.paths.secondary.impl_delay_ms * 1e-3 * fs))
    if impl > 0:
        s = np.concatenate([np.zeros(impl), s])[: cfg.paths.secondary.L]

    # truncate/pad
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

    # ---- RMT branch ----
    if cfg.rmt.enable:
        geo = cfg.geometry
        sec = geo.secondary_source
        m1 = geo.monitor1
        m2 = geo.monitor2
        err = geo.error
        pri = geo.primary_source

        # primary: primary_source -> each mic
        P_e = make_air_path_ir(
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

        # true secondary: secondary_source -> each mic
        G_e = _secondary_ir_at_distance(distance(sec, err), fs, cfg)
        G_m1 = _secondary_ir_at_distance(distance(sec, m1), fs, cfg)
        G_m2 = _secondary_ir_at_distance(distance(sec, m2), fs, cfg)

        # ---- estimate secondary paths (3本) ----
        if cfg.secondary_id.enable:
            Ghat_e = identify_secondary_path(
                true_s=G_e, fs=fs,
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
            Ghat_e = G_e.copy()
            Ghat_m1 = G_m1.copy()
            Ghat_m2 = G_m2.copy()

        # ---- calibration (paper-like): build d_hat = p - Ghat*u ----
        cal = build_rmt_calibration_signals(
            x_ref=x, fs=fs,
            P_e=P_e, P_m1=P_m1, P_m2=P_m2,
            G_e=G_e, G_m1=G_m1, G_m2=G_m2,
            Ghat_e=Ghat_e, Ghat_m1=Ghat_m1, Ghat_m2=Ghat_m2,
            calib_seconds=cfg.rmt.calib.seconds,
            u_band=cfg.rmt.calib.u_band,
            u_level=cfg.rmt.calib.u_level,
            seed=cfg.io.seed + 2000,
        )

        # ---- observation filters (RMT): ridge regression ----
        model_delay_samp = int(round(cfg.rmt.model_delay_ms * 1e-3 * fs))
        o1, o2 = fit_observation_filters_ridge(
            dm1=cal["d_m1_hat_dist"],
            dm2=cal["d_m2_hat_dist"],
            de=cal["d_e_hat_dist"],
            J=cfg.rmt.J,
            beta=cfg.rmt.beta,
            model_delay_samples=model_delay_samp,
        )

        # ---- plotting (create figures only; show at end) ----
        if cfg.analysis.make_plots:
            plot_rmt_observation_filters(o1, o2, fs, title=f"RMT O(f) [{cfg.run.name}]")
            plot_rmt_de_reconstruction(
                de_teacher=cal["d_e_hat_dist"],
                dm1=cal["d_m1_hat_dist"],
                dm2=cal["d_m2_hat_dist"],
                o1=o1, o2=o2,
                fs=fs,
                title=f"RMT calibration d_e recon [{cfg.run.name}]",
                show_seconds=1.0,
            )

        # ---- CONTROL (RMT-FXLMS) ----
        fx = fxlms_rmt_two_monitor_one_error(
            x_ref=x,
            P_e=P_e, P_m1=P_m1, P_m2=P_m2,
            G_e=G_e, G_m1=G_m1, G_m2=G_m2,
            Ghat_e=Ghat_e, Ghat_m1=Ghat_m1, Ghat_m2=Ghat_m2,
            o1=o1, o2=o2,
            Lw=cfg.fxlms.Lw, mu0=cfg.fxlms.mu0, eps=cfg.fxlms.eps, leak=cfg.fxlms.leak,
            clip_y=cfg.fxlms.clip_y, delta_max=cfg.fxlms.delta_max,
            model_delay_samples=model_delay_samp,
        )

        # evaluate with TRUE remote mic pressure (e_true)
        d_before = fx["d_e"]      # disturbance at remote point
        e_after = fx["e_true"]    # true pressure at remote point with control
        e_hat = fx["e_hat"]       # estimated error used for adaptation

        ev = {}
        if cfg.analysis.make_plots:
            ev = evaluate_and_plot(d_before, e_after, fs, title_prefix=f"RMT-ANC [{cfg.run.name}]")

        # ---- save arrays / wav / figures ----
        arrays = {
            "x": x,
            "d_e": fx["d_e"], "e_true": fx["e_true"], "e_hat": fx["e_hat"],
            "d_m1": fx["d_m1"], "d_m2": fx["d_m2"],
            "p_m1": fx["p_m1"], "p_m2": fx["p_m2"],
            "dm1_hat": fx["dm1_hat"], "dm2_hat": fx["dm2_hat"],
            "d_e_hat": fx["d_e_hat"],
            "P_e": P_e, "P_m1": P_m1, "P_m2": P_m2,
            "G_e": G_e, "G_m1": G_m1, "G_m2": G_m2,
            "Ghat_e": Ghat_e, "Ghat_m1": Ghat_m1, "Ghat_m2": Ghat_m2,
            "o1": o1, "o2": o2,
            "y": fx["y"], "w": fx["w"],
            # calibration diagnostics
            "cal_u": cal["u_cal"],
            "cal_p_e": cal["p_e"],
            "cal_p_m1": cal["p_m1"],
            "cal_p_m2": cal["p_m2"],
            "cal_d_e_hat_dist": cal["d_e_hat_dist"],
            "cal_d_m1_hat_dist": cal["d_m1_hat_dist"],
            "cal_d_m2_hat_dist": cal["d_m2_hat_dist"],
            "cal_N": np.array([cal["N"]], dtype=np.int64),
            "rmt_model_delay_samp": np.array([model_delay_samp], dtype=np.int64),
            "model_delay_samples": fx["model_delay_samples"],
            "d_e_hat_aligned": fx["d_e_hat_aligned"],
        }
        save_arrays_npz(run_dir, arrays)

        if cfg.io.save_error_wav:
            save_wav(run_dir, "error_at_mic_true.wav", e_after, fs)
            save_wav(run_dir, "error_at_mic_hat.wav", e_hat, fs)

        if cfg.analysis.make_plots:
            save_all_figures(run_dir, prefix="rmt")

        # show at end (CLI)
        if cfg.analysis.make_plots:
            import matplotlib.pyplot as plt
            plt.show()

        out = {"run_dir": str(run_dir), "fs": fs, "evaluation": ev, "config": config_to_dict(cfg)}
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
        x_ref=x,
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

    ev = {}
    if cfg.analysis.make_plots:
        ev = evaluate_and_plot(d, e, fs, title_prefix=f"ANC (FXLMS) [{cfg.run.name}]")

    arrays = {"x": x, "d": d, "e": e, "y": y, "P": P, "S": S, "S_hat": S_hat, "w": w}
    save_arrays_npz(run_dir, arrays)

    if cfg.io.save_error_wav:
        save_wav(run_dir, "error_at_mic.wav", e, fs)

    if cfg.analysis.make_plots:
        save_all_figures(run_dir, prefix="anc")
        import matplotlib.pyplot as plt
        plt.show()

    out = {"run_dir": str(run_dir), "fs": fs, "evaluation": ev, "config": config_to_dict(cfg)}
    print(f"Saved results to: {run_dir}")
    return out
