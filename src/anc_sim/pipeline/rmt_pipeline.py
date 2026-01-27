from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import numpy as np

from anc_sim.config_schema import ExperimentConfig
from anc_sim.identification.secondary_id import identify_secondary_path

from anc_sim.rmt.calibration import build_rmt_calibration_signals
from anc_sim.rmt.observation import fit_observation_filters_ridge

from anc_sim.analysis.plots import evaluate_and_plot
from anc_sim.analysis.rmt_plots import plot_rmt_observation_filters
from anc_sim.analysis.rmt_diagnostics import plot_rmt_de_reconstruction

from anc_sim.pipeline.common import call_with_optional_kwargs
from anc_sim.pipeline.geometry_points import GeometryPoints
from anc_sim.pipeline.paths import build_primary_paths_rmt, build_secondary_paths_rmt, PrimaryPathsRMT, SecondaryPathsRMT


@dataclass(frozen=True)
class ErrorMicModel:
    # error_mic point dependent
    err_xy: Tuple[float, float]
    P_e: np.ndarray
    G_e: np.ndarray
    Ghat_e: np.ndarray
    o1: np.ndarray
    o2: np.ndarray


def _gp_with_error_mic(gp: GeometryPoints, err_xy: Tuple[float, float]) -> GeometryPoints:
    # GeometryPoints は frozen なので作り直し
    return GeometryPoints(
        secondary_source=gp.secondary_source,
        primary_source=gp.primary_source,
        monitor1=gp.monitor1,
        monitor2=gp.monitor2,
        error_mic=np.array(err_xy, dtype=float),
        reference_mic=gp.reference_mic,
    )


def _as_positions(cfg: ExperimentConfig, gp: GeometryPoints) -> Tuple[List[Tuple[float, float]], float]:
    sched = getattr(cfg.geometry, "error_mic_schedule", None)
    if sched is None or not getattr(sched, "enable", False):
        return [(float(gp.error_mic[0]), float(gp.error_mic[1]))], float("inf")

    positions = list(getattr(sched, "positions", []) or [])
    if len(positions) == 0:
        # enableなのに空なら fallback
        positions = [(float(gp.error_mic[0]), float(gp.error_mic[1]))]

    dwell = float(getattr(sched, "dwell_seconds", 20.0))
    if dwell <= 0:
        raise ValueError("geometry.error_mic_schedule.dwell_seconds must be > 0")

    return [(float(p[0]), float(p[1])) for p in positions], dwell


def _precompute_models(
    *,
    x: np.ndarray,
    x_ref: np.ndarray,
    fs: int,
    cfg: ExperimentConfig,
    gp: GeometryPoints,
) -> Tuple[List[ErrorMicModel], Dict[str, Any]]:
    """
    各 error_mic 位置について：
      - P_e, G_e, Ghat_e
      - calibration → o1,o2
    を事前計算する
    """
    # monitor paths are fixed
    P_fixed: PrimaryPathsRMT = build_primary_paths_rmt(fs, cfg, gp)
    G_fixed: SecondaryPathsRMT = build_secondary_paths_rmt(fs, cfg, gp)

    # monitors
    P_m1, P_m2 = P_fixed.P_m1, P_fixed.P_m2
    G_m1, G_m2 = G_fixed.G_m1, G_fixed.G_m2

    # identify monitor secondary estimates once (fixed)
    if cfg.secondary_id.enable:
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
        Ghat_m1, Ghat_m2 = G_m1.copy(), G_m2.copy()

    positions, dwell = _as_positions(cfg, gp)

    models: List[ErrorMicModel] = []
    diag: Dict[str, Any] = {
        "error_mic_positions": np.array(positions, dtype=float),
        "error_mic_dwell_seconds": np.array([dwell], dtype=float),
    }

    for i, err_xy in enumerate(positions):
        gp_i = _gp_with_error_mic(gp, err_xy)

        P_i = build_primary_paths_rmt(fs, cfg, gp_i)
        G_i = build_secondary_paths_rmt(fs, cfg, gp_i)

        # identify error_mic secondary estimate for this position
        if cfg.secondary_id.enable:
            Ghat_e = identify_secondary_path(
                true_s=G_i.G_e, fs=fs,
                Lhat=cfg.secondary_id.Lhat,
                id_seconds=cfg.secondary_id.id_seconds,
                mu_id=cfg.secondary_id.mu_id,
                snr_db=cfg.secondary_id.snr_db,
                band=cfg.secondary_id.band,
                mild_nonlinear=cfg.secondary_id.mild_nonlinear,
                seed=cfg.io.seed + 1000 + i,  # position-dependent seed
            )
        else:
            Ghat_e = G_i.G_e.copy()

        # calibration (build o1,o2 for this position)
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

        model_delay_samp = int(round(cfg.rmt.model_delay_ms * 1e-3 * fs))
        o1, o2 = fit_observation_filters_ridge(
            dm1=cal["d_m1_hat_dist"],
            dm2=cal["d_m2_hat_dist"],
            de=cal["d_e_hat_dist"],
            J=cfg.rmt.J,
            beta=cfg.rmt.beta,
            model_delay_samples=model_delay_samp,
        )

        # optional diagnostic plots per position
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

        # store (diag can be big; keep only when rmt_calib_plots)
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

    # also return fixed monitor estimates for control loop
    diag["Ghat_m1"] = Ghat_m1
    diag["Ghat_m2"] = Ghat_m2
    diag["P_m1"] = P_fixed.P_m1
    diag["P_m2"] = P_fixed.P_m2
    diag["G_m1"] = G_fixed.G_m1
    diag["G_m2"] = G_fixed.G_m2
    diag["model_delay_samp"] = np.array([int(round(cfg.rmt.model_delay_ms * 1e-3 * fs))], dtype=np.int64)

    return models, diag


def _rmt_fxlms_with_switching(
    *,
    x: np.ndarray,
    x_ref: np.ndarray,
    fs: int,
    cfg: ExperimentConfig,
    gp: GeometryPoints,
    models: List[ErrorMicModel],
    dwell_seconds: float,
    Ghat_m1: np.ndarray,
    Ghat_m2: np.ndarray,
    P_m1: np.ndarray,
    P_m2: np.ndarray,
    G_m1: np.ndarray,
    G_m2: np.ndarray,
) -> Dict[str, Any]:
    """
    1サンプルループで、error_mic位置に応じて
      P_e / G_e / Ghat_e / o1 / o2 を切り替えながら適応を継続する
    """
    N = len(x)
    Lw = int(cfg.fxlms.Lw)
    J = int(cfg.rmt.J)

    mu0 = float(cfg.fxlms.mu0)
    eps = float(cfg.fxlms.eps)
    leak = float(cfg.fxlms.leak)
    clip_y = float(cfg.fxlms.clip_y)
    delta_max = float(cfg.fxlms.delta_max)

    # determine max FIR lengths for buffers
    maxP = max(len(m.P_e) for m in models)
    maxG = max(max(len(m.G_e), len(m.Ghat_e)) for m in models)
    maxG = max(maxG, len(G_m1), len(G_m2), len(Ghat_m1), len(Ghat_m2))
    maxP = max(maxP, len(P_m1), len(P_m2))

    # buffers: newest at index 0
    xbuf_drive = np.zeros(maxP, dtype=np.float64)
    xbuf_ref = np.zeros(Lw, dtype=np.float64)
    ybuf = np.zeros(maxG, dtype=np.float64)

    # filtered-x buffer for NLMS update
    xbuf_f = np.zeros(Lw, dtype=np.float64)

    # disturbance estimate buffers for remote estimation
    dm1_hat_buf = np.zeros(J, dtype=np.float64)
    dm2_hat_buf = np.zeros(J, dtype=np.float64)

    # adaptive filter
    w = np.zeros(Lw, dtype=np.float64)

    # outputs
    y = np.zeros(N, dtype=np.float64)
    d_e = np.zeros(N, dtype=np.float64)
    e_true = np.zeros(N, dtype=np.float64)
    e_hat = np.zeros(N, dtype=np.float64)

    # optional: store which position index was active
    pos_index = np.zeros(N, dtype=np.int64)

    dwell_samp = int(round(dwell_seconds * fs)) if np.isfinite(dwell_seconds) else N + 1
    K = len(models)

    for n in range(N):
        # choose model (teleport)
        k = min(n // dwell_samp, K - 1) if dwell_samp > 0 else 0
        m = models[k]
        pos_index[n] = k

        # update drive/ref buffers
        xbuf_drive[1:] = xbuf_drive[:-1]
        xbuf_drive[0] = x[n]

        xbuf_ref[1:] = xbuf_ref[:-1]
        xbuf_ref[0] = x_ref[n]

        # control output y[n] = w^T x_ref_vec
        y_n = float(np.dot(w, xbuf_ref))
        if clip_y > 0:
            y_n = float(np.clip(y_n, -clip_y, clip_y))

        # update y buffer for secondary propagation
        ybuf[1:] = ybuf[:-1]
        ybuf[0] = y_n
        y[n] = y_n

        # primary disturbance at error mic (switching P_e)
        Pe = m.P_e
        d_n = float(np.dot(Pe, xbuf_drive[:len(Pe)]))
        d_e[n] = d_n

        # true secondary contribution at error mic (switching G_e)
        Ge = m.G_e
        y_to_e_true = float(np.dot(Ge, ybuf[:len(Ge)]))
        e_true_n = d_n + y_to_e_true
        e_true[n] = e_true_n

        # monitors (fixed paths)
        d_m1 = float(np.dot(P_m1, xbuf_drive[:len(P_m1)]))
        d_m2 = float(np.dot(P_m2, xbuf_drive[:len(P_m2)]))
        p_m1 = d_m1 + float(np.dot(G_m1, ybuf[:len(G_m1)]))
        p_m2 = d_m2 + float(np.dot(G_m2, ybuf[:len(G_m2)]))

        # disturbance estimates at monitors using Ghat_m*
        dm1_hat = p_m1 - float(np.dot(Ghat_m1, ybuf[:len(Ghat_m1)]))
        dm2_hat = p_m2 - float(np.dot(Ghat_m2, ybuf[:len(Ghat_m2)]))

        dm1_hat_buf[1:] = dm1_hat_buf[:-1]
        dm2_hat_buf[1:] = dm2_hat_buf[:-1]
        dm1_hat_buf[0] = dm1_hat
        dm2_hat_buf[0] = dm2_hat

        # estimated error at error mic using observation filters (switching o1,o2)
        # 1) remote disturbance estimate (what O predicts)
        o1, o2 = m.o1, m.o2
        dhat_e_n = float(np.dot(o1, dm1_hat_buf) + np.dot(o2, dm2_hat_buf))

        # 2) estimated control contribution at error mic using Ghat_e
        Ghat_e = m.Ghat_e
        yhat_e_n = float(np.dot(Ghat_e, ybuf[:len(Ghat_e)]))

        # 3) estimated total error/pressure at error mic
        e_hat_n = dhat_e_n + yhat_e_n
        e_hat[n] = e_hat_n

        # filtered reference x_f = Ghat_e * x_ref (switching Ghat_e)
        Ghat_e = m.Ghat_e
        # compute instantaneous filtered sample (FIR on xbuf_ref with same newest-at-0)
        xf_n = float(np.dot(Ghat_e, xbuf_ref[:min(len(Ghat_e), len(xbuf_ref))]))
        xbuf_f[1:] = xbuf_f[:-1]
        xbuf_f[0] = xf_n

        # NLMS update with limiter
        denom = float(eps + np.dot(xbuf_f, xbuf_f))
        delta = float(mu0 * e_hat_n / denom)
        if delta_max > 0:
            delta = float(np.clip(delta, -delta_max, delta_max))

        w = (1.0 - leak) * w - delta * xbuf_f

    return {
        "y": y,
        "d_e": d_e,
        "e_true": e_true,
        "e_hat": e_hat,
        "pos_index": pos_index,
        "pos_list": np.array([m.err_xy for m in models], dtype=float),
        "dwell_seconds": float(dwell_seconds),
        "w_final": w,
    }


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
    # 1) precompute (P_e/G_e/Ghat_e/o1/o2) for each position
    models, pre_diag = _precompute_models(x=x, x_ref=x_ref, fs=fs, cfg=cfg, gp=gp)

    positions, dwell = _as_positions(cfg, gp)

    # 2) switching control loop (keeps adaptation running)
    fx = _rmt_fxlms_with_switching(
        x=x, x_ref=x_ref, fs=fs, cfg=cfg, gp=gp,
        models=models, dwell_seconds=dwell,
        Ghat_m1=pre_diag["Ghat_m1"], Ghat_m2=pre_diag["Ghat_m2"],
        P_m1=pre_diag["P_m1"], P_m2=pre_diag["P_m2"],
        G_m1=pre_diag["G_m1"], G_m2=pre_diag["G_m2"],
    )

    # 3) evaluation at error_mic only
    evaluation: Dict[str, Any] = {}
    if cfg.analysis.make_plots:
        evaluation = evaluate_and_plot(
            fx["d_e"], fx["e_true"], fs,
            title_prefix=f"RMT-ANC ERROR_MIC (switching) [{cfg.run.name}]"
        )

    # 4) arrays (core/diag split)
    arrays_core: Dict[str, Any] = {
        "x": x,
        "x_ref": x_ref,
        "y": fx["y"],
        "d_error_mic": fx["d_e"],
        "e_true_error_mic": fx["e_true"],
        "e_hat_error_mic": fx["e_hat"],
        "pos_index": fx["pos_index"],
        "pos_list": fx["pos_list"],
        "dwell_seconds": np.array([fx["dwell_seconds"]], dtype=float),
        "w_final": fx["w_final"],
    }

    arrays_diag: Dict[str, Any] = dict(pre_diag)

    return evaluation, arrays_core, arrays_diag
