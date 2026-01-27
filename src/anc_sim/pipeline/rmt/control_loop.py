# src/anc_sim/pipeline/rmt/control_loop.py
from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from anc_sim.config_schema import ExperimentConfig
from anc_sim.pipeline.rmt.types import ErrorMicModel, FixedMonitorPack
from anc_sim.pipeline.rmt.convergence import OnlineConvergenceA, ConvergenceParamsA


def rmt_fxlms_switching_loop(
    *,
    x: np.ndarray,
    x_ref: np.ndarray,
    fs: int,
    cfg: ExperimentConfig,
    models: List[ErrorMicModel],
    fixed: FixedMonitorPack,
    dwell_seconds: float,
    schedule_mode: str = "fixed",            # "fixed" | "converged_plus"
    conv_params: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    1サンプルループで、error_mic位置に応じて
      P_e / G_e / Ghat_e / o1 / o2 を切り替えながら適応を継続する

    schedule_mode:
      - fixed          : dwell_secondsで切替
      - converged_plus : 収束(A)検出 + post_settle_seconds待ちで切替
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
    maxG = max(maxG, len(fixed.G_m1), len(fixed.G_m2), len(fixed.Ghat_m1), len(fixed.Ghat_m2))
    maxP = max(maxP, len(fixed.P_m1), len(fixed.P_m2))

    # buffers: newest at index 0
    xbuf_drive = np.zeros(maxP, dtype=np.float64)
    xbuf_ref = np.zeros(Lw, dtype=np.float64)
    ybuf = np.zeros(maxG, dtype=np.float64)

    # filtered-x buffer for NLMS update
    xbuf_f = np.zeros(Lw, dtype=np.float64)

    # disturbance estimate buffers
    dm1_hat_buf = np.zeros(J, dtype=np.float64)
    dm2_hat_buf = np.zeros(J, dtype=np.float64)

    # adaptive filter
    w = np.zeros(Lw, dtype=np.float64)

    # outputs
    y = np.zeros(N, dtype=np.float64)
    d_e = np.zeros(N, dtype=np.float64)
    e_true = np.zeros(N, dtype=np.float64)
    e_hat = np.zeros(N, dtype=np.float64)
    pos_index = np.zeros(N, dtype=np.int64)

    # switching log
    switch_samples: List[int] = [0]  # start
    converge_samples = np.full((len(models),), -1, dtype=np.int64)
    converged_flag = [False] * len(models)

    K = len(models)

    # fixed schedule
    dwell_samp = int(round(dwell_seconds * fs)) if np.isfinite(dwell_seconds) else N + 1

    # convergence schedule
    if conv_params is None:
        conv_params = {}
    conv = OnlineConvergenceA(
        fs=fs,
        p=ConvergenceParamsA(
            rms_win_seconds=float(conv_params.get("rms_win_seconds", 0.20)),
            rms_hop_seconds=float(conv_params.get("rms_hop_seconds", 0.02)),
            tail_seconds=float(conv_params.get("tail_seconds", 5.0)),
            delta_db=float(conv_params.get("delta_db", 1.0)),
            hold_seconds=float(conv_params.get("hold_seconds", 1.0)),
            post_settle_seconds=float(conv_params.get("post_settle_seconds", 10.0)),
        )
    )

    # current position index
    k = 0
    if schedule_mode == "converged_plus":
        conv.reset()

    for n in range(N):
        # choose model index k
        if schedule_mode == "fixed":
            if dwell_samp > 0:
                k = min(n // dwell_samp, K - 1)
        else:
            # converged_plus: kは収束+10秒でのみ進む
            k = min(k, K - 1)

        m = models[k]
        pos_index[n] = k

        # update drive/ref buffers
        xbuf_drive[1:] = xbuf_drive[:-1]
        xbuf_drive[0] = x[n]

        xbuf_ref[1:] = xbuf_ref[:-1]
        xbuf_ref[0] = x_ref[n]

        # control output
        y_n = float(np.dot(w, xbuf_ref))
        if clip_y > 0:
            y_n = float(np.clip(y_n, -clip_y, clip_y))

        ybuf[1:] = ybuf[:-1]
        ybuf[0] = y_n
        y[n] = y_n

        # primary disturbance at error mic
        Pe = m.P_e
        d_n = float(np.dot(Pe, xbuf_drive[:len(Pe)]))
        d_e[n] = d_n

        # true secondary at error mic
        Ge = m.G_e
        e_true_n = d_n + float(np.dot(Ge, ybuf[:len(Ge)]))
        e_true[n] = e_true_n

        # monitors (fixed)
        d_m1 = float(np.dot(fixed.P_m1, xbuf_drive[:len(fixed.P_m1)]))
        d_m2 = float(np.dot(fixed.P_m2, xbuf_drive[:len(fixed.P_m2)]))
        p_m1 = d_m1 + float(np.dot(fixed.G_m1, ybuf[:len(fixed.G_m1)]))
        p_m2 = d_m2 + float(np.dot(fixed.G_m2, ybuf[:len(fixed.G_m2)]))

        dm1_hat = p_m1 - float(np.dot(fixed.Ghat_m1, ybuf[:len(fixed.Ghat_m1)]))
        dm2_hat = p_m2 - float(np.dot(fixed.Ghat_m2, ybuf[:len(fixed.Ghat_m2)]))

        dm1_hat_buf[1:] = dm1_hat_buf[:-1]
        dm2_hat_buf[1:] = dm2_hat_buf[:-1]
        dm1_hat_buf[0] = dm1_hat
        dm2_hat_buf[0] = dm2_hat

        # estimated remote disturbance (via O)
        dhat_e_n = float(np.dot(m.o1, dm1_hat_buf) + np.dot(m.o2, dm2_hat_buf))

        # estimated control contribution at error mic (via Ghat_e)
        yhat_e_n = float(np.dot(m.Ghat_e, ybuf[:len(m.Ghat_e)]))

        # estimated total pressure used for adaptation
        e_hat_n = dhat_e_n + yhat_e_n
        e_hat[n] = e_hat_n

        # filtered reference x_f = Ghat_e * x_ref
        xf_n = float(np.dot(m.Ghat_e, xbuf_ref[:min(len(m.Ghat_e), len(xbuf_ref))]))
        xbuf_f[1:] = xbuf_f[:-1]
        xbuf_f[0] = xf_n

        denom = float(eps + np.dot(xbuf_f, xbuf_f))
        delta = float(mu0 * e_hat_n / denom)
        if delta_max > 0:
            delta = float(np.clip(delta, -delta_max, delta_max))

        w = (1.0 - leak) * w - delta * xbuf_f

        # ---- converged_plus switching logic ----
        if schedule_mode == "converged_plus" and (k < K - 1):
            conv.update(n, e_true_n)

            if conv.converged and (not converged_flag[k]):
                converged_flag[k] = True
                converge_samples[k] = int(conv.conv_sample) if conv.conv_sample is not None else int(n)

            if conv.ready_to_switch(n):
                k += 1
                switch_samples.append(int(n))
                conv.reset()

    return {
        "y": y,
        "d_e": d_e,
        "e_true": e_true,
        "e_hat": e_hat,
        "pos_index": pos_index,
        "pos_list": np.array([m.err_xy for m in models], dtype=float),

        # fixed mode info（互換）
        "dwell_seconds": float(dwell_seconds),

        # convergence mode debug
        "schedule_mode": schedule_mode,
        "switch_samples": np.array(switch_samples, dtype=np.int64),
        "converge_samples": converge_samples,

        "w_final": w,
    }
