# src/anc_sim/adaptive/fxlms.py
from __future__ import annotations

from typing import Dict
import numpy as np


def fxlms_nlms_vector(
    x_drive: np.ndarray,
    x_ref: np.ndarray,
    P: np.ndarray,
    S_true: np.ndarray,
    S_hat: np.ndarray,
    Lw: int,
    mu0: float,
    eps: float,
    leak: float,
    clip_y: float = 1.0,
    delta_max: float = 0.05,
) -> Dict[str, np.ndarray]:
    """
    FX-LMS (vector filtered-x, NLMS)

    Parameters
    ----------
    x_drive:
        disturbance source "drive" signal. Used ONLY to generate the disturbance via P.
        (Physical meaning: the primary noise source excitation.)
    x_ref:
        reference microphone signal used by the controller.
        (Physical meaning: what the controller actually observes as reference.)
    P:
        primary path IR (x_drive -> error mic disturbance)
    S_true:
        true secondary path IR (control -> error mic)
    S_hat:
        estimated secondary path IR used for filtered-x adaptation
    Lw:
        control filter length
    mu0, eps, leak:
        NLMS parameters
    clip_y:
        saturation of actuator output
    delta_max:
        per-sample update norm cap

    Returns
    -------
    dict with:
      y: actuator output
      e: error at error mic
      d: disturbance at error mic (from x_drive through P)
      w: final control filter
    """
    # ---- sanity ----
    if len(x_drive) != len(x_ref):
        raise ValueError(f"x_drive and x_ref must have same length. got {len(x_drive)} vs {len(x_ref)}")
    if Lw <= 0:
        raise ValueError("Lw must be positive.")
    if mu0 <= 0:
        raise ValueError("mu0 must be positive.")
    if eps <= 0:
        raise ValueError("eps must be positive (avoid divide-by-zero).")

    N = len(x_ref)
    Ls = len(S_true)
    Lw = int(Lw)

    # ---- disturbance at error mic: d = P * x_drive ----
    d = np.convolve(x_drive, P, mode="full")[:N]

    # ---- filtered-x reference used for adaptation: x_f = S_hat * x_ref ----
    x_f = np.convolve(x_ref, S_hat, mode="full")[:N]

    # ---- buffers ----
    w = np.zeros(Lw, dtype=np.float64)
    xbuf = np.zeros(Lw, dtype=np.float64)    # buffer for x_ref
    xfbuf = np.zeros(Lw, dtype=np.float64)   # buffer for x_f
    y = np.zeros(N, dtype=np.float64)
    e = np.zeros(N, dtype=np.float64)

    # to compute S_true * y incrementally
    y_hist = np.zeros(Ls, dtype=np.float64)

    for n in range(N):
        # update buffers (shift right)
        xbuf[1:] = xbuf[:-1]
        xbuf[0] = x_ref[n]

        xfbuf[1:] = xfbuf[:-1]
        xfbuf[0] = x_f[n]

        # control output
        y_n = float(np.dot(w, xbuf))
        if clip_y is not None:
            y_n = float(np.clip(y_n, -clip_y, +clip_y))
        y[n] = y_n

        # update y history for secondary-path convolution
        y_hist[1:] = y_hist[:-1]
        y_hist[0] = y_n

        # secondary contribution at error mic
        sec = float(np.dot(S_true, y_hist))
        e_n = float(d[n] + sec)
        e[n] = e_n

        # NLMS update
        power = float(np.dot(xfbuf, xfbuf))
        if power < 1e-12:
            # skip update when near-silent reference
            continue

        mu = float(mu0 / (eps + power))
        dw = -mu * e_n * xfbuf

        # cap update norm
        dw_norm = float(np.linalg.norm(dw))
        if delta_max is not None and dw_norm > float(delta_max):
            dw = dw * (float(delta_max) / (dw_norm + 1e-12))

        # leaky update
        w = (1.0 - float(leak)) * w + dw

    return {"y": y, "e": e, "d": d, "w": w}
