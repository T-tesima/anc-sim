from __future__ import annotations
import numpy as np

def fxlms_nlms_vector(x_ref: np.ndarray,
                      P: np.ndarray,
                      S_true: np.ndarray,
                      S_hat: np.ndarray,
                      Lw: int,
                      mu0: float,
                      eps: float,
                      leak: float,
                      clip_y: float = 1.0,
                      delta_max: float = 0.05) -> dict:
    """
    Vector filtered-x NLMS FXLMS.
    IMPORTANT: filtered-x must be made with S_hat (estimate), not S_true.
    """
    N = len(x_ref)
    Ls = len(S_true)
    Lw = int(Lw)

    # primary response
    d = np.convolve(x_ref, P, mode="full")[:N]

    # filtered-x reference: x passed through S_hat (estimated secondary path)
    x_f = np.convolve(x_ref, S_hat, mode="full")[:N]

    w = np.zeros(Lw, dtype=np.float64)
    x_buf = np.zeros(Lw, dtype=np.float64)
    xf_buf = np.zeros(Lw, dtype=np.float64)

    y = np.zeros(N, dtype=np.float64)
    y_sec = np.zeros(N, dtype=np.float64)
    e = np.zeros(N, dtype=np.float64)

    for n in range(N):
        x_buf[1:] = x_buf[:-1]
        x_buf[0] = x_ref[n]
        xf_buf[1:] = xf_buf[:-1]
        xf_buf[0] = x_f[n]

        # control output
        y_n = float(np.dot(w, x_buf))
        y_n = float(np.clip(y_n, -clip_y, +clip_y))
        y[n] = y_n

        # true secondary path to error
        kmax = min(n + 1, Ls)
        y_sec[n] = float(np.dot(S_true[:kmax], y[n - kmax + 1:n + 1][::-1]))

        # error
        e[n] = d[n] + y_sec[n]

        # NLMS update
        power_xf = float(np.dot(xf_buf, xf_buf))
        if power_xf < 1e-8:
            continue

        denom = float(eps) + power_xf
        mu = float(mu0) / denom
        delta_w = -mu * float(e[n]) * xf_buf

        # norm limit
        dw_norm = float(np.linalg.norm(delta_w))
        if dw_norm > float(delta_max):
            delta_w = delta_w * (float(delta_max) / (dw_norm + 1e-12))

        w = (1.0 - float(leak)) * w + delta_w

    return {"y": y, "e": e, "d": d, "w": w}
