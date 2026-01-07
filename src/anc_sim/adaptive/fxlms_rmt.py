from __future__ import annotations
import numpy as np

def fxlms_rmt_two_monitor_one_error(
    x_ref: np.ndarray,
    # primary disturbances to each mic
    P_e: np.ndarray, P_m1: np.ndarray, P_m2: np.ndarray,
    # true secondary paths (control -> each mic)
    G_e: np.ndarray, G_m1: np.ndarray, G_m2: np.ndarray,
    # estimated secondary paths (used inside controller)
    Ghat_e: np.ndarray, Ghat_m1: np.ndarray, Ghat_m2: np.ndarray,
    # observation filters (RMT): dm -> de
    o1: np.ndarray, o2: np.ndarray,
    # controller
    Lw: int, mu0: float, eps: float, leak: float,
    clip_y: float = 1.0, delta_max: float = 0.05,
) -> dict:
    """
    RMT-based FXLMS:
    - monitor pressures p_mi = d_mi + (G_mi * y)
    - subtract estimated control contribution to get disturbance estimate: d_mi_hat = p_mi - (Ghat_mi * y)
    - estimate remote disturbance: d_e_hat = o1*d_m1_hat + o2*d_m2_hat
    - estimate remote error: e_hat = d_e_hat + (Ghat_e * y)
    - update FXLMS with e_hat and filtered-x (S_hat=Ghat_e)
    Also computes true remote error e_true = d_e + (G_e * y) for evaluation.
    """
    x_ref = x_ref.astype(np.float64)
    N = len(x_ref)

    # disturbances (true)
    d_e = np.convolve(x_ref, P_e, mode="full")[:N]
    d_m1 = np.convolve(x_ref, P_m1, mode="full")[:N]
    d_m2 = np.convolve(x_ref, P_m2, mode="full")[:N]

    # filtered-x uses estimated secondary to error
    x_f = np.convolve(x_ref, Ghat_e, mode="full")[:N]

    Lw = int(Lw)
    w = np.zeros(Lw, dtype=np.float64)
    x_buf = np.zeros(Lw, dtype=np.float64)
    xf_buf = np.zeros(Lw, dtype=np.float64)

    # buffers for y and FIR conv (online dot products)
    LGe = len(G_e); LGm1 = len(G_m1); LGm2 = len(G_m2)
    LGhe = len(Ghat_e); LGhm1 = len(Ghat_m1); LGhm2 = len(Ghat_m2)

    y = np.zeros(N, dtype=np.float64)

    # true pressures at mics (for outputs)
    p_e = np.zeros(N, dtype=np.float64)
    p_m1 = np.zeros(N, dtype=np.float64)
    p_m2 = np.zeros(N, dtype=np.float64)

    # estimated disturbances at monitors
    dm1_hat = np.zeros(N, dtype=np.float64)
    dm2_hat = np.zeros(N, dtype=np.float64)

    # estimated remote disturbance and error
    d_e_hat = np.zeros(N, dtype=np.float64)
    e_hat = np.zeros(N, dtype=np.float64)
    e_true = np.zeros(N, dtype=np.float64)

    # observation filter buffers
    J = len(o1)
    dm1_buf = np.zeros(J, dtype=np.float64)
    dm2_buf = np.zeros(J, dtype=np.float64)

    for n in range(N):
        # update controller input buffers
        x_buf[1:] = x_buf[:-1]; x_buf[0] = x_ref[n]
        xf_buf[1:] = xf_buf[:-1]; xf_buf[0] = x_f[n]

        # controller output y[n]
        y_n = float(np.dot(w, x_buf))
        y_n = float(np.clip(y_n, -clip_y, +clip_y))
        y[n] = y_n

        # ----- control contribution (true) to each mic -----
        # p = d + G*y
        kmax = min(n + 1, LGe)
        ye_true = float(np.dot(G_e[:kmax], y[n-kmax+1:n+1][::-1]))

        kmax = min(n + 1, LGm1)
        ym1_true = float(np.dot(G_m1[:kmax], y[n-kmax+1:n+1][::-1]))

        kmax = min(n + 1, LGm2)
        ym2_true = float(np.dot(G_m2[:kmax], y[n-kmax+1:n+1][::-1]))

        p_e[n] = d_e[n] + ye_true
        p_m1[n] = d_m1[n] + ym1_true
        p_m2[n] = d_m2[n] + ym2_true

        e_true[n] = p_e[n]

        # ----- estimate monitor disturbances by subtracting estimated control sound -----
        kmax = min(n + 1, LGhm1)
        ym1_hat = float(np.dot(Ghat_m1[:kmax], y[n-kmax+1:n+1][::-1]))

        kmax = min(n + 1, LGhm2)
        ym2_hat = float(np.dot(Ghat_m2[:kmax], y[n-kmax+1:n+1][::-1]))

        dm1_hat[n] = p_m1[n] - ym1_hat
        dm2_hat[n] = p_m2[n] - ym2_hat

        # ----- observation filter (RMT) to estimate remote disturbance -----
        dm1_buf[1:] = dm1_buf[:-1]; dm1_buf[0] = dm1_hat[n]
        dm2_buf[1:] = dm2_buf[:-1]; dm2_buf[0] = dm2_hat[n]
        d_e_hat[n] = float(np.dot(o1, dm1_buf) + np.dot(o2, dm2_buf))

        # ----- add estimated control contribution at remote error point -----
        kmax = min(n + 1, LGhe)
        ye_hat = float(np.dot(Ghat_e[:kmax], y[n-kmax+1:n+1][::-1]))
        e_hat[n] = d_e_hat[n] + ye_hat

        # ----- FXLMS update with e_hat -----
        power_xf = float(np.dot(xf_buf, xf_buf))
        if power_xf < 1e-8:
            continue

        mu = float(mu0) / (float(eps) + power_xf)
        delta_w = -mu * float(e_hat[n]) * xf_buf

        dw_norm = float(np.linalg.norm(delta_w))
        if dw_norm > float(delta_max):
            delta_w *= (float(delta_max) / (dw_norm + 1e-12))

        w = (1.0 - float(leak)) * w + delta_w

    return {
        "y": y,
        "p_e": p_e,
        "p_m1": p_m1,
        "p_m2": p_m2,
        "e_true": e_true,
        "e_hat": e_hat,
        "d_e": d_e,
        "d_m1": d_m1,
        "d_m2": d_m2,
        "dm1_hat": dm1_hat,
        "dm2_hat": dm2_hat,
        "d_e_hat": d_e_hat,
        "w": w,
    }
