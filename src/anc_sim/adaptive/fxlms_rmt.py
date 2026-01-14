from __future__ import annotations
import numpy as np


def fxlms_rmt_two_monitor_one_error(
    # ★NEW: disturbance/source drive (physical cause of primary-path disturbance)
    x_drive: np.ndarray,
    # reference signal used by the controller (may be non-ideal)
    x_ref: np.ndarray,
    # primary disturbances to each mic (from source -> mic)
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
    # observation modeling delay (samples)
    model_delay_samples: int = 0,
) -> dict:
    """
    RMT-based FXLMS (2 monitor mics -> 1 remote error point).

    Signal definitions (consistent):
      x_drive  : physical disturbance/source drive that generates primary-path disturbances
      x_ref    : reference sensor signal used for adaptation (can be noisy/delayed/band-limited)

      d_*      : true disturbance at each mic = P_* * x_drive
      p_*      : true pressure at each mic = d_* + (G_* * y)
      dm*_hat  : estimated disturbance at monitors = p_m* - (Ghat_m* * y)
      d_e_hat  : estimated remote disturbance from monitor disturbance estimates via O filters
      e_hat    : estimated remote error = d_e_hat + (Ghat_e * y)  (used for adaptation)
      e_true   : true remote error = d_e + (G_e * y)              (evaluation)

    Delay alignment:
      If O was fitted with model_delay_samples = D, then d_e_hat_raw[n] corresponds to older
      monitor disturbances; to align the gradient, we feed x_f[n-D] into the adaptation buffer.
    """
    x_drive = np.asarray(x_drive, dtype=np.float64)
    x_ref = np.asarray(x_ref, dtype=np.float64)

    # Use common length
    N = int(min(len(x_drive), len(x_ref)))
    x_drive = x_drive[:N]
    x_ref = x_ref[:N]
    D = int(model_delay_samples)

    # -------------------------
    # true disturbances (primary) MUST come from x_drive
    # -------------------------
    d_e = np.convolve(x_drive, P_e, mode="full")[:N]
    d_m1 = np.convolve(x_drive, P_m1, mode="full")[:N]
    d_m2 = np.convolve(x_drive, P_m2, mode="full")[:N]

    # -------------------------
    # filtered-x (use estimated secondary to error) from x_ref
    # -------------------------
    x_f = np.convolve(x_ref, Ghat_e, mode="full")[:N]

    # controller state
    Lw = int(Lw)
    w = np.zeros(Lw, dtype=np.float64)
    x_buf = np.zeros(Lw, dtype=np.float64)
    xf_buf = np.zeros(Lw, dtype=np.float64)

    # lengths
    LGe = len(G_e);     LGm1 = len(G_m1);     LGm2 = len(G_m2)
    LGhe = len(Ghat_e); LGhm1 = len(Ghat_m1); LGhm2 = len(Ghat_m2)

    # outputs
    y = np.zeros(N, dtype=np.float64)

    p_e = np.zeros(N, dtype=np.float64)
    p_m1 = np.zeros(N, dtype=np.float64)
    p_m2 = np.zeros(N, dtype=np.float64)

    dm1_hat = np.zeros(N, dtype=np.float64)
    dm2_hat = np.zeros(N, dtype=np.float64)

    # observation
    J = len(o1)
    dm1_buf = np.zeros(J, dtype=np.float64)
    dm2_buf = np.zeros(J, dtype=np.float64)

    d_e_hat_raw = np.zeros(N, dtype=np.float64)     # raw from O (as computed online)
    d_e_hat_aligned = np.zeros(N, dtype=np.float64) # diagnostic: shifted earlier by D

    e_hat = np.zeros(N, dtype=np.float64)           # used for adaptation
    e_true = np.zeros(N, dtype=np.float64)          # evaluation

    for n in range(N):
        # ---------------------------------
        # controller input buffers
        # ---------------------------------
        x_buf[1:] = x_buf[:-1]
        x_buf[0] = x_ref[n]

        # ---------------------------------
        # filtered-x buffer with delay alignment
        # ---------------------------------
        xf_in = x_f[n - D] if (n - D) >= 0 else 0.0
        xf_buf[1:] = xf_buf[:-1]
        xf_buf[0] = xf_in

        # ---------------------------------
        # controller output
        # ---------------------------------
        y_n = float(np.dot(w, x_buf))
        y_n = float(np.clip(y_n, -clip_y, +clip_y))
        y[n] = y_n

        # ---------------------------------
        # true control contribution at each mic (G * y)
        # ---------------------------------
        kmax = min(n + 1, LGe)
        ye_true = float(np.dot(G_e[:kmax], y[n - kmax + 1 : n + 1][::-1]))

        kmax = min(n + 1, LGm1)
        ym1_true = float(np.dot(G_m1[:kmax], y[n - kmax + 1 : n + 1][::-1]))

        kmax = min(n + 1, LGm2)
        ym2_true = float(np.dot(G_m2[:kmax], y[n - kmax + 1 : n + 1][::-1]))

        p_e[n] = d_e[n] + ye_true
        p_m1[n] = d_m1[n] + ym1_true
        p_m2[n] = d_m2[n] + ym2_true

        e_true[n] = p_e[n]

        # ---------------------------------
        # estimated control contribution at monitors (Ghat_m * y)
        # ---------------------------------
        kmax = min(n + 1, LGhm1)
        ym1_hat = float(np.dot(Ghat_m1[:kmax], y[n - kmax + 1 : n + 1][::-1]))

        kmax = min(n + 1, LGhm2)
        ym2_hat = float(np.dot(Ghat_m2[:kmax], y[n - kmax + 1 : n + 1][::-1]))

        dm1_hat[n] = p_m1[n] - ym1_hat
        dm2_hat[n] = p_m2[n] - ym2_hat

        # ---------------------------------
        # observation filter to estimate remote disturbance
        # ---------------------------------
        dm1_buf[1:] = dm1_buf[:-1]
        dm1_buf[0] = dm1_hat[n]
        dm2_buf[1:] = dm2_buf[:-1]
        dm2_buf[0] = dm2_hat[n]

        d_e_hat_raw[n] = float(np.dot(o1, dm1_buf) + np.dot(o2, dm2_buf))

        # diagnostic aligned view
        if D > 0 and (n - D) >= 0:
            d_e_hat_aligned[n - D] = d_e_hat_raw[n]
        elif D == 0:
            d_e_hat_aligned[n] = d_e_hat_raw[n]

        # ---------------------------------
        # add estimated control contribution at remote point (Ghat_e * y)
        # ---------------------------------
        kmax = min(n + 1, LGhe)
        ye_hat = float(np.dot(Ghat_e[:kmax], y[n - kmax + 1 : n + 1][::-1]))

        e_hat[n] = d_e_hat_raw[n] + ye_hat

        # ---------------------------------
        # FXLMS update with e_hat
        # ---------------------------------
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
        "d_e_hat": d_e_hat_raw,
        "d_e_hat_aligned": d_e_hat_aligned,
        "model_delay_samples": np.array([D], dtype=np.int64),
        "w": w,
    }
