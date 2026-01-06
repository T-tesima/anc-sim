from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

from anc_sim.analysis.rms import frame_rms
from anc_sim.analysis.spectrum import welch_psd


def evaluate_and_plot(d: np.ndarray, e: np.ndarray, fs: int, title_prefix: str = "") -> dict:
    # --- learning curves (RMS over time) ---
    rms_d, t = frame_rms(d, fs)
    rms_e, _ = frame_rms(e, fs)

    # 1) RMS convergence (dB)
    plt.figure()
    plt.plot(t, 20*np.log10(rms_d + 1e-18), label="before: RMS(d) [dB]")
    plt.plot(t, 20*np.log10(rms_e + 1e-18), label="after:  RMS(e) [dB]")
    plt.xlabel("Time [s]"); plt.ylabel("Level [dB]")
    plt.title(f"{title_prefix} Convergence (RMS over time)")
    plt.grid(True); plt.legend()

    # 2) Time-varying attenuation (negative is good)
    att_db_t = 20*np.log10((rms_e + 1e-18) / (rms_d + 1e-18))
    plt.figure()
    plt.plot(t, att_db_t)
    plt.axhline(0, color="k", lw=1)
    plt.xlabel("Time [s]"); plt.ylabel("Attenuation [dB] (e vs d)")
    plt.title(f"{title_prefix} Time-varying Attenuation (negative is good)")
    plt.grid(True)

    # --- Welch PSD ---
    f_d, Pxx_d = welch_psd(d, fs)
    f_e, Pxx_e = welch_psd(e, fs)

    # Convert to dB (power -> 10log10)
    L_d = 10*np.log10(Pxx_d + 1e-30)
    L_e = 10*np.log10(Pxx_e + 1e-30)

    # 3) PSD before vs after
    plt.figure()
    plt.semilogx(f_d, L_d, label="before: d (primary)", alpha=0.8)
    plt.semilogx(f_e, L_e, label="after:  e (error)", alpha=0.8)
    plt.xlabel("Frequency [Hz]"); plt.ylabel("Level [dB]")
    plt.title(f"{title_prefix} PSD (Welch) before vs after")
    plt.grid(True, which="both"); plt.legend()

    # 4) PSD difference (e - d) in dB
    # NOTE: because L is already in dB, (L_e - L_d) means dB difference.
    # Negative -> reduction, Positive -> increase.
    L_diff = L_e - L_d

    plt.figure()
    plt.semilogx(f_d, L_diff)
    plt.axhline(0, color="k", lw=1)
    plt.xlabel("Frequency [Hz]"); plt.ylabel("ΔLevel [dB] (e - d)")
    plt.title(f"{title_prefix} PSD Difference (Welch) (negative is good)")
    plt.grid(True, which="both")

    # --- broadband attenuation (whole signal) ---
    rms = lambda v: float(np.sqrt(np.mean(v**2) + 1e-18))
    att_db_bb = 20*np.log10(rms(e) / rms(d))
    print(f"Broadband attenuation (e vs d): {att_db_bb:.2f} dB (negative is good)")

    return {
        "att_db_time": att_db_t,
        "t_time": t,
        "f_psd": f_d,
        "L_d": L_d,
        "L_e": L_e,
        "L_diff": L_diff,
        "att_db_broadband": att_db_bb
    }
