
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

from anc_sim.analysis.rms import frame_rms
from anc_sim.analysis.spectrum import welch_psd, third_oct_centers, band_power_from_welch

def evaluate_and_plot(d: np.ndarray, e: np.ndarray, fs: int, title_prefix: str = "") -> dict:
    t_sig = np.arange(len(d)) / fs

    # 0) waveform
    plt.figure()
    plt.plot(t_sig, d, label="before ANC: d (primary)", alpha=0.7)
    plt.plot(t_sig, e, label="after ANC:  e (error)", alpha=0.7)
    plt.xlabel("Time [s]"); plt.ylabel("Amplitude")
    plt.title(f"{title_prefix} Waveform (before vs after)")
    plt.grid(True); plt.legend()

    # 1) RMS convergence
    rms_d, t = frame_rms(d, fs)
    rms_e, _ = frame_rms(e, fs)
    plt.figure()
    plt.plot(t, 20*np.log10(rms_d+1e-18), label="before: RMS(d) [dB]")
    plt.plot(t, 20*np.log10(rms_e+1e-18), label="after:  RMS(e) [dB]")
    plt.xlabel("Time [s]"); plt.ylabel("Level [dB]")
    plt.title(f"{title_prefix} Convergence (RMS)")
    plt.grid(True); plt.legend()

    # 2) attenuation vs time
    att_db_t = 20*np.log10((rms_e+1e-18)/(rms_d+1e-18))
    plt.figure()
    plt.plot(t, att_db_t)
    plt.axhline(0, color="k", lw=1)
    plt.xlabel("Time [s]"); plt.ylabel("Attenuation [dB] (e vs d)")
    plt.title(f"{title_prefix} Time-varying Attenuation (negative is good)")
    plt.grid(True)

    # 3) PSD
    f_d, Pxx_d = welch_psd(d, fs)
    f_e, Pxx_e = welch_psd(e, fs)
    L_d = 10*np.log10(Pxx_d + 1e-30)
    L_e = 10*np.log10(Pxx_e + 1e-30)

    plt.figure()
    plt.semilogx(f_d, L_d, label="before: d (primary)", alpha=0.8)
    plt.semilogx(f_e, L_e, label="after:  e (error)", alpha=0.8)
    plt.xlabel("Frequency [Hz]"); plt.ylabel("Level [dB]")
    plt.title(f"{title_prefix} PSD (Welch)")
    plt.grid(True, which="both"); plt.legend()

    # 4) 1/3-oct
    fc_list = third_oct_centers(20, min(8000, fs/2*0.95))
    Pb_d = band_power_from_welch(f_d, Pxx_d, fc_list)
    Pb_e = band_power_from_welch(f_e, Pxx_e, fc_list)
    Lb_d = 10*np.log10(Pb_d + 1e-30)
    Lb_e = 10*np.log10(Pb_e + 1e-30)
    atten_b = Lb_e - Lb_d

    plt.figure()
    plt.semilogx(fc_list, Lb_d, marker="o", label="before: d")
    plt.semilogx(fc_list, Lb_e, marker="o", label="after:  e")
    plt.xlabel("Center Frequency [Hz]"); plt.ylabel("Level [dB]")
    plt.title(f"{title_prefix} 1/3-Octave Levels")
    plt.grid(True, which="both"); plt.legend()

    plt.figure()
    plt.semilogx(fc_list, atten_b, marker="o")
    plt.axhline(0, color="k", lw=1)
    plt.xlabel("Center Frequency [Hz]"); plt.ylabel("Attenuation [dB] (e - d)")
    plt.title(f"{title_prefix} 1/3-Octave Attenuation (negative is good)")
    plt.grid(True, which="both")

    # broadband attenuation
    rms = lambda v: float(np.sqrt(np.mean(v**2) + 1e-18))
    att_db_bb = 20*np.log10(rms(e)/rms(d))
    print(f"Broadband attenuation (e vs d): {att_db_bb:.2f} dB (negative is good)")

    return {
        "fc_list": fc_list,
        "atten_b": atten_b,
        "att_db_time": att_db_t,
        "t_time": t,
        "att_db_broadband": att_db_bb,
    }
