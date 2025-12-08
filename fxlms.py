# -*- coding: utf-8 -*-
import numpy as np
import soundfile as sf
from scipy.signal import lfilter, butter, filtfilt, resample_poly, welch
import matplotlib.pyplot as plt
from math import gcd

# =========================
# Utility: fractional delay
# =========================
def lagrange_frac_delay_taps(D, M=8):
    n = np.arange(M+1)
    h = np.ones(M+1)
    for k in range(M+1):
        for m in range(M+1):
            if m != k:
                h[k] *= (D - m) / (k - m)
    return h

# =========================
# IR builders (realistic-ish)
# =========================
def make_air_path_ir(distance_m, fs, tail_ms=20, add_lp=True, reflections=None):
    c = 343.0
    base_delay = distance_m / c * fs
    L = int(tail_ms * 1e-3 * fs)
    L = max(L, 64)
    ir = np.zeros(L)

    # direct (fractional delay)
    d_int = int(np.floor(base_delay))
    d_frac = base_delay - d_int
    h_fd = lagrange_frac_delay_taps(d_frac, M=8)
    if d_int + len(h_fd) <= L:
        ir[d_int:d_int+len(h_fd)] += h_fd

    # soft LP (air/driver mild roll-off)
    if add_lp:
        lp_len = max(5, int(0.2e-3 * fs))
        lp = np.hanning(lp_len); lp /= lp.sum()
        ir = np.convolve(ir, lp, mode='same')

    # early reflections
    if reflections:
        for extra_dist, g in reflections:
            d2 = (distance_m + extra_dist) / c * fs
            d2_int = int(np.floor(d2))
            d2_frac = d2 - d2_int
            h2 = lagrange_frac_delay_taps(d2_frac, M=8) * g
            if d2_int + len(h2) <= L:
                ir[d2_int:d2_int+len(h2)] += h2

    ir *= 0.9
    return ir

def make_primary_ir(fs):
    # P(z): noise source -> error mic (d_NE = 0.80 m)
    reflections = [(1.6, 0.25), (3.2, 0.12)]
    return make_air_path_ir(0.80, fs, tail_ms=32, add_lp=True, reflections=reflections)

def make_secondary_ir(fs):
    # S(z): control spk -> error mic (d_SE=0.10 m + impl. latency ≈1.5 ms)
    d_SE = 0.10
    c = 343.0
    acoustic_delay = d_SE / c * fs  # ~4.67 samples
    impl_delay_samples = int(round(0.0015 * fs))  # ~1.5 ms
    total_delay = acoustic_delay + impl_delay_samples

    L = 256
    ir = np.zeros(L)
    d_int = int(np.floor(total_delay))
    d_frac = total_delay - d_int
    h_fd = lagrange_frac_delay_taps(d_frac, M=8)
    if d_int + len(h_fd) <= L:
        ir[d_int:d_int+len(h_fd)] += h_fd

    # color: soft LP + tiny resonance
    lp_len = max(5, int(0.15e-3 * fs))
    lp = np.hanning(lp_len); lp /= lp.sum()
    ir = np.convolve(ir, lp, mode='same')

    ring = np.zeros(L)
    k0 = min(L-1, d_int + 20)
    if k0+10 < L:
        ring[k0:k0+10] = np.hanning(10) * 0.05
        ir += ring

    ir *= 0.8
    return ir

def make_secondary_estimated_ir(true_s):
    gain = 1.0 * (1.0 + np.random.uniform(-0.1, 0.1))
    shift = np.random.choice([-1, 0, 1])
    eps_noise = 1e-4 * np.random.randn(len(true_s))
    if shift > 0:
        est = np.concatenate([np.zeros(shift), true_s[:-shift]]) * gain + eps_noise
    elif shift < 0:
        est = np.concatenate([true_s[-shift:], np.zeros(-shift)]) * gain + eps_noise
    else:
        est = true_s.copy() * gain + eps_noise
    ma = np.ones(3)/3
    est = np.convolve(est, ma, mode='same')
    return est

# =========================
# Pre/post helpers
# =========================
def dc_cut(sig, fs, fc=20.0):
    b, a = butter(2, fc/(fs/2), btype='highpass')
    return filtfilt(b, a, sig)

def resample_to(sig, fs_in, fs_out):
    if fs_in == fs_out:
        return sig, fs_in
    g = gcd(fs_in, fs_out)
    up, down = fs_out//g, fs_in//g
    return resample_poly(sig, up, down), fs_out

# =========================
# FX-LMS (vector filtered-x, NLMS)
# =========================
def fxlms_nlms_vector(x_ref, P, S_true, S_hat, Lw, mu0, eps, leak):
    """
    x_ref: reference signal
    P: primary IR (source->error)
    S_true: true secondary IR (spk->error)
    S_est: estimated secondary IR
    Returns: dict with y (control drive), e (error), d (primary response), w_hist (optional)
    """
    N = len(x_ref)
    Ls = len(S_true)
    Lw = int(Lw)

    # desired at error = P * x
    d = np.convolve(x_ref, P, mode='full')[:N]

    # filtered-x reference (pass x through S_hat)
    x_f = np.convolve(x_ref, S_true, mode='full')[:N]

    # buffers
    w = np.zeros(Lw)
    x_buf = np.zeros(Lw)      # raw reference buffer for control filter
    xf_buf = np.zeros(Lw)     # filtered-x buffer for adaptation
    y = np.zeros(N)
    y_sec = np.zeros(N)
    e = np.zeros(N)

    # incremental FIR for S_true * y
    for n in range(N):
        # reference buffers update
        x_buf[1:] = x_buf[:-1];  x_buf[0] = x_ref[n]
        xf_buf[1:] = xf_buf[:-1]; xf_buf[0] = x_f[n]

        # control output
        y[n] = np.dot(w, x_buf)
        # 実機の物理的振幅上限を模倣してクリップ
        y[n] = np.clip(y[n], -1.0, +1.0)

        # secondary path to error (true)
        # y_sec[n] = sum_{k=0}^{Ls-1} S_true[k] * y[n-k]
        kmax = min(n+1, Ls)
        y_sec[n] = np.dot(S_true[:kmax], y[n-kmax+1:n+1][::-1])

        # error
        e[n] = d[n] + y_sec[n]

        # NLMS step (vector filtered-x)
        power_xf = np.dot(xf_buf, xf_buf)
        #無音時はフィルタ更新をスキップ
        if power_xf < 1e-8:
            continue

        denom = eps + np.dot(xf_buf, xf_buf)
        mu = mu0 / denom
        delta_j = - mu * e[n] * xf_buf

        # Δw のノルム制限
        dw_norm = np.linalg.norm(delta_j)
        delta_max = 0.05  # ← 1サンプルあたりの“最大更新量”（要調整）
        if dw_norm > delta_max:
        # ノルムが delta_max になるようにスケーリング
            delta_j *= (delta_max / (dw_norm + 1e-12))

        w = (1.0 - leak) * w + delta_j

    return {"y": y, "e": e, "d": d, "w": w}

# =========================
# 1/3-octave tools
# =========================
def third_oct_centers(fmin=20, fmax=8000, fref=1000.0):
    centers = []
    k = int(np.round(3*np.log2(fmin/fref)))
    while True:
        fc = fref * (2 ** (k/3))
        if fc > fmax: break
        if fc >= fmin: centers.append(fc)
        k += 1
    return np.array(centers)

def band_edges(fc):
    k = 2**(1/6)
    return fc/k, fc*k

def band_power_from_welch(f, Pxx, fc_list):
    out = []
    for fc in fc_list:
        fl, fh = band_edges(fc)
        idx = np.where((f >= fl) & (f < fh))[0]
        if len(idx) == 0:
            out.append(np.nan)
        else:
            df = np.mean(np.diff(f))
            out.append(np.sum(Pxx[idx]) * df)
    return np.array(out)

# =========================
# Evaluation & plotting
# =========================
def frame_rms(x, fs, win_sec=0.2, hop_sec=0.02):
    W = int(win_sec * fs); H = int(hop_sec * fs)
    out = []
    for start in range(0, len(x)-W+1, H):
        seg = x[start:start+W]
        out.append(np.sqrt(np.mean(seg**2) + 1e-18))
    return np.array(out), np.arange(len(out))*hop_sec

def evaluate_and_plot(d, e, fs, title_prefix=""):
    # --- learning curves ---
    rms_d, t = frame_rms(d, fs)
    rms_e, _ = frame_rms(e, fs)
    att_db_t = 20*np.log10((rms_e+1e-18)/(rms_d+1e-18))

    plt.figure()
    plt.plot(t, 20*np.log10(rms_d+1e-18), label="RMS(d) [dB]")
    plt.plot(t, 20*np.log10(rms_e+1e-18), label="RMS(e) [dB]")
    plt.xlabel("Time [s]"); plt.ylabel("Level [dB]")
    plt.title(f"{title_prefix} Convergence (RMS over time)")
    plt.grid(True); plt.legend()

    plt.figure()
    plt.plot(t, att_db_t)
    plt.axhline(0, color='k', lw=1)
    plt.xlabel("Time [s]"); plt.ylabel("Attenuation [dB] (e vs d)")
    plt.title(f"{title_prefix} Time-varying Attenuation (negative is good)")
    plt.grid(True)

    # --- Welch PSD & 1/3-octave ---
    nperseg = 4096; noverlap = nperseg//2
    f_d, Pxx_d = welch(d, fs=fs, nperseg=nperseg, noverlap=noverlap)
    f_e, Pxx_e = welch(e, fs=fs, nperseg=nperseg, noverlap=noverlap)

    fc_list = third_oct_centers(20, min(8000, fs/2*0.95))
    Pb_d = band_power_from_welch(f_d, Pxx_d, fc_list)
    Pb_e = band_power_from_welch(f_e, Pxx_e, fc_list)
    Lb_d = 10*np.log10(Pb_d + 1e-30)
    Lb_e = 10*np.log10(Pb_e + 1e-30)
    atten_b = Lb_e - Lb_d

    plt.figure()
    plt.semilogx(fc_list, Lb_d, marker='o', label="d (primary)")
    plt.semilogx(fc_list, Lb_e, marker='o', label="e (error)")
    plt.xlabel("Center Frequency [Hz]"); plt.ylabel("Level [dB]")
    plt.title(f"{title_prefix} 1/3-Octave Band Levels")
    plt.grid(True, which='both'); plt.legend()

    plt.figure()
    plt.semilogx(fc_list, atten_b, marker='o')
    plt.axhline(0, color='k', lw=1)
    plt.xlabel("Center Frequency [Hz]"); plt.ylabel("Attenuation [dB] (e - d)")
    plt.title(f"{title_prefix} 1/3-Octave Attenuation (negative is good)")
    plt.grid(True, which='both')

    # --- broadband attenuation (whole signal) ---
    rms = lambda v: np.sqrt(np.mean(v**2)+1e-18)
    att_db_bb = 20*np.log10(rms(e)/rms(d))
    print(f"Broadband attenuation (e vs d): {att_db_bb:.2f} dB (negative is good)")

    plt.show()
    return {"fc_list": fc_list, "Lb_d": Lb_d, "Lb_e": Lb_e, "atten_b": atten_b,
            "att_db_time": att_db_t, "t_time": t, "att_db_broadband": att_db_bb}

# =========================
# Top-level runner
# =========================
def run_anc_and_evaluate(path_to_wav,
                         save_error_wav,
                         fs_target=16000,
                         seconds=60,
                         Lw=512,
                         mu0=0.01,
                         eps=1e-6,
                         leak=1e-5,
                         scale_for_save=0.99,
                         make_plots=True,
                         seed=0):
    np.random.seed(seed)

    # --- load and resample ---
    x, fs = sf.read(path_to_wav)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if seconds is not None:
        x = x[:int(seconds*fs)]
    x, fs = resample_to(x, fs, fs_target)
    x = x.astype(np.float64)
    x = dc_cut(x, fs)

    # 最大振幅が 1 になるように正規化（ゼロ除算防止も兼ねて）
    peak = np.max(np.abs(x)) + 1e-12
    x = x / peak

    # --- build paths ---
    P = make_primary_ir(fs)
    S = make_secondary_ir(fs)
    S_hat = make_secondary_estimated_ir(S)

    # --- FX-LMS ---
    fx = fxlms_nlms_vector(x, P, S, S_hat, Lw=Lw, mu0=mu0, eps=eps, leak=leak)
    y, e, d = fx["y"], fx["e"], fx["d"]

    # --- optional: save error mic signal (observed sound) ---
    if save_error_wav is not None:
        save_error_wav_path = f"{path_to_wav}_{save_error_wav}"

        # 軽いスケーリング（クリップ予防）。研究ならそのままfloat保存でもOK。
        peak = np.max(np.abs(e)) + 1e-12
        s = e * (scale_for_save/peak if peak > 1.0 else 1.0)
        sf.write(save_error_wav_path, s.astype(np.float32), fs)
        print(f"Saved error signal (observed at mic) to: {save_error_wav_path}")

    # --- evaluate ---
    ev = evaluate_and_plot(d, e, fs, title_prefix="ANC (FXLMS)")

    return {
        "fs": fs, "x": x, "P": P, "S": S, "S_hat": S_hat,
        "y": y, "e": e, "d": d, "w": fx["w"], "evaluation": ev
    }


# usage:

res = run_anc_and_evaluate(path_to_wav="train.wav",
                            save_error_wav="error_at_mic.wav",
                          )
