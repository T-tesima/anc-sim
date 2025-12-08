import os
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, butter, filtfilt
import matplotlib.pyplot as plt

# ---------- Utilities (same style as primary-path checker) ----------

def lagrange_frac_delay_taps(D, M=8):
    n = np.arange(M+1)
    h = np.ones(M+1)
    for k in range(M+1):
        for m in range(M+1):
            if m != k:
                h[k] *= (D - m) / (k - m)
    return h

def make_secondary_ir(fs):
    """
    二次経路IR S[n]（制御スピーカー→誤差マイク）
    - d_SE = 0.10 m（音響遅延）
    - 実装遅延 ~1.5 ms を仮定
    - 短いLP + 小さなリングで「現実っぽく」色付け
    """
    d_SE = 0.10   # meters
    c = 343.0
    acoustic_delay = d_SE / c * fs  # ≈ 4〜5 samples

    impl_delay_samples = int(round(0.0015 * fs))  # ~1.5ms implementation latency
    total_delay = acoustic_delay + impl_delay_samples

    L = 256
    ir = np.zeros(L)
    d_int = int(np.floor(total_delay))
    d_frac = total_delay - d_int
    h_fd = lagrange_frac_delay_taps(d_frac, M=8)
    if d_int + len(h_fd) <= L:
        ir[d_int:d_int+len(h_fd)] += h_fd

    # 軽いLP（移動平均的なスムージング）
    lp_len = max(5, int(0.15e-3 * fs))
    win = np.hanning(lp_len)
    win /= np.sum(win)
    ir = np.convolve(ir, win, mode='same')

    # 小さなリング（エンクロージャ共振のような見た目）
    ring = np.zeros(L)
    k0 = min(L-1, d_int + 20)
    if k0 + 10 < L:
        ring[k0:k0+10] = np.hanning(10) * 0.05
        ir += ring

    ir *= 0.8
    return ir

def dc_cut(sig, fs, fc=20.0):
    b, a = butter(2, fc/(fs/2), btype='highpass')
    return filtfilt(b, a, sig)

def ensure_mono(x):
    if x.ndim == 1:
        return x
    return x.mean(axis=1)

def load_and_resample(path, fs_target=16000):
    x, fs = sf.read(path, always_2d=False)
    x = ensure_mono(x).astype(np.float64)
    if fs != fs_target:
        from math import gcd
        g = gcd(fs, fs_target)
        up = fs_target // g
        down = fs // g
        x = resample_poly(x, up, down)
        fs = fs_target
    return x, fs

def save_wav(path, data, fs):
    peak = np.max(np.abs(data)) + 1e-12
    y = data / max(1.0, peak)
    sf.write(path, y.astype(np.float32), fs)

def mag_spectrum_db(x, fs):
    w = np.hanning(len(x))
    X = np.fft.rfft(x * w)
    f = np.fft.rfftfreq(len(x), 1.0/fs)
    mag = 20.0 * np.log10(np.maximum(np.abs(X), 1e-12))
    return f, mag

# ---------- Secondary-path verification ----------

def verify_secondary_convolution(audio_path=None, seconds=None, fs_target=16000, out_path=None):
    # 1) Load or synthesize audio
    if audio_path and os.path.exists(audio_path):
        x, fs = load_and_resample(audio_path, fs_target=fs_target)
        src_desc = f"Loaded file: {os.path.basename(audio_path)}"
    else:
        # fallback: synthetic demo
        fs = fs_target
        T = 20 if seconds is None else max(1, int(seconds))
        t = np.arange(T * fs) / fs
        sweep = np.sin(2*np.pi*(100*t + (3000-100)/(2*T)*t**2))
        noise = np.random.randn(len(t))
        b, a = butter(1, 0.1, btype='lowpass')
        noise = filtfilt(b, a, noise)
        x = 0.6*sweep + 0.2*noise
        src_desc = "Generated demo signal (sweep + noise)"
    if seconds is not None:
        N = min(len(x), int(seconds*fs))
        x = x[:N]

    x = dc_cut(x, fs)

    # 2) Build secondary-path IR S(fs) and convolve
    S = make_secondary_ir(fs)
    y = np.convolve(x, S, mode='full')[:len(x)]

    # 3) Export processed audio
    save_wav(out_path, y, fs)

    # 4) Plots
    Ns = min(len(x), 2*fs)
    t = np.arange(Ns) / fs
    plt.figure()
    plt.plot(t, x[:Ns], label="Original (resampled/DC-cut)")
    plt.plot(t, y[:Ns], label="Convolved (x * S)")
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")
    plt.title("Waveforms via Secondary Path S (first 2 s)")
    plt.legend()

    plt.figure()
    plt.plot(S)
    plt.xlabel("Sample index")
    plt.ylabel("Amplitude")
    plt.title("Secondary Path Impulse Response S[n]")

    seg = min(len(x), 8*fs)
    f1, m_x = mag_spectrum_db(x[:seg], fs)
    f2, m_y = mag_spectrum_db(y[:seg], fs)
    plt.figure()
    plt.semilogx(f1, m_x, label="Original")
    plt.semilogx(f2, m_y, label="Convolved (x * S)")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Magnitude [dB]")
    plt.title("Spectra via Secondary Path S (first ~8 s)")
    plt.legend()

    def rms(v): return float(np.sqrt(np.mean(v**2) + 1e-18))
    print("=== Secondary Path Verification Summary ===")
    print(src_desc)
    print(f"Sampling rate: {fs} Hz")
    print(f"Original length: {len(x)/fs:.2f} s")
    print(f"RMS (original):  {rms(x):.6f}")
    print(f"RMS (processed): {rms(y):.6f}")
    print(f"IR length (S):   {len(S)} samples")
    print(f"Output file: {out_path}")

    return out_path, S, x, y, fs

# Run once with a demo signal (you can set audio_path to your own file path)
audio_path = "wind.wav"  # e.g., "/mnt/data/your_audio.wav"
verify_secondary_convolution(audio_path=audio_path, seconds=60, fs_target=16000, out_path=audio_path + "_SIR.wav")
plt.show()  # Show all plots at the end
