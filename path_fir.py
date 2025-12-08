# This cell provides a self-contained utility to verify the primary-path (P) impulse response
# by convolving it with an arbitrary audio file, then comparing waveforms and exporting the processed audio.
#
# How to use:
# 1) Put your input file path in `audio_path` below (WAV/AIFF/FLAC etc. supported by soundfile).
# 2) Run the cell. If the file isn't found, it will generate a synthetic demo tone/noise instead.
# 3) The processed file will be saved to /mnt/data/processed_primary_16k.wav (16 kHz mono).
#
# Notes:
# - The primary IR P(fs) is identical in structure to the one used in the ANC simulation (fractional delay + early reflections).
# - All plots follow the constraints: matplotlib only, one chart per figure, no explicit color setting.

import os
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, butter, filtfilt
import matplotlib.pyplot as plt

# ---------------------------
# Utility: fractional delay FIR (Lagrange)
# ---------------------------
def lagrange_frac_delay_taps(D, M=8):
    n = np.arange(M+1)
    h = np.ones(M+1)
    for k in range(M+1):
        for m in range(M+1):
            if m != k:
                h[k] *= (D - m) / (k - m)
    return h

def make_air_path_ir(distance_m, fs, tail_ms=32, add_lp=True, reflections=None):
    c = 343.0
    base_delay = distance_m / c * fs
    L = int(tail_ms * 1e-3 * fs)
    if L < 64: L = 64

    ir = np.zeros(L)
    d_int = int(np.floor(base_delay))
    d_frac = base_delay - d_int
    h_fd = lagrange_frac_delay_taps(d_frac, M=8)
    if d_int + len(h_fd) <= L:
        ir[d_int:d_int+len(h_fd)] += h_fd

    if add_lp:
        lp_len = max(5, int(0.2e-3 * fs))  # ~0.2 ms smoothing
        win = np.hanning(lp_len)
        win /= np.sum(win)
        ir = np.convolve(ir, win, mode='same')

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
    # Same design as in the simulation: distance ~ 0.80 m, with a couple of early reflections
    d_NE = 0.80  # meters
    reflections = [
        (1.6, 0.25),     # first reflection (~ round trip)
        (1.6*2, 0.12),   # second reflection
    ]
    ir = make_air_path_ir(d_NE, fs, tail_ms=32, add_lp=True, reflections=reflections)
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
    # Normalize to avoid clipping while preserving relative dynamics
    peak = np.max(np.abs(data)) + 1e-12
    y = data / max(1.0, peak)
    sf.write(path, y.astype(np.float32), fs)

def mag_spectrum_db(x, fs):
    w = np.hanning(len(x))
    X = np.fft.rfft(x * w)
    f = np.fft.rfftfreq(len(x), 1.0/fs)
    mag = 20.0 * np.log10(np.maximum(np.abs(X), 1e-12))
    return f, mag

# ---------------------------
# Main verification routine
# ---------------------------
def verify_primary_convolution(audio_path, seconds, fs_target, out_path):
    # 1) Load or synthesize audio
    if audio_path and os.path.exists(audio_path):
        x, fs = load_and_resample(audio_path, fs_target=fs_target)
        src_desc = f"Loaded file: {os.path.basename(audio_path)}"
    else:
        # Fallback: synthesize 20 s demo signal (tone sweep + gaussian noise)
        fs = fs_target
        T = 20 if seconds is None else max(1, int(seconds))
        t = np.arange(T * fs) / fs
        # chirp from 100 Hz to 3 kHz + pink-ish noise
        sweep = np.sin(2*np.pi*(100*t + (3000-100)/(2*T)*t**2))
        noise = np.random.randn(len(t))
        b, a = butter(1, 0.1, btype='lowpass')
        noise = filtfilt(b, a, noise)
        x = 0.6*sweep + 0.2*noise
        src_desc = "Generated demo signal (sweep + noise)"
    if seconds is not None:
        N = min(len(x), int(seconds*fs))
        x = x[:N]

    # Optional DC cut (keeps it consistent with the simulation preproc)
    x = dc_cut(x, fs)

    # 2) Build the primary-path IR P(fs) and convolve
    P = make_primary_ir(fs)
    y = np.convolve(x, P, mode='full')[:len(x)]

    # 3) Export processed audio
    save_wav(out_path, y, fs)

    # 4) Plots for verification
    # a) Time-domain (first 2 s or whole if shorter)
    Ns = min(len(x), 2*fs)
    t = np.arange(Ns) / fs
    plt.figure()
    plt.plot(t, x[:Ns], label="Original (resampled/DC-cut)")
    plt.plot(t, y[:Ns], label="Convolved (x * P)")
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")
    plt.title("Waveforms (first 2 s)")
    plt.legend()

    # b) Impulse response P[n]
    plt.figure()
    plt.plot(P)
    plt.xlabel("Sample index")
    plt.ylabel("Amplitude")
    plt.title("Primary Path Impulse Response P[n]")

    # c) Spectrum comparison (use first ~8 s or all if shorter)
    seg = min(len(x), 8*fs)
    f1, m_x = mag_spectrum_db(x[:seg], fs)
    f2, m_y = mag_spectrum_db(y[:seg], fs)
    plt.figure()
    plt.semilogx(f1, m_x, label="Original")
    plt.semilogx(f2, m_y, label="Convolved (x * P)")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Magnitude [dB]")
    plt.title("Spectra (first ~8 s)")
    plt.legend()

    # d) Print a few quick stats
    def rms(v): return float(np.sqrt(np.mean(v**2) + 1e-18))
    print("=== Verification Summary ===")
    print(src_desc)
    print(f"Sampling rate: {fs} Hz")
    print(f"Original length: {len(x)/fs:.2f} s")
    print(f"RMS (original):  {rms(x):.6f}")
    print(f"RMS (processed): {rms(y):.6f}")
    print(f"IR length (P):   {len(P)} samples")
    print(f"Output file: {out_path}")

    return out_path, P, x, y, fs

# ---------------------------
# Set your audio file path here (or leave None to use a synthetic demo)
# ---------------------------
audio_path = "wind.wav"  # e.g., "/mnt/data/your_audio.wav"
verify_primary_convolution(audio_path=audio_path, seconds=60, fs_target=16000, out_path=audio_path + "_FIR.wav")
plt.show()  # Show all plots at the end
