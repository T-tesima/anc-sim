from __future__ import annotations
import numpy as np


def _make_multisine(
    fs: int,
    N: int,
    fmin: float,
    fmax: float,
    df_hz: float,
    rng: np.random.Generator,
    phase_mode: str = "random",
    amplitude_shape: str = "flat",
) -> tuple[np.ndarray, np.ndarray]:
    """
    周期マルチサイン u[n] を生成（Nサンプルで周期）
    - 励振周波数は FFT bin に厳密に乗るように df_hz を使って配置
    - phase_mode: "random" (基本) / "schroeder" (ピーク低めになりやすい)
    - amplitude_shape: "flat" / "pinkish"（低域を少し強め）
    Returns:
      u: time signal (length N)
      bins: excited FFT bin indices
    """
    kmin = int(np.ceil(fmin / fs * N))
    kmax = int(np.floor(fmax / fs * N))
    if kmax <= kmin + 1:
        raise ValueError("Band too narrow or N too small for the requested fmin/fmax.")

    # df_hz に合わせて bin を間引き（実測で「線スペクトル」を置く感じ）
    # df_hz が 0 のときは全bin励振
    if df_hz is None or df_hz <= 0:
        bins = np.arange(kmin, kmax + 1, dtype=int)
    else:
        step = max(1, int(round(df_hz / (fs / N))))
        bins = np.arange(kmin, kmax + 1, step, dtype=int)

    # 振幅（周波数ごと）
    if amplitude_shape == "flat":
        A = np.ones_like(bins, dtype=np.float64)
    elif amplitude_shape == "pinkish":
        # 低域をやや強め（1/sqrt(f)）
        freqs = bins * fs / N
        A = 1.0 / np.sqrt(np.maximum(freqs, 1e-6))
        A /= np.max(A)
    else:
        raise ValueError("amplitude_shape must be 'flat' or 'pinkish'.")

    # 位相
    if phase_mode == "random":
        phi = rng.uniform(0, 2*np.pi, size=len(bins))
    elif phase_mode == "schroeder":
        # Schroeder位相（経験的に crest factor が下がりやすい）
        # phi_k = -pi * k*(k-1)/M
        M = len(bins)
        m = np.arange(M)
        phi = -np.pi * m * (m - 1) / max(M, 1)
    else:
        raise ValueError("phase_mode must be 'random' or 'schroeder'.")

    n = np.arange(N, dtype=np.float64)
    u = np.zeros(N, dtype=np.float64)

    # 正弦の和（振幅Aと位相phi）
    for k, Ak, ph in zip(bins, A, phi):
        u += Ak * np.sin(2*np.pi * k * n / N + ph)

    # 正規化（ピークを1程度に）
    u /= (np.max(np.abs(u)) + 1e-12)
    return u, bins


def _apply_bandpass_like_drive_chain(
    u: np.ndarray,
    drive_gain: float,
    rng: np.random.Generator,
    jitter_frac: float,
    jitter_int_choices: list[int] | None,
) -> np.ndarray:
    """
    実測っぽい「駆動系・同期ズレ」を u 側に入れる（推定器が見ている入力にズレがある想定）
    - 分数サンプル jitter（簡易近似）
    - 整数サンプル jitter
    """
    u_use = u.astype(np.float64) * float(drive_gain)

    # 分数ジッタ（簡易）：0～jitter_fracサンプル程度の移動を“近似”
    if jitter_frac and jitter_frac > 0:
        Dj = rng.uniform(-abs(jitter_frac), abs(jitter_frac))
        # ここは簡易。厳密には分数遅延FIRをかけるのが理想だが、
        # FRF推定では「微小位相ズレ」が目的なので簡易で十分リアルに効く
        if Dj > 0:
            # 少し遅らせる
            shift = int(np.floor(Dj))
            if shift > 0:
                u_use = np.concatenate([np.zeros(shift), u_use[:-shift]])
        elif Dj < 0:
            # 少し進める
            shift = int(np.floor(-Dj))
            if shift > 0:
                u_use = np.concatenate([u_use[shift:], np.zeros(shift)])

    # 整数ジッタ
    if jitter_int_choices:
        dint = int(rng.choice(jitter_int_choices))
        if dint > 0:
            u_use = np.concatenate([np.zeros(dint), u_use[:-dint]])
        elif dint < 0:
            u_use = np.concatenate([u_use[-dint:], np.zeros(-dint)])

    return u_use


def identify_secondary_path_multisine(
    true_s: np.ndarray,
    fs: int,
    Lhat: int = 256,
    id_seconds: float = 2.0,
    band: tuple[float, float] = (30.0, 1800.0),
    df_hz: float = 5.0,
    n_avg: int = 4,
    phase_mode: str = "random",      # "random" or "schroeder"
    amplitude_shape: str = "flat",   # "flat" or "pinkish"
    drive_gain: float = 0.8,
    snr_db: float = 30.0,
    mild_nonlinear: float = 0.01,
    mic_noise_floor: float = 0.0,
    jitter_frac: float = 0.2,
    jitter_int_choices: list[int] | None = None,
    regularize: float = 1e-8,
    seed: int | None = None,
) -> np.ndarray:
    """
    マルチサイン「実測」っぽい二次経路同定：
      1) Nサンプル周期のマルチサインを生成（FFT bin整合）
      2) 何周期か再生 → マイクで観測（true_s*drive + 雑音 + 軽い非線形）
      3) 周期ごとに FFT → 励振binだけ FRF H=Y/U を推定
      4) 平均化（coherent averaging）でSNR改善
      5) H(ω) をHermitian対称にして IFFT → IR化 → 窓で整形 → Lhatへ

    ※「同定のリアルさ」の核は
      - 周期信号
      - bin整合
      - 平均化
      - FRF→IFFT
      - ノイズ/歪み/同期ズレ
      です。
    """
    rng = np.random.default_rng(seed)
    if jitter_int_choices is None:
        jitter_int_choices = [-2, -1, 0, 1, 2]

    fmin, fmax = float(band[0]), float(band[1])
    Nid = max(int(id_seconds * fs), 1)

    # 1) 周期長 N：平均化のため 1周期を確保しつつ、id_seconds内で n_avg回は取れるように
    # まずは「2の冪」に近い長さに寄せると FFT が扱いやすい（必須ではない）
    # ここでは単純に「N = floor(Nid / n_avg)」を周期として使う
    N = max(256, (Nid // max(1, int(n_avg))))
    # あまり小さいと低周波binが粗いので、最低でも ~1秒相当を推奨
    # ただしid_secondsが短い時は仕方ない
    N = int(N)

    # 2) 1周期 u を生成（bin整合）
    u_one, bins = _make_multisine(
        fs=fs, N=N, fmin=fmin, fmax=fmax, df_hz=df_hz,
        rng=rng, phase_mode=phase_mode, amplitude_shape=amplitude_shape
    )

    # 3) n_avg周期分だけ作って「再生」
    # 実測っぽく：駆動側に gain やジッタを入れた u_use を使う（推定器が把握してる入力に誤差がある想定）
    # ただし FRF推定では「Uは推定器が記録したもの」を使うので、u_use をそのままUに使うのが自然
    U_acc = np.zeros(N, dtype=np.complex128)
    Y_acc = np.zeros(N, dtype=np.complex128)

    # 観測ノイズ設定（SNR）
    # まず1周期の理想出力を作ってパワーを見積もる
    u_drive_ideal = _apply_bandpass_like_drive_chain(
        u_one, drive_gain=drive_gain, rng=rng,
        jitter_frac=0.0, jitter_int_choices=None
    )
    y_ideal = np.convolve(u_drive_ideal, true_s, mode="full")[:N]
    sig_pow = float(np.mean(y_ideal**2) + 1e-18)
    snr_lin = 10.0 ** (float(snr_db) / 10.0)
    noise_pow = sig_pow / snr_lin

    for _ in range(int(n_avg)):
        # 実測風：周期ごとに少し駆動が変わる（gainやジッタ）
        # gainゆらぎ（±5%程度）
        g = float(drive_gain) * (1.0 + rng.uniform(-0.05, 0.05))
        u_use = _apply_bandpass_like_drive_chain(
            u_one, drive_gain=g, rng=rng,
            jitter_frac=jitter_frac, jitter_int_choices=jitter_int_choices
        )

        # マイク観測：y = S_true*u + noise + (mild nonlinearity) + mic floor
        y = np.convolve(u_use, true_s, mode="full")[:N]
        if mild_nonlinear and mild_nonlinear > 0:
            y = y + float(mild_nonlinear) * (y ** 3)

        v = rng.standard_normal(N) * np.sqrt(noise_pow)
        if mic_noise_floor and mic_noise_floor > 0:
            v = v + rng.standard_normal(N) * float(mic_noise_floor)

        y_obs = y + v

        # 窓（周期同期が前提なので矩形でも良いが、現実風に軽く窓をかける）
        w = np.hanning(N).astype(np.float64)
        u_w = u_use * w
        y_w = y_obs * w

        U = np.fft.rfft(u_w)
        Y = np.fft.rfft(y_w)

        # 平均化（coherent averaging）
        U_acc += U
        Y_acc += Y

    U_mean = U_acc / max(1, int(n_avg))
    Y_mean = Y_acc / max(1, int(n_avg))

    # 4) FRF推定：励振binのみ H=Y/U を計算（それ以外は0）
    # rfftなのでbinは 0..N/2
    H = np.zeros_like(U_mean, dtype=np.complex128)

    # 正則化（Uが小さい時の暴れ防止）
    reg = float(regularize)

    for k in bins:
        if 0 <= k < len(H):
            denom = (np.abs(U_mean[k])**2 + reg)
            H[k] = Y_mean[k] * np.conj(U_mean[k]) / denom  # cross-power/auto-power（安定）

    # 5) IFFTでIR化
    h_full = np.fft.irfft(H, n=N).astype(np.float64)

    # 実測のIRっぽく整形：先頭付近を残し、後半はテーパ（窓）で落とす
    # ここは「測定後に窓掛けして因果っぽくする」イメージ
    taper = np.hanning(min(N, max(16, 2*Lhat))).astype(np.float64)
    h_full[:len(taper)] *= taper

    # 最終的に Lhat に切り出し（因果IRとして扱う）
    h_hat = h_full[:int(Lhat)].copy()

    # 余計なDC成分を抑える軽い整形（任意）
    # h_hat -= np.mean(h_hat[:max(1, Lhat//16)])

    return h_hat
