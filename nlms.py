def fxlms_nlms_vector(x_ref, d_primary, s_true, s_used, Lw=512, mu0=0.2, eps=1e-6, leak=1e-5):
    """
    s_used に True S を入れれば『真の二次経路をそのまま使用』版になります。
    （もちろん別の Ŝ を入れれば従来の“推定版”にもなる）
    """
    N = len(x_ref)
    w = np.zeros(Lw)
    y = np.zeros(N)
    y_sec = np.zeros(N)
    e = np.zeros(N)

    # filtered-x 用の参照をベクトルで用意（x_ref * s_used）
    x_prefilt = np.convolve(x_ref, s_used, mode='full')[:N]

    x_buf  = np.zeros(Lw)  # 生の参照の遅延線（出力合成用）
    xf_buf = np.zeros(Lw)  # filtered-x の遅延線（更新用）
    for n in range(N):
        x_buf  = np.roll(x_buf, 1);  x_buf[0]  = x_ref[n]
        xf_buf = np.roll(xf_buf, 1); xf_buf[0] = x_prefilt[n]

        # 制御信号（スピーカ駆動）
        y[n] = np.dot(w, x_buf)

        # 二次経路を通った制御音（畳み込みを逐次計算）
        if n < len(s_true):
            y_sec[n] = np.dot(s_true[:n+1][::-1], y[:n+1])
        else:
            y_sec[n] = np.dot(s_true, y[n-len(s_true)+1:n+1])

        # 誤差
        e[n] = d_primary[n] + y_sec[n]

        # NLMS 更新（リーク付き）
        denom = eps + np.dot(xf_buf, xf_buf)
        mu = mu0 / denom
        w = (1.0 - leak) * w - mu * e[n] * xf_buf

    return y, e, w

# 使い方（run の中で差し替え）:
# d = np.convolve(x, P, mode='full')[:N]
# y, e, w = fxlms_nlms_vector(x, d, s_true=S, s_used=S, Lw=512, mu0=0.2)
