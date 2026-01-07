from __future__ import annotations
import numpy as np

def _build_tap_matrix(x: np.ndarray, J: int) -> np.ndarray:
    """
    X[n] = [x[n], x[n-1], ..., x[n-J+1]] を行として積む
    shape: (N-J+1, J)
    """
    N = len(x)
    T = N - J + 1
    X = np.zeros((T, J), dtype=np.float64)
    for i in range(T):
        n = i + J - 1
        X[i, :] = x[n - np.arange(J)]
    return X

def fit_observation_filters_ridge(dm1: np.ndarray,
                                 dm2: np.ndarray,
                                 de: np.ndarray,
                                 J: int,
                                 beta: float,
                                 model_delay_samples: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """
    dm1, dm2 -> (delayed) de を最小二乗 + ridge で解いて o1,o2 を返す。
    model_delay_samples > 0 のとき、ターゲットdeを遅らせて因果性を確保する（論文のモデリング遅延の考え方）。
    """
    dm1 = dm1.astype(np.float64)
    dm2 = dm2.astype(np.float64)
    de = de.astype(np.float64)

    if model_delay_samples > 0:
        de_t = np.concatenate([np.zeros(model_delay_samples), de[:-model_delay_samples]])
    else:
        de_t = de.copy()

    # tap matrices
    X1 = _build_tap_matrix(dm1, J)
    X2 = _build_tap_matrix(dm2, J)

    # align target
    T = X1.shape[0]
    y = de_t[J-1:J-1+T].reshape(-1, 1)

    # concatenate: [X1 X2]
    X = np.concatenate([X1, X2], axis=1)  # (T, 2J)

    # ridge solution: (X^T X + beta I) w = X^T y
    XtX = X.T @ X
    reg = beta * np.eye(XtX.shape[0], dtype=np.float64)
    w = np.linalg.solve(XtX + reg, X.T @ y).reshape(-1)

    o1 = w[:J].copy()
    o2 = w[J:].copy()
    return o1, o2

def apply_observation_filters(o1: np.ndarray,
                              o2: np.ndarray,
                              dm1: np.ndarray,
                              dm2: np.ndarray) -> np.ndarray:
    """
    de_hat = o1*dm1 + o2*dm2 (FIR convolution)
    """
    de1 = np.convolve(dm1, o1, mode="full")[:len(dm1)]
    de2 = np.convolve(dm2, o2, mode="full")[:len(dm2)]
    return de1 + de2
