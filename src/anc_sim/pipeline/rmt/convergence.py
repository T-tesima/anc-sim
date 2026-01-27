# src/anc_sim/pipeline/rmt/convergence.py
from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ConvergenceParamsA:
    # RMS計算窓/ホップ
    rms_win_seconds: float = 0.20
    rms_hop_seconds: float = 0.02

    # “最終値推定”に使う末尾区間
    tail_seconds: float = 5.0

    # A: final ± delta_db に hold_seconds 滞在
    delta_db: float = 1.0
    hold_seconds: float = 1.0

    # 収束後さらに待つ（要件: 10秒）
    post_settle_seconds: float = 10.0


class OnlineConvergenceA:
    """
    Online convergence detector for:
      "stay within final_value ± delta_db for hold_seconds"

    final_value ≈ median(RMS_dB over last tail_seconds).
    """
    def __init__(self, fs: int, p: ConvergenceParamsA):
        self.fs = int(fs)
        self.p = p

        self.W = max(2, int(round(self.p.rms_win_seconds * self.fs)))
        self.H = max(1, int(round(self.p.rms_hop_seconds * self.fs)))

        self.tail_frames = max(1, int(round(self.p.tail_seconds / self.p.rms_hop_seconds)))
        self.hold_frames = max(1, int(round(self.p.hold_seconds / self.p.rms_hop_seconds)))
        self.post_samples = max(0, int(round(self.p.post_settle_seconds * self.fs)))

        self._buf = np.zeros(self.W, dtype=np.float64)
        self._buf_i = 0
        self._filled = 0

        self._tail = deque(maxlen=self.tail_frames)
        self._hold = 0

        self.converged: bool = False
        self.conv_sample: Optional[int] = None

    def reset(self) -> None:
        self._buf[:] = 0.0
        self._buf_i = 0
        self._filled = 0
        self._tail.clear()
        self._hold = 0
        self.converged = False
        self.conv_sample = None

    def update(self, n: int, e_true_n: float) -> Optional[float]:
        """
        Feed 1 sample. Returns RMS(dB) at hop instants; otherwise None.
        """
        self._buf[self._buf_i] = float(e_true_n)
        self._buf_i = (self._buf_i + 1) % self.W
        self._filled = min(self.W, self._filled + 1)
        if self._filled < self.W:
            return None

        if (n % self.H) != 0:
            return None

        rms = float(np.sqrt(np.mean(self._buf * self._buf) + 1e-18))
        rms_db = 20.0 * np.log10(rms + 1e-12)
        self._tail.append(rms_db)

        if len(self._tail) >= self.tail_frames:
            med = float(np.median(np.array(self._tail, dtype=np.float64)))

            if rms_db <= med + float(self.p.delta_db):
                self._hold += 1
            else:
                self._hold = 0

            if (not self.converged) and (self._hold >= self.hold_frames):
                self.converged = True
                self.conv_sample = n

        return rms_db

    def ready_to_switch(self, n: int) -> bool:
        if (not self.converged) or (self.conv_sample is None):
            return False
        return (n - self.conv_sample) >= self.post_samples
