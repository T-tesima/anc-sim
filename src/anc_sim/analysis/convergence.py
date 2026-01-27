# src/anc_sim/analysis/convergence.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List, Tuple

import numpy as np


@dataclass
class ConvergenceDecision:
    is_converged: bool
    median_att_db: float
    improve_db: float
    t_now: float
    t_converged: Optional[float]


class ConvergenceTracker:
    """
    収束判定（2指標）:
      - median_att_db: 直近 median_window_sec の attenuation(dB) の中央値
      - improve_db: (median_now - median_initial_after_switch)
        ※良い方向は「より負」なので improve_db が負になる。閾値は -improve_db_threshold 以下で合格。

    判定条件（両方）:
      1) median_att_db <= median_db_threshold
      2) improve_db <= -improve_db_threshold
    """

    def __init__(
        self,
        fs: int,
        win_sec: float,
        hop_sec: float,
        median_window_sec: float,
        initial_window_sec: float,
        min_check_after_switch_sec: float,
        median_db_threshold: float,
        improve_db_threshold: float,
    ) -> None:
        self.fs = int(fs)
        self.win_samp = max(8, int(round(win_sec * fs)))
        self.hop_samp = max(1, int(round(hop_sec * fs)))

        self.median_window_frames = max(1, int(round(median_window_sec / hop_sec)))
        self.initial_window_frames = max(1, int(round(initial_window_sec / hop_sec)))
        self.min_check_after_switch_sec = float(min_check_after_switch_sec)

        self.median_db_threshold = float(median_db_threshold)
        self.improve_db_threshold = float(improve_db_threshold)

        self._reset_segment(0)

    def _reset_segment(self, start_sample: int) -> None:
        self.seg_start_sample = int(start_sample)
        self.t_converged: Optional[float] = None
        self.att_db_series: List[float] = []
        self.t_series: List[float] = []
        self.initial_median_att_db: Optional[float] = None

    def start_new_segment(self, start_sample: int) -> None:
        self._reset_segment(start_sample)

    def update_if_hop(
        self,
        n: int,
        d: np.ndarray,
        e: np.ndarray,
    ) -> Optional[ConvergenceDecision]:
        """
        n: current sample index (inclusive)
        d,e: full arrays (length N) (we look at window ending at n)
        """
        if n < self.win_samp:
            return None
        if (n % self.hop_samp) != 0:
            return None

        seg_elapsed_sec = (n - self.seg_start_sample) / self.fs
        t_now = n / self.fs

        # compute RMS in last win_samp samples
        d_win = d[n - self.win_samp : n]
        e_win = e[n - self.win_samp : n]
        rd = float(np.sqrt(np.mean(d_win * d_win) + 1e-18))
        re = float(np.sqrt(np.mean(e_win * e_win) + 1e-18))
        att_db = 20.0 * np.log10((re + 1e-18) / (rd + 1e-18))  # negative is good

        self.att_db_series.append(float(att_db))
        self.t_series.append(float(t_now))

        # initial median (after switch)
        if self.initial_median_att_db is None and len(self.att_db_series) >= self.initial_window_frames:
            self.initial_median_att_db = float(np.median(self.att_db_series[: self.initial_window_frames]))

        # not enough info yet
        if len(self.att_db_series) < self.median_window_frames:
            return ConvergenceDecision(
                is_converged=False,
                median_att_db=float(np.median(self.att_db_series)),
                improve_db=0.0 if self.initial_median_att_db is None else float(np.median(self.att_db_series)) - self.initial_median_att_db,
                t_now=t_now,
                t_converged=self.t_converged,
            )

        # median on last window
        recent = self.att_db_series[-self.median_window_frames :]
        median_att = float(np.median(recent))

        # improvement
        if self.initial_median_att_db is None:
            improve_db = 0.0
        else:
            improve_db = float(median_att - self.initial_median_att_db)  # negative = improved

        # check
        ok_time = seg_elapsed_sec >= self.min_check_after_switch_sec
        ok_median = median_att <= self.median_db_threshold
        ok_improve = improve_db <= (-self.improve_db_threshold)

        is_conv = bool(ok_time and ok_median and ok_improve)

        if is_conv and self.t_converged is None:
            self.t_converged = t_now

        return ConvergenceDecision(
            is_converged=is_conv,
            median_att_db=median_att,
            improve_db=improve_db,
            t_now=t_now,
            t_converged=self.t_converged,
        )
