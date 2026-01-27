# src/anc_sim/pipeline/rmt/types.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, List, Dict, Any
import numpy as np


@dataclass(frozen=True)
class ErrorMicModel:
    """error_mic位置依存のモデル一式"""
    err_xy: Tuple[float, float]
    P_e: np.ndarray
    G_e: np.ndarray
    Ghat_e: np.ndarray
    o1: np.ndarray
    o2: np.ndarray


@dataclass(frozen=True)
class FixedMonitorPack:
    """monitor系は位置で変えない前提の固定パック"""
    P_m1: np.ndarray
    P_m2: np.ndarray
    G_m1: np.ndarray
    G_m2: np.ndarray
    Ghat_m1: np.ndarray
    Ghat_m2: np.ndarray
    model_delay_samp: int


@dataclass(frozen=True)
class PrecomputeResult:
    models: List[ErrorMicModel]
    fixed: FixedMonitorPack
    diag: Dict[str, Any]


@dataclass(frozen=True)
class ErrorMicSchedule:
    """
    mode:
      - "fixed"          : dwell_secondsで切替
      - "converged_plus" : 収束(A) + post_settle_secondsで切替
    """
    positions: List[Tuple[float, float]]
    mode: str
    dwell_seconds: float
    conv_params: Dict[str, float]
