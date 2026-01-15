from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List, Tuple


# -----------------
# Run / IO
# -----------------

@dataclass(frozen=True)
class RunConfig:
    name: str
    results_root: str = "results"


@dataclass(frozen=True)
class ReferenceConfig:
    """Non-ideal reference signal settings."""
    enable: bool = False
    snr_db: float = 25.0
    extra_delay_ms: float = 0.0
    # None にできるようにしたい場合は Optional[Tuple[float,float]] に変更してください
    band: Tuple[float, float] = (30.0, 3000.0)


@dataclass(frozen=True)
class IOConfig:
    input_wav: str
    seconds: Optional[float] = None
    fs_target: int = 16000
    seed: int = 0
    save_error_wav: bool = True

    # Input source selection
    source: str = "wav"  # "wav" or "pink"
    pink_band: Tuple[float, float] = (30.0, 1500.0)
    pink_level: float = 0.8

    white_band: Tuple[float, float] = (30.0, 3000.0)
    white_level: float = 0.8

    # reference signal
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)


# -----------------
# Adaptive control
# -----------------

@dataclass(frozen=True)
class FXLMSConfig:
    Lw: int = 512
    mu0: float = 0.01
    eps: float = 1e-6
    leak: float = 1e-5
    clip_y: float = 1.0
    delta_max: float = 0.05


# -----------------
# Paths
# -----------------

@dataclass(frozen=True)
class PrimaryPathConfig:
    distance_m: float = 0.80
    tail_ms: float = 32.0
    reflections: List[Tuple[float, float]] = field(default_factory=list)  # [(extra_dist_m, gain), ...]


@dataclass(frozen=True)
class SecondaryRingConfig:
    offset_samples: int = 20
    length: int = 10
    gain: float = 0.05


@dataclass(frozen=True)
class SecondaryPathConfig:
    d_SE: float = 0.10
    impl_delay_ms: float = 1.5
    L: int = 256
    lp_ms: float = 0.15
    ring: SecondaryRingConfig = field(default_factory=SecondaryRingConfig)

    # optional early reflections for secondary path: [(extra_dist_m, gain), ...]
    reflections: List[Tuple[float, float]] = field(default_factory=list)


@dataclass(frozen=True)
class PathsConfig:
    primary: PrimaryPathConfig
    secondary: SecondaryPathConfig


# -----------------
# Secondary path identification
# -----------------

@dataclass(frozen=True)
class SecondaryIDConfig:
    enable: bool = True

    # NLMS identification params
    id_seconds: float = 1.5
    Lhat: int = 256
    mu_id: float = 0.2
    eps: float = 1e-6
    leak: float = 0.0

    snr_db: float = 35.0
    band: Tuple[float, float] = (30.0, 1800.0)  # Hz
    mild_nonlinear: float = 0.0


# -----------------
# Analysis
# -----------------

@dataclass(frozen=True)
class AnalysisConfig:
    make_plots: bool = True
    rmt_calib_plots: bool = False


# -----------------
# Geometry / RMT
# -----------------

@dataclass(frozen=True)
class GeometryConfig:
    secondary_source: Tuple[float, float]
    monitor1: Tuple[float, float]
    monitor2: Tuple[float, float]

    # ★フィルタ更新に使う「誤差マイク」（= update_mic の正式名称）
    #   - RMT=true  : 推定誤差 e_hat を作って更新する点（teacher/target for observation filters もここ）
    #   - RMT=false : 実誤差 e をそのまま使って更新する点
    error_mic: Tuple[float, float]

    # ★制御したい「目的点」（評価点）
    #   - ここは更新には使わず、性能評価（真の音圧）に使う
    target_point: Tuple[float, float]

    # primary noise source position
    primary_source: Tuple[float, float]

    # reference mic location (optional)
    reference_mic: Optional[Tuple[float, float]] = None


@dataclass(frozen=True)
class RMTCalibConfig:
    seconds: float = 2.0
    u_band: Tuple[float, float] = (30.0, 1800.0)
    u_level: float = 0.8


@dataclass(frozen=True)
class RMTConfig:
    enable: bool = True
    J: int = 128
    beta: float = 1e-3
    model_delay_ms: float = 0.7
    calib: RMTCalibConfig = field(default_factory=RMTCalibConfig)


# -----------------
# Experiment
# -----------------

@dataclass(frozen=True)
class ExperimentConfig:
    run: RunConfig
    io: IOConfig
    fxlms: FXLMSConfig
    paths: PathsConfig
    secondary_id: SecondaryIDConfig
    analysis: AnalysisConfig
    geometry: GeometryConfig
    rmt: RMTConfig
