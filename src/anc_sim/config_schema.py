from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Literal

# -----------------
# Run / IO
# -----------------

@dataclass(frozen=True)
class RunConfig:
    name: str
    results_root: str = "results"


@dataclass(frozen=True)
class ReferenceConfig:
    enable: bool = False
    snr_db: float = 25.0
    extra_delay_ms: float = 0.0
    band: Optional[Tuple[float, float]] = (30.0, 3000.0)


@dataclass(frozen=True)
class IOConfig:
    input_wav: str
    seconds: Optional[float] = None
    fs_target: int = 16000
    seed: int = 0
    save_error_wav: bool = True

    source: str = "wav"  # "wav" / "pink" / "white"
    pink_band: Tuple[float, float] = (30.0, 1500.0)
    pink_level: float = 0.8
    white_band: Tuple[float, float] = (30.0, 3000.0)
    white_level: float = 0.8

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
    reflections: List[Tuple[float, float]] = field(default_factory=list)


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
    id_seconds: float = 1.5
    Lhat: int = 256
    mu_id: float = 0.2
    eps: float = 1e-6
    leak: float = 0.0
    snr_db: float = 35.0
    band: Tuple[float, float] = (30.0, 1800.0)
    mild_nonlinear: float = 0.0


# -----------------
# Analysis
# -----------------

@dataclass(frozen=True)
class AnalysisConfig:
    make_plots: bool = True
    rmt_calib_plots: bool = False


# -----------------
# Geometry schedule
# -----------------

ScheduleMode = Literal["fixed", "converged_plus"]

@dataclass(frozen=True)
class ErrorMicScheduleConfig:
    enable: bool = False
    mode: ScheduleMode = "fixed"

    # fixed mode
    dwell_seconds: float = 20.0

    # converged_plus mode
    post_settle_seconds: float = 10.0

    # convergence criterion (A)
    delta_db: float = 1.0
    hold_seconds: float = 1.0
    tail_seconds: float = 5.0
    rms_win_seconds: float = 0.20
    rms_hop_seconds: float = 0.02

    # positions
    positions: List[Tuple[float, float]] = field(default_factory=list)


# -----------------
# Geometry / RMT
# -----------------

@dataclass(frozen=True)
class GeometryConfig:
    secondary_source: Tuple[float, float]
    monitor1: Tuple[float, float]
    monitor2: Tuple[float, float]
    error_mic: Tuple[float, float]
    primary_source: Tuple[float, float]
    reference_mic: Optional[Tuple[float, float]] = None

    error_mic_schedule: ErrorMicScheduleConfig = field(default_factory=ErrorMicScheduleConfig)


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
