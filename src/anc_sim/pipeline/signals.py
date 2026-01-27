from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

from anc_sim.config_schema import ExperimentConfig
from anc_sim.utils.audio_io import load_wav
from anc_sim.dsp.preprocess import resample_to, dc_cut, peak_normalize
from anc_sim.dsp.noise import generate_band_limited_pink, generate_band_limited_white


def build_input_signal(cfg: ExperimentConfig, config_path: Path) -> Tuple[np.ndarray, int]:
    """cfg.io.source に応じて入力信号を作る。
      - "wav": inputs/ から wav を読む
      - "pink": バンド制限ピンク
      - "white": バンド制限ホワイト
    """
    src = str(getattr(cfg.io, "source", "wav")).lower()

    # pink
    if src == "pink":
        fs = int(cfg.io.fs_target)
        seconds = float(cfg.io.seconds) if cfg.io.seconds is not None else 60.0
        band = getattr(cfg.io, "pink_band", (30.0, 1500.0))
        level = float(getattr(cfg.io, "pink_level", 0.8))
        x = generate_band_limited_pink(
            fs=fs, seconds=seconds, band=band, seed=int(cfg.io.seed), level=level
        )
        x = dc_cut(x, fs)
        x = peak_normalize(x)
        return x, fs

    # white
    if src == "white":
        fs = int(cfg.io.fs_target)
        seconds = float(cfg.io.seconds) if cfg.io.seconds is not None else 60.0
        band = getattr(cfg.io, "white_band", (30.0, 3000.0))
        level = float(getattr(cfg.io, "white_level", 0.8))
        x = generate_band_limited_white(
            fs=fs, seconds=seconds, band=band, seed=int(cfg.io.seed), level=level
        )
        x = dc_cut(x, fs)
        x = peak_normalize(x)
        return x, fs

    # wav
    inputs_dir = (config_path.parent / "inputs").resolve()
    wav_path = (inputs_dir / cfg.io.input_wav).resolve()
    x, fs = load_wav(str(wav_path))

    if cfg.io.seconds is not None:
        x = x[: int(cfg.io.seconds * fs)]

    x, fs = resample_to(x, fs, cfg.io.fs_target)
    x = dc_cut(x, fs)
    x = peak_normalize(x)
    return x, fs
