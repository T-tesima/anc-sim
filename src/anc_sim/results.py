from __future__ import annotations

from dataclasses import is_dataclass, asdict
from pathlib import Path
from datetime import datetime
import json
import re
import shutil
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt


def _slug(s: str) -> str:
    s = s.strip().replace(" ", "_")
    s = re.sub(r"[^A-Za-z0-9_\-\.]+", "", s)
    return s[:80] if len(s) > 80 else s


def _format_error_mic_positions(positions: Iterable[Tuple[float, float]]) -> str:
    parts = []
    for x, y in positions:
        parts.append(f"[{x:.2f}, {y:.2f}]")
    return ", ".join(parts) if parts else "[]"


def make_run_dir(results_root: str | Path,
                 condition_name: str,
                 seed: int,
                 error_mic_positions: Iterable[Tuple[float, float]] | None = None) -> Path:
    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%m%d_%H%M")
    pos_str = _format_error_mic_positions(error_mic_positions or [])
    run_id = f"{ts}_{pos_str}"

    run_dir = results_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def save_config_files(run_dir: Path,
                      cfg_obj: Any,
                      config_yaml_path: Path | None = None) -> None:
    # 1) YAMLコピー（最強の再現性）
    if config_yaml_path is not None and config_yaml_path.exists():
        shutil.copy2(config_yaml_path, run_dir / "config.yaml")

    # 2) JSON化（diffしやすい）
    if is_dataclass(cfg_obj):
        d = asdict(cfg_obj)
    elif isinstance(cfg_obj, dict):
        d = cfg_obj
    else:
        d = {"config_repr": repr(cfg_obj)}

    with (run_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2, sort_keys=True)


def save_arrays_npz(run_dir: Path, arrays: Dict[str, np.ndarray]) -> None:
    np.savez_compressed(run_dir / "arrays.npz", **arrays)


def save_wav(run_dir: Path, filename: str, sig: np.ndarray, fs: int,
             scale_for_save: float = 0.99) -> Path:
    path = run_dir / filename
    sig = sig.astype(np.float64)

    peak = float(np.max(np.abs(sig)) + 1e-12)
    if peak > 1.0:
        sig = sig * (scale_for_save / peak)

    sf.write(str(path), sig.astype(np.float32), fs)
    return path


def save_all_figures(run_dir: Path, prefix: str = "fig", dpi: int = 200) -> None:
    for num in plt.get_fignums():
        fig = plt.figure(num)
        fig.savefig(run_dir / f"{prefix}_{num:02d}.png", dpi=dpi, bbox_inches="tight")
