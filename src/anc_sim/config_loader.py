from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Tuple, List

import yaml

from anc_sim.config_schema import (
    ExperimentConfig, RunConfig, IOConfig, FXLMSConfig,
    PrimaryPathConfig, SecondaryPathConfig, SecondaryRingConfig, PathsConfig,
    SecondaryIDConfig, AnalysisConfig
)


def _require(d: Dict[str, Any], key: str) -> Any:
    if key not in d:
        raise KeyError(f"Missing required config key: {key}")
    return d[key]


def load_experiment_config(config_path: str | Path) -> Tuple[ExperimentConfig, Path]:
    """
    Returns:
      cfg: ExperimentConfig
      base_dir: config.yaml が置かれているディレクトリ（相対パス解決用）
    """
    config_path = Path(config_path)
    base_dir = config_path.parent.resolve()

    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError("config.yaml top-level must be a mapping (dict).")

    # --- run ---
    run_raw = _require(raw, "run")
    run = RunConfig(
        name=_require(run_raw, "name"),
        results_root=run_raw.get("results_root", "results"),
    )

    # --- io ---
    io_raw = _require(raw, "io")
    io = IOConfig(
        input_wav=_require(io_raw, "input_wav"),
        seconds=io_raw.get("seconds", None),
        fs_target=int(io_raw.get("fs_target", 16000)),
        seed=int(io_raw.get("seed", 0)),
        save_error_wav=bool(io_raw.get("save_error_wav", True)),
    )

    # --- fxlms ---
    fxlms_raw = _require(raw, "fxlms")
    fxlms = FXLMSConfig(
        Lw=int(fxlms_raw.get("Lw", 512)),
        mu0=float(fxlms_raw.get("mu0", 0.01)),
        eps=float(fxlms_raw.get("eps", 1e-6)),
        leak=float(fxlms_raw.get("leak", 1e-5)),
        clip_y=float(fxlms_raw.get("clip_y", 1.0)),
        delta_max=float(fxlms_raw.get("delta_max", 0.05)),
    )

    # --- paths ---
    paths_raw = _require(raw, "paths")
    prim_raw = _require(paths_raw, "primary")
    reflections = prim_raw.get("reflections", [])
    reflections_t: List[Tuple[float, float]] = [tuple(map(float, r)) for r in reflections]

    primary = PrimaryPathConfig(
        distance_m=float(prim_raw.get("distance_m", 0.80)),
        tail_ms=float(prim_raw.get("tail_ms", 32.0)),
        reflections=reflections_t,
    )

    sec_raw = _require(paths_raw, "secondary")
    ring_raw = sec_raw.get("ring", {})
    ring = SecondaryRingConfig(
        offset_samples=int(ring_raw.get("offset_samples", 20)),
        length=int(ring_raw.get("length", 10)),
        gain=float(ring_raw.get("gain", 0.05)),
    )
    secondary = SecondaryPathConfig(
        d_SE=float(sec_raw.get("d_SE", 0.10)),
        impl_delay_ms=float(sec_raw.get("impl_delay_ms", 1.5)),
        L=int(sec_raw.get("L", 256)),
        lp_ms=float(sec_raw.get("lp_ms", 0.15)),
        ring=ring,
    )

    paths = PathsConfig(primary=primary, secondary=secondary)

    # --- secondary_id ---
    sid_raw = _require(raw, "secondary_id")
    extra_choices = sid_raw.get("extra_int_delay_choices", [-2, -1, 0, 1, 2])
    secondary_id = SecondaryIDConfig(
        enable=bool(sid_raw.get("enable", True)),
        id_seconds=float(sid_raw.get("id_seconds", 1.5)),
        Lhat=int(sid_raw.get("Lhat", 256)),
        mu_id=float(sid_raw.get("mu_id", 0.2)),
        snr_db=float(sid_raw.get("snr_db", 25.0)),
        band=tuple(map(float, sid_raw.get("band", [30.0, 1800.0]))),  # type: ignore
        frac_delay_jitter=float(sid_raw.get("frac_delay_jitter", 0.25)),
        extra_int_delay_choices=[int(v) for v in extra_choices],
        mild_nonlinear=float(sid_raw.get("mild_nonlinear", 0.02)),
    )

    # --- analysis ---
    ana_raw = _require(raw, "analysis")
    analysis = AnalysisConfig(make_plots=bool(ana_raw.get("make_plots", True)))

    cfg = ExperimentConfig(
        run=run,
        io=io,
        fxlms=fxlms,
        paths=paths,
        secondary_id=secondary_id,
        analysis=analysis,
    )

    # 最低限の妥当性チェック
    if cfg.io.fs_target <= 0:
        raise ValueError("io.fs_target must be positive.")
    if cfg.fxlms.Lw <= 0:
        raise ValueError("fxlms.Lw must be positive.")
    if cfg.fxlms.mu0 <= 0:
        raise ValueError("fxlms.mu0 must be positive.")

    return cfg, base_dir


def config_to_dict(cfg: ExperimentConfig) -> Dict[str, Any]:
    # dataclass→dict（JSON保存用）
    return asdict(cfg)
