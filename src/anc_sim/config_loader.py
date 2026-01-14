from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Tuple, List, Iterable

import yaml

from anc_sim.config_schema import (
    ExperimentConfig,
    RunConfig, IOConfig, ReferenceConfig, FXLMSConfig,
    PrimaryPathConfig, SecondaryPathConfig, SecondaryRingConfig, PathsConfig,
    SecondaryIDConfig, AnalysisConfig,
    GeometryConfig, RMTConfig, RMTCalibConfig,
)


def _require(d: Dict[str, Any], key: str) -> Any:
    if key not in d:
        raise KeyError(f"Missing required config key: {key}")
    return d[key]


def _as_float_pair(name: str, v: Any) -> Tuple[float, float]:
    if not (isinstance(v, (list, tuple)) and len(v) == 2):
        raise ValueError(f"{name} must be a 2-element list/tuple, got: {v}")
    return (float(v[0]), float(v[1]))


def _as_reflections(name: str, v: Any) -> List[Tuple[float, float]]:
    """
    reflections: [[extra_dist_m, gain], ...]
    - v が None / [] / タプル混在でも受ける
    """
    if v is None:
        return []
    if not isinstance(v, list):
        raise ValueError(f"{name} must be a list like [[extra_dist, gain], ...], got: {type(v)}")
    out: List[Tuple[float, float]] = []
    for i, r in enumerate(v):
        if not (isinstance(r, (list, tuple)) and len(r) == 2):
            raise ValueError(f"{name}[{i}] must be [extra_dist, gain], got: {r}")
        out.append((float(r[0]), float(r[1])))
    return out


def _as_band(name: str, v: Any, default: Tuple[float, float]) -> Tuple[float, float]:
    """
    band: [f_lo, f_hi]
    """
    if v is None:
        return (float(default[0]), float(default[1]))
    if not (isinstance(v, (list, tuple)) and len(v) == 2):
        raise ValueError(f"{name} must be a 2-element list/tuple, got: {v}")
    f_lo, f_hi = float(v[0]), float(v[1])
    return (f_lo, f_hi)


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
    if not isinstance(run_raw, dict):
        raise ValueError("run must be a mapping (dict).")
    run = RunConfig(
        name=_require(run_raw, "name"),
        results_root=run_raw.get("results_root", "results"),
    )

    # --- io ---
    io_raw = _require(raw, "io")
    if not isinstance(io_raw, dict):
        raise ValueError("io must be a mapping (dict).")

    # --- io.reference (non-ideal reference) ---
    ref_raw = (io_raw.get("reference", {}) or {})
    if not isinstance(ref_raw, dict):
        raise ValueError("io.reference must be a mapping (dict).")

    reference = ReferenceConfig(
        enable=bool(ref_raw.get("enable", False)),
        snr_db=float(ref_raw.get("snr_db", 25.0)),
        extra_delay_ms=float(ref_raw.get("extra_delay_ms", 0.0)),
        band=_as_band("io.reference.band", ref_raw.get("band", None), default=(30.0, 3000.0)),
    )

    io = IOConfig(
        input_wav=_require(io_raw, "input_wav"),
        seconds=io_raw.get("seconds", None),
        fs_target=int(io_raw.get("fs_target", 16000)),
        seed=int(io_raw.get("seed", 0)),
        save_error_wav=bool(io_raw.get("save_error_wav", True)),
        source=str(io_raw.get("source", "wav")),
        pink_band=_as_band("io.pink_band", io_raw.get("pink_band", None), default=(30.0, 1500.0)),
        pink_level=float(io_raw.get("pink_level", 0.8)),
        reference=reference,
    )

    # --- fxlms ---
    fxlms_raw = _require(raw, "fxlms")
    if not isinstance(fxlms_raw, dict):
        raise ValueError("fxlms must be a mapping (dict).")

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
    if not isinstance(paths_raw, dict):
        raise ValueError("paths must be a mapping (dict).")

    # primary
    prim_raw = _require(paths_raw, "primary")
    if not isinstance(prim_raw, dict):
        raise ValueError("paths.primary must be a mapping (dict).")
    primary_reflections = _as_reflections("paths.primary.reflections", prim_raw.get("reflections", None))

    primary = PrimaryPathConfig(
        distance_m=float(prim_raw.get("distance_m", 0.80)),
        tail_ms=float(prim_raw.get("tail_ms", 32.0)),
        reflections=primary_reflections,
    )

    # secondary
    sec_raw = _require(paths_raw, "secondary")
    if not isinstance(sec_raw, dict):
        raise ValueError("paths.secondary must be a mapping (dict).")

    ring_raw = sec_raw.get("ring", {}) or {}
    if not isinstance(ring_raw, dict):
        raise ValueError("paths.secondary.ring must be a mapping (dict).")

    ring = SecondaryRingConfig(
        offset_samples=int(ring_raw.get("offset_samples", 20)),
        length=int(ring_raw.get("length", 10)),
        gain=float(ring_raw.get("gain", 0.05)),
    )

    secondary_reflections = _as_reflections("paths.secondary.reflections", sec_raw.get("reflections", None))

    secondary = SecondaryPathConfig(
        d_SE=float(sec_raw.get("d_SE", 0.10)),
        impl_delay_ms=float(sec_raw.get("impl_delay_ms", 1.5)),
        L=int(sec_raw.get("L", 256)),
        lp_ms=float(sec_raw.get("lp_ms", 0.15)),
        ring=ring,
        reflections=secondary_reflections,
    )

    paths = PathsConfig(primary=primary, secondary=secondary)

    # --- secondary_id ---
    sid_raw = raw.get("secondary_id", {}) or {}
    if not isinstance(sid_raw, dict):
        raise ValueError("secondary_id must be a mapping (dict).")

    secondary_id = SecondaryIDConfig(
        enable=bool(sid_raw.get("enable", True)),
        id_seconds=float(sid_raw.get("id_seconds", 1.5)),
        Lhat=int(sid_raw.get("Lhat", 256)),
        mu_id=float(sid_raw.get("mu_id", 0.2)),
        eps=float(sid_raw.get("eps", 1e-6)),
        leak=float(sid_raw.get("leak", 0.0)),
        snr_db=float(sid_raw.get("snr_db", 35.0)),
        band=_as_band("secondary_id.band", sid_raw.get("band", None), default=(30.0, 1800.0)),
        mild_nonlinear=float(sid_raw.get("mild_nonlinear", 0.0)),
        # (2)で追加する予定の項目があるなら、ここで読む（無いなら dataclass に合わせて削除）
        # inject_model_error=bool(sid_raw.get("inject_model_error", False)),
        # int_delay_choices=list(map(int, sid_raw.get("int_delay_choices", [-1, 0, 1]))),
        # frac_delay_jitter=float(sid_raw.get("frac_delay_jitter", 0.0)),
        # gain_jitter=float(sid_raw.get("gain_jitter", 0.0)),
    )

    # --- geometry ---
    geo_raw = _require(raw, "geometry")
    if not isinstance(geo_raw, dict):
        raise ValueError("geometry must be a mapping (dict).")

    ref_mic = geo_raw.get("reference_mic", None)
    reference_mic = None
    if ref_mic is not None:
        reference_mic = _as_float_pair("geometry.reference_mic", ref_mic)

    geometry = GeometryConfig(
        secondary_source=_as_float_pair("geometry.secondary_source", _require(geo_raw, "secondary_source")),
        monitor1=_as_float_pair("geometry.monitor1", _require(geo_raw, "monitor1")),
        monitor2=_as_float_pair("geometry.monitor2", _require(geo_raw, "monitor2")),
        remote_point=_as_float_pair("geometry.remote_point", _require(geo_raw, "remote_point")),
        error_mic=_as_float_pair("geometry.error_mic", _require(geo_raw, "error_mic")),
        primary_source=_as_float_pair("geometry.primary_source", _require(geo_raw, "primary_source")),
        reference_mic=reference_mic,
    )


    # --- rmt ---
    rmt_raw = _require(raw, "rmt")
    if not isinstance(rmt_raw, dict):
        raise ValueError("rmt must be a mapping (dict).")
    calib_raw = rmt_raw.get("calib", {}) or {}
    if not isinstance(calib_raw, dict):
        raise ValueError("rmt.calib must be a mapping (dict).")

    rmt = RMTConfig(
        enable=bool(rmt_raw.get("enable", True)),
        J=int(rmt_raw.get("J", 128)),
        beta=float(rmt_raw.get("beta", 1e-3)),
        model_delay_ms=float(rmt_raw.get("model_delay_ms", 0.7)),
        calib=RMTCalibConfig(
            seconds=float(calib_raw.get("seconds", 2.0)),
            u_band=_as_band("rmt.calib.u_band", calib_raw.get("u_band", None), default=(30.0, 1800.0)),
            u_level=float(calib_raw.get("u_level", 0.8)),
        ),
    )

    # --- analysis ---
    ana_raw = _require(raw, "analysis")
    if not isinstance(ana_raw, dict):
        raise ValueError("analysis must be a mapping (dict).")

    analysis = AnalysisConfig(
        make_plots=bool(ana_raw.get("make_plots", True)),
        rmt_calib_plots=bool(ana_raw.get("rmt_calib_plots", False)),
    )

    cfg = ExperimentConfig(
        run=run,
        io=io,
        fxlms=fxlms,
        paths=paths,
        secondary_id=secondary_id,
        analysis=analysis,
        geometry=geometry,
        rmt=rmt,
    )

    # --- minimal validation ---
    if cfg.io.fs_target <= 0:
        raise ValueError("io.fs_target must be positive.")
    if cfg.fxlms.Lw <= 0:
        raise ValueError("fxlms.Lw must be positive.")
    if cfg.fxlms.mu0 <= 0:
        raise ValueError("fxlms.mu0 must be positive.")
    if cfg.rmt.J <= 0:
        raise ValueError("rmt.J must be positive.")
    if cfg.rmt.beta < 0:
        raise ValueError("rmt.beta must be >= 0.")
    if cfg.rmt.calib.seconds <= 0:
        raise ValueError("rmt.calib.seconds must be positive.")

    # band sanity
    if cfg.io.source.lower() == "pink":
        lo, hi = cfg.io.pink_band
        if not (0 < lo < hi):
            raise ValueError("io.pink_band must satisfy 0 < f_lo < f_hi")
    lo, hi = cfg.secondary_id.band
    if not (0 < lo < hi):
        raise ValueError("secondary_id.band must satisfy 0 < f_lo < f_hi")
    lo, hi = cfg.rmt.calib.u_band
    if not (0 < lo < hi):
        raise ValueError("rmt.calib.u_band must satisfy 0 < f_lo < f_hi")

    return cfg, base_dir


def config_to_dict(cfg: ExperimentConfig) -> Dict[str, Any]:
    return asdict(cfg)
