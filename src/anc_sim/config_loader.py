# src/anc_sim/config_loader.py
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Tuple, List

import yaml

from anc_sim.config_schema import (
    ExperimentConfig,
    RunConfig, IOConfig, ReferenceConfig, FXLMSConfig,
    PrimaryPathConfig, SecondaryPathConfig, SecondaryRingConfig, PathsConfig,
    SecondaryIDConfig, AnalysisConfig,
    GeometryConfig, RMTConfig, RMTCalibConfig,
    ErrorMicScheduleConfig,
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
    if v is None:
        return (float(default[0]), float(default[1]))
    if not (isinstance(v, (list, tuple)) and len(v) == 2):
        raise ValueError(f"{name} must be a 2-element list/tuple, got: {v}")
    f_lo, f_hi = float(v[0]), float(v[1])
    return (f_lo, f_hi)

def load_experiment_config(config_path: str | Path) -> Tuple[ExperimentConfig, Path]:
    config_path = Path(config_path)
    base_dir = config_path.parent.resolve()

    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError("config.yaml top-level must be a mapping (dict).")

    # run
    run_raw = _require(raw, "run")
    run = RunConfig(
        name=_require(run_raw, "name"),
        results_root=run_raw.get("results_root", "results"),
    )

    # io
    io_raw = _require(raw, "io")

    ref_raw = (io_raw.get("reference", {}) or {})
    # band は [f_lo, f_hi] か null を許可（null の場合は帯域制限なし）
    if "band" in ref_raw and ref_raw.get("band") is None:
        ref_band = None
    else:
        ref_band = _as_band("io.reference.band", ref_raw.get("band", None), default=(30.0, 3000.0))
    reference = ReferenceConfig(
        enable=bool(ref_raw.get("enable", False)),
        snr_db=float(ref_raw.get("snr_db", 25.0)),
        extra_delay_ms=float(ref_raw.get("extra_delay_ms", 0.0)),
        band=ref_band,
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
        white_band=_as_band("io.white_band", io_raw.get("white_band", None), default=(30.0, 3000.0)),
        white_level=float(io_raw.get("white_level", 0.8)),
        reference=reference,
    )

    # fxlms
    fxlms_raw = _require(raw, "fxlms")
    fxlms = FXLMSConfig(
        Lw=int(fxlms_raw.get("Lw", 512)),
        mu0=float(fxlms_raw.get("mu0", 0.01)),
        eps=float(fxlms_raw.get("eps", 1e-6)),
        leak=float(fxlms_raw.get("leak", 1e-5)),
        clip_y=float(fxlms_raw.get("clip_y", 1.0)),
        delta_max=float(fxlms_raw.get("delta_max", 0.05)),
    )

    # paths
    paths_raw = _require(raw, "paths")

    prim_raw = _require(paths_raw, "primary")
    primary = PrimaryPathConfig(
        distance_m=float(prim_raw.get("distance_m", 0.80)),
        tail_ms=float(prim_raw.get("tail_ms", 32.0)),
        reflections=_as_reflections("paths.primary.reflections", prim_raw.get("reflections", None)),
    )

    sec_raw = _require(paths_raw, "secondary")
    ring_raw = sec_raw.get("ring", {}) or {}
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
        reflections=_as_reflections("paths.secondary.reflections", sec_raw.get("reflections", None)),
    )
    paths = PathsConfig(primary=primary, secondary=secondary)

    # secondary_id
    sid_raw = raw.get("secondary_id", {}) or {}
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
    )

    # geometry
    geo_raw = _require(raw, "geometry")

    sched_raw = (geo_raw.get("error_mic_schedule", {}) or {})
    if not isinstance(sched_raw, dict):
        raise ValueError("geometry.error_mic_schedule must be a mapping (dict).")

    positions_raw = sched_raw.get("positions", []) or []
    if not isinstance(positions_raw, list):
        raise ValueError("geometry.error_mic_schedule.positions must be a list.")

    positions = [_as_float_pair("geometry.error_mic_schedule.positions", p) for p in positions_raw]

    mode = str(sched_raw.get("mode", "fixed")).lower()
    if mode not in ("fixed", "converged_plus"):
        raise ValueError("geometry.error_mic_schedule.mode must be 'fixed' or 'converged_plus'")

    error_mic_schedule = ErrorMicScheduleConfig(
        enable=bool(sched_raw.get("enable", False)),
        mode=mode,
        dwell_seconds=float(sched_raw.get("dwell_seconds", 20.0)),

        # converged_plus
        post_settle_seconds=float(sched_raw.get("post_settle_seconds", 10.0)),

        # convergence criterion A
        delta_db=float(sched_raw.get("delta_db", 1.0)),
        hold_seconds=float(sched_raw.get("hold_seconds", 1.0)),
        tail_seconds=float(sched_raw.get("tail_seconds", 5.0)),
        rms_win_seconds=float(sched_raw.get("rms_win_seconds", 0.20)),
        rms_hop_seconds=float(sched_raw.get("rms_hop_seconds", 0.02)),

        positions=positions,
    )

    geometry = GeometryConfig(
        secondary_source=_as_float_pair("geometry.secondary_source", _require(geo_raw, "secondary_source")),
        monitor1=_as_float_pair("geometry.monitor1", _require(geo_raw, "monitor1")),
        monitor2=_as_float_pair("geometry.monitor2", _require(geo_raw, "monitor2")),

        # ★制御・評価・更新を行う誤差マイク（RMT on/off どちらでも同じ点を使う）
        error_mic=_as_float_pair("geometry.error_mic", _require(geo_raw, "error_mic")),

        primary_source=_as_float_pair("geometry.primary_source", _require(geo_raw, "primary_source")),
        reference_mic=_as_float_pair("geometry.reference_mic", geo_raw["reference_mic"]) if "reference_mic" in geo_raw else None,
        error_mic_schedule=error_mic_schedule,
    )

    # rmt
    rmt_raw = _require(raw, "rmt")
    calib_raw = rmt_raw.get("calib", {}) or {}
    rmt = RMTConfig(
        enable=bool(rmt_raw.get("enable", True)),
        J=int(rmt_raw.get("J", 128)),
        beta=float(rmt_raw.get("beta", 1e-3)),
        model_delay_ms=float(rmt_raw.get("model_delay_ms", 0.0)),
        calib=RMTCalibConfig(
            seconds=float(calib_raw.get("seconds", 2.0)),
            u_band=_as_band("rmt.calib.u_band", calib_raw.get("u_band", None), default=(30.0, 1800.0)),
            u_level=float(calib_raw.get("u_level", 0.8)),
        ),
    )

    # analysis
    ana_raw = _require(raw, "analysis")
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

    # minimal validation
    if cfg.io.reference.enable and cfg.geometry.reference_mic is None:
        raise ValueError("io.reference.enable=true but geometry.reference_mic is not set")

    return cfg, base_dir

def config_to_dict(cfg: ExperimentConfig) -> Dict[str, Any]:
    return asdict(cfg)
