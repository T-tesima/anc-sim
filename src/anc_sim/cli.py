from __future__ import annotations

import argparse
from pathlib import Path

from anc_sim.config_loader import load_experiment_config
from anc_sim.runner import run_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="ANC (FXLMS) simulation runner")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg, _base_dir = load_experiment_config(config_path)

    out = run_from_config(cfg, config_path=config_path)
    # runnerがreturnする形に合わせて表示（NotImplemented中はここに到達しません）
    if out is not None and isinstance(out, dict) and "run_dir" in out:
        print(f"Saved results to: {out['run_dir']}")
