#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate simulated spectra using augmented water bases.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spinforge_paths import DATA_ROOT, expand_data_paths

import yaml

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="src/config.yaml")
    ap.add_argument("--water-library", default=str(DATA_ROOT / "derived/water_library_aug.h5"))
    ap.add_argument("--num", type=int, default=50)
    ap.add_argument("--output", default=str(DATA_ROOT / "derived/simulated_with_aug_water.h5"))
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        raise FileNotFoundError(cfg_path)

    config = expand_data_paths(yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {})
    config["output_format"] = "hdf5"
    config["num_spectra"] = int(args.num)
    config["use_water_library"] = True
    config["water_library_path"] = str(Path(args.water_library).resolve())
    config["hdf5_output_path"] = str(Path(args.output).resolve())
    # keep sqlite path valid but unused
    if "sqlite_db_path" not in config:
        config["sqlite_db_path"] = str((DATA_ROOT / "outputs" / "tmp.db").resolve())

    # resolve relative paths
    for key in ["spinbase_json_path", "metabolites_tsv_path", "input_profiles_tsv", "baseline_library_path"]:
        val = config.get(key)
        if val and not os.path.isabs(str(val)):
            config[key] = str((ROOT / val).resolve())

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = Path(tmpdir) / "config.yaml"
        tmp_cfg.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        cmd = [
            os.environ.get("PYTHON", sys.executable),
            str(ROOT / "src" / "spinforge_simulator.py"),
            "--config",
            str(tmp_cfg),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or "Simulation failed")

    print(f"Wrote {args.num} spectra to {config['hdf5_output_path']}")


if __name__ == "__main__":
    main()
