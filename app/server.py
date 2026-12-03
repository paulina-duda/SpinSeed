#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import h5py
import yaml
import csv

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(ROOT / "src"))
from spinforge_paths import expand_data_paths


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def setting(payload: dict, cfg: dict, key: str, default):
    """First non-null of payload[key], cfg[key], default.

    dict.get returns None for a key that exists with a null YAML value, so
    payload.get(key, cfg.get(key, default)) never reaches the default;
    src/config.yaml ships seed_rng: null, which made int() raise on it.
    """
    for source in (payload, cfg):
        value = source.get(key)
        if value is not None:
            return value
    return default


def load_base_config() -> dict:
    cfg_path = ROOT / "src" / "config.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        return expand_data_paths(yaml.safe_load(fh))


def export_hdf5_to_json(h5_path: Path, downsample: int, water_library_path: str | None = None) -> dict:
    name_map = load_csf_name_map()
    spectra = []
    with h5py.File(h5_path, "r") as h5f:
        keys = sorted(k for k in h5f.keys() if k.startswith("spectrum_"))
        step = max(1, int(downsample))
        for key in keys:
            grp = h5f[key]
            ppm = grp["ppm"][::step].tolist()
            intensity = grp["intensity"][::step].tolist()
            water = None
            if "water" in grp:
                water = grp["water"][::step].tolist()
            meta_raw = grp.attrs.get("metadata", "{}")
            try:
                metadata = json.loads(meta_raw)
            except Exception:
                metadata = {}
            if isinstance(metadata, dict):
                mets = metadata.get("metabolites_used", [])
                for entry in mets:
                    if not isinstance(entry, dict):
                        continue
                    if entry.get("name"):
                        continue
                    hid = str(entry.get("hmdb_id", "")).strip()
                    if not hid:
                        continue
                    entry["name"] = name_map.get(hid, "")

            metabolite_profiles = {}
            if "metabolite_profiles" in grp:
                prof_grp = grp["metabolite_profiles"]
                for hid in prof_grp.keys():
                    try:
                        metabolite_profiles[hid] = prof_grp[hid][::step].tolist()
                    except Exception:
                        continue
            spectra.append(
                {
                    "id": key,
                    "ppm": ppm,
                    "intensity": intensity,
                    "water": water,
                    "metadata": metadata,
                    "metabolite_profiles": metabolite_profiles,
                }
            )
    return {"spectra": spectra}


def export_water_library(water_library_path: str | None, downsample: int) -> dict | None:
    if not water_library_path:
        return None
    path = Path(water_library_path)
    if not path.is_file():
        return None
    with h5py.File(path, "r") as h5f:
        keys = sorted(k for k in h5f.keys() if k.startswith("water_"))
        if not keys:
            return None
        step = max(1, int(downsample))
        first = h5f[keys[0]]
        ppm = first["ppm"][::step].tolist()
        traces = []
        for key in keys:
            grp = h5f[key]
            if "water" not in grp:
                continue
            label = key
            meta_raw = grp.attrs.get("metadata")
            if isinstance(meta_raw, (bytes, str)):
                try:
                    meta = json.loads(meta_raw)
                    if isinstance(meta, dict) and meta.get("source"):
                        label = str(meta.get("source"))
                except Exception:
                    pass
            traces.append(
                {
                    "id": label,
                    "water": grp["water"][::step].tolist(),
                }
            )
        return {"ppm": ppm, "traces": traces}


def load_csf_name_map() -> dict:
    path = ROOT / "data" / "metabolites_lists" / "csf_list.tsv"
    if not path.is_file():
        return {}
    out = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            hid = (row.get("hmdb_id") or "").strip()
            name = (row.get("name") or "").strip()
            if hid:
                out[hid] = name
    return out


class Handler(SimpleHTTPRequestHandler):
    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/generate":
            self.send_error(404, "Not found")
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON")
            return

        try:
            data = run_generation(payload)
        except Exception as exc:
            self.send_error(500, str(exc))
            return

        out = json.dumps(data).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def run_generation(payload: dict) -> dict:
    cfg = load_base_config()
    cfg["num_spectra"] = clamp(int(setting(payload, cfg, "num_spectra", 5)), 1, 10)
    cfg["seed_rng"] = int(setting(payload, cfg, "seed_rng", 12345))
    cfg["ppm_min"] = float(setting(payload, cfg, "ppm_min", -1.0))
    cfg["ppm_max"] = float(setting(payload, cfg, "ppm_max", 11.0))
    cfg["n_points"] = clamp(int(setting(payload, cfg, "n_points", 30000)), 2048, 120000)
    cfg["noise_level"] = float(setting(payload, cfg, "noise_level", 0.0))
    cfg["shift_random"] = float(setting(payload, cfg, "shift_random", 0.0))
    cfg["gamma_range"] = setting(payload, cfg, "gamma_range", [0.00025, 0.001])
    cfg["sigma_range"] = setting(payload, cfg, "sigma_range", [0.0025, 0.003])
    cfg["freq_mhz"] = float(setting(payload, cfg, "freq_mhz", 500.0))
    cfg["reference_target_amp"] = float(setting(payload, cfg, "reference_target_amp", 1000000))
    cfg["store_metabolite_profiles"] = True

    if payload.get("use_synthetic_profiles", True):
        cfg["input_profiles_tsv"] = cfg.get("input_profiles_tsv", "data/synthetic_csf_controls.tsv")
        cfg["input_profile_value_mode"] = cfg.get("input_profile_value_mode", "anchor_height")
    else:
        cfg["input_profiles_tsv"] = None

    downsample = clamp(int(payload.get("downsample") or 1), 1, 20)

    # resolve relative paths against repo root
    for key in ["spinbase_json_path", "metabolites_tsv_path", "input_profiles_tsv", "baseline_library_path", "water_library_path"]:
        val = cfg.get(key)
        if val and not os.path.isabs(str(val)):
            cfg[key] = str((ROOT / val).resolve())

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cfg["output_format"] = "hdf5"
        cfg["hdf5_output_path"] = str(tmp / "app_preview.h5")
        cfg["sqlite_db_path"] = str(tmp / "app_preview.db")

        cfg_path = tmp / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        cmd = [
            os.environ.get("PYTHON") or sys.executable,
            str(ROOT / "src" / "spinforge_simulator.py"),
            "--config",
            str(cfg_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or "Simulation failed")

        data = export_hdf5_to_json(Path(cfg["hdf5_output_path"]), downsample, cfg.get("water_library_path"))
        water_library = export_water_library(cfg.get("water_library_path"), downsample)
        if water_library:
            data["water_library"] = water_library
        return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()

    os.chdir(APP_DIR)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"Serving on http://localhost:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
