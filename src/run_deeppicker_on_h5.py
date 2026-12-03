#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run DeepPicker 1D + Voigt fitting on one or more SpinForge HDF5 spectra."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from spinforge_paths import TOOLS_ROOT


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEEP_BUILD = TOOLS_ROOT / "DeepPicker/build"


def load_metadata(group: h5py.Group) -> dict[str, Any]:
    raw = group.attrs.get("metadata", "{}")
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        data = json.loads(raw)
    except Exception:
        data = {}
    return data if isinstance(data, dict) else {}


def select_spectrum_groups(h5f: h5py.File, spectra: str) -> list[str]:
    names = sorted(name for name in h5f.keys() if name.startswith("spectrum_"))
    if spectra.strip().lower() == "all":
        return names
    try:
        count = int(spectra)
    except ValueError as exc:
        raise ValueError("--spectra must be an integer or 'all'") from exc
    if count <= 0:
        raise ValueError("--spectra must be positive or 'all'")
    return names[:count]


def write_topspin_ascii_txt(path: Path, ppm: np.ndarray, intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ppm_out = np.asarray(ppm, dtype=float)
    intensity_out = np.asarray(intensity, dtype=float)
    if ppm_out[0] < ppm_out[-1]:
        ppm_out = ppm_out[::-1]
        intensity_out = intensity_out[::-1]

    left = float(ppm_out[0])
    right = float(ppm_out[-1])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# File created = SpinForge HDF5 export for DEEP Picker\n")
        handle.write(f"# Data set = {path.stem}\n")
        handle.write("# Spectral Region:\n")
        handle.write(f"# LEFT = {left} ppm. RIGHT = {right} ppm.\n")
        handle.write("#\n")
        handle.write(f"# SIZE = {len(ppm_out)} ( = number of points)\n")
        handle.write("#\n")
        handle.write("# In the following ordering is from the 'left' to the 'right' limits!\n")
        handle.write("# Lines beginning with '#' must be considered as comment lines.\n")
        handle.write("#\n")
        for value in intensity_out:
            handle.write(f"{float(value):.17g}\n")
    return ppm_out, intensity_out


def read_peaklist_1d(tab_path: Path) -> list[dict[str, float]]:
    if not tab_path.is_file():
        return []
    lines = tab_path.read_text(encoding="utf-8", errors="replace").splitlines()
    header = None
    rows: list[dict[str, float]] = []
    for line in lines:
        if not line.strip():
            continue
        if line.startswith("VARS"):
            header = line.split()[1:]
            continue
        if line.startswith("FORMAT") or header is None:
            continue
        parts = line.split()
        if len(parts) < len(header):
            continue
        raw = dict(zip(header, parts))
        row: dict[str, float] = {}
        for key, value in raw.items():
            try:
                row[key] = float(value)
            except ValueError:
                continue
        if row:
            rows.append(row)
    return rows


def filter_finite_peak_rows(
    rows: list[dict[str, float]],
    required_fields: tuple[str, ...],
) -> tuple[list[dict[str, float]], int]:
    """Keep only DeepPicker rows usable as finite ML tokens.

    DeepPicker can write a successful process result while an individual Voigt
    optimization has diverged and emitted ``-nan`` values.  The raw tab file is
    retained for audit, but these rows must not enter JSON/HDF5 training data.
    """
    clean: list[dict[str, float]] = []
    dropped = 0
    for row in rows:
        try:
            values = [float(row[field]) for field in required_fields]
        except (KeyError, TypeError, ValueError):
            dropped += 1
            continue
        if not np.all(np.isfinite(values)):
            dropped += 1
            continue
        clean.append(row)
    return clean, dropped


def filter_fitted_by_local_height(
    rows: list[dict[str, float]],
    ppm: np.ndarray,
    intensity: np.ndarray,
    max_fit_to_local_height: float,
) -> tuple[list[dict[str, float]], int]:
    """Reject numerically finite but physically implausible Voigt fits.

    Peak fitting occasionally converges to a very narrow, enormous curve at a
    modest local feature.  Such a fit is finite and can report high confidence,
    but it is not a usable DeepPicker token or reconstruction component.
    """
    if max_fit_to_local_height <= 0:
        return rows, 0
    if ppm.size < 2:
        return rows, 0
    ppm_step = float(np.median(np.abs(np.diff(ppm))))
    clean: list[dict[str, float]] = []
    dropped = 0
    for row in rows:
        position = float(row["X_PPM"])
        fitted_height = abs(float(row["HEIGHT"]))
        width_points = abs(float(row.get("XW", 0.0)))
        local_half_window = max(0.01, 3.0 * width_points * ppm_step)
        mask = np.abs(ppm - position) <= local_half_window
        local_height = float(np.max(np.abs(intensity[mask]))) if np.any(mask) else 0.0
        local_height = max(local_height, 1e-6)
        if fitted_height > max_fit_to_local_height * local_height:
            dropped += 1
            continue
        clean.append(row)
    return clean, dropped


def filter_recon_to_fitted_rows(
    recon: dict[str, Any],
    fitted_rows: list[dict[str, float]],
) -> dict[str, Any]:
    """Keep only reconstruction curves corresponding to accepted fitted rows."""
    params = recon.get("peak_params") or []
    curves = recon.get("peaks_recon") or []
    accepted_indices: list[int] = []
    used_rows: set[int] = set()
    for index, param in enumerate(params):
        try:
            position = float(param.get("position", param.get("X_PPM")))
            height = abs(float(param.get("intensity", param.get("HEIGHT"))))
        except (AttributeError, TypeError, ValueError):
            continue
        candidates = []
        for row_index, row in enumerate(fitted_rows):
            if row_index in used_rows:
                continue
            delta_ppm = abs(float(row["X_PPM"]) - position)
            if delta_ppm > 0.002:
                continue
            ratio = height / max(abs(float(row["HEIGHT"])), 1e-12)
            if 0.5 <= ratio <= 2.0:
                candidates.append((delta_ppm, row_index))
        if candidates:
            _, row_index = min(candidates)
            used_rows.add(row_index)
            accepted_indices.append(index)

    # When the raw JSON has no one-to-one peak list, retain the already parsed
    # reconstruction rather than accidentally dropping valid curves.
    if not params or not accepted_indices:
        return recon

    kept_params = [params[index] for index in accepted_indices]
    kept_curves = [curves[index] for index in accepted_indices if index < len(curves)]
    spectrum_recon = recon.get("spectrum_recon") or []
    if spectrum_recon and kept_curves:
        x_grid = np.asarray([row[0] for row in spectrum_recon], dtype=float)
        y_sum = np.zeros_like(x_grid)
        for curve in kept_curves:
            if not curve:
                continue
            curve_x = np.asarray([row[0] for row in curve], dtype=float)
            curve_y = np.asarray([row[1] for row in curve], dtype=float)
            order = np.argsort(curve_x)
            y_sum += np.interp(x_grid, curve_x[order], curve_y[order], left=0.0, right=0.0)
        spectrum_recon = [[float(x), float(y)] for x, y in zip(x_grid, y_sum)]

    return {
        "spectrum_recon": spectrum_recon,
        "peak_params": kept_params,
        "peaks_recon": kept_curves,
        "individual_curve_count": len(kept_curves),
    }


def read_recon_json(json_path: Path) -> dict[str, Any]:
    if not json_path.is_file():
        return {"spectrum_recon": [], "peak_params": [], "peaks_recon": [], "individual_curve_count": 0}
    root = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))

    spectrum_recon = []
    for row in root.get("spectrum_recon") or []:
        if isinstance(row, list) and len(row) >= 2:
            try:
                parsed = [float(row[0]), float(row[1])]
                if np.all(np.isfinite(parsed)):
                    spectrum_recon.append(parsed)
            except (TypeError, ValueError):
                continue

    peak_params = []
    for peak in root.get("peak_params") or []:
        if not isinstance(peak, dict):
            continue
        out = {}
        for key, value in peak.items():
            try:
                out[key] = float(value)
            except (TypeError, ValueError):
                out[key] = value
        numeric_values = [value for value in out.values() if isinstance(value, float)]
        if numeric_values and np.all(np.isfinite(numeric_values)):
            peak_params.append(out)

    peaks_recon = []
    for curve in root.get("peaks_recon") or []:
        curve_rows = []
        if not isinstance(curve, list):
            continue
        for row in curve:
            if isinstance(row, list) and len(row) >= 2:
                try:
                    parsed = [float(row[0]), float(row[1])]
                    if np.all(np.isfinite(parsed)):
                        curve_rows.append(parsed)
                except (TypeError, ValueError):
                    continue
        if curve_rows:
            peaks_recon.append(curve_rows)

    return {
        "spectrum_recon": spectrum_recon,
        "peak_params": peak_params,
        "peaks_recon": peaks_recon,
        "individual_curve_count": len(peaks_recon),
    }


def run_command(cmd: list[str], cwd: Path) -> dict[str, Any]:
    proc = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, check=False)
    return {
        "cmd": cmd,
        "returncode": int(proc.returncode),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def nearest_y(ppm: np.ndarray, intensity: np.ndarray, peak_ppm: np.ndarray) -> np.ndarray:
    if peak_ppm.size == 0:
        return np.asarray([], dtype=float)
    idx = np.abs(ppm[:, None] - peak_ppm[None, :]).argmin(axis=0)
    return intensity[idx]


def result_from_completed_files(
    *,
    ppm: np.ndarray,
    intensity: np.ndarray,
    metadata: dict[str, Any],
    group_name: str,
    paths: dict[str, str],
    export_ppm: np.ndarray,
    picker_run: dict[str, Any],
    fit_run: dict[str, Any],
    status: str,
    max_fit_to_local_height: float,
) -> dict[str, Any]:
    """Parse one completed DeepPicker directory into one spectrum result."""
    picked_raw = read_peaklist_1d(Path(paths["picked_tab"]))
    fitted_raw = read_peaklist_1d(Path(paths["fitted_tab"]))
    picked, dropped_picked = filter_finite_peak_rows(picked_raw, ("X_PPM", "XW", "HEIGHT"))
    fitted, dropped_fitted_nonfinite = filter_finite_peak_rows(
        fitted_raw,
        ("X_PPM", "XW", "HEIGHT", "SIMGAX", "GAMMAX"),
    )
    recon = read_recon_json(Path(paths["recon_json"]))
    fitted, dropped_fitted_implausible = filter_fitted_by_local_height(
        fitted,
        ppm,
        intensity,
        max_fit_to_local_height,
    )
    recon = filter_recon_to_fitted_rows(recon, fitted)

    picked_ppm = np.asarray([row["X_PPM"] for row in picked if "X_PPM" in row], dtype=float)
    fitted_ppm = np.asarray(
        [
            float(row.get("X_PPM", row.get("position")))
            for row in fitted
            if "X_PPM" in row or "position" in row
        ],
        dtype=float,
    )
    return {
        "spectrum_id": group_name,
        "status": status,
        "paths": paths,
        "export": {
            "ppm_first": float(export_ppm[0]),
            "ppm_last": float(export_ppm[-1]),
            "n_points": int(len(export_ppm)),
            "intensity_scale": float(np.max(np.abs(intensity)) / max(np.max(np.abs(intensity)), 1e-12)),
        },
        "counts": {
            "ground_truth_peaks": int(len(metadata.get("ground_truth_peaks") or metadata.get("fid_lines") or [])),
            "picked_peaks": int(len(picked)),
            "fitted_peaks": int(len(fitted)),
            "dropped_nonfinite_picked_rows": int(dropped_picked),
            "dropped_nonfinite_fitted_rows": int(dropped_fitted_nonfinite),
            "dropped_implausible_fitted_rows": int(dropped_fitted_implausible),
            "peak_params": int(len(recon.get("peak_params") or [])),
            "individual_curves": int(recon.get("individual_curve_count") or 0),
        },
        "picked_peaks": picked,
        "fitted_peaks": fitted,
        "quality": {
            "raw_picked_rows": int(len(picked_raw)),
            "raw_fitted_rows": int(len(fitted_raw)),
            "dropped_nonfinite_picked_rows": int(dropped_picked),
            "dropped_nonfinite_fitted_rows": int(dropped_fitted_nonfinite),
            "dropped_implausible_fitted_rows": int(dropped_fitted_implausible),
            "max_fit_to_local_height": float(max_fit_to_local_height),
        },
        "picked_peak_y_on_spectrum": nearest_y(ppm, intensity, picked_ppm).tolist(),
        "fitted_peak_y_on_spectrum": nearest_y(ppm, intensity, fitted_ppm).tolist(),
        "fit": recon,
        "input_metadata": {
            "simulator": metadata.get("simulator"),
            "spectrum_id": metadata.get("spectrum_id", group_name),
            "n_lines": metadata.get("n_lines"),
            "n_points": metadata.get("n_points"),
        },
        "picker": picker_run,
        "fitter": fit_run,
    }


def process_group(
    group: h5py.Group,
    group_name: str,
    args: argparse.Namespace,
    deep_picker_bin: Path,
    peak_fit_bin: Path,
    output_workdir: Path,
) -> dict[str, Any]:
    ppm = np.asarray(group["ppm"][:], dtype=float)
    intensity = np.asarray(group["intensity"][:], dtype=float) * float(args.intensity_scale)
    metadata = load_metadata(group)

    spectrum_dir = output_workdir / group_name
    spectrum_dir.mkdir(parents=True, exist_ok=True)
    txt_path = spectrum_dir / f"{group_name}_deep_input.txt"
    picked_path = spectrum_dir / "peaks.tab"
    fitted_path = spectrum_dir / "fitted.tab"
    recon_json_path = spectrum_dir / "recon.json"
    paths = {
        "input_txt": str(txt_path),
        "picked_tab": str(picked_path),
        "fitted_tab": str(fitted_path),
        "recon_json": str(recon_json_path),
        "workdir": str(spectrum_dir),
    }

    if (
        bool(getattr(args, "resume_existing", False))
        and picked_path.is_file()
        and fitted_path.is_file()
        and recon_json_path.is_file()
    ):
        return result_from_completed_files(
            ppm=ppm,
            intensity=intensity,
            metadata=metadata,
            group_name=group_name,
            paths=paths,
            export_ppm=ppm,
            picker_run={"returncode": 0, "resumed": True},
            fit_run={"returncode": 0, "resumed": True},
            status="ok",
            max_fit_to_local_height=float(getattr(args, "max_fit_to_local_height", 5.0)),
        )

    export_ppm, export_intensity = write_topspin_ascii_txt(txt_path, ppm, intensity)

    picker_cmd = [
        str(deep_picker_bin),
        "-in", str(txt_path),
        "-out", str(picked_path),
        "-scale", str(args.scale),
        "-scale2", str(args.scale2),
        "-model", str(args.model),
        "-interp_step", str(args.interp_step),
        "-auto_ppp", "yes" if abs(float(args.interp_step) - 1.0) < 1e-12 else "no",
        "-negative", "yes" if args.negative else "no",
    ]
    fit_cmd = [
        str(peak_fit_bin),
        "-in", str(txt_path),
        "-peak_in", str(picked_path),
        "-out", str(fitted_path),
        "-method", str(args.fit_method),
        "-scale", str(args.scale),
        "-scale2", str(args.scale2),
        "-maxround", str(args.maxround),
        "-combine", str(args.combine),
        "-remove", "yes" if getattr(args, "remove_failed", True) else "no",
        "-recon", "no",
        "-out_json", "yes",
        "-out_json_fname", str(recon_json_path),
        "-individual", "yes" if args.individual else "no",
        "-negative", "yes" if args.negative else "no",
    ]

    picker_run = run_command(picker_cmd, spectrum_dir)
    if picker_run["returncode"] != 0:
        return {
            "spectrum_id": group_name,
            "status": "picker_failed",
            "paths": {"input_txt": str(txt_path), "picked_tab": str(picked_path)},
            "picker": picker_run,
        }

    fit_run = run_command(fit_cmd, spectrum_dir)
    status = "ok" if fit_run["returncode"] == 0 else "fit_failed"
    result = result_from_completed_files(
        ppm=ppm,
        intensity=intensity,
        metadata=metadata,
        group_name=group_name,
        paths=paths,
        export_ppm=export_ppm,
        picker_run=picker_run,
        fit_run=fit_run,
        status=status,
        max_fit_to_local_height=float(getattr(args, "max_fit_to_local_height", 5.0)),
    )
    result["export"]["intensity_scale"] = float(args.intensity_scale)
    return result


def run_deeppicker_h5(args: argparse.Namespace) -> dict[str, Any]:
    hdf5_path = Path(args.hdf5)
    deep_build = Path(args.deep_build)
    deep_picker_bin = deep_build / "deep_picker_1d"
    peak_fit_bin = deep_build / "peak_fit_1d"
    if not hdf5_path.is_file():
        raise FileNotFoundError(f"HDF5 not found: {hdf5_path}")
    if not deep_picker_bin.is_file():
        raise FileNotFoundError(f"Missing DeepPicker binary: {deep_picker_bin}")
    if not peak_fit_bin.is_file():
        raise FileNotFoundError(f"Missing DeepPicker fitter binary: {peak_fit_bin}")

    output_path = Path(args.output) if args.output else hdf5_path.with_suffix(hdf5_path.suffix + ".deeppicker.json")
    workdir = Path(args.workdir) if args.workdir else output_path.with_suffix("")
    workdir.mkdir(parents=True, exist_ok=True)

    with h5py.File(hdf5_path, "r") as h5f:
        group_names = select_spectrum_groups(h5f, args.spectra)
        spectra = [
            process_group(h5f[name], name, args, deep_picker_bin.resolve(), peak_fit_bin.resolve(), workdir.resolve())
            for name in group_names
        ]

    result = {
        "tool": "DeepPicker 1D + peak_fit_1d",
        "input_hdf5": str(hdf5_path),
        "output_json": str(output_path),
        "deep_build": str(deep_build),
        "workdir": str(workdir),
        "args": {
            "spectra": args.spectra,
            "scale": args.scale,
            "scale2": args.scale2,
            "model": args.model,
            "interp_step": args.interp_step,
            "negative": bool(args.negative),
            "fit_method": args.fit_method,
            "maxround": args.maxround,
            "combine": args.combine,
            "individual": bool(args.individual),
            "remove_failed": bool(getattr(args, "remove_failed", True)),
            "max_fit_to_local_height": float(getattr(args, "max_fit_to_local_height", 5.0)),
            "intensity_scale": args.intensity_scale,
        },
        "spectra": spectra,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def _compact_fit(fit: dict[str, Any]) -> dict[str, Any]:
    """Retain fit parameters, not sampled 65k-point reconstruction curves."""
    params: list[dict[str, Any]] = []
    for raw in fit.get("peak_params") or []:
        if not isinstance(raw, dict):
            continue
        item: dict[str, Any] = {}
        for key in ("position", "intensity", "gamma", "sigma", "background"):
            try:
                value = float(raw[key])
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(value):
                item[key] = value
        if {"position", "intensity", "gamma", "sigma"}.issubset(item):
            params.append(item)
    return {
        "storage": "compact_peak_parameters",
        "peak_params": params,
        "individual_curve_count": int(len(params)),
    }


def compact_spectrum_result(result: dict[str, Any]) -> dict[str, Any]:
    """Make one result suitable for scalable HDF5 metadata storage."""
    return {
        "spectrum_id": result.get("spectrum_id"),
        "status": result.get("status"),
        "paths": result.get("paths"),
        "export": result.get("export"),
        "counts": result.get("counts"),
        "quality": result.get("quality"),
        "picked_peaks": result.get("picked_peaks") or [],
        "fitted_peaks": result.get("fitted_peaks") or [],
        "fit": _compact_fit(result.get("fit") or {}),
    }


def _embedded_result(group: h5py.Group, group_name: str) -> dict[str, Any] | None:
    deeppicker = load_metadata(group).get("deeppicker")
    if not isinstance(deeppicker, dict) or deeppicker.get("status") != "ok":
        return None
    return {
        "spectrum_id": group_name,
        "status": deeppicker.get("status"),
        "paths": deeppicker.get("paths") or {},
        "counts": deeppicker.get("counts") or {},
        "quality": deeppicker.get("quality") or {},
        "embedded": True,
    }


def _embed_compact_result(group: h5py.Group, result: dict[str, Any]) -> None:
    metadata = load_metadata(group)
    metadata["deeppicker"] = {
        "status": result.get("status"),
        "counts": result.get("counts"),
        "paths": result.get("paths"),
        "export": result.get("export"),
        "quality": result.get("quality"),
        "picked_peaks": result.get("picked_peaks"),
        "fitted_peaks": result.get("fitted_peaks"),
        "fit": result.get("fit"),
    }
    group.attrs["metadata"] = json.dumps(metadata, ensure_ascii=False)


def _deeppicker_args_metadata(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "spectra": str(args.spectra),
        "scale": float(args.scale),
        "scale2": float(args.scale2),
        "model": int(args.model),
        "interp_step": float(args.interp_step),
        "negative": bool(args.negative),
        "fit_method": str(args.fit_method),
        "maxround": int(args.maxround),
        "combine": float(args.combine),
        "individual": bool(args.individual),
        "remove_failed": bool(getattr(args, "remove_failed", True)),
        "max_fit_to_local_height": float(getattr(args, "max_fit_to_local_height", 5.0)),
        "intensity_scale": float(args.intensity_scale),
        "storage": "compact_hdf5_metadata",
    }


def _prune_raw_files(result: dict[str, Any], args: argparse.Namespace) -> None:
    paths = result.get("paths") or {}
    keys: list[str] = []
    if bool(getattr(args, "prune_raw_recon", False)):
        keys.append("recon_json")
    if bool(getattr(args, "prune_input_txt", False)):
        keys.append("input_txt")
    for key in keys:
        value = paths.get(key)
        if not value:
            continue
        path = Path(value)
        if path.is_file():
            path.unlink()


def run_deeppicker_h5_streaming(
    args: argparse.Namespace,
    *,
    embed_hdf5: bool = True,
) -> dict[str, Any]:
    """Run DeepPicker one spectrum at a time with bounded RAM.

    Each completed result is immediately embedded as compact metadata. Raw
    reconstruction arrays are intentionally discarded after extracting fitted
    parameters; they can be regenerated analytically for plotting. This keeps
    memory independent of the number of spectra and makes ``--resume`` safe.
    """
    hdf5_path = Path(args.hdf5)
    deep_build = Path(args.deep_build)
    deep_picker_bin = deep_build / "deep_picker_1d"
    peak_fit_bin = deep_build / "peak_fit_1d"
    if not hdf5_path.is_file():
        raise FileNotFoundError(f"HDF5 not found: {hdf5_path}")
    if not deep_picker_bin.is_file() or not peak_fit_bin.is_file():
        raise FileNotFoundError(f"Missing DeepPicker binaries in {deep_build}")

    output_path = Path(args.output) if args.output else hdf5_path.with_suffix(hdf5_path.suffix + ".deeppicker.json")
    workdir = Path(args.workdir) if args.workdir else output_path.with_suffix("")
    workdir.mkdir(parents=True, exist_ok=True)
    flush_every = max(1, int(getattr(args, "flush_every", 1)))
    resume = bool(getattr(args, "resume_existing", False))
    summaries: list[dict[str, Any]] = []
    reused_embedded = 0
    reused_raw = 0
    executed = 0

    with h5py.File(hdf5_path, "r+" if embed_hdf5 else "r") as h5f:
        group_names = select_spectrum_groups(h5f, str(args.spectra))
        for index, group_name in enumerate(group_names, start=1):
            group = h5f[group_name]
            result = _embedded_result(group, group_name) if resume else None
            if result is not None:
                reused_embedded += 1
                _prune_raw_files(result, args)
            else:
                before = bool(
                    getattr(args, "resume_existing", False)
                    and (workdir / group_name / "fitted.tab").is_file()
                    and (workdir / group_name / "recon.json").is_file()
                )
                result = process_group(group, group_name, args, deep_picker_bin.resolve(), peak_fit_bin.resolve(), workdir.resolve())
                if before:
                    reused_raw += 1
                else:
                    executed += 1
                result = compact_spectrum_result(result)
                if embed_hdf5:
                    _embed_compact_result(group, result)
                _prune_raw_files(result, args)

            summaries.append(
                {
                    "spectrum_id": group_name,
                    "status": result.get("status"),
                    "fitted_peaks": int((result.get("counts") or {}).get("fitted_peaks", 0)),
                }
            )
            if embed_hdf5 and index % flush_every == 0:
                h5f.flush()
            if index % 25 == 0 or index == len(group_names):
                print(
                    f"[INFO] DeepPicker {index}/{len(group_names)} "
                    f"executed={executed} resumed_raw={reused_raw} resumed_embedded={reused_embedded}",
                    flush=True,
                )

        if embed_hdf5:
            root_metadata = load_metadata(h5f)
            root_metadata["deeppicker"] = {
                "tool": "DeepPicker 1D + peak_fit_1d",
                "output_json": str(output_path),
                "deep_build": str(deep_build),
                "workdir": str(workdir),
                "args": _deeppicker_args_metadata(args),
                "storage": "compact_per_spectrum_hdf5_metadata",
                "num_spectra": len(group_names),
                "completed": len(summaries),
                "resume": resume,
            }
            h5f.attrs["metadata"] = json.dumps(root_metadata, ensure_ascii=False)
            h5f.flush()

    manifest = {
        "tool": "DeepPicker 1D + peak_fit_1d",
        "input_hdf5": str(hdf5_path),
        "output_json": str(output_path),
        "deep_build": str(deep_build),
        "workdir": str(workdir),
        "args": _deeppicker_args_metadata(args),
        "storage": "compact_per_spectrum_hdf5_metadata" if embed_hdf5 else "raw_workdir_only",
        "summary": {
            "requested": len(summaries),
            "ok": sum(item["status"] == "ok" for item in summaries),
            "executed": executed,
            "resumed_raw": reused_raw,
            "resumed_embedded": reused_embedded,
        },
        "spectra": summaries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", required=True, help="Input SpinForge HDF5 file")
    parser.add_argument("--spectra", default="1", help="How many spectra to process: integer or 'all'")
    parser.add_argument("--output", default=None, help="Combined output JSON path")
    parser.add_argument("--workdir", default=None, help="Directory for DeepPicker intermediate files")
    parser.add_argument("--deep-build", default=str(DEFAULT_DEEP_BUILD), help="Directory with deep_picker_1d and peak_fit_1d")
    parser.add_argument("--scale", type=float, default=5.5)
    parser.add_argument("--scale2", type=float, default=3.0)
    parser.add_argument("--model", type=int, default=2)
    parser.add_argument("--interp-step", type=float, default=1.0)
    parser.add_argument("--negative", action="store_true")
    parser.add_argument("--fit-method", choices=["voigt", "gaussian", "lorentz"], default="voigt")
    parser.add_argument("--maxround", type=int, default=50)
    parser.add_argument("--combine", type=float, default=0.01)
    parser.add_argument("--individual", action="store_true", help="Ask peak_fit_1d to store individual fitted curves in raw recon.json")
    parser.add_argument(
        "--keep-failed",
        dest="remove_failed",
        action="store_false",
        default=True,
        help="Keep DeepPicker rows that its fitter has marked as failed",
    )
    parser.add_argument("--intensity-scale", type=float, default=1.0, help="Multiply HDF5 intensity before exporting to DeepPicker")
    parser.add_argument("--stream", action="store_true", help="Process and persist one spectrum at a time; safe for large HDF5 files")
    parser.add_argument("--resume", dest="resume_existing", action="store_true", help="Reuse already embedded or complete raw DeepPicker results")
    parser.add_argument("--embed-hdf5", action="store_true", help="Store compact fitted-peak results into each HDF5 spectrum metadata")
    parser.add_argument("--flush-every", type=int, default=1, help="Flush HDF5 metadata after this many spectra in --stream mode")
    parser.add_argument("--prune-raw-recon", action="store_true", help="Delete recon.json after compact metadata has been embedded")
    parser.add_argument("--prune-input-txt", action="store_true", help="Delete DeepPicker input text after compact metadata has been embedded")
    parser.add_argument(
        "--max-fit-to-local-height",
        type=float,
        default=5.0,
        help="Reject fitted Voigts taller than this multiple of local observed intensity; 0 disables",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_deeppicker_h5_streaming(args, embed_hdf5=bool(args.embed_hdf5)) if args.stream else run_deeppicker_h5(args)
    output = sum(1 for spectrum in result["spectra"] if spectrum.get("status") == "ok")
    failed = len(result["spectra"]) - output
    print(f"[OK] wrote DeepPicker results for {output} spectrum(s) to {result['output_json']}")
    print(f"[INFO] ok={output} failed={failed} workdir={result['workdir']}")


if __name__ == "__main__":
    main()
