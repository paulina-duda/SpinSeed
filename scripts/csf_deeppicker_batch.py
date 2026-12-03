#!/usr/bin/env python3
"""DeepPicker peaks for every record of csf_c3 and for the three annotated pilot spectra.

Each spectrum goes through step 2 of the fit trial exactly (docs/csf_fit_trial_plan.md):
reference to the tallest TSP point, scale TSP = 1e6, cut 0.4-4.3 ppm, arPLS baseline at
a cutoff of 0.1 ppm, deep_picker_1d and peak_fit_1d with the trial's settings. The
functions of scripts/csf_fit_trial.py are called unchanged, so a spectrum gives the
same peaks here as in the trial.

Every spectrum writes one part file as soon as it is done, so an interrupted run picks
up where it stopped; a failed spectrum is tried again on the next run. peak_fit_1d
aborts on some spectra (std::length_error, about 1 in 100 in the first 100 csf_c3
records, the same at any thread count); such a spectrum stays in the result with
status "failed", its message and no peaks, and its tool files are kept. When every
spectrum of a dataset has its part, the parts are gathered into one HDF5: peaks on the trial's axis and scale and on the record's own
axis and units, one row per spectrum with its numbers, and a manifest. Run the same
command again to resume; `--consolidate-only` only gathers.
"""
import os

# One thread per process: peak_fit_1d uses OpenMP and OpenBLAS, and many processes each
# starting a thread per core would only compete for the same cores.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from csf_fit_trial import (FITTER_ARGS, MARGIN, PICKER_ARGS, ROI, TSP_SCALE, TSP_WINDOW,  # noqa: E402
                           arpls_lambda, collect, load_spectrum, prepare, run_tools, sha256)
from spinforge_paths import DATA_ROOT, TOOLS_ROOT  # noqa: E402

CUTOFF_PPM = 0.1
BASELINE = {"method": "arpls", "cutoff_ppm": CUTOFF_PPM}
DATASETS = {
    "csf_c3": {"kind": "simulation",
               "path": DATA_ROOT / "outputs/csf_c3_12500_seed42/csf_c3_12500_seed42.h5",
               "output": "csf_c3_deeppicker_arpls_L0.1.h5"},
    "pilot": {"kind": "experiment",
              "path": Path("/home/paulina/Documents/SpinAnchor/tasks/csf_t1_pilot/spectra.h5"),
              "output": "pilot_raw1r_v1_deeppicker_arpls_L0.1.h5"},
}
PEAK_COLUMNS = {   # name: (dtype, unit or meaning)
    "spectrum_id": ("int32", "record index (pilot: the number in the group name)"),
    "ppm": ("float64", "centre, ppm against the tallest TSP point"),
    "ppm_record": ("float64", "centre on the record's own axis: ppm + tsp_ppm"),
    "height": ("float64", "height on the trial scale, TSP = 1e6"),
    "height_record": ("float64", "height in the record's intensity units: height / factor"),
    "sigma_ppm": ("float64", "Gaussian standard deviation, ppm"),
    "gamma_ppm": ("float64", "Lorentzian half-width at half maximum, ppm"),
    "fwhm_ppm": ("float64", "full width at half maximum reported by peak_fit_1d, ppm"),
    "integral": ("float64", "INTEGRAL column of peak_fit_1d, its own units on the trial scale"),
    "confidence": ("float32", "CONFIDENCE column of peak_fit_1d"),
    "rounds": ("int16", "fitting rounds used; 50 is the limit"),
    "background": ("int8", "BACKGROUND flag of peak_fit_1d"),
    "zero_height": ("bool", "row of height 0 that peak_fit_1d also lists; adds nothing to the fit"),
    "in_roi": ("bool", f"centre within {ROI[0]}-{ROI[1]} ppm against TSP"),
}
NUMBER_FIELDS = ("tsp_ppm", "tsp_height", "factor", "step_ppm", "lam", "tool_noise",
                 "corrected_minus_input_plus_baseline_max", "profile_from_parameters_vs_tool_curve_max_relative",
                 "sum_of_all_profiles_vs_tool_sum_max", "seconds_arpls", "seconds_deep_picker_1d",
                 "seconds_peak_fit_1d", "seconds_total")
COUNT_FIELDS = ("n_points", "picked", "fitted_rows", "fitted_nonzero", "zero_height_rows", "nonzero_in_roi",
                "background_nonzero", "rounds_at_limit_nonzero", "all_finite")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def list_spectra(name: str) -> list[dict]:
    """Every spectrum of a dataset, in its order, with the group and the source label."""
    path = DATASETS[name]["path"]
    if name == "csf_c3":
        spectra = []
        with open(path.with_suffix(".provenance.tsv"), encoding="utf-8") as handle:
            header = handle.readline().rstrip("\n").split("\t")
            for line in handle:
                row = dict(zip(header, line.rstrip("\n").split("\t")))
                spectra.append({"spectrum_id": int(row["spectrum_id"]), "group": row["group"], "source": ""})
        return sorted(spectra, key=lambda s: s["spectrum_id"])
    with h5py.File(path, "r") as handle:
        return [{"spectrum_id": int(group.rsplit("_", 1)[1]), "group": group,
                 "source": json.loads(handle[group].attrs["metadata"]).get("source", "")} for group in sorted(handle)]


def part_path(out: Path, name: str, group: str) -> Path:
    return out / "parts" / name / f"{group}.npz"


def read_summary(path: Path) -> dict | None:
    try:
        with np.load(path, allow_pickle=False) as part:
            return json.loads(str(part["summary"]))
    except (OSError, ValueError, KeyError):
        return None


def process(job: dict) -> dict:
    """One spectrum: the trial's procedure in a temporary folder, the result as a part file."""
    start = time.perf_counter()
    summary = {"spectrum_id": job["spectrum_id"], "group": job["group"], "source": job["source"],
               "status": "ok", "message": ""}
    columns = {name: np.empty(0, dtype=dtype) for name, (dtype, _) in PEAK_COLUMNS.items()}
    try:
        spec = {"kind": job["kind"], "key": job["group"], "group": job["group"]}
        data = load_spectrum(spec, {job["kind"]: Path(job["path"])})
        recorded = data["metadata"].get("spectrum_id")
        if job["kind"] == "simulation" and recorded != job["spectrum_id"]:
            raise ValueError(f"metadata spectrum_id {recorded}, provenance {job['spectrum_id']}")
        prep = prepare(spec, data)
        x = prep["x"]
        step = float((x[-1] - x[0]) / (x.size - 1))
        Path(job["work"]).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=job["work"]) as tmp:
            folder, done = Path(tmp), False
            try:
                record = run_tools(folder, prep, Path(job["tools"]), True, BASELINE)
                fit = collect(folder, prep, record)
                problems = [f"{name} exited with {run['returncode']}" for name, run in record.items()
                            if run["returncode"] != 0] + fit["errors"]
                if problems:
                    raise RuntimeError("; ".join(problems))
                done = True
            finally:
                if job["keep"] or not done:
                    shutil.copytree(folder, Path(job["keep_dir"]), dirs_exist_ok=True)
        peaks = fit["peaks"]
        real = fit["peaks_real"]
        columns.update({
            "spectrum_id": np.full(len(peaks), job["spectrum_id"], dtype="int32"),
            "ppm": np.array([p["ppm"] for p in peaks], dtype="float64"),
            "height": np.array([p["height"] for p in peaks], dtype="float64"),
            "sigma_ppm": np.array([p["sigma_points"] * step for p in peaks], dtype="float64"),
            "gamma_ppm": np.array([p["gamma_points"] * step for p in peaks], dtype="float64"),
            "fwhm_ppm": np.array([p["fwhm_mppm"] / 1e3 for p in peaks], dtype="float64"),
            "integral": np.array([p["integral"] for p in peaks], dtype="float64"),
            "confidence": np.array([p["confidence"] for p in peaks], dtype="float32"),
            "rounds": np.array([p["rounds"] for p in peaks], dtype="int16"),
            "background": np.array([p["background"] for p in peaks], dtype="int8"),
        })
        columns["ppm_record"] = columns["ppm"] + prep["tsp_ppm"]
        columns["height_record"] = columns["height"] / prep["factor"]
        columns["zero_height"] = columns["height"] == 0
        columns["in_roi"] = (columns["ppm"] >= ROI[0]) & (columns["ppm"] <= ROI[1])
        nonzero = np.asarray(real, dtype=bool)
        checks = fit["checks"]
        summary.update({
            "tsp_ppm": prep["tsp_ppm"], "tsp_height": prep["tsp_height"], "factor": prep["factor"],
            "step_ppm": step, "lam": arpls_lambda(CUTOFF_PPM, step), "tool_noise": fit["tool_noise"],
            "n_points": int(x.size), "picked": len(fit["picked"]), "fitted_rows": len(peaks),
            "fitted_nonzero": int(nonzero.sum()), "zero_height_rows": int(columns["zero_height"].sum()),
            "nonzero_in_roi": int((nonzero & columns["in_roi"]).sum()),
            "background_nonzero": int((nonzero & (columns["background"] == 1)).sum()),
            "rounds_at_limit_nonzero": int((nonzero & (columns["rounds"] >= 50)).sum()),
            "all_finite": int(checks["all_finite"] and all(fit["peaks_finite"])),
            "corrected_minus_input_plus_baseline_max": checks["corrected_minus_input_plus_baseline_max"],
            "profile_from_parameters_vs_tool_curve_max_relative": checks["profile_from_parameters_vs_tool_curve_max_relative"],
            "sum_of_all_profiles_vs_tool_sum_max": checks["sum_of_all_profiles_vs_tool_sum_max"],
            **{f"seconds_{name}": run["seconds"] for name, run in record.items()},
        })
    except Exception as error:   # recorded in the part and retried on the next run
        summary.update(status="failed", message=f"{type(error).__name__}: {error}")
    summary["seconds_total"] = round(time.perf_counter() - start, 2)
    summary["finished_at"] = utc_now()
    target = Path(job["part"])
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with open(temporary, "wb") as handle:
        np.savez(handle, summary=np.array(json.dumps(summary)), **columns)
    os.replace(temporary, target)
    return summary


def git(*command) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *command], text=True, capture_output=True).stdout.strip()


def consolidate(out: Path, name: str, spectra: list[dict], tools: Path, workers: int) -> Path:
    """Gather the parts of a complete dataset into one HDF5 and a manifest beside it; failed spectra keep no peaks."""
    summaries, columns = [], {key: [] for key in PEAK_COLUMNS}
    for spectrum in spectra:
        with np.load(part_path(out, name, spectrum["group"]), allow_pickle=False) as part:
            summary = json.loads(str(part["summary"]))
            for key in PEAK_COLUMNS:
                columns[key].append(part[key])
            summaries.append(summary)
    counts = np.array([column.size for column in columns["ppm"]])
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    source = DATASETS[name]["path"]
    with h5py.File(source, "r") as handle:
        attribute = "dataset_metadata" if "dataset_metadata" in handle.attrs else "metadata"
        source_metadata = handle.attrs[attribute]
        source_metadata = source_metadata.decode() if isinstance(source_metadata, bytes) else str(source_metadata)
    finished = sorted(s["finished_at"] for s in summaries)
    manifest = {
        "created_at": utc_now(), "dataset": name, "source": str(source),
        "source_metadata_attribute": attribute,
        "source_metadata_sha256": hashlib.sha256(source_metadata.encode()).hexdigest(),
        "spectra": len(summaries), "peaks": int(counts.sum()),
        "spectra_ok": sum(s["status"] == "ok" for s in summaries),
        "spectra_failed": {s["group"]: s["message"] for s in summaries if s["status"] != "ok"},
        "parts_finished_between": [finished[0], finished[-1]], "workers": workers,
        "procedure": "scripts/csf_fit_trial.py step 2 (docs/csf_fit_trial_plan.md): tallest TSP point -> TSP = 1e6 -> "
                     f"cut {ROI[0] - MARGIN:g}-{ROI[1] + MARGIN:g} ppm -> arPLS (cutoff {CUTOFF_PPM} ppm) -> "
                     "deep_picker_1d -> peak_fit_1d",
        "settings": {"roi_ppm": ROI, "margin_ppm": MARGIN, "tsp_window_ppm": TSP_WINDOW, "tsp_scale": TSP_SCALE,
                     "baseline": {**BASELINE, "lambda": "(cutoff / (2 pi step))^4", "ratio": 1e-3, "max_iter": 100,
                                  "code": "src/processing/baseline_fit.py:arpls_baseline"},
                     "deep_picker_1d": PICKER_ARGS, "peak_fit_1d": FITTER_ARGS,
                     "threads_per_process": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}},
        "tool_commit": subprocess.run(["git", "-C", str(tools.parent), "rev-parse", "HEAD"], text=True,
                                      capture_output=True).stdout.strip(),
        "tool_binaries_sha256": {n: sha256(tools / n) for n in ("deep_picker_1d", "peak_fit_1d")},
        "tool_version": "DEEP Picker package (version in each deep_picker_1d.log)",
        "script_commit": git("rev-parse", "HEAD"), "script_dirty": bool(git("status", "--porcelain")),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "h5py": h5py.__version__},
        "peak_columns": {key: unit for key, (_, unit) in PEAK_COLUMNS.items()},
        "record_columns": "spectrum_id, group, source, peak_start, peak_count, " + ", ".join(NUMBER_FIELDS + COUNT_FIELDS),
    }
    target = out / DATASETS[name]["output"]
    partial = target.with_name(target.name + ".partial")
    with h5py.File(partial, "w") as handle:
        handle.attrs["manifest"] = json.dumps(manifest, ensure_ascii=False)
        peaks = handle.create_group("peaks")
        for key, (dtype, unit) in PEAK_COLUMNS.items():
            values = np.concatenate(columns[key]).astype(dtype)
            peaks.create_dataset(key, data=values, compression="gzip", shuffle=True)
            peaks[key].attrs["meaning"] = unit
        records = handle.create_group("records")
        text = h5py.string_dtype()
        records.create_dataset("spectrum_id", data=np.array([s["spectrum_id"] for s in summaries], dtype="int32"))
        for key in ("group", "source", "status"):
            records.create_dataset(key, data=np.array([s.get(key, "") for s in summaries], dtype=object), dtype=text)
        records.create_dataset("peak_start", data=starts.astype("int64"))
        records.create_dataset("peak_count", data=counts.astype("int32"))
        for key in NUMBER_FIELDS:
            records.create_dataset(key, data=np.array([s.get(key, np.nan) if s.get(key) is not None else np.nan
                                                       for s in summaries], dtype="float64"))
        for key in COUNT_FIELDS:
            records.create_dataset(key, data=np.array([s.get(key, -1) for s in summaries], dtype="int32"))
        handle.attrs["complete"] = True
    with h5py.File(partial, "r") as handle:   # read back before publishing
        if handle["records/peak_count"][:].sum() != handle["peaks/ppm"].shape[0] or handle["records/spectrum_id"].shape[0] != len(spectra):
            raise RuntimeError("consolidated file does not add up")
    os.replace(partial, target)
    target.with_name(target.name + ".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                                                 encoding="utf-8")
    return target


def parse_ids(text: str) -> set[int]:
    ids = set()
    for piece in text.split(","):
        if "-" in piece:
            low, high = piece.split("-")
            ids.update(range(int(low), int(high) + 1))
        elif piece:
            ids.add(int(piece))
    return ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "derived/csf_c3_deeppicker_arpls_L0.1")
    parser.add_argument("--tools", type=Path, default=TOOLS_ROOT / "DeepPicker/build")
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--ids", default=None, help="only these spectrum ids, e.g. 0-99 or 1115,8182")
    parser.add_argument("--keep-first", type=int, default=20,
                        help="keep the tool files of the first N spectra of the dataset (always for failures)")
    parser.add_argument("--keep-all", action="store_true", help="keep the tool files of every spectrum processed")
    parser.add_argument("--consolidate-only", action="store_true")
    args = parser.parse_args()

    name, kind = args.dataset, DATASETS[args.dataset]["kind"]
    spectra = list_spectra(name)
    position = {s["group"]: i for i, s in enumerate(spectra)}
    chosen = [s for s in spectra if args.ids is None or s["spectrum_id"] in parse_ids(args.ids)]
    log = args.out / "progress.log"
    args.out.mkdir(parents=True, exist_ok=True)

    def note(text: str) -> None:
        line = f"{utc_now()} {name}: {text}"
        print(line, flush=True)
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    pending = [] if args.consolidate_only else [
        s for s in chosen if (read_summary(part_path(args.out, name, s["group"])) or {}).get("status") != "ok"]
    if pending:
        note(f"{len(pending)} of {len(chosen)} chosen spectra to compute, {args.workers} processes, "
             f"script {git('rev-parse', '--short', 'HEAD')}{' (dirty)' if git('status', '--porcelain') else ''}")
        jobs = [{"kind": kind, "path": str(DATASETS[name]["path"]), "tools": str(args.tools), **s,
                 "work": str(args.out / "work"), "part": str(part_path(args.out, name, s["group"])),
                 "keep": args.keep_all or position[s["group"]] < args.keep_first,
                 "keep_dir": str(args.out / "tool_files" / name / s["group"])} for s in pending]
        start, done, failed = time.time(), 0, []
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for future in as_completed([pool.submit(process, job) for job in jobs]):
                summary = future.result()
                done += 1
                if summary["status"] != "ok":
                    failed.append(summary["group"])
                    note(f"FAILED {summary['group']}: {summary['message']}")
                if done % 100 == 0 or done == len(jobs):
                    rate = done / (time.time() - start)
                    note(f"{done}/{len(jobs)} done, {len(failed)} failed, {rate * 60:.1f} per minute, "
                         f"about {(len(jobs) - done) / rate / 60:.0f} min left")
        if failed:
            note(f"{len(failed)} spectra failed; run the same command again to retry them")

    summaries = {s["group"]: read_summary(part_path(args.out, name, s["group"])) for s in spectra}
    missing = [group for group, summary in summaries.items() if summary is None]
    if missing:
        note(f"{len(spectra) - len(missing)} of {len(spectra)} spectra have a part; not consolidating yet")
        return 0
    target = consolidate(args.out, name, spectra, args.tools, args.workers)
    failed = sorted(group for group, summary in summaries.items() if summary["status"] != "ok")
    note(f"consolidated {len(spectra)} spectra into {target}; failed {len(failed)}" + (f": {', '.join(failed)}" if failed else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
