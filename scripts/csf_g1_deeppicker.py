#!/usr/bin/env python3
"""DeepPicker for every record of a CSF-G1 role file, absent and trace states included.

Each record goes through the procedure of the csf_c3 run (scripts/csf_fit_trial.py,
called unchanged): tallest TSP point within 0.05 ppm, TSP = 1e6, cut 0.4-4.3 ppm,
arPLS at a 0.1 ppm cutoff (lambda = (L / (2 pi step))^4, ratio 0.001, 100 iterations),
deep_picker_1d and peak_fit_1d with the same binaries and settings.

New against csf_c3:
- explicit input and output paths; an existing consolidated output is never replaced;
- a part is reused only when its key matches: record content (ppm, intensity and
  metadata), this script, csf_fit_trial.py, the binaries and the settings;
- failed records stay failed with their message (rerun with --retry-failed to try again);
- per-peak flags without ground truth (free_absurd as in csf_gt_vs_deeppicker.py):
  support max(4.3 sigma + 100 gamma, 5 step) on the cut grid, E = step sum max(p -
  max(corrected, 0) - 2 tool_noise, 0), A = step sum p, U = median unit area of the
  record's nonzero ROI peaks; free_absurd = E/A >= 0.5 and E >= 5 tool_noise U. Invalid
  tool noise, U or A gives -1 (unavailable), never False;
- R3 (owner, 2026-10-20): records are kept; a free_absurd peak gets exclude_from_d_input
  = 1 and stays in the export;
- the G1 adapter: ppm_model = ppm + tsp_ppm - rop.centre, height_rel = height / (factor
  * rop.height), with Rop from the record's own fit_tsp (NaN when that fit failed).
"""
import os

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
from scipy.special import wofz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from csf_fit_trial import (FITTER_ARGS, MARGIN, PICKER_ARGS, ROI, TSP_SCALE, TSP_WINDOW,  # noqa: E402
                           arpls_lambda, collect, prepare, run_tools, sha256)
from spinforge_h5 import spectrum_group_name  # noqa: E402
from spinforge_paths import TOOLS_ROOT  # noqa: E402

CUTOFF_PPM = 0.1
BASELINE = {"method": "arpls", "cutoff_ppm": CUTOFF_PPM}
ABSURD_FRACTION, ABSURD_LINE, FREE_NOISE_K = 0.5, 5.0, 2.0
POLICY = "g1-r3-keep-records-exclude-free-absurd-peaks-v1"
PEAK_COLUMNS = {
    "spectrum_id": ("int32", "record index"),
    "ppm": ("float64", "centre, ppm against the tallest TSP point"),
    "ppm_record": ("float64", "centre on the record's own axis: ppm + tsp_ppm"),
    "ppm_model": ("float64", "G1 adapter: ppm + tsp_ppm - rop.centre (NaN without Rop)"),
    "height": ("float64", "height on the tool scale, tallest TSP point = 1e6"),
    "height_record": ("float64", "height in the record's units: height / factor"),
    "height_rel": ("float64", "G1 adapter: height / (factor * rop.height) (NaN without Rop)"),
    "sigma_ppm": ("float64", "Gaussian standard deviation, ppm"),
    "gamma_ppm": ("float64", "Lorentzian half-width at half maximum, ppm"),
    "fwhm_ppm": ("float64", "FWHM reported by peak_fit_1d, ppm"),
    "integral": ("float64", "INTEGRAL column of peak_fit_1d"),
    "confidence": ("float32", "CONFIDENCE column of peak_fit_1d"),
    "rounds": ("int16", "fitting rounds used; 50 is the limit (not a rejection)"),
    "background": ("int8", "BACKGROUND flag of peak_fit_1d"),
    "zero_height": ("bool", "row of height 0 listed by peak_fit_1d"),
    "in_roi": ("bool", f"centre within {ROI[0]}-{ROI[1]} ppm against TSP"),
    "free_area": ("float64", "E: area of the profile above max(corrected, 0) + 2 tool_noise, on the cut grid"),
    "area": ("float64", "A: area of the profile on its support, on the cut grid"),
    "free_absurd": ("int8", "1 absurd, 0 not, -1 unavailable (invalid noise, U or A)"),
    "exclude_from_d_input": ("int8", "R3: 1 when free_absurd = 1; the peak stays in the export"),
}
NUMBER_FIELDS = ("tsp_ppm", "tsp_height", "factor", "step_ppm", "lam", "tool_noise", "median_unit_area",
                 "rop_centre", "rop_height", "seconds_total")
COUNT_FIELDS = ("n_points", "picked", "fitted_rows", "fitted_nonzero", "nonzero_in_roi", "background_nonzero",
                "rounds_at_limit_nonzero", "free_absurd_peaks", "unavailable_peaks", "all_finite")


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def voigt_unit(x, centre, sigma, gamma):
    z = (x - centre + 1j * gamma) / (sigma * np.sqrt(2))
    return np.real(wofz(z)) / np.real(wofz(1j * gamma / (sigma * np.sqrt(2))))


def unit_area(sigma, gamma):
    sigma, gamma = np.abs(np.asarray(sigma, float)), np.abs(np.asarray(gamma, float))
    area = np.pi * gamma
    g = sigma > 0
    s = sigma[g] * np.sqrt(2.0)
    area[g] = s * np.sqrt(np.pi) / np.real(wofz(1j * gamma[g] / s))
    return area


def free_flags(x, corrected, peaks, tool_noise):
    step = float((x[-1] - x[0]) / (x.size - 1))
    n = len(peaks)
    free_area, area = np.full(n, np.nan), np.full(n, np.nan)
    flag = np.full(n, -1, dtype=np.int8)
    noise_ok = tool_noise is not None and np.isfinite(tool_noise) and tool_noise > 0
    real = np.array([p["height"] != 0 and all(np.isfinite([p["height"], p["sigma"], p["gamma"]])) for p in peaks], bool)
    roi = np.array([ROI[0] <= p["ppm"] <= ROI[1] for p in peaks], bool)
    use = real & roi
    median_u = float(np.median(unit_area([p["sigma"] for p in np.array(peaks)[use]], [p["gamma"] for p in np.array(peaks)[use]]))) \
        if use.any() else float("nan")
    data_pos = np.maximum(corrected, 0.0)
    for j, p in enumerate(peaks):
        if not real[j]:
            continue
        reach = max(4.3 * abs(p["sigma"]) + 100.0 * abs(p["gamma"]), 5 * step)
        a, b = np.searchsorted(x, p["ppm"] - reach), np.searchsorted(x, p["ppm"] + reach)
        prof = p["height"] * voigt_unit(x[a:b], p["ppm"], abs(p["sigma"]), abs(p["gamma"]))
        total = float(prof.sum())
        A = total * step
        E = float(np.maximum(prof - data_pos[a:b] - FREE_NOISE_K * (tool_noise if noise_ok else 0.0), 0.0).sum()) * step
        free_area[j], area[j] = E, A
        if not noise_ok or not np.isfinite(median_u) or median_u <= 0 or not np.isfinite(A) or A <= 0:
            continue
        flag[j] = int(E / A >= ABSURD_FRACTION and E >= ABSURD_LINE * tool_noise * median_u)
    return free_area, area, flag, median_u


def process(job: dict) -> dict:
    start = time.perf_counter()
    summary = {"spectrum_id": job["spectrum_id"], "group": job["group"], "status": "ok", "message": "", "key": job["key"]}
    columns = {name: np.empty(0, dtype=dtype) for name, (dtype, _) in PEAK_COLUMNS.items()}
    try:
        with h5py.File(job["path"], "r") as h5:
            g = h5[job["group"]]
            data = {"ppm": g["ppm"][:].astype(float), "intensity": g["intensity"][:].astype(float),
                    "water": g["water"][:].astype(float), "metadata": json.loads(g.attrs["metadata"])}
        spec = {"kind": "simulation", "key": job["group"], "group": job["group"]}
        prep = prepare(spec, data)
        x = prep["x"]
        step = float((x[-1] - x[0]) / (x.size - 1))
        Path(job["work"]).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=job["work"]) as tmp:
            folder, done = Path(tmp), False
            try:
                record = run_tools(folder, prep, Path(job["tools"]), True, BASELINE)
                fit = collect(folder, prep, record)
                problems = [f"{n} exited with {r['returncode']}" for n, r in record.items() if r["returncode"] != 0] + fit["errors"]
                if problems:
                    raise RuntimeError("; ".join(problems))
                done = True
            finally:
                if job["keep"] or not done:
                    shutil.copytree(folder, Path(job["keep_dir"]), dirs_exist_ok=True)
        peaks = fit["peaks"]
        for p in peaks:
            p["sigma"], p["gamma"] = p["sigma_points"] * step, p["gamma_points"] * step
        free_area, area, flag, median_u = free_flags(x, fit["corrected"], peaks, fit["tool_noise"])
        rop = data["metadata"].get("rop_fit", {})
        rc, rh = (float(rop["centre"]), float(rop["height"])) if "height" in rop else (np.nan, np.nan)
        ppm = np.array([p["ppm"] for p in peaks], float)
        height = np.array([p["height"] for p in peaks], float)
        columns.update({
            "spectrum_id": np.full(len(peaks), job["spectrum_id"], "int32"), "ppm": ppm,
            "ppm_record": ppm + prep["tsp_ppm"], "ppm_model": ppm + prep["tsp_ppm"] - rc,
            "height": height, "height_record": height / prep["factor"], "height_rel": height / (prep["factor"] * rh),
            "sigma_ppm": np.array([p["sigma"] for p in peaks], float), "gamma_ppm": np.array([p["gamma"] for p in peaks], float),
            "fwhm_ppm": np.array([p["fwhm_mppm"] / 1e3 for p in peaks], float),
            "integral": np.array([p["integral"] for p in peaks], float),
            "confidence": np.array([p["confidence"] for p in peaks], "float32"),
            "rounds": np.array([p["rounds"] for p in peaks], "int16"),
            "background": np.array([p["background"] for p in peaks], "int8"),
            "zero_height": height == 0, "in_roi": (ppm >= ROI[0]) & (ppm <= ROI[1]),
            "free_area": free_area, "area": area, "free_absurd": flag,
            "exclude_from_d_input": (flag == 1).astype("int8"),
        })
        nonzero = np.asarray(fit["peaks_real"], bool)
        summary.update({
            "tsp_ppm": prep["tsp_ppm"], "tsp_height": prep["tsp_height"], "factor": prep["factor"], "step_ppm": step,
            "lam": arpls_lambda(CUTOFF_PPM, step), "tool_noise": fit["tool_noise"], "median_unit_area": median_u,
            "rop_centre": rc, "rop_height": rh, "n_points": int(x.size), "picked": len(fit["picked"]),
            "fitted_rows": len(peaks), "fitted_nonzero": int(nonzero.sum()),
            "nonzero_in_roi": int((nonzero & columns["in_roi"]).sum()),
            "background_nonzero": int((nonzero & (columns["background"] == 1)).sum()),
            "rounds_at_limit_nonzero": int((nonzero & (columns["rounds"] >= 50)).sum()),
            "free_absurd_peaks": int((flag == 1).sum()), "unavailable_peaks": int(((flag == -1) & nonzero).sum()),
            "all_finite": int(fit["checks"]["all_finite"] and all(fit["peaks_finite"])),
        })
    except Exception as error:
        summary.update(status="failed", message=f"{type(error).__name__}: {error}")
    summary["seconds_total"] = round(time.perf_counter() - start, 2)
    summary["finished_at"] = utc()
    target = Path(job["part"])
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with open(tmp, "wb") as handle:
        np.savez(handle, summary=np.array(json.dumps(summary, default=float)), **columns)
    os.replace(tmp, target)
    return summary


def read_summary(path: Path) -> dict | None:
    try:
        with np.load(path, allow_pickle=False) as part:
            return json.loads(str(part["summary"]))
    except (OSError, ValueError, KeyError):
        return None


def git(*command) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *command], text=True, capture_output=True).stdout.strip()


def file_sha(path: Path) -> str:
    return sha256(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--h5", type=Path, required=True, help="CSF-G1 role file")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tools", type=Path, default=TOOLS_ROOT / "DeepPicker/build")
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--ids", default=None, help="e.g. 0-9; no consolidation")
    parser.add_argument("--keep-first", type=int, default=10)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    name = args.h5.stem
    target = args.out / f"{name}_deeppicker_arpls_L0.1.h5"
    if target.exists():
        raise SystemExit(f"{target} exists; it is never replaced")
    args.out.mkdir(parents=True, exist_ok=True)
    binaries = {n: file_sha(args.tools / n) for n in ("deep_picker_1d", "peak_fit_1d")}
    code = {"script": file_sha(Path(__file__)), "csf_fit_trial": file_sha(ROOT / "scripts/csf_fit_trial.py")}
    settings = {"roi": ROI, "margin": MARGIN, "tsp_window": TSP_WINDOW, "tsp_scale": TSP_SCALE, "baseline": BASELINE,
                "picker": PICKER_ARGS, "fitter": FITTER_ARGS, "free": [ABSURD_FRACTION, ABSURD_LINE, FREE_NOISE_K]}
    base_key = hashlib.sha256(json.dumps({"binaries": binaries, "code": code, "settings": settings}, sort_keys=True).encode()).hexdigest()
    with h5py.File(args.h5, "r") as h5:
        groups = sorted(k for k in h5 if k.startswith("spectrum_"))
        manifest_in = json.loads(h5.attrs["dataset_metadata"])
        record_keys = {}
        for gname in groups:
            g = h5[gname]
            digest = hashlib.sha256()
            digest.update(g["ppm"][:].tobytes()); digest.update(g["intensity"][:].tobytes())
            digest.update(str(g.attrs["metadata"]).encode())
            record_keys[gname] = hashlib.sha256((digest.hexdigest() + base_key).encode()).hexdigest()
    chosen = groups
    if args.ids:
        lo, hi = (int(v) for v in args.ids.split("-"))
        chosen = [spectrum_group_name(i) for i in range(lo, hi + 1)]
    log = args.out / "progress.log"

    def note(text):
        line = f"{utc()} {name}: {text}"
        print(line, flush=True)
        with open(log, "a") as handle:
            handle.write(line + "\n")

    def part(gname):
        return args.out / "parts" / f"{gname}.npz"

    pending = []
    for gname in chosen:
        s = read_summary(part(gname))
        if s is None or s.get("key") != record_keys[gname] or (args.retry_failed and s["status"] != "ok"):
            pending.append(gname)
    if pending:
        note(f"{len(pending)} of {len(chosen)} records to compute, {args.workers} processes, script "
             f"{git('rev-parse', '--short', 'HEAD')}{' (dirty)' if git('status', '--porcelain') else ''}")
        jobs = [{"spectrum_id": int(g.split("_")[1]), "group": g, "path": str(args.h5), "tools": str(args.tools),
                 "key": record_keys[g], "work": str(args.out / "work"), "part": str(part(g)),
                 "keep": groups.index(g) < args.keep_first, "keep_dir": str(args.out / "tool_files" / g)} for g in pending]
        start, done, failed = time.time(), 0, []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(process, j) for j in jobs]):
                s = future.result()
                done += 1
                if s["status"] != "ok":
                    failed.append(s["group"]); note(f"FAILED {s['group']}: {s['message']}")
                if done % 100 == 0 or done == len(jobs):
                    rate = done / (time.time() - start)
                    note(f"{done}/{len(jobs)} done, {len(failed)} failed, {rate * 60:.1f}/min")
    if args.ids:
        return 0
    summaries = [read_summary(part(g)) for g in groups]
    if any(s is None or s.get("key") != record_keys[g] for s, g in zip(summaries, groups)):
        note("not every record has a current part; not consolidating")
        return 1
    cols = {k: [] for k in PEAK_COLUMNS}
    for g in groups:
        with np.load(part(g), allow_pickle=False) as p:
            for k in PEAK_COLUMNS:
                cols[k].append(p[k])
    counts = np.array([c.size for c in cols["ppm"]])
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    manifest = {"created_at": utc(), "input": str(args.h5), "input_sha256": file_sha(args.h5),
                "input_dataset_metadata_sha256": hashlib.sha256(json.dumps(manifest_in, sort_keys=True, default=float).encode()).hexdigest(),
                "input_code": manifest_in.get("code"), "records": len(groups), "peaks": int(counts.sum()),
                "records_ok": sum(s["status"] == "ok" for s in summaries),
                "records_failed": {s["group"]: s["message"] for s in summaries if s["status"] != "ok"},
                "procedure": "csf_fit_trial step 2: tallest TSP point -> TSP = 1e6 -> cut 0.4-4.3 ppm -> arPLS (0.1 ppm) -> "
                             "deep_picker_1d -> peak_fit_1d", "settings": settings, "binaries_sha256": binaries,
                "tool_commit": subprocess.run(["git", "-C", str(args.tools.parent), "rev-parse", "HEAD"], text=True,
                                              capture_output=True).stdout.strip(),
                "code_sha256": code, "script_commit": git("rev-parse", "HEAD"), "script_dirty": bool(git("status", "--porcelain")),
                "r3_policy": POLICY, "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                                     "h5py": h5py.__version__},
                "peak_columns": {k: u for k, (_, u) in PEAK_COLUMNS.items()}, "workers": args.workers}
    partial = target.with_name(target.name + ".partial")
    with h5py.File(partial, "w") as h5:
        h5.attrs["manifest"] = json.dumps(manifest, default=float)
        pk = h5.create_group("peaks")
        for k, (dtype, unit) in PEAK_COLUMNS.items():
            pk.create_dataset(k, data=np.concatenate(cols[k]).astype(dtype), compression="gzip", shuffle=True)
            pk[k].attrs["meaning"] = unit
        rec = h5.create_group("records")
        text = h5py.string_dtype()
        rec.create_dataset("spectrum_id", data=np.array([s["spectrum_id"] for s in summaries], "int32"))
        for k in ("group", "status", "message", "key"):
            rec.create_dataset(k, data=np.array([s.get(k, "") for s in summaries], dtype=object), dtype=text)
        rec.create_dataset("peak_start", data=starts.astype("int64"))
        rec.create_dataset("peak_count", data=counts.astype("int32"))
        for k in NUMBER_FIELDS:
            rec.create_dataset(k, data=np.array([s.get(k) if s.get(k) is not None else np.nan for s in summaries], float))
        for k in COUNT_FIELDS:
            rec.create_dataset(k, data=np.array([s.get(k, -1) for s in summaries], "int32"))
        h5.attrs["complete"] = True
    os.replace(partial, target)
    target.with_name(target.name + ".manifest.json").write_text(json.dumps(manifest, indent=1, default=float) + "\n")
    note(f"consolidated {len(groups)} records, {int(counts.sum())} peaks, failed {len(manifest['records_failed'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
