#!/usr/bin/env python3
"""C2 of CSF-G1: is the operational Rop biased when fit_tsp ends at the lower sigma bound?

For the 60 csf_c3 records of the B8 sample (spinsense-ml results/csf_g1/b8_20261019), the
TSP contribution is rebuilt from the record's metadata with the pinned T1 consumer
(scripts/csf_t1/components.py, hash checked). Its true maxima are compared with the
operational `height` (Rop_op) of that sample:
- phased: continuous maximum of the observed (phased) TSP line without background or
  noise; the grid values of T1 are refined with the analytic complex Voigt, and the two
  are compared on the grid;
- unphased: T1 `Signal.maximum()` of the clean TSP line.
Only `ppm` and the `metadata` attribute of these 60 groups are read. Criterion C2-1 is in
docs/csf_g1_kryteria.md (written before this run).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import wofz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spinforge_h5 import spectrum_group_name  # noqa: E402
from spinforge_paths import DATA_ROOT  # noqa: E402

T1 = Path("/home/paulina/Documents/spinsense-ml")
SAMPLE = T1 / "results/csf_g1/b8_20261019/sample.json"
CSF_C3 = DATA_ROOT / "outputs/csf_c3_12500_seed42/csf_c3_12500_seed42.h5"
OUT = DATA_ROOT / "derived/csf_g1_r1/c2"
SIGMA_BOUNDARY = 5e-5 * 1.01


def load_t1_components():
    pinned = json.loads((T1 / "scripts/csf_t2/legacy_hashes.json").read_text())
    path = T1 / "scripts/csf_t1/components.py"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != pinned["scripts/csf_t1/components.py"]:
        raise RuntimeError("pinned T1 components.py changed")
    spec = importlib.util.spec_from_file_location("t1_components", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, digest


def analytic_observed(sig, m: dict, x: np.ndarray, ref_shift: float, x_full: np.ndarray) -> np.ndarray:
    """Observed TSP line from the complex Voigt, with T1's phases taken as slowly varying."""
    span = x_full[-1] - x_full[0]
    centre_full = (x_full[0] + x_full[-1]) / 2

    def angle(phi0, phi1, pivot):
        pivot = centre_full if pivot is None else pivot
        return np.deg2rad(phi0 + phi1 * (x - pivot) / span)

    total = np.zeros_like(x, dtype=complex)
    for i, (mu, a) in enumerate(zip(sig.positions + ref_shift, sig.amplitudes)):
        z = (x - mu + 1j * sig.gamma) / (sig.sigma * np.sqrt(2))
        line = a * wofz(z) / (sig.sigma * np.sqrt(2 * np.pi))
        line *= np.cos(np.deg2rad(m["subpeak_phase0_deg"][i]))
        total += line
    phi = np.zeros_like(x)
    if m["phase_applied"]:
        phi += angle(m["phase0_deg"], m["phase1_deg"], m["phase_pivot_ppm"])
    if m["multiplet_artifact_applied"]:
        raise ValueError("multiplet artefacts on TSP are not handled")
    phi += angle(m["global_phase0_deg"], m["global_phase1_deg"], m["global_phase_pivot_ppm"])
    return np.real(total * np.exp(1j * phi))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    t1, t1_hash = load_t1_components()
    sample = json.loads(SAMPLE.read_text())
    records = sample["records"]
    rows = []
    with h5py.File(CSF_C3, "r") as handle:
        manifest = json.loads(handle.attrs["dataset_metadata"])
        for rec in records:
            group = handle[spectrum_group_name(rec["spectrum_id"])]
            x = group["ppm"][:].astype(float)
            meta = json.loads(group.attrs["metadata"])
            if meta.get("spectrum_id") != rec["spectrum_id"]:
                raise ValueError("spectrum id mismatch")
            t1.validate_full_axis(x, meta, manifest)
            signals, _ = t1.parse_components(meta)
            tsp = [s for k, s in signals.items() if k.startswith("TSP-d4__")]
            if len(tsp) != 1:
                raise ValueError("expected one TSP signal")
            sig = tsp[0]
            ref_shift = float(meta["reference_shift"])
            grid_obs = sig.observed(x, ref_shift)
            near = np.abs(x) <= 0.02
            i = int(np.argmax(np.where(near, grid_obs, -np.inf)))
            x_full = x + ref_shift
            # agreement of the analytic form with T1's Hilbert phase on the grid around the peak
            local = np.abs(x - x[i]) <= 0.01
            analytic_grid = analytic_observed(sig, sig.metadata, x_full[local], ref_shift, x_full)
            agreement = float(np.max(np.abs(analytic_grid - grid_obs[local])) / grid_obs[i])
            f = lambda t: -float(analytic_observed(sig, sig.metadata, np.array([t + ref_shift]), ref_shift, x_full)[0])
            opt = minimize_scalar(f, bounds=(x[max(i - 2, 0)], x[min(i + 2, x.size - 1)]), method="bounded",
                                  options={"xatol": 1e-12})
            true_phased = max(-float(opt.fun), float(grid_obs[i]))
            true_unphased, _ = sig.maximum()
            reasons = list(rec["reasons"])
            if rec["valid"]:
                cls = "strict_pass"
            elif reasons == ["width_boundary"] and rec["sigma"] <= SIGMA_BOUNDARY:
                cls = "width_boundary_only"
            else:
                cls = "other_rejection"
            rows.append({
                "spectrum_id": rec["spectrum_id"], "stratum": rec["stratum"], "line_shape_source": rec["line_shape_source"],
                "class": cls, "reasons": reasons, "rop_op": rec["height"], "rop_true_phased": true_phased,
                "rop_true_grid_max": float(grid_obs[i]), "rop_true_unphased": float(true_unphased),
                "err_phased": rec["height"] / true_phased - 1.0, "err_unphased": rec["height"] / true_unphased - 1.0,
                "fit_sigma": rec["sigma"], "fit_gamma": rec["gamma"], "true_sigma": sig.sigma, "true_gamma": sig.gamma,
                "global_phase0_deg": sig.metadata["global_phase0_deg"], "analytic_vs_t1_grid_rel": agreement,
            })
    summary = {}
    for cls in ("strict_pass", "width_boundary_only", "other_rejection"):
        e = np.array([abs(r["err_phased"]) for r in rows if r["class"] == cls])
        u = np.array([abs(r["err_unphased"]) for r in rows if r["class"] == cls])
        s = np.array([r["err_phased"] for r in rows if r["class"] == cls])
        summary[cls] = {"n": int(e.size)} | ({} if not e.size else {
            "abs_err_phased_median": float(np.median(e)), "abs_err_phased_p95": float(np.percentile(e, 95)),
            "abs_err_phased_max": float(e.max()), "signed_err_phased_median": float(np.median(s)),
            "abs_err_unphased_median": float(np.median(u)), "abs_err_unphased_max": float(u.max())})
    limit = max(0.01, summary["strict_pass"].get("abs_err_phased_p95", 0.0))
    observed = summary["width_boundary_only"].get("abs_err_phased_p95", float("nan"))
    verdict = {"criterion": "C2-1 (docs/csf_g1_kryteria.md)", "limit": limit, "observed_p95": observed,
               "passed": bool(observed <= limit)}
    result = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sample": str(SAMPLE),
              "sample_sha256": hashlib.sha256(SAMPLE.read_bytes()).hexdigest(), "source": str(CSF_C3),
              "t1_components_sha256": t1_hash, "read": "ppm and metadata of the 60 sample groups",
              "summary": summary, "verdict": verdict,
              "max_analytic_vs_t1_grid_rel": max(r["analytic_vs_t1_grid_rel"] for r in rows), "records": rows}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "c2.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("summary", "verdict", "max_analytic_vs_t1_grid_rel")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
