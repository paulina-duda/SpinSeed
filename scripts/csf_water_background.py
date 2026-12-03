#!/usr/bin/env python3
"""Read-only diagnosis of the water background of a CSF Voigt dataset against its signal.

The measure is the owner's illustration of background against signal: the lowest
point in 3.70-3.80 ppm as a percentage of the highest point in 0.5-4.2 ppm. It is
computed on every record of the dataset, on the experiments the water library was
built from, and on the records with the water redrawn or rescaled the ways a repair
could do it. Nothing is written to the dataset, the library or the experiments.

Signal level is a probabilistic-quotient style number: the median, over six
well-separated signals, of a signal's height divided by its median height in the
source experiments. A height is the maximum in the signal's window minus the minimum
within 0.03 ppm around the window, so a background under the signal cancels.

Experiments are read the way the library builder read them: the Bruker 1r (scaled by
2**NC_proc) or the TopSpin text export, then the axis moved so the tallest point
within 0.2 ppm of 0 sits at 0 and the spectrum scaled so that point is 1e6.
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spinforge_paths import DATA_ROOT  # noqa: E402
from processing.experimental_spectra import find_experiments, read_experiment, tsp_aligned  # noqa: E402
from processing.signal_level import (LEVEL_MARGIN, LEVEL_SIGNALS,  # noqa: E402
                                     signal_heights as heights, signal_level as level)

LOW_WINDOW = (3.70, 3.80)
PEAK_WINDOW = (0.5, 4.2)
GLUCOSE_REGION = (3.20, 3.95)
WATER_POINTS = (0.6, 1.0, 2.0, 3.0, 3.75, 4.2, 4.4, 5.6, 6.0, 7.5, 9.0)
RECORD_RANGE = (0.40, 4.30)
PILOT_MAX = 6.8   # highest value of the measure in the three pilot experiments

# The owner's decisions of 2026-10-14 (docs/csf_water_background.md) on which source
# experiments a new library may draw on, matched by prefix of the library's source name.
POOL = (
    ("pilot, may be tested", ("CSF_279_1_", "CSF_281_3_", "CSF_283_5_5A_")),
    ("fit trial, development", ("CSF_B_14_", "CSF_284_6_5B_")),
    ("excluded, atypical", ("CSF_287_9_", "CSF_280_2_", "CSF_B_15_")),
)
FIGURE_SOURCES = ("CSF_B_14_", "CSF_284_6_5B_", "CSF_279_1_")
FIGURE_RANGE = (2.8, 4.25)   # stops short of the water peak's foot, which would set the scale
WORST_SOURCE = "CSF_287_9_"


def window(ppm, low, high):
    return (ppm >= low) & (ppm <= high)


def measure(ppm, y) -> float:
    return float(100.0 * y[window(ppm, *LOW_WINDOW)].min() / y[window(ppm, *PEAK_WINDOW)].max())


def pool_of(source: str) -> str:
    for label, prefixes in POOL:
        if source.startswith(prefixes):
            return label
    return "allowed"


def series_of(source: str, mode: str) -> str:
    if mode == "txt":
        return "CSF_B text export"
    return "CSF_B 100 ul D2O" if "100ulD2O" in source else "CSF_2xx control"


def short(source: str) -> str:
    for tail in ("_control_D2O_TSP_256_presat", "_norma_100ulD2O_TSP_256_presat", "_norma_presat",
                 "_control_presat"):
        source = source.replace(tail, "")
    return source


def load_library(path: Path) -> list:
    entries = []
    with h5py.File(path, "r") as h5:
        for key in sorted(k for k in h5.keys() if k.startswith("water_") and k != "water_mean"):
            entries.append({"id": key, "ppm": h5[key]["ppm"][:], "water": h5[key]["water"][:],
                            "metadata": json.loads(h5[key].attrs["metadata"])})
    return entries


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def percentiles(values, qs=(1, 5, 25, 50, 75, 95, 99)) -> dict:
    values = np.asarray(values, dtype=float)
    out = {f"p{q:02d}": float(np.percentile(values, q)) for q in qs}
    out["max"] = float(values.max())
    return out


def correlation(x, y) -> tuple:
    """Pearson r of log y on log x over positive pairs, the OLS slope and the count."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = (x > 0) & (y > 0)
    if keep.sum() < 3:
        return float("nan"), float("nan"), int(keep.sum())
    lx, ly = np.log(x[keep]), np.log(y[keep])
    return float(np.corrcoef(lx, ly)[0, 1]), float(np.polyfit(lx, ly, 1)[0]), int(keep.sum())


def source_table(library: list, experiments_root: Path) -> tuple:
    found = find_experiments(experiments_root)
    rows, spectra = [], {}
    for entry in library:
        meta = entry["metadata"]
        if meta.get("augmented"):
            continue
        source = meta["source"]
        if source not in found:
            raise FileNotFoundError(f"no experiment titled {source} under {experiments_root}")
        mode, path = found[source]
        ppm, y = read_experiment(mode, path)
        ppm, y, scale = tsp_aligned(ppm, y)
        spectra[source] = (ppm, y)
        low = window(ppm, *LOW_WINDOW)
        peak = window(ppm, *PEAK_WINDOW)
        row = {
            "source": source, "short": short(source), "entry": entry["id"], "mode": mode,
            "series": series_of(source, mode), "pool": pool_of(source),
            "scale_factor": float(meta["scale_factor"]),
            "scale_factor_check": float(scale / meta["scale_factor"] - 1.0),
            "measure": measure(ppm, y), "valley": float(y[low].min()),
            "peak": float(y[peak].max()), "peak_ppm": float(ppm[peak][np.argmax(y[peak])]),
            "glucose_region": float(y[window(ppm, *GLUCOSE_REGION)].max() - y[low].min()),
        }
        row.update({f"h_{name}": value for name, value in heights(ppm, y).items()})
        for point in WATER_POINTS:
            row[f"W{point:g}"] = float(np.interp(point, entry["ppm"], entry["water"]))
        row["library_over_valley"] = row["W3.75"] / row["valley"] if row["valley"] > 0 else float("nan")
        rows.append(row)
    table = pd.DataFrame(rows)
    reference = {name: float(table[f"h_{name}"].median()) for name in LEVEL_SIGNALS}
    table["level"] = [level({n: r[f"h_{n}"] for n in LEVEL_SIGNALS}, reference) for _, r in table.iterrows()]
    table["glucose_over_lactate"] = table["glucose_region"] / table["h_lactate"]
    return table, reference, spectra


def correlation_table(sources: pd.DataFrame) -> pd.DataFrame:
    rows = []
    without = ~sources["source"].str.startswith(WORST_SOURCE)
    targets = [("valley", "valley")] + [(f"W{p:g}", f"library curve at {p:g} ppm") for p in WATER_POINTS]
    for column, label in targets:
        for against in ("level", "h_lactate", "glucose_region", "scale_factor"):
            r_all, _, n_all = correlation(sources[against], sources[column])
            r_wo, slope_wo, n_wo = correlation(sources.loc[without, against], sources.loc[without, column])
            rows.append({"quantity": label, "against": against, "r": r_all, "n": n_all,
                         "r_without_287_9": r_wo, "slope_without_287_9": slope_wo, "n_without_287_9": n_wo})
    return pd.DataFrame(rows)


def record_table(dataset: Path, provenance: Path, library: list, sources: pd.DataFrame,
                 reference: dict, gain: float) -> pd.DataFrame:
    by_source = {r.source: r for r in sources.itertuples()}
    originals = {e["metadata"]["source"]: e for e in library if not e["metadata"].get("augmented")}
    names = list(originals)
    log_levels = np.log([by_source[name].level for name in names])
    usable = np.array([not name.startswith(WORST_SOURCE) for name in names])

    def redrawn(name, ppm):
        return gain * np.interp(ppm, originals[name]["ppm"], originals[name]["water"])

    prov = pd.read_csv(provenance, sep="\t")
    rows = []
    with h5py.File(dataset, "r") as h5:
        first = h5[prov.group.iloc[0]]["ppm"][:]
        margin = 50
        part = slice(max(int(np.searchsorted(first, RECORD_RANGE[0])) - margin, 0),
                     int(np.searchsorted(first, RECORD_RANGE[1])) + margin)
        for r in prov.itertuples():
            group = h5[r.group]
            ppm, intensity, water = group["ppm"][part], group["intensity"][part], group["water"][part]
            if ppm[0] > RECORD_RANGE[0] or ppm[-1] < RECORD_RANGE[1]:
                raise ValueError(f"{r.group}: the read slice does not cover {RECORD_RANGE} ppm")
            signal = intensity - water
            low, peak = window(ppm, *LOW_WINDOW), window(ppm, *PEAK_WINDOW)
            at_min = int(np.argmin(intensity[low]))
            signal_heights = heights(ppm, signal)
            sim_level = level(signal_heights, reference)
            source = by_source[r.water_source]
            k = sim_level / source.level
            distance = np.abs(log_levels - np.log(sim_level))
            nearest = names[int(np.argmin(distance))]
            nearest_usable = names[int(np.argmin(np.where(usable, distance, np.inf)))]
            rows.append({
                "spectrum_id": r.spectrum_id, "group": r.group, "water_id": r.water_id,
                "source": r.water_source, "augmented": bool(r.water_augmented), "profile_id": r.profile_id,
                "measure": measure(ppm, intensity), "measure_signal_only": measure(ppm, signal),
                "water_at_min": float(water[low][at_min]), "water_3.75": float(np.interp(3.75, ppm, water)),
                "signal_peak": float(signal[peak].max()), "signal_peak_ppm": float(ppm[peak][np.argmax(signal[peak])]),
                "lactate": signal_heights["lactate"],
                "glucose_region": float(signal[window(ppm, *GLUCOSE_REGION)].max() - signal[low].min()),
                "level": sim_level, "level_ratio": k,
                "measure_scaled": measure(ppm, signal + k * water),
                "measure_scaled_gain1": measure(ppm, signal + k * water / gain),
                "nearest_source": nearest, "measure_nearest": measure(ppm, signal + redrawn(nearest, ppm)),
                "measure_nearest_without_287_9": measure(ppm, signal + redrawn(nearest_usable, ppm)),
            })
    return pd.DataFrame(rows)


def option_table(records: pd.DataFrame) -> pd.DataFrame:
    options = {
        "measure": "today: entry = record mod 50, gain 1.1",
        "measure_scaled": "entry x (simulated level / source level), gain 1.1",
        "measure_scaled_gain1": "entry x (simulated level / source level), no gain",
        "measure_nearest": "original of the source nearest in level, gain 1.1",
    }
    subsets = {"all records": np.ones(len(records), bool),
               "without CSF_287_9": ~records["source"].str.startswith(WORST_SOURCE).to_numpy()}
    rows = []
    for subset, keep in subsets.items():
        for column, label in options.items():
            if column == "measure_nearest" and subset != "all records":
                column = "measure_nearest_without_287_9"
            values = records.loc[keep, column].to_numpy()
            row = {"records": subset, "option": label, "n": int(keep.sum())}
            row.update(percentiles(values))
            row.update({f"above_{PILOT_MAX:g}": float((values > PILOT_MAX).mean()),
                        "above_10": float((values > 10).mean()), "above_20": float((values > 20).mean()),
                        "below_0": float((values < 0).mean())})
            rows.append(row)
    return pd.DataFrame(rows)


def entry_table(records: pd.DataFrame, library: list) -> pd.DataFrame:
    meta = {e["id"]: e["metadata"] for e in library}
    rows = []
    for entry, group in records.groupby("water_id"):
        m = meta[entry]
        values = group["measure"].to_numpy()
        rows.append({
            "entry": entry, "source": m["source"], "short": short(m["source"]),
            "copy_of": m.get("source_id") if m.get("augmented") else "", "records": len(group),
            "water_3.75": float(group["water_3.75"].median()),
            "min": float(values.min()), "p05": float(np.percentile(values, 5)), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(values.max()),
            "scaled_median": float(group["measure_scaled"].median()),
            "scaled_p95": float(np.percentile(group["measure_scaled"], 95)),
        })
    return pd.DataFrame(rows)


def source_summary(sources: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    grouped = records.groupby("source")
    summary = sources.set_index("source")[["short", "entry", "series", "pool", "scale_factor", "level",
                                           "measure", "W3.75", "library_over_valley"]].copy()
    summary["entries"] = grouped["water_id"].nunique()
    summary["records"] = grouped.size()
    summary["today_p05"] = grouped["measure"].quantile(0.05)
    summary["today_median"] = grouped["measure"].median()
    summary["today_p95"] = grouped["measure"].quantile(0.95)
    summary["scaled_median"] = grouped["measure_scaled"].median()
    summary["scaled_p05"] = grouped["measure_scaled"].quantile(0.05)
    summary["scaled_p95"] = grouped["measure_scaled"].quantile(0.95)
    return summary.reset_index().sort_values("measure")


def fit_trial_check(trial: Path, records: pd.DataFrame) -> pd.DataFrame:
    selection = json.loads((trial / "selection.json").read_text())
    by_group = records.set_index("group")
    rows = []
    for item in selection["simulations"]:
        arrays = np.load(trial / f"sim_{item['group']}" / "arrays.npz")
        rec = by_group.loc[item["group"]]
        rows.append({"spectrum": item["group"], "kind": "simulation", "water": item["water_id"],
                     "measure_trial_input": measure(arrays["ppm"], arrays["input"]),
                     "measure_record": rec["measure"], "level_ratio": rec["level_ratio"],
                     "measure_scaled": rec["measure_scaled"]})
    for item in selection["experiments"]:
        arrays = np.load(trial / f"exp_{item['group']}" / "arrays.npz")
        rows.append({"spectrum": item["group"], "kind": "pilot experiment", "water": item["source"],
                     "measure_trial_input": measure(arrays["ppm"], arrays["input"])})
    return pd.DataFrame(rows)


def write_figure(path: Path, sources: pd.DataFrame, spectra: dict, library: list, summary: pd.DataFrame) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    curves = {e["metadata"]["source"]: e for e in library if not e["metadata"].get("augmented")}
    picked = [s for prefix in FIGURE_SOURCES for s in sources["source"] if s.startswith(prefix)]
    titles = [f"{short(s)}: widmo (TSP = 10⁶) i krzywa water z biblioteki" for s in picked]
    titles.append("Miara tła: widmo źródłowe, dziś w csf_c2 i po przeskalowaniu wpisu (mediana, 5.–95. percentyl)")
    fig = make_subplots(rows=len(picked) + 1, cols=1, subplot_titles=titles, vertical_spacing=0.06)
    for row, source in enumerate(picked, start=1):
        ppm, y = spectra[source]
        keep = window(ppm, *FIGURE_RANGE)
        curve = curves[source]
        ckeep = window(curve["ppm"], *FIGURE_RANGE)
        fig.add_trace(go.Scattergl(x=ppm[keep], y=y[keep], name="widmo źródłowe", line=dict(color="#4a6fa5", width=1),
                                   showlegend=row == 1, legendgroup="spectrum"), row=row, col=1)
        fig.add_trace(go.Scattergl(x=curve["ppm"][ckeep], y=curve["water"][ckeep], name="krzywa water",
                                   line=dict(color="#c0392b", width=2), showlegend=row == 1, legendgroup="water"),
                      row=row, col=1)
        top = float(curve["water"][ckeep].max())
        bottom = float(min(curve["water"][ckeep].min(), y[keep].min()))
        fig.update_yaxes(range=[bottom - 0.1 * abs(top), 3.0 * top], title_text="TSP = 10⁶", row=row, col=1)
        fig.update_xaxes(autorange="reversed", title_text="ppm", row=row, col=1)
    last = len(picked) + 1
    names = summary["short"] + " (" + summary["pool"] + ")"
    fig.add_trace(go.Scatter(x=names, y=summary["measure"], mode="markers", name="widmo źródłowe",
                             marker=dict(symbol="diamond", size=10, color="#222222")), row=last, col=1)
    for column, lo, hi, label, color in (("today_median", "today_p05", "today_p95", "dziś", "#c0392b"),
                                         ("scaled_median", "scaled_p05", "scaled_p95", "po przeskalowaniu", "#27ae60")):
        fig.add_trace(go.Scatter(x=names, y=summary[column], mode="markers", name=label,
                                 marker=dict(size=8, color=color),
                                 error_y=dict(type="data", symmetric=False, array=summary[hi] - summary[column],
                                              arrayminus=summary[column] - summary[lo])), row=last, col=1)
    fig.update_yaxes(title_text="% najwyższego piku", row=last, col=1)
    fig.update_layout(height=430 * last, template="plotly_white", paper_bgcolor="white", plot_bgcolor="white",
                      title="csf_c2: tło water względem sygnału", legend=dict(orientation="h", y=1.02, x=0))
    fig.write_html(path, include_plotlyjs=True, full_html=True)


def main() -> None:
    default_dataset = DATA_ROOT / "outputs/csf_c2_12500_seed42/csf_c2_12500_seed42.h5"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=default_dataset)
    parser.add_argument("--fit-trial", type=Path, default=DATA_ROOT / "derived/csf_c2_fit_trial",
                        help="fit-trial directory whose six inputs are measured as a cross-check")
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "derived/csf_c2_water_background")
    args = parser.parse_args()

    with h5py.File(args.dataset, "r") as h5:
        manifest = json.loads(h5.attrs["dataset_metadata"])
    config = manifest["resolved_config"]
    library_path = Path(config["water_library_path"])
    experiments_root = Path(config["water_model_root"])
    gain = float(config.get("water_gain", 1.0))
    provenance = args.dataset.with_suffix(".provenance.tsv")

    library = load_library(library_path)
    sources, reference, spectra = source_table(library, experiments_root)
    records = record_table(args.dataset, provenance, library, sources, reference, gain)
    summary = source_summary(sources, records)
    options = option_table(records)
    entries = entry_table(records, library)
    correlations = correlation_table(sources)
    trial = fit_trial_check(args.fit_trial, records) if args.fit_trial.is_dir() else pd.DataFrame()

    args.out.mkdir(parents=True, exist_ok=True)
    tables = {"sources": sources, "source_summary": summary, "records": records, "entries": entries,
              "options": options, "correlations": correlations, "fit_trial_check": trial}
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.tsv", sep="\t", index=False, float_format="%.6g")
    write_figure(args.out / "figure.html", sources, spectra, library, summary)
    run = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": str(Path(__file__).relative_to(ROOT)), "git": git_state(),
        "dataset": str(args.dataset), "provenance": str(provenance), "library": str(library_path),
        "experiments_root": str(experiments_root), "fit_trial": str(args.fit_trial), "water_gain": gain,
        "measure": {"low_window_ppm": LOW_WINDOW, "peak_window_ppm": PEAK_WINDOW},
        "level": {"signals_ppm": LEVEL_SIGNALS, "margin_ppm": LEVEL_MARGIN, "reference_heights": reference},
        "pool": {label: list(prefixes) for label, prefixes in POOL},
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "h5py": h5py.__version__},
    }
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    print(f"records {len(records)}, library entries {len(entries)}, source experiments {len(sources)}")
    print(f"scale factor recomputed from the experiments: largest relative difference "
          f"{sources['scale_factor_check'].abs().max():.2e}")
    print("\nfit-trial cross-check\n", trial.round(3).to_string(index=False))
    print("\noptions\n", options.round(3).to_string(index=False))
    print("\nper source\n", summary.drop(columns=["source"]).round(3).to_string(index=False))
    print("\nper entry\n", entries.drop(columns=["source"]).round(2).to_string(index=False))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
