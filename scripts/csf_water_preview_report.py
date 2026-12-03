#!/usr/bin/env python3
"""Interactive review of a signal-scaled water preview against the dataset it was cut from.

The preview (src/config_csf_water_v1_preview.yaml) holds the first records of a
dataset with only the water background replaced, so each record is shown with its
new background, the old one and the signal they both sit on. Ten records are shown,
chosen by a rule fixed before the preview was generated: for each library shape the
record with the lowest, the middle and the highest simulated signal level, and one
more drawn with numpy.random.default_rng(42) from the rest. The experiments the
shapes come from are shown first, for comparison. Nothing is written to the datasets.
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spinforge_paths import DATA_ROOT  # noqa: E402
from processing.experimental_spectra import find_experiments, read_experiment, tsp_aligned  # noqa: E402
from processing.water_library import load_water_library, load_water_library_metadata  # noqa: E402

LOW_WINDOW, PEAK_WINDOW = (3.70, 3.80), (0.5, 4.2)
FULL_RANGE = (-0.5, 10.5)


def window(ppm, low, high):
    return (ppm >= low) & (ppm <= high)


def measure(ppm, y) -> float:
    return float(100.0 * y[window(ppm, *LOW_WINDOW)].min() / y[window(ppm, *PEAK_WINDOW)].max())


def short(source: str) -> str:
    for tail in ("_control_D2O_TSP_256_presat", "_norma_100ulD2O_TSP_256_presat", "_norma_presat", "_control_presat"):
        source = source.replace(tail, "")
    return source


def choose(levels: dict) -> list:
    """Lowest, middle and highest level per shape, then one random record from the rest."""
    chosen = []
    for shape in sorted({s for s, _ in levels.values()}):
        ranked = sorted((lv, key) for key, (s, lv) in levels.items() if s == shape)
        for label, position in (("lowest", 0), ("middle", (len(ranked) - 1) // 2), ("highest", len(ranked) - 1)):
            chosen.append((ranked[position][1], f"{shape}, level {label}"))
    rest = sorted(key for key in levels if key not in {c[0] for c in chosen})
    chosen.append((rest[int(np.random.default_rng(42).integers(len(rest)))], "random"))
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", type=Path,
                        default=DATA_ROOT / "outputs/csf_water_v1_preview_300_seed42/csf_water_v1_preview_300_seed42.h5")
    parser.add_argument("--before", type=Path, default=DATA_ROOT / "outputs/csf_c2_12500_seed42/csf_c2_12500_seed42.h5",
                        help="dataset whose first records the preview repeats with a new background")
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "derived/csf_water_v1_preview")
    args = parser.parse_args()

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    with h5py.File(args.preview, "r") as handle:
        manifest = json.loads(handle.attrs["dataset_metadata"])
        keys = sorted(k for k in handle if k.startswith("spectrum_"))
        levels = {}
        for key in keys:
            water = json.loads(handle[key].attrs["metadata"])["water"]
            levels[key] = (water["water_id"], water["signal_level"])
    library_path = manifest["resolved_config"]["water_library_path"]
    library = load_water_library_metadata(library_path)
    entries = {e["id"]: e for e in load_water_library(library_path)}
    chosen = choose(levels)

    sources = [entries[i]["metadata"]["source"] for i in sorted(entries)]
    found = find_experiments(Path(manifest["resolved_config"]["water_model_root"]))
    rows = len(sources) + len(chosen)
    titles = []
    for source in sources:
        titles += [f"Widmo źródłowe {short(source)}: 0,5–4,2 ppm, skala tła", f"{short(source)}: całe widmo"]
    table = []
    with h5py.File(args.preview, "r") as new, h5py.File(args.before, "r") as old:
        records = []
        for key, why in chosen:
            group = new[key]
            ppm, intensity, water = group["ppm"][:], group["intensity"][:], group["water"][:]
            meta = json.loads(group.attrs["metadata"])["water"]
            before_water = old[key]["water"][:]
            before = old[key]["intensity"][:]
            signal = intensity - water
            row = {"record": key, "why": why, "shape": short(meta["source"]), "level": meta["signal_level"],
                   "ratio": meta["ratio_drawn"], "measure_new": measure(ppm, intensity),
                   "measure_before": measure(ppm, before), "measure_signal": measure(ppm, signal),
                   "old_water_source": short(json.loads(old[key].attrs["metadata"])["water"]["source"])}
            table.append(row)
            records.append((ppm, intensity, water, before_water, signal))
            titles += [f"{key} ({why}): kształt {row['shape']}, poziom {row['level']:.2f}, stosunek {row['ratio']:.0f}; "
                       f"miara {row['measure_new']:.1f}% (było {row['measure_before']:.1f}% z {row['old_water_source']})",
                       f"{key}: całe widmo"]
    fig = make_subplots(rows=rows, cols=2, column_widths=[0.62, 0.38], subplot_titles=titles,
                        vertical_spacing=0.2 / rows, horizontal_spacing=0.05)

    def zoom(row, curves, top):
        bottom = min(float(np.min(c[window(x, *PEAK_WINDOW)])) for x, c, *_ in curves)
        fig.update_yaxes(range=[min(bottom, 0.0) - 0.05 * top, top], row=row, col=1)
        fig.update_xaxes(range=[PEAK_WINDOW[1], PEAK_WINDOW[0]], row=row, col=1)
        fig.update_xaxes(range=[FULL_RANGE[1], FULL_RANGE[0]], row=row, col=2)

    def trace(row, col, x, y, name, color, width=1.0, dash=None, step=1, show=False):
        keep = window(x, *(PEAK_WINDOW if col == 1 else FULL_RANGE))
        fig.add_trace(go.Scattergl(x=x[keep][::step], y=y[keep][::step], name=name, legendgroup=name,
                                   showlegend=show, line=dict(color=color, width=width, dash=dash)), row=row, col=col)

    for r, source in enumerate(sources, start=1):
        mode, path = found[source]
        ppm, y, _ = tsp_aligned(*read_experiment(mode, path))
        entry = entries[sorted(entries)[r - 1]]
        for col in (1, 2):
            trace(r, col, ppm, y, "widmo źródłowe", "#4a6fa5", step=2 if col == 1 else 6, show=(r == 1 and col == 1))
            trace(r, col, entry["ppm"], entry["water"], "kształt tła (źródło)", "#c0392b", 2.0, show=(r == 1 and col == 1))
        anchor = float(np.median(entry["water"][window(entry["ppm"], *LOW_WINDOW)]))
        zoom(r, [(entry["ppm"], entry["water"])], 4.0 * anchor)
    for i, (ppm, intensity, water, before_water, signal) in enumerate(records):
        r = len(sources) + 1 + i
        first = i == 0
        trace(r, 1, ppm, intensity, "nowe widmo", "#222222", show=first)
        trace(r, 1, ppm, signal, "sam sygnał", "#4a6fa5", 0.8, show=first)
        trace(r, 1, ppm, before_water, "stare tło (csf_c2)", "#888888", 1.5, "dash", show=first)
        trace(r, 1, ppm, water, "nowe tło", "#c0392b", 2.0, show=first)
        trace(r, 2, ppm, intensity, "nowe widmo", "#222222", step=4)
        trace(r, 2, ppm, before_water, "stare tło (csf_c2)", "#888888", 1.5, "dash", step=4)
        trace(r, 2, ppm, water, "nowe tło", "#c0392b", 2.0, step=4)
        top = 4.0 * float(max(np.median(water[window(ppm, *LOW_WINDOW)]), 1.0))
        zoom(r, [(ppm, water), (ppm, signal)], top)
    reference = library.get("measure_reference", {})
    fig.update_layout(height=360 * rows, template="plotly_white", paper_bgcolor="white", plot_bgcolor="white",
                      title=(f"Podgląd tła water skalowanego do sygnału ({args.preview.name}); miara tła w 15 dozwolonych "
                             f"widmach {reference.get('min', float('nan')):.1f}–{reference.get('max', float('nan')):.1f}%. "
                             "Lewa kolumna: 0,5–4,2 ppm w skali tła (wysokie linie ucięte)"),
                      legend=dict(orientation="h", y=1.0 + 40 / (360 * rows), x=0))
    args.out.mkdir(parents=True, exist_ok=True)
    fig.write_html(args.out / "review.html", include_plotlyjs=True, full_html=True)
    (args.out / "selection.json").write_text(json.dumps({
        "rule": "per shape: lowest, middle, highest signal level; one more by numpy.random.default_rng(42) from the rest",
        "preview": str(args.preview), "before": str(args.before), "records": table}, indent=2) + "\n")
    for row in table:
        print(f"{row['record']} {row['why']:28s} level {row['level']:.2f} ratio {row['ratio']:7.0f} "
              f"measure {row['measure_new']:6.2f}% (before {row['measure_before']:6.2f}%, signal alone {row['measure_signal']:5.2f}%)")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
