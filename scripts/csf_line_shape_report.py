#!/usr/bin/env python3
"""Interactive comparison of the TSP line-shape preview with an experiment and with csf_c2.

The preview (src/config_csf_lineshape_v1_preview.yaml) repeats csf_c2 records with
every line shaped like the TSP of an allowed experiment and the signal-scaled water
background. Shown, by rules fixed before the preview was generated:
- the experiment: of the allowed experiments that are not water shape sources, the one
  whose signal level is closest to the median level of all allowed experiments;
- three preview records whose signal level is closest to that experiment's,
  each next to the same csf_c2 record (old line shape, old background).
Columns: 0.5-4.2 ppm on the background's scale, the crowded 3.3-4.0 ppm region, and
the acetate singlet. The table gives the background measure and Voigt fits of TSP and
acetate. Nothing is written to the datasets.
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
from processing.line_shape import fit_voigt  # noqa: E402
from processing.signal_level import signal_heights, signal_level  # noqa: E402
from processing.water_library import load_water_library, load_water_library_metadata  # noqa: E402

LOW_WINDOW, PEAK_WINDOW = (3.70, 3.80), (0.5, 4.2)
CROWDED, ACETATE = (3.30, 4.00), (1.88, 1.96)
FREQ_MHZ = 500.2423461256


def window(ppm, low, high):
    return (ppm >= low) & (ppm <= high)


def measure(ppm, y) -> float:
    return float(100.0 * y[window(ppm, *LOW_WINDOW)].min() / y[window(ppm, *PEAK_WINDOW)].max())


def short(source: str) -> str:
    for tail in ("_control_D2O_TSP_256_presat", "_norma_100ulD2O_TSP_256_presat", "_norma_presat", "_control_presat"):
        source = source.replace(tail, "")
    return source


def shapes(ppm, y, acetate: bool = True) -> dict:
    """Voigt fits of TSP and, in an experiment, of acetate.

    In a simulation acetate is no singlet to fit: arginine, GABA, lysine, citrulline and
    isoleucine lines lie within 1.90-1.94 ppm, so only TSP measures the shape there.
    """
    tsp = fit_voigt(ppm, y, 0.0, 0.04, FREQ_MHZ, satellites=True)
    out = {"tsp_lorentz_hz": tsp["lorentz_fwhm_hz"], "tsp_gauss_hz": tsp["gauss_fwhm_hz"],
           "acetate_lorentz_hz": None, "acetate_gauss_hz": None}
    if acetate:
        ace = fit_voigt(ppm, y, 1.92, 0.012, FREQ_MHZ)
        out.update({"acetate_lorentz_hz": ace["lorentz_fwhm_hz"], "acetate_gauss_hz": ace["gauss_fwhm_hz"]})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", type=Path, default=DATA_ROOT
                        / "outputs/csf_lineshape_v1_preview_300_seed42/csf_lineshape_v1_preview_300_seed42.h5")
    parser.add_argument("--before", type=Path, default=DATA_ROOT / "outputs/csf_c2_12500_seed42/csf_c2_12500_seed42.h5")
    parser.add_argument("--water-preview", type=Path, default=DATA_ROOT
                        / "outputs/csf_water_v1_preview_300_seed42/csf_water_v1_preview_300_seed42.h5",
                        help="same records with the new background and the old line shape, for the measure table")
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "derived/csf_lineshape_v1_preview")
    args = parser.parse_args()

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    with h5py.File(args.preview, "r") as handle:
        manifest = json.loads(handle.attrs["dataset_metadata"])
    config = manifest["resolved_config"]
    library = load_water_library_metadata(config["water_library_path"])
    reference = library["amplitude"]["reference_heights"]
    shape_sources = {e["metadata"]["source"] for e in load_water_library(config["water_library_path"])}
    found = find_experiments(Path(config["water_model_root"]))
    levels = {}
    for source in library["allowed"]:
        ppm, y, _ = tsp_aligned(*read_experiment(*found[source]))
        levels[source] = signal_level(signal_heights(ppm, y), reference)
    median_level = float(np.median(list(levels.values())))
    experiment = min((s for s in levels if s not in shape_sources), key=lambda s: abs(levels[s] - median_level))

    with h5py.File(args.preview, "r") as handle:
        record_levels = {k: json.loads(handle[k].attrs["metadata"])["water"]["signal_level"]
                         for k in handle if k.startswith("spectrum_")}
    chosen = sorted(record_levels, key=lambda k: abs(record_levels[k] - levels[experiment]))[:3]

    ppm_e, y_e, _ = tsp_aligned(*read_experiment(*found[experiment]))
    rows = [{"spectrum": f"eksperyment {short(experiment)}", "level": levels[experiment],
             "measure": measure(ppm_e, y_e), **shapes(ppm_e, y_e)}]
    panels = [("experiment", short(experiment), ppm_e, y_e, None, None, None, None)]
    with h5py.File(args.preview, "r") as new, h5py.File(args.before, "r") as old:
        for key in chosen:
            ppm, intensity, water = new[key]["ppm"][:], new[key]["intensity"][:], new[key]["water"][:]
            meta = json.loads(new[key].attrs["metadata"])
            pair = meta["line_shape"]
            old_intensity = old[key]["intensity"][:]
            rows.append({"spectrum": f"{key} nowy kształt", "level": meta["water"]["signal_level"],
                         "measure": measure(ppm, intensity), "pair_source": short(pair["source"]),
                         "pair_lorentz_hz": 2 * pair["gamma_ppm"] * FREQ_MHZ,
                         "pair_gauss_hz": 2.3548 * pair["sigma_ppm"] * FREQ_MHZ, **shapes(ppm, intensity, False)})
            rows.append({"spectrum": f"{key} csf_c2", "measure": measure(ppm, old_intensity),
                         **shapes(ppm, old_intensity, False)})
            panels.append(("simulation", key, ppm, intensity, water, intensity - water, old_intensity,
                           f"kształt TSP z {short(pair['source'])}"))

    # Measure over all 300 records: the final spectra, and the simulated signal alone (its own carpet).
    stats = {}
    for label, path in (("nowy kształt + nowe tło", args.preview), ("stary kształt + nowe tło", args.water_preview),
                        ("csf_c2", args.before)):
        with h5py.File(path, "r") as handle:
            keys = sorted(k for k in handle if k.startswith("spectrum_"))[:300]
            final, alone = [], []
            for k in keys:
                ppm, intensity, water = handle[k]["ppm"][:], handle[k]["intensity"][:], handle[k]["water"][:]
                final.append(measure(ppm, intensity))
                alone.append(measure(ppm, intensity - water))
        stats[label] = (np.percentile(final, [5, 50, 95]), np.percentile(alone, [5, 50, 95]))

    titles = []
    for kind, name, *_rest in panels:
        note = _rest[-1]
        head = f"Widmo eksperymentalne {name} (surowe)" if kind == "experiment" else f"{name}: {note}"
        titles += [f"{head}: 0,5–4,2 ppm, skala tła", "3,3–4,0 ppm (gęsty obszar)", "octan 1,92 ppm"]
    fig = make_subplots(rows=len(panels), cols=3, column_widths=[0.5, 0.3, 0.2], subplot_titles=titles,
                        vertical_spacing=0.25 / len(panels), horizontal_spacing=0.04)

    def add(row, col, x, y, name, color, width=1.0, dash=None, show=False):
        low, high = (PEAK_WINDOW, CROWDED, ACETATE)[col - 1]
        keep = window(x, low, high)
        fig.add_trace(go.Scattergl(x=x[keep], y=y[keep], name=name, legendgroup=name, showlegend=show,
                                   line=dict(color=color, width=width, dash=dash)), row=row, col=col)

    for row, (kind, name, ppm, y, water, signal, old_y, _) in enumerate(panels, start=1):
        first_sim = kind == "simulation" and row == 2
        for col in (1, 2, 3):
            if kind == "experiment":
                add(row, col, ppm, y, "widmo eksperymentalne", "#222222", show=(col == 1))
            else:
                add(row, col, ppm, old_y, "csf_c2 (stary kształt, stare tło)", "#999999", 1.2, "dash", show=first_sim and col == 1)
                add(row, col, ppm, signal, "sam sygnał (nowy kształt)", "#4a6fa5", 0.8, show=first_sim and col == 1)
                add(row, col, ppm, water, "nowe tło", "#c0392b", 2.0, show=first_sim and col == 1)
                add(row, col, ppm, y, "nowe widmo", "#222222", show=first_sim and col == 1)
        anchor = float(np.median((water if water is not None else y)[window(ppm, *LOW_WINDOW)]))
        if kind == "experiment":
            anchor = float(y[window(ppm, *LOW_WINDOW)].min())
        fig.update_yaxes(range=[-0.2 * abs(anchor), 4.0 * abs(anchor)], row=row, col=1)
        crowded_top = float(y[window(ppm, *CROWDED)].max())
        fig.update_yaxes(range=[-0.02 * crowded_top, 0.2 * crowded_top], row=row, col=2)
        acetate_top = float(y[window(ppm, *ACETATE)].max())
        fig.update_yaxes(range=[-0.05 * acetate_top, 1.1 * acetate_top], row=row, col=3)
        for col, (low, high) in enumerate((PEAK_WINDOW, CROWDED, ACETATE), start=1):
            fig.update_xaxes(range=[high, low], row=row, col=col)
    fig.update_layout(height=380 * len(panels), template="plotly_white", paper_bgcolor="white", plot_bgcolor="white",
                      title="Kształt linii z TSP i tło skalowane do sygnału: eksperyment i 3 symulacje "
                            "(środkowa kolumna do 20% najwyższej linii w obszarze)",
                      legend=dict(orientation="h", y=1.0 + 40 / (380 * len(panels)), x=0))

    def cell(value, digits=2):
        return "" if value is None else f"{value:.{digits}f}"

    head = ("<tr><th>widmo</th><th>poziom</th><th>miara tła %</th><th>TSP Lorentz Hz</th><th>TSP Gauss Hz</th>"
            "<th>octan Lorentz Hz</th><th>octan Gauss Hz</th><th>para TSP z</th></tr>")
    body = "".join(
        f"<tr><td>{r['spectrum']}</td><td>{cell(r.get('level'))}</td><td>{cell(r['measure'], 1)}</td>"
        f"<td>{cell(r['tsp_lorentz_hz'])}</td><td>{cell(r['tsp_gauss_hz'])}</td><td>{cell(r['acetate_lorentz_hz'])}</td>"
        f"<td>{cell(r['acetate_gauss_hz'])}</td><td>{r.get('pair_source', '')}"
        + (f" (L {r['pair_lorentz_hz']:.2f}, G {r['pair_gauss_hz']:.2f})" if 'pair_lorentz_hz' in r else "")
        + "</td></tr>" for r in rows)
    stat_rows = "".join(
        f"<tr><td>{label}</td><td>{f[0]:.1f} / {f[1]:.1f} / {f[2]:.1f}</td><td>{a[0]:.2f} / {a[1]:.2f} / {a[2]:.2f}</td></tr>"
        for label, (f, a) in stats.items())
    reference_measure = library.get("measure_reference", {})
    table = (f"<div style='font-family:sans-serif;max-width:1100px;margin:16px'>"
             f"<h3>Tabela</h3><table border='1' cellpadding='4' style='border-collapse:collapse'>{head}{body}</table>"
             f"<p>Miara tła: najniższy punkt w 3,70–3,80 ppm jako % najwyższego w 0,5–4,2 ppm. "
             f"W 15 dozwolonych widmach rzeczywistych: {reference_measure.get('min', float('nan')):.1f}–"
             f"{reference_measure.get('max', float('nan')):.1f}% (mediana {reference_measure.get('median', float('nan')):.1f}%). "
             f"Szerokości z dopasowania Voigta; w symulacjach tylko TSP, bo octan nie jest tam samotnym singletem "
             f"(w 1,90–1,94 ppm leżą linie argininy, GABA, lizyny, cytruliny i izoleucyny).</p>"
             f"<h3>300 rekordów (te same profile i przesunięcia)</h3><table border='1' cellpadding='4' "
             f"style='border-collapse:collapse'><tr><th>wariant</th><th>miara tła: 5. / mediana / 95. percentyl</th>"
             f"<th>sam sygnał (własny dywan): 5. / mediana / 95.</th></tr>{stat_rows}</table></div>")
    args.out.mkdir(parents=True, exist_ok=True)
    html = fig.to_html(include_plotlyjs=True, full_html=True)
    html = html.replace("<body>", "<body>" + table, 1)
    (args.out / "review.html").write_text(html)
    (args.out / "selection.json").write_text(json.dumps({
        "rules": {"experiment": "allowed, not a water shape source, signal level closest to the median of the allowed",
                  "simulations": "three preview records with signal level closest to the experiment's"},
        "experiment": experiment, "experiment_level": levels[experiment], "median_level": median_level,
        "records": chosen, "rows": rows,
        "measure_over_300": {k: {"final_p5_p50_p95": f.tolist(), "signal_alone_p5_p50_p95": a.tolist()}
                             for k, (f, a) in stats.items()}}, indent=2) + "\n")
    for r in rows:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    for label, (f, a) in stats.items():
        print(f"{label:28s} measure p5/50/95 {np.round(f, 1)}  signal alone {np.round(a, 2)}")
    print(f"experiment {short(experiment)} (level {levels[experiment]:.2f}, median {median_level:.2f}); "
          f"records {chosen}; written to {args.out}")


if __name__ == "__main__":
    main()
