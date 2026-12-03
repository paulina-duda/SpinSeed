#!/usr/bin/env python
"""Plot spectra from a generated dataset into one self-contained HTML file.

Reads only the groups it plots, so it is cheap on a large dataset. Works for the
Voigt, FID and liver routes; FID records additionally carry a frequency axis and
the FID itself, which this ignores in favour of the ppm spectrum.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spinforge_h5 import find_spectrum_group, sorted_spectrum_keys  # noqa: E402


def describe(metadata):
    """One line of what this spectrum contains, for a legend or panel title."""
    used = metadata.get("metabolites_used", []) or []
    present = [e for e in used if float(e.get("concentration") or 0.0) > 0.0]
    signals = sum(len(e.get("signals", []) or []) for e in present)
    phased = sum(1 for e in present for s in (e.get("signals") or [])
                 if s.get("phase_applied"))
    parts = [f"{len(present)} metabolites", f"{signals} signals"]
    if len(used) > len(present):
        parts.append(f"{len(used) - len(present)} at zero")
    if phased:
        parts.append(f"{phased} phased")
    tier = (metadata.get("phase") or {}).get("profile_tier")
    if tier:
        parts.append(f"phase tier {tier}")
    return ", ".join(parts)


def explain_missing(dataset):
    """Why the file is not there, in terms of what the generator does.

    A run publishes its output only after the record count checks out, so while
    it is working the directory holds a `.partial` and no dataset. Raw h5py just
    reports a missing file, which reads like a typo rather than a run in flight.
    """
    if not dataset.parent.is_dir():
        return f"No such directory: {dataset.parent}"
    partials = sorted(dataset.parent.glob("*.partial"), key=lambda q: q.stat().st_size,
                      reverse=True)
    if not partials:
        return f"No such file: {dataset}"
    partial = partials[0]
    megabytes = partial.stat().st_size / (1 << 20)
    idle = time.time() - partial.stat().st_mtime
    state = (f"last written {idle:.0f} s ago" if idle < 300
             else f"but it has not been written to for {idle / 60:.0f} min, so the run "
                  f"may have stopped")
    return (f"{dataset.name} does not exist yet.\n"
            f"A generation run writes to {partial.name} ({megabytes:.0f} MB, {state})\n"
            f"and publishes the dataset only once the record count checks out.")


def summary_row(key, group):
    """One table row of what this spectrum actually contains."""
    metadata = json.loads(group.attrs["metadata"])
    used = metadata.get("metabolites_used", []) or []
    present = [e for e in used if float(e.get("concentration") or 0.0) > 0.0]
    signals = [s for e in present for s in (e.get("signals") or [])]
    phased = [s for s in signals if s.get("phase_applied")]
    ppm = group["ppm"]
    cells = [
        key,
        f"{len(present)}",
        f"{len(used) - len(present)}",
        f"{len(signals)}",
        f"{len(phased)}",
        (metadata.get("phase") or {}).get("profile_tier") or "-",
        _number(metadata.get("reference_shift"), "{:+.5f}"),
        _number(metadata.get("reference_scale_factor"), "{:.4g}"),
        f"{ppm.shape[0]}",
        f"{ppm[0]:.3f} – {ppm[-1]:.3f}",
    ]
    return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


def _number(value, fmt):
    try:
        return fmt.format(float(value))
    except (TypeError, ValueError):
        return "-"


SPECTRUM_COLUMNS = ["spectrum", "metabolites", "at zero", "signals", "phased",
                    "phase tier", "reference shift", "reference scale", "points", "ppm range"]

PAGE_CSS = """
body { font: 14px/1.5 system-ui, sans-serif; margin: 24px; color: #1a1a1a; }
h2 { font-size: 15px; text-transform: uppercase; letter-spacing: .06em;
     color: #555; margin: 28px 0 8px; }
table { border-collapse: collapse; font-size: 13px; }
th, td { padding: 4px 12px 4px 0; text-align: left; white-space: nowrap; }
th { border-bottom: 1px solid #ccc; font-weight: 600; }
td { border-bottom: 1px solid #f0f0f0; font-variant-numeric: tabular-nums; }
dt { float: left; clear: left; width: 190px; color: #555; }
dd { margin: 0 0 2px 200px; font-variant-numeric: tabular-nums; }
.note { color: #666; font-size: 13px; max-width: 70ch; }
"""


def page(title, figure, manifest, rows_html, dataset):
    """The figure plus the metadata a reader needs to know what they are seeing."""
    provenance = manifest.get("provenance") or {}
    code = provenance.get("code") or {}
    environment = provenance.get("environment") or {}
    facts = [
        ("file", dataset.name),
        ("generated", manifest.get("created_at")),
        ("spectra in dataset", manifest.get("actual_count", manifest.get("num_spectra"))),
        ("seed", manifest.get("seed_rng")),
        ("RNG scheme", manifest.get("rng_scheme")),
        ("points per spectrum", manifest.get("n_points")),
        ("ppm range", None if manifest.get("ppm_min") is None
         else f"{manifest.get('ppm_min')} – {manifest.get('ppm_max')}"),
        ("code commit", (code.get("commit") or "")[:12] +
         (" (dirty working tree)" if code.get("dirty") else "") if code.get("commit") else None),
        ("environment", None if not environment else
         f"Python {environment.get('python')}, NumPy {environment.get('numpy')}, "
         f"SciPy {environment.get('scipy')}, h5py {environment.get('h5py')}"),
        ("inputs hashed", len(provenance.get("inputs") or {}) or None),
    ]
    listed = "".join(f"<dt>{name}</dt><dd>{value}</dd>"
                     for name, value in facts if value not in (None, ""))
    header = "".join(f"<th>{c}</th>" for c in SPECTRUM_COLUMNS)
    note = ("Counts describe the metadata, not the drawn curve: “at zero” are metabolites "
            "listed with concentration 0, which are true negatives rather than positives, "
            "and “phased” counts signals carrying a phase distortion. Reference scaling "
            "shifts each record's ppm axis, so the ranges differ slightly between spectra.")
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title><style>{PAGE_CSS}</style></head>
<body>
{figure.to_html(full_html=False, include_plotlyjs="cdn")}
<h2>Plotted spectra</h2>
<table><thead><tr>{header}</tr></thead><tbody>{"".join(rows_html)}</tbody></table>
<p class="note">{note}</p>
<h2>Dataset</h2>
<dl>{listed}</dl>
</body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="path to the generated .h5 file")
    parser.add_argument("-n", "--count", type=int, default=5,
                        help="how many spectra to plot (default 5)")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for choosing which spectra, so a plot can be repeated")
    parser.add_argument("--ids", nargs="+",
                        help="plot these spectra instead of a random choice; accepts "
                             "indices or group names, e.g. --ids 0 7 spectrum_000123")
    parser.add_argument("--ppm", nargs=2, type=float, metavar=("MIN", "MAX"),
                        help="restrict the plotted ppm range")
    parser.add_argument("--stacked", action="store_true",
                        help="one panel per spectrum instead of all in a single plot")
    parser.add_argument("--water", action="store_true",
                        help="also draw the stored water background where present")
    parser.add_argument("--height", type=int,
                        help="figure height in pixels (default 900, or 320 per stacked panel)")
    parser.add_argument("-o", "--out", help="output .html (default: next to the dataset)")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    if not dataset.is_file():
        raise SystemExit(explain_missing(dataset))
    out = Path(args.out) if args.out else dataset.with_suffix(".preview.html")

    with h5py.File(dataset, "r") as handle:
        keys = sorted_spectrum_keys(handle)
        if not keys:
            raise SystemExit(f"No spectrum groups in {dataset}")
        if args.ids:
            chosen, missing = [], []
            for wanted in args.ids:
                found = find_spectrum_group(handle, wanted)
                (chosen if found else missing).append(found or wanted)
            if missing:
                raise SystemExit(f"Not in {dataset.name}: {', '.join(missing)}")
        else:
            count = min(args.count, len(keys))
            index = np.random.default_rng(args.seed).choice(len(keys), count, replace=False)
            chosen = [keys[i] for i in sorted(index)]

        manifest = {}
        if "dataset_metadata" in handle.attrs:
            manifest = json.loads(handle.attrs["dataset_metadata"])

        rows = len(chosen) if args.stacked else 1
        titles = None
        if args.stacked:
            titles = [f"{key} — {describe(json.loads(handle[key].attrs['metadata']))}"
                      for key in chosen]
        figure = make_subplots(rows=rows, cols=1, shared_xaxes=True,
                               vertical_spacing=0.06 / (rows - 1) if rows > 1 else 0.0,
                               subplot_titles=titles)

        for position, key in enumerate(chosen, start=1):
            group = handle[key]
            ppm = group["ppm"][:]
            intensity = group["intensity"][:]
            mask = slice(None)
            if args.ppm:
                inside = (ppm >= min(args.ppm)) & (ppm <= max(args.ppm))
                if not inside.any():
                    raise SystemExit(f"{key}: no points in ppm range {args.ppm}")
                ppm, intensity, mask = ppm[inside], intensity[inside], inside
            row = position if args.stacked else 1
            summary = describe(json.loads(group.attrs["metadata"]))
            figure.add_trace(
                go.Scatter(x=ppm, y=intensity, mode="lines", name=key,
                           legendgroup=key,
                           hovertemplate="%{x:.4f} ppm<br>%{y:.4g}"
                                         f"<extra>{key}<br>{summary}</extra>"),
                row=row, col=1)
            if args.water and "water" in group:
                figure.add_trace(
                    go.Scatter(x=ppm, y=group["water"][:][mask], mode="lines",
                               name=f"{key} water", legendgroup=key, opacity=0.55,
                               line=dict(dash="dot")), row=row, col=1)

        title = dataset.name
        if manifest.get("seed_rng") is not None:
            title += f" — seed {manifest['seed_rng']}"
        if manifest.get("actual_count") is not None:
            title += f", {manifest['actual_count']} spectra"
        height = args.height or (320 * rows if args.stacked else 900)
        figure.update_layout(title=title, height=height, hovermode="closest",
                             template="plotly_white", showlegend=True,
                             margin=dict(r=260),
                             legend=dict(orientation="v", yanchor="top", y=1,
                                         xanchor="left", x=1.01))
        # NMR convention: chemical shift decreases to the right.
        figure.update_xaxes(autorange="reversed", title_text="ppm", row=rows, col=1)
        figure.update_yaxes(title_text="intensity")
        rows_html = [summary_row(key, handle[key]) for key in chosen]
        out.write_text(page(title, figure, manifest, rows_html, dataset), encoding="utf-8")

    print(f"Plotted {len(chosen)} of {len(keys)} spectra: {', '.join(chosen)}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
