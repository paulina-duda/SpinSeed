#!/usr/bin/env python3
"""Candidate baselines for the six fit-trial spectra: baseline_1d against ASLS and arPLS.

First step of the baseline change accepted on 2026-10-15 (docs/csf_fit_trial_plan.md):
each spectrum, prepared exactly as the fit trial gives it to the tools, gets ASLS and
arPLS baselines at three stiffnesses next to the baseline_1d one the trial used. The
owner picks one method and one stiffness common to the six spectra by eye; nothing is
fitted here.

Stiffness is a cutoff wavelength L in ppm, so that the simulated (0.4 mppm) and the
experimental (0.17 mppm) grids get the same one. Unweighted, the second-difference
penalty lam * sum((D2 z)^2) passes a sinusoid of L = 2 pi h lam^(1/4) ppm at half its
amplitude, h being the grid step, so lam = (L / (2 pi h))^4. Asymmetry and iteration
settings are the module defaults.

Numbers per spectrum, on 0.5-4.2 ppm: in simulations, how far each baseline lies from
the record's true background (`water`, moved like the data); in all six, the share of
points left below -3 sigma after subtraction, sigma being the noise deep_picker_1d
reported, which shows a baseline cutting into the spectrum.
"""
import argparse
import html
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from csf_fit_trial import DRAW_SCRIPT, MARGIN, ROI, load_spectrum, prepare  # noqa: E402
from processing.baseline_fit import arpls_baseline, baseline_asls  # noqa: E402
from spinforge_paths import DATA_ROOT  # noqa: E402

CUTOFFS = (0.1, 0.3, 1.0)          # ppm: flexible, middle, stiff
METHODS = {
    "ASLS": lambda y, lam: baseline_asls(y, lam=lam),
    "arPLS": lambda y, lam: arpls_baseline(y, lam=lam)[0],
}
COLOURS = {("ASLS", 0.1): "#9ecae1", ("ASLS", 0.3): "#3182bd", ("ASLS", 1.0): "#08306b",
           ("arPLS", 0.1): "#a1d99b", ("arPLS", 0.3): "#31a354", ("arPLS", 1.0): "#00441b"}


def stiffness(cutoff_ppm: float, step_ppm: float) -> float:
    return (cutoff_ppm / (2 * np.pi * step_ppm)) ** 4


def spot(x, values, pick):
    index = int(pick(values))
    return float(values[index]), float(x[index])


def describe(x, y, baseline, sigma, water):
    shown = (x >= ROI[0]) & (x <= ROI[1])
    row = {"below_3sigma_percent": float(100 * np.mean((y - baseline)[shown] < -3 * sigma)) if sigma else None}
    if water is not None:
        error = baseline - water
        edge = x > ROI[1]
        row.update(median_abs_error=float(np.median(np.abs(error[shown]))),
                   lowest_error=spot(x[shown], error[shown], np.argmin),
                   highest_error=spot(x[shown], error[shown], np.argmax),
                   lowest_error_above_roi=spot(x[edge], error[edge], np.argmin))
    return row


def figure(key: str, x, y, curves: dict):
    import plotly.graph_objects as go

    shown = (x >= ROI[0]) & (x <= ROI[1])
    first = int(np.flatnonzero(shown)[0])
    step = float((x[-1] - x[0]) / (x.size - 1))
    fig = go.Figure()

    def line(name, values, color, **extra):
        fig.add_trace(go.Scattergl(x0=float(x[first]), dx=step, y=np.asarray(values[shown], dtype=np.float32),
                                   mode="lines", name=name, line={"color": color, "width": 1.3, **extra.pop("line", {})},
                                   hovertemplate="%{x:.5f} ppm<br>%{y:.5g}<extra>" + name + "</extra>", **extra))

    line("wejście (przed korektą bazową)", y, "#8c8c8c")
    line("baseline_1d (obecna)", curves["baseline_1d"], "#ff7f0e", line={"dash": "dash"})
    for key_, values in curves.items():
        if key_ != "baseline_1d":
            line(f"{key_[0]}, L = {key_[1]:g} ppm", values, COLOURS[key_])
    fig.update_layout(
        template="plotly_white", height=800, margin={"l": 70, "r": 20, "t": 40, "b": 50},
        xaxis={"title": "ppm względem TSP", "range": [ROI[1], ROI[0]]},
        yaxis={"title": "wysokość (TSP = 1 000 000)"},
        legend={"font": {"size": 11}, "orientation": "h", "x": 0.0, "xanchor": "left", "y": -0.09, "yanchor": "top",
                "entrywidth": 0.25, "entrywidthmode": "fraction"}, hovermode="closest", uirevision=key)
    return fig


def cell(value, digits="{:.0f}"):
    if value is None:
        return "—"
    if isinstance(value, (list, tuple)):
        return f"{value[0]:.0f} przy {value[1]:.3f}"
    return digits.format(value)


def write_report(path: Path, items: list, info: dict) -> None:
    from plotly.offline import get_plotlyjs

    style = ("html{color-scheme:light;background:#fff}"
             "body{font-family:system-ui,sans-serif;margin:24px;color:#222;background:#fff}"
             "table{border-collapse:collapse;margin:8px 0 14px}td,th{border:1px solid #ccc;padding:4px 8px;"
             "font-size:13px;vertical-align:top;text-align:left;color:#222;background:#fff}th{background:#f3f3f3}"
             "h2{margin-top:36px}code{background:#f3f3f3;color:#222;padding:1px 4px}.small{font-size:13px;color:#444}")
    parts = [f"<!doctype html><html lang='pl'><head><meta charset='utf-8'><meta name='color-scheme' content='light'>"
             f"<title>Bazy kandydackie — {html.escape(info['dataset'])}</title><style>{style}</style>"
             f"<script>{get_plotlyjs()}</script></head><body>",
             f"<h1>Bazy kandydackie dla sześciu widm próby dopasowania ({html.escape(info['dataset'])})</h1>",
             f"<p class='small'>Wygenerowano {info['created_at']}. Krok 1 zaakceptowanej zmiany korekty bazowej: nic nie "
             "jest tu dopasowywane. Każde widmo jest dokładnie tym wejściem, które dostają narzędzia (ta sama oś, skala "
             f"TSP = 1 000 000, wycinek {ROI[0] - MARGIN:g}–{ROI[1] + MARGIN:g} ppm). Obok obecnej bazy z "
             "<code>baseline_1d</code> są ASLS i arPLS z <code>src/processing/baseline_fit.py</code> (ustawienia "
             "asymetrii i iteracji domyślne), każda w trzech sztywnościach.</p>",
             "<h3>Jak czytać</h3><ul class='small'>"
             "<li><b>L</b> to sztywność w ppm: fala o długości L przechodzi do bazy z połową amplitudy, krótsze struktury "
             "baza traktuje jak sygnał. L jest jednakowe dla obu siatek, więc λ jest inne w symulacjach i w eksperymentach "
             "(podane w tabelach). L = 0,1 to baza giętka, 1 — sztywna.</li>"
             "<li><b>Poniżej −3σ</b>: odsetek punktów w 0,5–4,2 ppm, które po odjęciu bazy leżą niżej niż −3 szumy "
             "(szum według deep_picker_1d). Dla bazy leżącej w środku szumu to ok. 0,1%; więcej znaczy, że baza wcina się "
             "w widmo.</li>"
             "<li>W symulacjach tabela podaje też odległość bazy od prawdziwego tła (<code>water</code> z rekordu): "
             "mediana |baza − water| i miejsca największego niedoszacowania i przeszacowania w 0,5–4,2 ppm oraz "
             "największe niedoszacowanie w marginesie 4,2–4,3 ppm. Krzywej tła nie rysujemy.</li>"
             "<li><b>Uwaga:</b> tła csf_c3 wycięto z prawdziwych widm metodą ASLS, więc w symulacjach ASLS może wypaść "
             "lepiej, niż wypadnie naprawdę. O wyborze powinny rozstrzygać eksperymenty.</li>"
             "<li>Kliknięcie w legendzie włącza lub wyłącza krzywą, dwuklik zostawia tylko ją; powiększanie "
             "przeciągnięciem, powrót dwuklikiem. Wykres rysuje się po przewinięciu do niego.</li></ul>"]
    for number, item in enumerate(items, start=1):
        spec, rows = item["spec"], item["rows"]
        kind = "symulacja" if spec["kind"] == "simulation" else "eksperyment"
        parts.append(f"<h2 id='{spec['key']}'>{number}. {html.escape(spec['group'])} — {kind}</h2>"
                     f"<p class='small'>{html.escape(spec['source_label'])}; krok siatki {item['step'] * 1e3:.4f} mppm, "
                     f"szum według deep_picker_1d {cell(item['sigma'], '{:.1f}')}.</p><table><tr><th>baza</th><th>λ</th>"
                     "<th>poniżej −3σ</th>"
                     + ("<th>mediana |baza − water|</th><th>najniżej baza − water (ppm)</th>"
                        "<th>najwyżej baza − water (ppm)</th><th>najniżej w 4,2–4,3 ppm</th>" if spec["kind"] == "simulation" else "")
                     + "</tr>")
        for label, row in rows:
            parts.append(f"<tr><td>{html.escape(label)}</td><td>{cell(row.get('lam'), '{:.3g}')}</td>"
                         f"<td>{cell(row['below_3sigma_percent'], '{:.2f}%')}</td>"
                         + (f"<td>{cell(row['median_abs_error'])}</td><td>{cell(row['lowest_error'])}</td>"
                            f"<td>{cell(row['highest_error'])}</td><td>{cell(row['lowest_error_above_roi'])}</td>"
                            if spec["kind"] == "simulation" else "") + "</tr>")
        parts.append("</table>")
        parts.append(f"<div id='fig-{spec['key']}' class='lazy-fig' data-key='{spec['key']}' "
                     f"style='width:100%;height:{item['figure'].layout.height}px'></div>"
                     f"<script type='application/json' id='json-{spec['key']}'>"
                     + item["figure"].to_json().replace("</", "<\\/") + "</script>")
    parts.append("<h2>Odtworzenie</h2><table>")
    parts.extend(f"<tr><th>{html.escape(k)}</th><td><code>{html.escape(str(v))}</code></td></tr>"
                 for k, v in info["reproduction"].items())
    parts.append("</table>" + DRAW_SCRIPT + "</body></html>")
    path.write_text("".join(parts), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", type=Path, default=DATA_ROOT / "derived/csf_c3_fit_trial",
                        help="fit-trial results folder: its selection.json, run.json and baseline.txt files are read")
    args = parser.parse_args()

    selection = json.loads((args.trial / "selection.json").read_text())
    run = json.loads((args.trial / "run.json").read_text())
    noise = {entry["key"]: entry["tool_noise"] for entry in run["spectra"]}
    sources = {"simulation": Path(selection["simulations_source"]), "experiment": Path(selection["experiments_source"])}
    specs = [{"kind": "simulation", "key": f"sim_{s['group']}", "group": s["group"], "dataset": s["dataset"],
              "source_label": f"water {s['water_id']} ({s['water_source']}), profil {s['profile_id']}"}
             for s in selection["simulations"]]
    specs += [{"kind": "experiment", "key": f"exp_{e['group']}", "group": e["group"], "dataset": e["dataset"],
               "source_label": e["source"]} for e in selection["experiments"]]

    out = args.trial / "baselines"
    out.mkdir(exist_ok=True)
    items, summary = [], []
    for spec in specs:
        prep = prepare(spec, load_spectrum(spec, sources))
        x, y = prep["x"], prep["y"]
        step = float((x[-1] - x[0]) / (x.size - 1))
        sigma = noise.get(spec["key"])
        curves = {"baseline_1d": np.loadtxt(args.trial / spec["key"] / "baseline.txt")[::-1]}
        if curves["baseline_1d"].size != x.size:
            print(f"FAIL: {spec['key']}: baseline.txt has {curves['baseline_1d'].size} points, the input {x.size}")
            return 1
        rows = [("baseline_1d (obecna)", describe(x, y, curves["baseline_1d"], sigma, prep["water"]))]
        for method, compute in METHODS.items():
            for cutoff in CUTOFFS:
                lam = stiffness(cutoff, step)
                curves[(method, cutoff)] = baseline = compute(y, lam)
                if not np.isfinite(baseline).all():
                    print(f"FAIL: {spec['key']}: {method} L={cutoff} gave non-finite values")
                    return 1
                rows.append((f"{method}, L = {cutoff:g} ppm", {"lam": lam, **describe(x, y, baseline, sigma, prep["water"])}))
        np.savez_compressed(out / f"{spec['key']}.npz", ppm=x, input=y,
                            **{("baseline_1d" if k == "baseline_1d" else f"{k[0]}_L{k[1]:g}"): v for k, v in curves.items()},
                            **({"water": prep["water"]} if prep["water"] is not None else {}))
        items.append({"spec": spec, "rows": rows, "step": step, "sigma": sigma, "figure": figure(spec["key"], x, y, curves)})
        summary.append({"key": spec["key"], "step_ppm": step, "sigma": sigma, "rows": [{"baseline": label, **row} for label, row in rows]})
        print(f"{spec['key']}: " + "; ".join(f"{label} {row['below_3sigma_percent']:.2f}%"
                                              + (f", |err| {row['median_abs_error']:.0f}" if "median_abs_error" in row else "")
                                              for label, row in rows))

    def git(*command):
        return subprocess.run(["git", "-C", str(ROOT), *command], text=True, capture_output=True).stdout.strip()

    info = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "dataset": selection["simulations"][0]["dataset"], "cutoffs_ppm": CUTOFFS,
            "script_commit": git("rev-parse", "HEAD"), "script_dirty": bool(git("status", "--porcelain")),
            "reproduction": {"komenda": f"python scripts/csf_baseline_compare.py --trial {args.trial}",
                             "skrypt": f"scripts/csf_baseline_compare.py (commit {git('rev-parse', '--short', 'HEAD')})",
                             "ASLS": "baseline_asls(y, lam) — p = 0.005, 10 iteracji (domyślne)",
                             "arPLS": "arpls_baseline(y, lam) — ratio = 1e-3, do 100 iteracji (domyślne)",
                             "λ": "(L / (2π · krok siatki))⁴, L w ppm",
                             "wyniki": str(out)}}
    (out / "baselines.json").write_text(json.dumps({**info, "spectra": summary}, indent=2, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
    write_report(out / "baselines.html", items, info)
    print(f"report: {out / 'baselines.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
