#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from scipy.special import wofz


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIVER_SPINBASE = REPO_ROOT / "data/spinbase/spinbase_hmdb_liver_tissue_1h.json"
DEFAULT_GLOBAL_SPINBASE = REPO_ROOT / "data/spinbase/spinbase_1h.json"


@dataclass
class Line:
    ppm: float
    relative_height: float
    signal_index: int


@dataclass
class Candidate:
    token_index: int
    ppm: float
    dp_height: float
    attributed_fraction: float
    attributed_height: float
    confidence: float
    width: float
    sigma: float
    gamma: float


@dataclass
class Match:
    line_index: int
    candidate_index: int
    delta_ppm: float
    scale: float


@dataclass
class MetaboliteEstimate:
    class_index: int
    hmdb_id: str
    name: str
    probability: float
    shift_ppm: float
    anchor_line: Line
    anchor_candidate: Candidate
    anchor_scale: float
    robust_scale: float
    matched_lines: int
    total_lines: int
    weighted_coverage: float
    median_log_error: float
    scale_disagreement: float
    quality: str
    matches: list[Match]
    lines: list[Line]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def metabolite_color(class_index: int) -> str:
    hue = (class_index * 137.508) % 360.0
    return f"hsl({hue:.1f}, 68%, 42%)"


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    values = values[order]
    weights = np.maximum(weights[order], 0.0)
    if not np.any(weights > 0):
        return float(np.median(values))
    cumulative = np.cumsum(weights)
    index = int(np.searchsorted(cumulative, 0.5 * cumulative[-1], side="left"))
    return float(values[min(index, len(values) - 1)])


def normalized_voigt(
    x: np.ndarray,
    center: float,
    height: float,
    sigma: float,
    gamma: float,
) -> np.ndarray:
    sigma = max(abs(float(sigma)), 1e-8)
    gamma = max(abs(float(gamma)), 1e-8)
    z = ((x - center) + 1j * gamma) / (sigma * math.sqrt(2.0))
    unit = np.real(wofz(z)) / (sigma * math.sqrt(2.0 * math.pi))
    apex_z = 1j * gamma / (sigma * math.sqrt(2.0))
    apex = float(np.real(wofz(apex_z)) / (sigma * math.sqrt(2.0 * math.pi)))
    return float(height) * unit / max(abs(apex), np.finfo(np.float64).eps)


def read_spinbase(primary: Path, fallback: Path | None) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    paths = [fallback, primary]
    for path in paths:
        if path is None:
            continue
        data = load_json(path)
        for item in data.get("metabolites", []) or []:
            hmdb_id = str(item.get("hmdb_id", "")).strip().upper()
            if hmdb_id:
                merged[hmdb_id] = item
    return merged


def collapse_spinbase_lines(metabolite: dict[str, Any]) -> list[Line]:
    raw: list[Line] = []
    for signal_index, signal in enumerate(metabolite.get("signals", []) or []):
        positions = signal.get("positions") or [signal.get("center")]
        heights = signal.get("heights") or [1.0] * len(positions)
        intensity = float(signal.get("intensity", 1.0))
        for position, height in zip(positions, heights, strict=False):
            try:
                ppm = float(position)
                relative_height = abs(intensity * float(height))
            except (TypeError, ValueError):
                continue
            if np.isfinite(ppm) and np.isfinite(relative_height) and relative_height > 0:
                raw.append(Line(ppm, relative_height, signal_index))

    # HMDB peak lists are rounded and can contain several lines at exactly the
    # same ppm. The simulator adds them, so the reference profile must too.
    grouped: dict[float, Line] = {}
    for line in raw:
        key = round(line.ppm, 6)
        if key in grouped:
            grouped[key].relative_height += line.relative_height
        else:
            grouped[key] = Line(line.ppm, line.relative_height, line.signal_index)
    return sorted(grouped.values(), key=lambda line: line.ppm)


def candidate_for_class(
    class_index: int,
    features: np.ndarray,
    top_indices: np.ndarray,
    top_scores: np.ndarray,
    known_fraction: np.ndarray,
    min_attribution: float,
    min_dp_confidence: float,
) -> list[Candidate]:
    candidates: list[Candidate] = []
    for token_index in range(len(features)):
        slots = np.where(top_indices[token_index] == class_index)[0]
        if not len(slots):
            continue
        conditional = float(top_scores[token_index, int(slots[0])])
        attributed_fraction = float(np.clip(known_fraction[token_index] * conditional, 0.0, 1.0))
        confidence = float(features[token_index, 6])
        if attributed_fraction < min_attribution or confidence < min_dp_confidence:
            continue
        dp_height = abs(float(features[token_index, 7] * np.exp(features[token_index, 1])))
        if not np.isfinite(dp_height) or dp_height <= 0:
            continue
        candidates.append(
            Candidate(
                token_index=token_index,
                ppm=float(features[token_index, 0]),
                dp_height=dp_height,
                attributed_fraction=attributed_fraction,
                attributed_height=dp_height * attributed_fraction,
                confidence=confidence,
                width=max(abs(float(features[token_index, 3])), 1e-5),
                sigma=max(abs(float(features[token_index, 4])), 1e-8),
                gamma=max(abs(float(features[token_index, 5])), 1e-8),
            )
        )
    return candidates


def match_for_shift(
    shift: float,
    lines: list[Line],
    candidates: list[Candidate],
    tolerance: float,
) -> list[Match]:
    possible: list[tuple[float, float, int, int]] = []
    for line_index, line in enumerate(lines):
        shifted_ppm = line.ppm + shift
        for candidate_index, candidate in enumerate(candidates):
            delta = abs(candidate.ppm - shifted_ppm)
            local_tolerance = max(tolerance, min(0.025, 1.5 * candidate.width))
            if delta <= local_tolerance:
                # Attribution and closeness decide conflicts; each DP curve and
                # each SpinBase line may be used at most once.
                merit = candidate.attributed_height * candidate.confidence / (1.0 + delta / local_tolerance)
                possible.append((merit, delta, line_index, candidate_index))
    matches: list[Match] = []
    used_lines: set[int] = set()
    used_candidates: set[int] = set()
    for _, delta, line_index, candidate_index in sorted(possible, reverse=True):
        if line_index in used_lines or candidate_index in used_candidates:
            continue
        line = lines[line_index]
        candidate = candidates[candidate_index]
        matches.append(
            Match(
                line_index=line_index,
                candidate_index=candidate_index,
                delta_ppm=float(delta),
                scale=candidate.attributed_height / line.relative_height,
            )
        )
        used_lines.add(line_index)
        used_candidates.add(candidate_index)
    return matches


def alignment_score(
    matches: list[Match],
    lines: list[Line],
    candidates: list[Candidate],
) -> tuple[float, float, float]:
    if not matches:
        return -np.inf, 0.0, np.inf
    scales = np.asarray([match.scale for match in matches], dtype=np.float64)
    weights = np.asarray(
        [
            lines[match.line_index].relative_height
            * candidates[match.candidate_index].attributed_fraction
            * candidates[match.candidate_index].confidence
            for match in matches
        ],
        dtype=np.float64,
    )
    robust_scale = weighted_median(scales, weights)
    log_error = np.abs(np.log(np.maximum(scales, 1e-15) / max(robust_scale, 1e-15)))
    median_log_error = weighted_median(log_error, weights)
    matched_weight = sum(lines[match.line_index].relative_height for match in matches)
    total_weight = sum(line.relative_height for line in lines) or 1.0
    coverage = float(np.clip(matched_weight / total_weight, 0.0, 1.0))
    support = sum(
        candidates[match.candidate_index].attributed_height
        * candidates[match.candidate_index].confidence
        for match in matches
    )
    score = math.log1p(1e4 * support) + 2.0 * coverage - 1.5 * median_log_error
    return score, robust_scale, median_log_error


def estimate_metabolite(
    class_index: int,
    hmdb_id: str,
    name: str,
    probability: float,
    lines: list[Line],
    candidates: list[Candidate],
    max_shift: float,
    match_tolerance: float,
) -> MetaboliteEstimate | None:
    if not lines or not candidates:
        return None
    shifts: list[float] = [0.0]
    for candidate in candidates:
        for line in lines:
            shift = candidate.ppm - line.ppm
            if abs(shift) <= max_shift:
                shifts.append(float(shift))

    best: tuple[float, float, float, float, list[Match]] | None = None
    for shift in shifts:
        matches = match_for_shift(shift, lines, candidates, match_tolerance)
        score, robust_scale, median_log_error = alignment_score(matches, lines, candidates)
        result = (score, shift, robust_scale, median_log_error, matches)
        if best is None or score > best[0]:
            best = result
    if best is None or not best[4]:
        return None

    _, shift, robust_scale, median_log_error, matches = best
    # The requested scale is anchored to one selected DP Voigt. Prefer a
    # strongly attributed, confident line whose scale agrees with the pattern.
    anchor_match = max(
        matches,
        key=lambda match: (
            candidates[match.candidate_index].attributed_height
            * candidates[match.candidate_index].confidence
            * math.exp(
                -abs(
                    math.log(
                        max(match.scale, 1e-15)
                        / max(robust_scale, 1e-15)
                    )
                )
            )
        ),
    )
    anchor_line = lines[anchor_match.line_index]
    anchor_candidate = candidates[anchor_match.candidate_index]
    anchor_scale = float(anchor_match.scale)
    scale_disagreement = abs(math.log(max(anchor_scale, 1e-15) / max(robust_scale, 1e-15)))
    matched_weight = sum(lines[match.line_index].relative_height for match in matches)
    total_weight = sum(line.relative_height for line in lines) or 1.0
    coverage = float(np.clip(matched_weight / total_weight, 0.0, 1.0))

    if len(matches) < 2 or coverage < 0.12:
        quality = "insufficient evidence"
    elif median_log_error <= 0.35 and scale_disagreement <= 0.45 and coverage >= 0.35:
        quality = "good"
    elif median_log_error <= 0.80 and scale_disagreement <= 1.00:
        quality = "caution"
    else:
        quality = "poor"

    return MetaboliteEstimate(
        class_index=class_index,
        hmdb_id=hmdb_id,
        name=name,
        probability=float(probability),
        shift_ppm=float(shift),
        anchor_line=anchor_line,
        anchor_candidate=anchor_candidate,
        anchor_scale=anchor_scale,
        robust_scale=float(robust_scale),
        matched_lines=len(matches),
        total_lines=len(lines),
        weighted_coverage=coverage,
        median_log_error=float(median_log_error),
        scale_disagreement=float(scale_disagreement),
        quality=quality,
        matches=matches,
        lines=lines,
    )


def sparse_profile(
    estimate: MetaboliteEstimate,
    curve_points: int,
) -> tuple[list[float | None], list[float | None]]:
    x_values: list[float | None] = []
    y_values: list[float | None] = []
    # One experimental linewidth model is used for the whole metabolite. The
    # SpinBase contribution here is positions plus relative line amplitudes;
    # using token-specific widths would let unrelated DP fitting errors deform
    # that chemical reference pattern.
    sigma = estimate.anchor_candidate.sigma
    gamma = estimate.anchor_candidate.gamma
    for line in estimate.lines:
        center = line.ppm + estimate.shift_ppm
        height = estimate.anchor_scale * line.relative_height
        half_window = min(0.12, max(0.008, 10.0 * (sigma + gamma)))
        x = np.linspace(center - half_window, center + half_window, curve_points)
        y = normalized_voigt(x, center, height, sigma, gamma)
        x_values.extend(x.tolist())
        y_values.extend(y.tolist())
        x_values.append(None)
        y_values.append(None)
    return x_values, y_values


def dense_profile(axis: np.ndarray, estimate: MetaboliteEstimate) -> np.ndarray:
    result = np.zeros_like(axis, dtype=np.float64)
    for line in estimate.lines:
        center = line.ppm + estimate.shift_ppm
        result += normalized_voigt(
            axis,
            center,
            estimate.anchor_scale * line.relative_height,
            estimate.anchor_candidate.sigma,
            estimate.anchor_candidate.gamma,
        )
    return result


def estimate_rows(
    features: np.ndarray,
    top_indices: np.ndarray,
    top_scores: np.ndarray,
    known_fraction: np.ndarray,
    probabilities: np.ndarray,
    predicted: np.ndarray,
    id_to_label: dict[str, str],
    label_to_name: dict[str, str],
    spinbase: dict[str, dict[str, Any]],
    min_attribution: float,
    min_dp_confidence: float,
    max_shift: float,
    match_tolerance: float,
    include_borderline: bool,
) -> tuple[list[MetaboliteEstimate], list[str]]:
    estimates: list[MetaboliteEstimate] = []
    missing: list[str] = []
    for class_index in range(len(probabilities)):
        if not bool(predicted[class_index]) and not include_borderline:
            continue
        hmdb_id = str(id_to_label[str(class_index)]).upper()
        name = str(label_to_name.get(hmdb_id, hmdb_id))
        metabolite = spinbase.get(hmdb_id)
        if metabolite is None:
            if bool(predicted[class_index]):
                missing.append(f"{name} ({hmdb_id})")
            continue
        lines = collapse_spinbase_lines(metabolite)
        candidates = candidate_for_class(
            class_index,
            features,
            top_indices,
            top_scores,
            known_fraction,
            min_attribution,
            min_dp_confidence,
        )
        estimate = estimate_metabolite(
            class_index,
            hmdb_id,
            name,
            float(probabilities[class_index]),
            lines,
            candidates,
            max_shift,
            match_tolerance,
        )
        if estimate is not None:
            estimates.append(estimate)
    estimates.sort(key=lambda item: (-item.probability, -item.anchor_scale, item.name))
    return estimates, missing


def build_figure(
    spectrum_key: str,
    ppm: np.ndarray,
    intensity: np.ndarray,
    estimates: list[MetaboliteEstimate],
    curve_points: int,
    max_spectrum_points: int,
) -> go.Figure:
    order = np.argsort(ppm)
    ppm = ppm[order]
    intensity = intensity[order]
    if max_spectrum_points > 0 and len(ppm) > max_spectrum_points:
        keep = np.linspace(0, len(ppm) - 1, max_spectrum_points, dtype=np.int64)
        display_ppm = ppm[keep]
        display_intensity = intensity[keep]
    else:
        display_ppm = ppm
        display_intensity = intensity

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=False,
        row_heights=[0.76, 0.24],
        vertical_spacing=0.13,
        subplot_titles=(
            "Observed spectrum and SpinBase-constrained metabolite reconstructions",
            "Anchor-derived relative abundance (maximum in this spectrum = 1)",
        ),
    )
    fig.add_trace(
        go.Scattergl(
            x=display_ppm,
            y=display_intensity,
            mode="lines",
            name="observed spectrum",
            line=dict(color="#172033", width=1.15),
            hovertemplate="ppm=%{x:.5f}<br>intensity=%{y:.6g}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    reconstruction_sum = np.zeros_like(ppm, dtype=np.float64)
    for estimate in estimates:
        reconstruction_sum += dense_profile(ppm, estimate)
    if max_spectrum_points > 0 and len(ppm) > max_spectrum_points:
        recon_x = ppm[keep]
        recon_y = reconstruction_sum[keep]
    else:
        recon_x = ppm
        recon_y = reconstruction_sum
    fig.add_trace(
        go.Scattergl(
            x=recon_x,
            y=recon_y,
            mode="lines",
            name="sum of inferred metabolite profiles",
            line=dict(color="#dc2626", width=1.3, dash="dash"),
            hovertemplate="ppm=%{x:.5f}<br>inferred sum=%{y:.6g}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    abundance_max = max((item.anchor_scale for item in estimates), default=1.0)
    for estimate in estimates:
        color = metabolite_color(estimate.class_index)
        x_curve, y_curve = sparse_profile(estimate, curve_points)
        hover = (
            f"<b>{html.escape(estimate.name)}</b><br>"
            f"{estimate.hmdb_id}<br>"
            f"global presence P: {estimate.probability:.1%}<br>"
            f"relative abundance: {estimate.anchor_scale / max(abundance_max, 1e-15):.4f}<br>"
            f"anchor DP: {estimate.anchor_candidate.ppm:.5f} ppm<br>"
            f"anchor attributed height: {estimate.anchor_candidate.attributed_height:.6g}<br>"
            f"SpinBase shift: {estimate.shift_ppm:+.5f} ppm<br>"
            f"matched lines: {estimate.matched_lines}/{estimate.total_lines}<br>"
            f"weighted coverage: {estimate.weighted_coverage:.1%}<br>"
            f"quality: {estimate.quality}"
        )
        fig.add_trace(
            go.Scattergl(
                x=x_curve,
                y=y_curve,
                mode="lines",
                name=f"{estimate.name} [{estimate.quality}]",
                legendgroup=estimate.hmdb_id,
                line=dict(color=color, width=1.0),
                opacity=0.72,
                hovertemplate=hover + "<br>ppm=%{x:.5f}<br>profile=%{y:.6g}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scattergl(
                x=[estimate.anchor_candidate.ppm],
                y=[estimate.anchor_candidate.attributed_height],
                mode="markers",
                name=f"{estimate.name} anchor",
                legendgroup=estimate.hmdb_id,
                showlegend=False,
                marker=dict(color=color, size=8, symbol="diamond", line=dict(color="white", width=0.7)),
                hovertemplate=hover + "<extra></extra>",
            ),
            row=1,
            col=1,
        )

    bar_estimates = sorted(estimates, key=lambda item: item.anchor_scale, reverse=True)
    fig.add_trace(
        go.Bar(
            x=[item.name for item in bar_estimates],
            y=[item.anchor_scale / max(abundance_max, 1e-15) for item in bar_estimates],
            marker_color=[metabolite_color(item.class_index) for item in bar_estimates],
            customdata=[
                [
                    item.hmdb_id,
                    item.probability,
                    item.anchor_scale,
                    item.robust_scale,
                    item.weighted_coverage,
                    item.median_log_error,
                    item.quality,
                ]
                for item in bar_estimates
            ],
            name="relative abundance",
            hovertemplate=(
                "<b>%{x}</b> (%{customdata[0]})<br>"
                "relative abundance=%{y:.4f}<br>"
                "global P=%{customdata[1]:.1%}<br>"
                "anchor scale=%{customdata[2]:.6g}<br>"
                "robust multi-line scale=%{customdata[3]:.6g}<br>"
                "weighted coverage=%{customdata[4]:.1%}<br>"
                "median |log ratio|=%{customdata[5]:.3f}<br>"
                "quality=%{customdata[6]}<extra></extra>"
            ),
        ),
        row=2,
        col=1,
    )
    fig.update_xaxes(autorange="reversed", title_text="ppm", row=1, col=1)
    fig.update_xaxes(title_text="metabolite", tickangle=-45, row=2, col=1)
    fig.update_yaxes(title_text="intensity (reference-normalized)", row=1, col=1)
    fig.update_yaxes(title_text="relative abundance", range=[0, 1.08], row=2, col=1)
    fig.update_layout(
        title=f"{spectrum_key}: inferred metabolite profiles constrained by SpinBase",
        template="plotly_white",
        height=930,
        margin=dict(l=70, r=40, t=85, b=140),
        legend=dict(orientation="v", x=1.01, y=1.0),
        hovermode="closest",
        barmode="group",
    )
    return fig


def estimate_table(estimates: list[MetaboliteEstimate]) -> str:
    if not estimates:
        return "<p>No globally detected metabolite had sufficient local DP evidence and a SpinBase profile.</p>"
    abundance_max = max(item.anchor_scale for item in estimates) or 1.0
    rows = []
    for item in sorted(estimates, key=lambda value: value.anchor_scale, reverse=True):
        rows.append(
            "<tr>"
            f"<td>{html.escape(item.name)}</td>"
            f"<td><code>{item.hmdb_id}</code></td>"
            f"<td>{item.probability:.1%}</td>"
            f"<td>{item.anchor_candidate.ppm:.5f}</td>"
            f"<td>{item.anchor_candidate.dp_height:.6g}</td>"
            f"<td>{item.anchor_candidate.attributed_fraction:.1%}</td>"
            f"<td>{item.anchor_candidate.attributed_height:.6g}</td>"
            f"<td>{item.shift_ppm:+.5f}</td>"
            f"<td>{item.anchor_scale / abundance_max:.4f}</td>"
            f"<td>{item.robust_scale / abundance_max:.4f}</td>"
            f"<td>{item.matched_lines}/{item.total_lines}</td>"
            f"<td>{item.weighted_coverage:.1%}</td>"
            f"<td>{item.median_log_error:.3f}</td>"
            f"<td class='quality-{item.quality.split()[0]}'>{html.escape(item.quality)}</td>"
            "</tr>"
        )
    return (
        "<div class='table-wrap'><table><thead><tr>"
        "<th>metabolite</th><th>HMDB</th><th>global P</th><th>anchor ppm</th>"
        "<th>DP height</th><th>assigned fraction</th><th>assigned height</th>"
        "<th>estimated shift</th><th>anchor abundance</th><th>robust abundance</th>"
        "<th>matched lines</th><th>weighted coverage</th><th>median |log ratio|</th><th>QC</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Infer relative metabolite profiles from Transformer token attribution, "
            "DeepPicker Voigts, and SpinBase relative line intensities."
        )
    )
    parser.add_argument("--h5", type=Path, required=True, help="H5 containing spectra used for prediction")
    parser.add_argument("--predictions-npz", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="Prepared model data directory containing vocab.json")
    parser.add_argument("--spinbase", type=Path, default=DEFAULT_LIVER_SPINBASE)
    parser.add_argument("--fallback-spinbase", type=Path, default=DEFAULT_GLOBAL_SPINBASE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-attribution", type=float, default=0.03)
    parser.add_argument("--min-dp-confidence", type=float, default=0.50)
    parser.add_argument("--max-shift-ppm", type=float, default=0.08)
    parser.add_argument("--match-tolerance-ppm", type=float, default=0.006)
    parser.add_argument("--curve-points", type=int, default=81)
    parser.add_argument("--max-spectrum-points", type=int, default=20000)
    parser.add_argument(
        "--include-borderline",
        action="store_true",
        help="Also reconstruct metabolites below the global presence threshold when local evidence exists",
    )
    args = parser.parse_args()

    predictions = np.load(args.predictions_npz)
    vocab = load_json(args.data_dir / "vocab.json")
    id_to_label = {str(key): str(value) for key, value in vocab["id_to_label"].items()}
    label_to_name = {str(key).upper(): str(value) for key, value in vocab.get("label_to_name", {}).items()}
    spinbase = read_spinbase(args.spinbase, args.fallback_spinbase)

    spectrum_keys = predictions["spectrum_keys"].astype(str)
    report_parts: list[str] = []
    report_parts.append(
        """<!doctype html><html><head><meta charset="utf-8">
<title>SpinSense metabolite profile report</title>
<style>
body{font-family:Inter,Arial,sans-serif;margin:0;color:#172033;background:#fff}
header{padding:22px 30px;border-bottom:1px solid #dbe3ef}
main{padding:18px 26px 40px}.note{max-width:1180px;line-height:1.48;color:#42526b}
select{padding:7px 10px;border:1px solid #aab7c8;border-radius:5px;background:#fff}
.panel{display:none}.panel.active{display:block}.table-wrap{overflow:auto;margin:8px 10px 35px}
table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:7px 8px;border-bottom:1px solid #e4e9f1;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}thead{position:sticky;top:0;background:#f5f8fc}
.quality-good{color:#087a45;font-weight:700}.quality-caution{color:#a05a00;font-weight:700}
.quality-poor{color:#b42318;font-weight:700}.quality-insufficient{color:#667085}
code{font-size:11px}
</style></head><body><header>
<h1>SpinSense: metabolite profiles inferred from model assignments</h1>
<p class="note"><b>Important:</b> the reported value is an anchor-derived relative abundance, not an
absolute concentration. For each globally detected metabolite, one reliable DeepPicker Voigt is selected.
Its fitted height is multiplied by the model-attributed fraction, then divided by the corresponding
SpinBase relative line height. The resulting scale reconstructs all SpinBase lines while preserving their
relative intensities. Other matched lines are an independent consistency check; poor agreement flags a
likely false or ambiguous assignment.</p>
<label for="spectrum-select">Spectrum: </label><select id="spectrum-select">"""
    )
    report_parts.extend(
        f"<option value='{index}'>{html.escape(key)}</option>" for index, key in enumerate(spectrum_keys)
    )
    report_parts.append("</select></header><main>")

    include_plotly = True
    with h5py.File(args.h5, "r") as h5:
        for spectrum_index, spectrum_key in enumerate(spectrum_keys):
            start = int(predictions["offsets"][spectrum_index])
            end = int(predictions["offsets"][spectrum_index + 1])
            features = np.asarray(predictions["features"][start:end], dtype=np.float64)
            top_indices = np.asarray(predictions["token_top_indices"][start:end], dtype=np.int64)
            top_scores = np.asarray(predictions["token_top_scores"][start:end], dtype=np.float64)
            known_fraction = np.asarray(predictions["token_known_fraction"][start:end], dtype=np.float64)
            probabilities = np.asarray(predictions["probabilities"][spectrum_index], dtype=np.float64)
            predicted = np.asarray(predictions["predicted_labels"][spectrum_index], dtype=bool)
            estimates, missing = estimate_rows(
                features,
                top_indices,
                top_scores,
                known_fraction,
                probabilities,
                predicted,
                id_to_label,
                label_to_name,
                spinbase,
                args.min_attribution,
                args.min_dp_confidence,
                args.max_shift_ppm,
                args.match_tolerance_ppm,
                args.include_borderline,
            )
            ppm = np.asarray(h5[spectrum_key]["ppm"], dtype=np.float64)
            intensity = np.asarray(h5[spectrum_key]["intensity"], dtype=np.float64)
            figure = build_figure(
                spectrum_key,
                ppm,
                intensity,
                estimates,
                args.curve_points,
                args.max_spectrum_points,
            )
            div = pio.to_html(
                figure,
                include_plotlyjs=True if include_plotly else False,
                full_html=False,
                config={"responsive": True, "displaylogo": False},
            )
            include_plotly = False
            missing_text = (
                "<p class='note'><b>Globally detected but absent from supplied SpinBase:</b> "
                + ", ".join(html.escape(value) for value in missing)
                + "</p>"
                if missing
                else ""
            )
            report_parts.append(
                f"<section class='panel{' active' if spectrum_index == 0 else ''}' data-spectrum='{spectrum_index}'>"
                f"{div}<h2>Per-metabolite anchor and consistency report</h2>{missing_text}"
                f"{estimate_table(estimates)}</section>"
            )
            print(
                f"[INFO] {spectrum_key}: global_detected={int(np.sum(predicted))} "
                f"reconstructed={len(estimates)} missing_spinbase={len(missing)}"
            )

    report_parts.append(
        """</main><script>
const selector=document.getElementById('spectrum-select');
selector.addEventListener('change',()=>{document.querySelectorAll('.panel').forEach(
  panel=>panel.classList.toggle('active',panel.dataset.spectrum===selector.value)
);window.dispatchEvent(new Event('resize'));});
</script></body></html>"""
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(report_parts), encoding="utf-8")
    print(f"[OK] wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
