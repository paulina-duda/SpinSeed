#!/usr/bin/env python3
"""Read-only quality control of a CSF Voigt dataset.

Measures what the generation config promises and what a consumer relies on:
completeness, per-record axes, the realized shift components, rigid multiplets,
one named close pair, the water library cycle, the noise the water background
adds, the line shape every line carries, and whether each saved spectrum is
explained by its own metadata. Nothing is written to the dataset.

Shift bookkeeping, per signal and in ppm:
    drawn        = shift_ppm - signal_manual_shift_ppm - effective_metabolite_shift_ppm
    on the axis  = drawn - reference_shift
    against TSP  = on the axis - centre of the TSP line on that axis
The last is what a consumer measures after referencing to a fitted TSP. The
standard draws from the same `shift_random` as every signal, so half the variance
of that deviation is common to all signals of a spectrum.
"""
import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spinforge_h5 import sorted_spectrum_keys, spectrum_index  # noqa: E402
from spinforge_provenance import file_digest  # noqa: E402
from processing.signal_level import signal_heights, signal_level  # noqa: E402
from processing.water_library import load_water_library, load_water_library_metadata  # noqa: E402
from processing.water_scaling import rebuild_water  # noqa: E402

MPPM = 1e3
LOW_WINDOW, PEAK_WINDOW = (3.70, 3.80), (0.5, 4.2)   # the owner's background measure
PIVOT_KEYS = ("phase_pivot_ppm", "global_phase_pivot_ppm")


def detrended_std(values, window: int = 31) -> float:
    """Std of what a short moving average leaves behind: noise, not the background.

    The window is a few line widths. On the smooth original water curves it leaves
    a few units where the foot of the water peak is steep; on the augmented ones it
    recovers the noise they were given, as resampled onto the record's grid.
    """
    values = np.asarray(values, dtype=float)
    if values.size < 3 * window:
        return float("nan")
    trend = np.convolve(values, np.ones(window) / window, mode="same")
    edge = window // 2
    return float(np.std((values - trend)[edge:-edge]))


def colored_mix_factor(strength: float, window: int) -> float:
    """Std of the generator's white/smoothed noise mix relative to the white draw."""
    c = float(strength)
    if c <= 0:
        return 1.0
    w = max(int(window), 3)
    w += w % 2 == 0
    return float(np.sqrt((1 - c) ** 2 + c ** 2 + 2 * c * (1 - c) / np.sqrt(w)))


def background_measure(ppm, intensity) -> float:
    """Lowest point in 3.70-3.80 ppm as a percentage of the tallest in 0.5-4.2 ppm."""
    low = (ppm >= LOW_WINDOW[0]) & (ppm <= LOW_WINDOW[1])
    peak = (ppm >= PEAK_WINDOW[0]) & (ppm <= PEAK_WINDOW[1])
    return float(100.0 * intensity[low].min() / intensity[peak].max())


def signal_key(text: str) -> tuple[str, int]:
    hmdb_id, index = text.rsplit(":", 1)
    return hmdb_id.strip().upper(), int(index)


def summary(values) -> dict | None:
    """Spread of a shift quantity in mppm, with the two shares the csf_c2 brief asks for."""
    v = np.asarray(values, dtype=float) * MPPM
    if v.size == 0:
        return None
    return {"n": int(v.size), "min": float(v.min()), "max": float(v.max()), "sd": float(v.std()),
            "within_3p5": float(np.mean(np.abs(v) <= 3.5)), "beyond_5": float(np.mean(np.abs(v) > 5.0))}


def rebuild_total(ppm, metadata, rebuild_metabolite):
    """Every signal and the standard, rebuilt from the record's own metadata.

    Phase pivots are saved on the axis as generated, positions and `ppm` after the
    reference shift, so the pivots move by that shift before rebuilding. With a
    fixed pivot the rebuild is exact only this way; an unset pivot is unaffected.
    """
    shift = float(metadata["reference_shift"])
    scale = metadata["reference_scale_factor"]
    entries = list(metadata["metabolites_used"])
    standard = metadata.get("standard_used")
    if standard and standard.get("signals"):
        factor = float(standard["signals"][0].get("manual_standard_scale_factor", 1.0))
        entries.append({**standard, "concentration": float(standard["concentration"]) * factor})
    total = np.zeros_like(ppm)
    for entry in entries:
        if not entry["signals"]:
            continue
        entry = copy.deepcopy(entry)
        for sig in entry["signals"]:
            for key in PIVOT_KEYS:
                if sig.get(key) is not None:
                    sig[key] = float(sig[key]) - shift
        total += rebuild_metabolite(ppm, entry, scale)
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="HDF5 written by src/spinforge_simulator.py")
    parser.add_argument("--limit", type=int, default=None, help="check only the first N records")
    parser.add_argument("--no-arrays", action="store_true", help="read metadata only; skips axis, value and noise checks")
    parser.add_argument("--rebuild", type=int, default=20,
                        help="records, evenly spaced, whose spectrum is rebuilt from metadata (about 2 s each; 0 disables)")
    parser.add_argument("--panel", type=Path, default=None,
                        help="JSON with signals[].{hmdb_id, signal_index, reference_positions_ppm, query_center_ppm}")
    parser.add_argument("--pair", nargs=2, default=["HMDB0000064:1", "HMDB0000562:0"], metavar=("LOW", "HIGH"),
                        help="close pair as HMDB:signal_index, lower ppm first (default: creatine 3.042, creatinine 3.050)")
    parser.add_argument("--min-gap-mppm", type=float, default=None, help="fail when the pair comes closer than this")
    parser.add_argument("--max-total-mppm", type=float, default=None,
                        help="fail when a line deviates from its nominal position against TSP by more than this")
    parser.add_argument("--noise-region", nargs=2, type=float, default=[-0.95, -0.65], metavar=("LOW", "HIGH"),
                        help="ppm window with no lines and a flat water background, for the simulated noise")
    parser.add_argument("--background-region", nargs=2, type=float, default=[0.5, 3.0], metavar=("LOW", "HIGH"),
                        help="ppm window, clear of the water peak's foot, in which the water background's own noise is measured")
    parser.add_argument("--out", type=Path, default=None, help="also write the report to this file")
    args = parser.parse_args()

    panel = {}
    if args.panel:
        panel = {(str(s["hmdb_id"]).upper(), int(s["signal_index"])): s
                 for s in json.loads(args.panel.read_text())["signals"]}
    pair_low, pair_high = signal_key(args.pair[0]), signal_key(args.pair[1])

    failures: list[str] = []
    drawn_all, on_axis_all, against_tsp_all, subpeak_all = [], [], [], []
    against_tsp_panel, panel_offset = [], []
    reference_shifts, tsp_drawn, tsp_centres, gaps = [], [], [], []
    nominal_first: dict = {}
    nominal_spread: dict = defaultdict(float)
    panel_mismatch: dict = defaultdict(float)
    panel_seen, panel_zero = Counter(), Counter()
    worst_line_against_tsp = 0.0
    water_ids, water_info = [], {}
    sim_noise, water_noise = [], defaultdict(list)
    tiers, signals_per_record = Counter(), []
    array_problems = Counter()
    reference_height_error = 0.0
    rebuild_rows = []
    scaled_rebuild_error, scaled_level_error = 0.0, 0.0
    measures = defaultdict(list)
    line_shape_problems, pair_use = Counter(), Counter()

    with h5py.File(args.dataset, "r") as handle:
        manifest = json.loads(handle.attrs["dataset_metadata"]) if "dataset_metadata" in handle.attrs else {}
        complete = bool(handle.attrs.get("complete", False))
        all_keys = sorted_spectrum_keys(handle)
        keys = all_keys[:args.limit] if args.limit else all_keys

        config = manifest.get("resolved_config", {})
        s_max = float(manifest.get("shift_random", float("nan")))
        intra = [float(v) for v in manifest.get("intra_signal_shift_range", [0.0, 0.0])]
        intra_max = max(abs(v) for v in intra)
        n_points = int(manifest.get("n_points", 0))
        ppm_min, ppm_step = manifest.get("ppm_min"), manifest.get("ppm_step")
        window = float(manifest.get("reference_window", 0.2))
        target_ppm = float(manifest.get("reference_target_ppm", 0.0))
        target_amp = float(manifest.get("reference_target_amp", 1.0))
        scaled_by_height = manifest.get("reference_scale_mode") == "height"
        expects_water = bool(manifest.get("use_water_library", False))
        noise_factor = float(manifest.get("noise_level", 0.0)) * colored_mix_factor(
            manifest.get("noise_colored_strength", 0.0), manifest.get("noise_colored_window", 31))

        amplitude_mode = manifest.get("water_amplitude_mode", "source")
        shape_entries, amplitude, library_meta = {}, {}, {}
        if expects_water and amplitude_mode == "signal_level" and not args.no_arrays:
            library_path = config.get("water_library_path")
            recorded = manifest.get("provenance", {}).get("inputs", {}).get("water_library_path", {})
            current = file_digest(library_path) if library_path else None
            if not current or current["sha256"] != recorded.get("sha256"):
                failures.append(f"water library {library_path} is missing or differs from the one the run hashed")
            else:
                shape_entries = {e["id"]: e for e in load_water_library(library_path)}
                library_meta = load_water_library_metadata(library_path)
                amplitude = library_meta.get("amplitude", {})

        # tsp_pairs: each record takes one (gamma, sigma) pair of the file, with sigma raised
        # to the floor the file records, and gives it to every line, the standard included.
        line_shape_mode = manifest.get("line_shape_mode", "ranges")
        pairs, sigma_floor = [], 0.0
        if line_shape_mode == "tsp_pairs":
            pairs_path = config.get("line_shape_pairs_path")
            recorded = manifest.get("provenance", {}).get("inputs", {}).get("line_shape_pairs_path", {})
            current = file_digest(pairs_path) if pairs_path else None
            if not current or current["sha256"] != recorded.get("sha256"):
                failures.append(f"line shape pairs {pairs_path} are missing or differ from the ones the run hashed")
            else:
                document = json.loads(Path(pairs_path).read_text())
                pairs, sigma_floor = document["pairs"], float(document.get("sigma_floor_ppm", 0.0))

        if not complete:
            failures.append("file attribute `complete` is not set")
        if manifest and not (len(all_keys) == manifest.get("actual_count") == manifest.get("num_spectra")):
            failures.append(f"{len(all_keys)} groups, manifest actual_count {manifest.get('actual_count')}, "
                            f"num_spectra {manifest.get('num_spectra')}")
        if [spectrum_index(k) for k in all_keys] != list(range(len(all_keys))):
            failures.append("group indices are not 0..n-1 without gaps")

        if not keys:
            print(f"FAIL: no spectrum groups in {args.dataset}")
            return 1
        rebuild_at = set()
        if args.rebuild > 0 and not args.no_arrays:
            # The reference rebuild lives with the round-trip test; importing it
            # pulls in the simulator, so only on request.
            sys.path.insert(0, str(ROOT / "tests"))
            from test_roundtrip import rebuild_metabolite
            rebuild_at = set(np.unique(np.linspace(0, len(keys) - 1, min(args.rebuild, len(keys))).astype(int)).tolist())

        for order, key in enumerate(keys):
            group = handle[key]
            index = spectrum_index(key)
            metadata = json.loads(group.attrs["metadata"])
            if metadata.get("spectrum_id") != index:
                failures.append(f"{key}: metadata spectrum_id {metadata.get('spectrum_id')}")
            reference_shift = float(metadata["reference_shift"])
            reference_shifts.append(reference_shift)
            tiers[metadata.get("phase", {}).get("profile_tier", "?")] += 1

            tsp_centre = None
            standard = metadata.get("standard_signals") or []
            if standard and standard[0].get("positions"):
                line = int(np.argmax(standard[0]["heights"]))
                tsp_centre = float(standard[0]["positions"][line])
                tsp_centres.append(tsp_centre)
                tsp_drawn.append(float(standard[0]["shift_ppm"]))
                subpeak_all.extend(standard[0].get("subpeak_shifts_ppm") or [])

            pair_positions, count = {}, 0
            for metabolite in metadata["metabolites_used"]:
                hmdb_id = str(metabolite["hmdb_id"]).upper()
                for sig in metabolite["signals"]:
                    count += 1
                    positions = np.asarray(sig["positions"], dtype=float)
                    subpeak = np.asarray(sig.get("subpeak_shifts_ppm") or np.zeros(positions.size), dtype=float)
                    drawn = (float(sig["shift_ppm"]) - float(sig["signal_manual_shift_ppm"])
                             - float(sig["effective_metabolite_shift_ppm"]))
                    on_axis = drawn - reference_shift
                    drawn_all.append(drawn)
                    on_axis_all.append(on_axis)
                    subpeak_all.extend(subpeak.tolist())
                    ident = (hmdb_id, int(sig["signal_index"]))
                    nominal = positions - on_axis - subpeak
                    first = nominal_first.setdefault(ident, nominal)
                    if first.shape != nominal.shape:
                        failures.append(f"{key}: {ident} has {nominal.size} lines, earlier records {first.size}")
                        continue
                    nominal_spread[ident] = max(nominal_spread[ident], float(np.abs(nominal - first).max()))
                    if tsp_centre is not None:
                        against_tsp_all.append(on_axis - tsp_centre)
                        worst_line_against_tsp = max(
                            worst_line_against_tsp, float(np.abs(on_axis + subpeak - tsp_centre).max()))
                    if ident in panel:
                        spec = panel[ident]
                        panel_seen[ident] += 1
                        panel_zero[ident] += metabolite["concentration"] <= 0
                        reference = np.asarray(spec["reference_positions_ppm"], dtype=float)
                        if reference.shape == nominal.shape:
                            panel_mismatch[ident] = max(panel_mismatch[ident], float(np.abs(nominal - reference).max()))
                        else:
                            failures.append(f"{ident}: panel lists {reference.size} lines, dataset {nominal.size}")
                        if tsp_centre is not None:
                            against_tsp_panel.append(on_axis - tsp_centre)
                            panel_offset.append((positions.min() + positions.max()) / 2 - tsp_centre
                                                - float(spec["query_center_ppm"]))
                    if ident in (pair_low, pair_high):
                        pair_positions[ident] = positions
            signals_per_record.append(count)
            if pair_low in pair_positions and pair_high in pair_positions:
                gaps.append(float(pair_positions[pair_high].min() - pair_positions[pair_low].max()))

            water_meta = metadata.get("water") or {}
            if water_meta:
                water_ids.append(water_meta.get("water_id"))
                water_info[water_meta.get("water_id")] = (water_meta.get("source"), water_meta.get("augmented"))

            if line_shape_mode == "tsp_pairs":
                shape = metadata.get("line_shape") or {}
                pick = shape.get("pair_index")
                pair_use[pick] += 1
                if pairs:
                    if not isinstance(pick, int) or not 0 <= pick < len(pairs):
                        line_shape_problems["pair index outside the pairs file"] += 1
                    else:
                        pair = pairs[pick]
                        expected = (pair.get("source"), float(pair["gamma_ppm"]),
                                    max(float(pair["sigma_ppm"]), sigma_floor))
                        if (shape.get("source"), shape.get("gamma_ppm"), shape.get("sigma_ppm")) != expected:
                            line_shape_problems["record pair differs from the file's pair at its index"] += 1
                lines = [s for m in metadata["metabolites_used"] for s in m["signals"]] + standard
                lines += (metadata.get("standard_used") or {}).get("signals") or []
                if {(s.get("gamma"), s.get("sigma")) for s in lines} != {(shape.get("gamma_ppm"), shape.get("sigma_ppm"))}:
                    line_shape_problems["a line's width differs from its record's pair"] += 1

            if args.no_arrays:
                continue
            names = set(group)
            if not {"ppm", "intensity"} <= names or (expects_water and "water" not in names):
                array_problems["missing dataset"] += 1
                continue
            ppm, intensity = group["ppm"][:], group["intensity"][:]
            water = group["water"][:] if "water" in names else np.zeros_like(intensity)
            if n_points and not (ppm.shape == intensity.shape == water.shape == (n_points,)):
                array_problems["unexpected length"] += 1
                continue
            if not (np.isfinite(ppm).all() and np.isfinite(intensity).all() and np.isfinite(water).all()):
                array_problems["non-finite value"] += 1
            if not np.all(np.diff(ppm) > 0):
                array_problems["axis not ascending"] += 1
            if ppm_step and abs((ppm[-1] - ppm[0]) / (ppm.size - 1) - ppm_step) > 1e-12:
                array_problems["axis step differs from the manifest"] += 1
            if ppm_min is not None and abs(ppm[0] - (ppm_min - reference_shift)) > 1e-9:
                array_problems["axis start is not ppm_min - reference_shift"] += 1
            signal = intensity - water
            if scaled_by_height:
                # Reference scaling ran before water was added: on `intensity - water`
                # the tallest sample near the target sits on it and equals the target height.
                near = np.abs(ppm - target_ppm) <= window
                peak = int(np.argmax(signal[near]))
                if abs(ppm[near][peak] - target_ppm) > 1e-9:
                    array_problems["reference peak is not on the target ppm"] += 1
                reference_height_error = max(reference_height_error, abs(signal[near][peak] / target_amp - 1.0))
            quiet = (ppm >= args.noise_region[0]) & (ppm <= args.noise_region[1])
            background = (ppm >= args.background_region[0]) & (ppm <= args.background_region[1])
            sim_noise.append(float(np.std(signal[quiet])))
            if water_meta:
                water_noise[water_meta.get("water_id")].append(detrended_std(water[background]))
                measures[water_meta.get("water_id")].append(background_measure(ppm, intensity))
            if water_meta.get("water_amplitude_mode") == "signal_level" and shape_entries:
                rebuilt = rebuild_water(ppm, shape_entries[water_meta["water_id"]], water_meta)
                scaled_rebuild_error = max(scaled_rebuild_error,
                                           float(np.abs(rebuilt - water).max() / np.abs(water).max()))
                level = signal_level(signal_heights(ppm, signal), amplitude["reference_heights"])
                scaled_level_error = max(scaled_level_error, abs(level / water_meta["signal_level"] - 1.0))
                low, high = water_meta["ratio_range"]
                if not low <= water_meta["ratio_drawn"] <= high:
                    failures.append(f"{key}: drawn ratio {water_meta['ratio_drawn']:.4g} outside [{low:.4g}, {high:.4g}]")
            if order in rebuild_at:
                total = rebuild_total(ppm, metadata, rebuild_metabolite)
                residual = signal - total
                expected = noise_factor * float(np.abs(total).max())
                rebuild_rows.append({"key": key, "tier": metadata.get("phase", {}).get("profile_tier", "?"),
                                     "std": float(residual.std()), "expected": expected,
                                     "peak": float(np.abs(residual).max())})

    # ---- verdicts -----------------------------------------------------------
    for problem, count in sorted(array_problems.items()):
        failures.append(f"{count} record(s): {problem}")
    for problem, count in sorted(line_shape_problems.items()):
        failures.append(f"{count} record(s): {problem}")
    if reference_height_error > 1e-6:
        failures.append(f"reference height is off the target by {reference_height_error:.2e} (relative)")
    if drawn_all and np.isfinite(s_max) and np.abs(drawn_all).max() > s_max * (1 + 1e-9):
        failures.append(f"a drawn shift of {np.abs(drawn_all).max() * MPPM:.4f} mppm exceeds shift_random {s_max * MPPM:.4f}")
    if tsp_drawn and np.isfinite(s_max) and np.abs(tsp_drawn).max() > s_max * (1 + 1e-9):
        failures.append("the standard's drawn shift exceeds shift_random")
    if subpeak_all and np.abs(subpeak_all).max() > intra_max + 1e-12:
        failures.append(f"a line moved by {np.abs(subpeak_all).max() * MPPM:.4f} mppm within its multiplet, "
                        f"configured range {intra}")
    bound = 2 * s_max + 2 * intra_max
    if tsp_centres and np.isfinite(bound) and worst_line_against_tsp > bound + 1e-9:
        failures.append(f"a line is {worst_line_against_tsp * MPPM:.4f} mppm off nominal against TSP, bound {bound * MPPM:.4f}")
    if args.max_total_mppm is not None and worst_line_against_tsp * MPPM > args.max_total_mppm:
        failures.append(f"a line is {worst_line_against_tsp * MPPM:.4f} mppm off nominal against TSP, "
                        f"limit {args.max_total_mppm}")
    worst_nominal = max(nominal_spread.values(), default=0.0)
    if worst_nominal > 1e-9:
        failures.append(f"nominal positions differ between records by up to {worst_nominal * MPPM:.2e} mppm")
    worst_panel = max(panel_mismatch.values(), default=0.0)
    if worst_panel > 1e-9:
        failures.append(f"nominal positions differ from the panel by up to {worst_panel * MPPM:.4f} mppm")
    missing = [f"{h}:{i}" for (h, i) in panel if panel_seen[(h, i)] != len(keys)]
    if missing:
        failures.append(f"panel signals absent from some records: {', '.join(missing)}")
    if gaps and min(gaps) <= 0:
        failures.append(f"the pair swaps order in {sum(g <= 0 for g in gaps)} record(s)")
    if gaps and args.min_gap_mppm is not None and min(gaps) * MPPM < args.min_gap_mppm:
        failures.append(f"the pair comes as close as {min(gaps) * MPPM:.3f} mppm, limit {args.min_gap_mppm}")
    entries = sorted(water_info)
    if water_ids:
        cycle = [entries[spectrum_index(k) % len(entries)] for k in keys]
        if len(water_ids) != len(keys) or water_ids != cycle:
            failures.append("water entries do not follow spectrum index modulo library size")
    if scaled_rebuild_error > 1e-9:
        failures.append(f"signal-scaled water differs from its rebuild by {scaled_rebuild_error:.2e} (relative)")
    if scaled_level_error > 1e-6:
        failures.append(f"signal level recomputed from `intensity - water` differs by {scaled_level_error:.2e}")
    for row in rebuild_rows:
        if row["expected"] > 0 and abs(row["std"] / row["expected"] - 1) > 0.10:
            failures.append(f"{row['key']}: residual std {row['std']:.2f}, expected noise {row['expected']:.2f}")
        if row["std"] > 0 and row["peak"] / row["std"] > 6.0:
            failures.append(f"{row['key']}: residual reaches {row['peak'] / row['std']:.1f} sigma, so metadata misses something")

    # ---- report -------------------------------------------------------------
    out: list[str] = []
    code = manifest.get("provenance", {}).get("code", {})
    out.append(f"# QC: {args.dataset.name}")
    out.append("")
    out.append(f"- file: `{args.dataset}`")
    out.append(f"- records checked: {len(keys)} of {len(all_keys)}; manifest num_spectra {manifest.get('num_spectra')}, "
               f"actual_count {manifest.get('actual_count')}, complete {complete}")
    out.append(f"- seed {manifest.get('seed_rng')}; commit {str(code.get('commit'))[:7]}, dirty {code.get('dirty')}; "
               f"rng {manifest.get('rng_scheme')}")
    out.append(f"- shift_random {s_max * MPPM:g} mppm; intra_signal_shift_range {[v * MPPM for v in intra]} mppm; "
               f"water library `{Path(str(config.get('water_library_path', '-'))).name}`")
    out.append(f"- signals per record {min(signals_per_record)}-{max(signals_per_record)}; phase tiers {dict(tiers)}")
    out.append("")
    out.append("## Shifts (mppm)")
    out.append("")
    out.append("| quantity | n | min | max | sd | within 3.5 | beyond 5 |")
    out.append("|---|---|---|---|---|---|---|")
    rows = [("drawn per signal", drawn_all), ("drawn for the standard", tsp_drawn),
            ("reference_shift", reference_shifts), ("TSP line centre on the record axis", tsp_centres),
            ("signal on the record axis", on_axis_all), ("signal against TSP", against_tsp_all)]
    if panel:
        rows += [("panel signal against TSP", against_tsp_panel),
                 ("panel centre offset, consumer definition", panel_offset)]
    for label, values in rows:
        s = summary(values)
        if s:
            out.append(f"| {label} | {s['n']} | {s['min']:+.3f} | {s['max']:+.3f} | {s['sd']:.3f} | "
                       f"{100 * s['within_3p5']:.1f}% | {100 * s['beyond_5']:.2f}% |")
    out.append("")
    out.append(f"- reference_shift takes {len(set(np.round(reference_shifts, 12)))} distinct values (it is quantized to the grid)")
    out.append(f"- largest line deviation against TSP, multiplet jitter included: {worst_line_against_tsp * MPPM:.4f} mppm "
               f"(bound from the config {bound * MPPM:.4f})")
    out.append("")
    out.append("## Multiplets and line identity")
    out.append("")
    out.append(f"- largest move of a line within its multiplet: {np.abs(subpeak_all).max() * MPPM if subpeak_all else 0:.4f} mppm")
    out.append(f"- {len(nominal_first)} distinct signals; nominal line positions agree between records to "
               f"{worst_nominal * MPPM:.1e} mppm")
    if panel:
        out.append(f"- {len(panel)} panel signals; nominal positions agree with the panel to {worst_panel * MPPM:.1e} mppm; "
                   f"records with zero concentration: "
                   + (", ".join(f"{h}:{i} {panel_zero[(h, i)]}" for (h, i) in panel if panel_zero[(h, i)]) or "none"))
    out.append("")
    if line_shape_mode == "tsp_pairs":
        out.append("## Line shape")
        out.append("")
        out.append(f"- mode `tsp_pairs`: one (gamma, sigma) pair per record for every line, the standard included; "
                   f"file `{Path(str(config.get('line_shape_pairs_path', '-'))).name}`, {len(pairs)} pairs, "
                   f"sigma floor {sigma_floor:g} ppm")
        out.append(f"- {sum(pair_use.values())} records; problems: "
                   + (", ".join(f"{p} {n}" for p, n in sorted(line_shape_problems.items())) or "none"))
        if pairs:
            used = [pair_use[k] for k in range(len(pairs))]
            out.append(f"- records per pair {min(used)}-{max(used)}; pairs never used: {used.count(0)}")
            out.append("")
            out.append("| pair | source | Lorentz FWHM (Hz) | Gauss FWHM (Hz) | records |")
            out.append("|---|---|---|---|---|")
            freq = float(manifest.get("freq_mhz", float("nan")))
            for k, pair in enumerate(pairs):
                sigma = max(float(pair["sigma_ppm"]), sigma_floor)
                out.append(f"| {k} | {pair.get('source')} | {2 * float(pair['gamma_ppm']) * freq:.3f} | "
                           f"{2 * np.sqrt(2 * np.log(2)) * sigma * freq:.3f} | {pair_use[k]} |")
        out.append("")
    out.append(f"## Close pair {args.pair[0]} / {args.pair[1]}")
    out.append("")
    if gaps:
        g = np.asarray(gaps) * MPPM
        out.append(f"- gap in {g.size} records: min {g.min():.3f}, mean {g.mean():.3f}, max {g.max():.3f} mppm")
        out.append(f"- order swaps: {int((g <= 0).sum())}; gap below 3.6 mppm: {100 * np.mean(g < 3.6):.2f}%; "
                   f"below 3.0 mppm: {100 * np.mean(g < 3.0):.2f}%")
    else:
        out.append("- the pair never occurs together")
    out.append("")
    out.append("## Water background")
    out.append("")
    if water_ids:
        per_entry = Counter(water_ids)
        sources = defaultdict(list)
        for entry in entries:
            sources[water_info[entry][0]].append(entry)
        per_source = sorted(sum(per_entry[e] for e in members) for members in sources.values())
        out.append(f"- {len(entries)} library entries from {len(sources)} sources; "
                   f"{sum(1 for e in entries if water_info[e][1])} entries augmented")
        out.append(f"- records per entry {min(per_entry.values())}-{max(per_entry.values())}; "
                   f"records per source {per_source[0]}-{per_source[-1]}: {dict(sorted(Counter(per_source).items()))} "
                   f"(size: number of sources)")
        if sim_noise:
            simulated = float(np.median(sim_noise))
            inflation = {e: float(np.hypot(simulated, np.median(water_noise[e])) / simulated) for e in entries}
            noisy = [e for e in entries if inflation[e] > 1.1]
            share = sum(per_entry[e] for e in noisy) / len(water_ids)
            out.append(f"- simulated noise, std of `intensity - water` in the line-free window, median over records: "
                       f"{simulated:.2f}")
            out.append(f"- entries whose own noise raises the total by more than 10%: {len(noisy)} of {len(entries)}, "
                       f"in {100 * share:.1f}% of records; total noise up to {max(inflation.values()):.2f}x the simulated")
            out.append("")
            out.append("| entry | source | augmented | records | water noise std | total / simulated |")
            out.append("|---|---|---|---|---|---|")
            for entry in entries:
                out.append(f"| {entry} | {water_info[entry][0]} | {water_info[entry][1]} | {per_entry[entry]} | "
                           f"{np.median(water_noise[entry]):.2f} | {inflation[entry]:.2f} |")
        if measures:
            reference = library_meta.get("measure_reference", {})
            low, high = reference.get("min", float("nan")), reference.get("max", float("nan"))
            out.append("")
            out.append(f"- amplitude mode `{amplitude_mode}`"
                       + (f"; library {library_meta.get('kind')} v{library_meta.get('version')}, ratio range "
                          f"{amplitude.get('ratio_range')}; background rebuilt from metadata to "
                          f"{scaled_rebuild_error:.1e}, signal level recomputed to {scaled_level_error:.1e}"
                          if amplitude_mode == "signal_level" else ""))
            out.append(f"- background measure: lowest point in {LOW_WINDOW[0]}-{LOW_WINDOW[1]} ppm, % of the tallest in "
                       f"{PEAK_WINDOW[0]}-{PEAK_WINDOW[1]} ppm"
                       + (f"; allowed experiments behind the library {low:.1f}-{high:.1f}%" if reference else ""))
            out.append("")
            out.append("| entry | records | min | 5th | median | 95th | max | outside the experiments' range |")
            out.append("|---|---|---|---|---|---|---|---|")
            for entry in entries:
                v = np.asarray(measures[entry])
                outside = f"{100 * np.mean((v < low) | (v > high)):.1f}%" if reference else "-"
                out.append(f"| {entry} | {v.size} | {v.min():.2f} | {np.percentile(v, 5):.2f} | {np.median(v):.2f} | "
                           f"{np.percentile(v, 95):.2f} | {v.max():.2f} | {outside} |")
    else:
        out.append("- no water metadata")
    out.append("")
    out.append("## Spectrum rebuilt from metadata")
    out.append("")
    if rebuild_rows:
        ratio = [r["std"] / r["expected"] for r in rebuild_rows if r["expected"] > 0]
        sigma = [r["peak"] / r["std"] for r in rebuild_rows if r["std"] > 0]
        out.append(f"- {len(rebuild_rows)} records, tiers {dict(Counter(r['tier'] for r in rebuild_rows))}")
        out.append(f"- residual `intensity - water - rebuilt` std {min(r['std'] for r in rebuild_rows):.2f}-"
                   f"{max(r['std'] for r in rebuild_rows):.2f}; ratio to the configured noise "
                   + (f"{min(ratio):.3f}-{max(ratio):.3f}" if ratio else "not defined (noise_level 0)"))
        if sigma:
            out.append(f"- largest residual {max(sigma):.2f} sigma (a 30000-point Gaussian record reaches about 4.5)")
    else:
        out.append("- not run")
    if not args.no_arrays and scaled_by_height:
        off_target = array_problems.get("reference peak is not on the target ppm", 0)
        out.append(f"- reference peak on `intensity - water`: off the target ppm in {off_target} record(s), "
                   f"height within {reference_height_error:.1e} of the target")
    out.append("")
    out.append("## Verdict")
    out.append("")
    out.extend([f"- FAIL: {text}" for text in failures] or ["- all checks passed"])
    report = "\n".join(out) + "\n"
    print(report, end="")
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
