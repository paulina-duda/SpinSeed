#!/usr/bin/env python3
"""Export the CSF-G2 hypothesis library H (src/csf_g2/hlib.py) as versioned JSON with hashes.

`--h-version 1` (default) writes csf-g2-h-v1, the H the generator used. `--h-version 2` writes
csf-g2-h-v2 (owner decisions of 2026-10-27): the v1 content unchanged, after the v1 build has
reproduced the v1 hash, plus the proportion rule with its support, sigma and gamma of every signal
in every TSP row, the phase and UNKNOWN width rules spelled out, and the binding to the records
generated with v1. v2 is built here, not in src/, so every generator file the manifests list
(`inputs.generator_code`) stays byte-identical; no record is regenerated. With
`--check-records N`, v2 is written only after N records of each open role (train, dev_select,
dev_cal; metadata only) agree with its rules, and the result goes to csf-g2-h-v2.check.json.
The test role is never opened.

Output (default derived/csf_g2/h/): csf-g2-h-vK.json (pretty JSON; `content_sha256` is the
sha256 of the canonical JSON of everything except `content_sha256` and `provenance`, so it does
not change with the export time) and csf-g2-h-vK.json.sha256 (sha256 of the file bytes).
Reads the library r1, the background library metadata and the 15 source rows (realism.json
through src/csf_g1/evidence.py); v2 also reads the H v1 file and the manifests of the open roles.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from csf_g1 import evidence, render  # noqa: E402
from csf_g2 import generate, hlib, unknown  # noqa: E402
from spinforge_paths import DATA_ROOT, expand_data_paths  # noqa: E402
from spinforge_provenance import code_provenance, file_digest  # noqa: E402

H_V2_ID = "csf-g2-h-v2"
OPEN_ROLES = ("train", "dev_select", "dev_cal")
SUPPORT_MASS = 1e-4                                  # outside the support of one multiplier, both tails
Z_SUPPORT = float(stats.norm.isf(SUPPORT_MASS / 2))
TIER_ORDER = ("very_mild", "normal", "strong")       # cumulative order of the tier draw in parent_state
V2_TOP = ("h_version", "changes_from_v1", "proportions", "widths", "binding")
V2_PHASE = ("tier_draw", "tier_none", "signal_phase", "application", "phi1_scale_use")
ROWS_NOTE = "15 allowed sources of the 20 non-pilot spectra in realism.json; rows shared by all roles"


def load_config(path: Path) -> dict:
    return expand_data_paths(yaml.safe_load(Path(path).read_text()))


def build_v1(cfg: dict) -> tuple[generate.Context, dict]:
    ctx = generate.Context(cfg)
    return ctx, hlib.build(ctx.lib, ctx.model, ctx.rows, ctx.universe, cfg)


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data_relative(path: Path) -> str:
    return str(Path(path).relative_to(DATA_ROOT))


def manifest_path(role: str) -> Path:
    return DATA_ROOT / f"outputs/csf_g2/{role}/csf_g2_r1_{role}.h5.metadata.json"


# ---- proportions -----------------------------------------------------------------------------

def multiplier_law(cv: float) -> dict:
    """Per-signal multiplier of src/csf_g2/generate.py for ratio CV `cv`, with its central 1 - 1e-4."""
    s = np.sqrt(np.log1p(cv ** 2)) / np.sqrt(2.0)        # the generator's expression, bit for bit
    mu = -s * s / 2
    lo, hi = float(np.exp(mu - Z_SUPPORT * s)), float(np.exp(mu + Z_SUPPORT * s))
    sr = s * np.sqrt(2.0)
    return {"proportion_cv_ratio": float(cv), "sigma_log": float(s), "mu_log": float(mu),
            "multiplier_support": [lo, hi], "ratio_range_implied_by_support": [lo / hi, hi / lo],
            "ratio_law": {"median": 1.0, "cv": float(cv), "sigma_log": float(sr),
                          "central_1_minus_1e-4": [float(np.exp(-Z_SUPPORT * sr)), float(np.exp(Z_SUPPORT * sr))]}}


def component_proportions(comp: dict, entry: dict) -> dict:
    idx = [int(s["signal_index"]) for s in comp["signals"]]
    cv = entry.get("proportion_cv_ratio")
    if comp["kind"] != "standard" and cv and len(idx) > 1:
        law = multiplier_law(float(cv))
        return {"proportion_cv_ratio": float(cv), "variable_signals": idx, "constant_signals": [],
                "sigma_log": law["sigma_log"], "mu_log": law["mu_log"],
                "multiplier_support": law["multiplier_support"],
                "ratio_range_implied_by_support": law["ratio_range_implied_by_support"],
                "joint_coverage": (1.0 - SUPPORT_MASS) ** len(idx),
                "reason": "independent lognormal multiplier per signal"}
    if comp["kind"] == "standard":
        reason = "standard: no multiplier, amount fixed by the TSP height"
    elif len(idx) == 1:
        reason = "single signal"
    else:
        reason = f"one spin system (library model {entry['model']}): the signals share the amount"
    return {"proportion_cv_ratio": cv, "variable_signals": [], "constant_signals": idx, "multiplier": 1.0,
            "reason": reason}


def proportion_rule(components: list[dict]) -> dict:
    variable = [c for c in components if c["proportions"]["variable_signals"]]
    by_cv = {}
    for cv in sorted({c["proportions"]["proportion_cv_ratio"] for c in variable}):
        members = [c for c in variable if c["proportions"]["proportion_cv_ratio"] == cv]
        by_cv[f"{cv:g}"] = {**multiplier_law(cv), "components": len(members),
                            "variable_signals": sum(len(c["proportions"]["variable_signals"]) for c in members)}
    return {
        "rule": "Proportion multipliers of csf_g2_r1 as drawn by src/csf_g2/generate.py (parent_state). A "
                "metabolite whose library entry has proportion_cv_ratio c and more than one signal gets one "
                "independent multiplier per signal, m_k = exp(X_k - s^2/2), X_k ~ N(0, s^2), "
                "s = sqrt(ln(1 + c^2)) / sqrt(2): lognormal with mean 1, so the ratio m_i/m_j of two signals is "
                "lognormal with median 1 and CV exactly c (c = 0.05 for lactate, 0.10 otherwise). Entries with "
                "c = null (single signals; the citrate AB system and the taurine, myo-inositol and glucose spin "
                "systems) and TSP have m_k = 1: no variation inside one spin system. The lines of a signal share "
                "its multiplier.",
        "draw": "once per parent from its stream 'multipliers', metabolites in sorted HMDB order, the variable "
                "signals of one metabolite in signal order; derivatives and interventions keep the parent's "
                "multipliers",
        "use": "line weights of signal k = pattern weights x m_k; the amount is set afterwards from the clean "
               "maximum of the metabolite's strongest signal with the multipliers applied, so a spectrum fixes "
               "the multipliers only up to the common amount",
        "recorded_as": "metabolites_used[].signals[].proportion_multiplier; manual_signal_scale_factor = "
                       "proportion_multiplier x intervention_signal_scale",
        "support": {
            "definition": "central 1 - 1e-4 of each drawn multiplier (owner decisions of 2026-10-27): "
                          "[exp(mu_log - z sigma_log), exp(mu_log + z sigma_log)], mu_log = -sigma_log^2/2, "
                          "z = Phi^-1(1 - 5e-5); a box over the variable signals of one metabolite",
            "z": Z_SUPPORT, "mass_outside_each_multiplier": SUPPORT_MASS,
            "joint_coverage": "(1 - 1e-4)^k for a metabolite with k variable signals "
                              "(components[].proportions.joint_coverage)",
            "ratios": "with a free common amount the box is equivalent to max_k m_k / min_k m_k <= upper/lower; "
                      "every ratio m_i/m_j then lies in ratio_range_implied_by_support = [lower/upper, upper/lower]",
        },
        "by_cv": by_cv,
        "variable_components": len(variable), "constant_components": len(components) - len(variable),
        "outside_the_rule": "intervention_signal_scale (0.3 for siblings_weakened, 0 for siblings_removed; "
                            "intervention bank of dev_select and test) and intervention_amount_factor (amount_x0.5, "
                            "amount_x2) are interventions, not proportion draws; a trace state rescales the whole "
                            "metabolite",
    }


# ---- widths ----------------------------------------------------------------------------------

def width_rows(ctx: generate.Context) -> dict:
    """The per-row inputs of render.width, with the reference increment parent_state uses."""
    rows = {}
    for sid, row in sorted(ctx.rows.items()):
        inc, used = evidence.reference_increment(row, ctx.pool["delta_class_median_hz"])
        rows[sid] = {"series": row["series"], "tsp_class": row["tsp_class"],
                     "l2_class": "valid" if row["tsp_class"] == "valid" else "boundary",
                     "tsp_sigma_ppm": float(row["tsp"]["sigma_ppm"]), "tsp_gamma_ppm": float(row["tsp"]["gamma_ppm"]),
                     "delta_hz_measured": {k: float(v) for k, v in sorted(row["delta_hz"].items())},
                     "reference_increment_hz": float(inc), "reference_increment_terms": used}
    return rows


def by_row(ctx: generate.Context, rows: dict, delta_key) -> dict:
    out = {}
    for sid, info in rows.items():
        w = render.width(ctx.rows[sid], delta_key, ctx.pool, info["reference_increment_hz"], ctx.f_mhz)
        if not w["admissible"]:
            raise ValueError(f"gamma < 0 for {delta_key} in {sid}")
        out[sid] = {"sigma_ppm": w["sigma"], "gamma_ppm": w["gamma"], "delta_hz": w["delta_hz"], "level": w["level"]}
    return out


def width_rule(ctx: generate.Context, rows: dict) -> dict:
    return {
        "rule": "sigma and gamma of a signal in a record come from the record's TSP row (metadata row_source; "
                "rows below), as render.width in src/csf_g1/render.py: sigma = tsp_sigma_ppm of the row for every "
                "signal; gamma = tsp_gamma_ppm + delta_hz / (2 f_mhz). delta_hz by the signal's width.delta_key, "
                "first rule that applies: 'tsp' -> 0 (level tsp); a key in the row's delta_hz_measured -> that "
                "value (L1_row); a key in class_median_signals -> class_median_hz[l2_class][key] (L2_class_valid "
                "or L2_class_boundary; l2_class is valid for a valid TSP row, boundary otherwise); any other key, "
                "also null -> the row's reference_increment_hz (L3_row_reference): the median over reference_set "
                "of the row's measured value, or of the class median where the row has none",
        "lookup": "components[].signals[].width.by_row[row_source] gives sigma_ppm, gamma_ppm, delta_hz and level "
                  "for every signal of H in every row, also for metabolites absent from the record",
        "spread_between_records": "none: one row and one signal give the same sigma and gamma in every record "
                                  "(parents, derivatives, interventions); only UNKNOWN decoys rescale them "
                                  "(unknown.width_rule)",
        "row_draw": "one row per parent, uniform over the sources of its background's series (series_rows); "
                    "derivatives and interventions keep the parent's row",
        "v1_lists": "width.sigma_ppm and width.gamma_ppm, kept from v1, are [min, median, max] over the 15 rows",
        "f_mhz": ctx.f_mhz,
        "class_median_signals": list(evidence.CLASS_MEDIAN_SIGNALS),
        "reference_set": list(evidence.REFERENCE_SET),
        "class_median_hz": copy.deepcopy(ctx.pool["delta_class_median_hz"]),
        "rows": rows,
        "series_rows": {s: sorted(v) for s, v in sorted(ctx.series_sources.items())},
        "all_admissible": True,
    }


# ---- phase and UNKNOWN widths ----------------------------------------------------------------

def phase_rules(cfg: dict) -> dict:
    tiers = cfg["phase"]["tiers"]
    acc, bounds = 0.0, []
    for name in TIER_ORDER:
        acc += tiers[name]["spectrum_prob"]
        bounds.append(f"{name} if u < {acc:.12g}")
    return {
        "tier_draw": f"one tier per parent: u ~ U(0, 1); {', '.join(bounds)} (cumulative spectrum_prob in that "
                     "order), otherwise none. Derivatives and interventions keep the parent's tier, global phase "
                     "and signal phases; a decoy draws its own signal phase with the parent's tier",
        "tier_none": {"probability": float(f"{1.0 - acc:.12g}"),
                      "definition": "no phase at all: global phase0 = phase1 = 0 and no signal phase on any signal "
                                    "(metabolites, TSP, UNKNOWN decoys); in a record phase.tier = 'none', "
                                    "global_phase0_deg = global_phase1_deg = 0 and phase_applied = false on every "
                                    "signal"},
        "signal_phase": "each signal of the parent (TSP and every metabolite signal) and each decoy separately: with "
                        "probability signal_phase_chance of the tier, phi0 ~ U(signal_phase0_range) and phi1 ~ "
                        "U(signal_phase1_range), applied to that signal's own profile; otherwise no signal phase",
        "application": "angle(x) = deg2rad(phi0 + phi1 (x - pivot_ppm) / (x_max - x_min)) on the full generation "
                       "axis x (frame.axis, x_max - x_min = 10.8 ppm), pivot_ppm = 0 in the generation frame "
                       "(-reference_shift on the record axis); phased profile = Re(hilbert(profile) exp(i angle)) "
                       "(src/csf_g1/render.py phase). Signal phases act on each signal's profile, then the global "
                       "phase (global_phase0_range, global_phase1_range) on the sum of all components, before water "
                       "and noise",
        "phi1_scale_use": "phi1_scale is read by no code. phi1 (signal and global) is drawn from the tier ranges as "
                          "given and used as is, in degrees over the full 10.8 ppm generation axis; do not multiply "
                          "it by phi1_scale. The value 0.9 = 10.8/12 records that the phi1 of the csf_c3 tiers was "
                          "scaled to the 10.8 ppm span when these ranges were set (src/csf_g1/generate.py, step 5)",
    }


def unknown_width_rule() -> dict:
    return {"inherits": "sigma and gamma of the imitated target signal in the record: "
                        "components[].signals[].width.by_row[row_source] of the target named in decoys_used[].imitates",
            "factor": "sigma and gamma both multiplied by the same k ~ U(factor_range), one k per decoy (bank stream)",
            "factor_range": [float(v) for v in unknown.WIDTH_RANGE],
            "recorded_as": "decoys_used[].width_factor and the decoy signal's sigma and gamma",
            "applies_to": "unknown_in_place and competitor (derivative bank), decoy_at_prior (intervention bank); "
                          "copy_in_place keeps k = 1 and is not in H"}


# ---- binding to the v1 records ---------------------------------------------------------------

def binding(ctx: generate.Context, h1: dict, cfg: dict, config_path: Path) -> dict:
    """Checks that generator, inputs and v1 are those of the open-role manifests; the test is not read."""
    v1_path = DATA_ROOT / "derived/csf_g2/h" / f"{hlib.H_ID}.json"
    v1_sha = sha256(v1_path)
    problems = []
    if (v1_path.parent / f"{v1_path.name}.sha256").read_text().split()[0] != v1_sha:
        problems.append("v1 .sha256 differs from the v1 file")
    v1 = json.loads(v1_path.read_text())
    if hlib.canonical({k: v for k, v in v1.items() if k != "provenance"}) != hlib.canonical(h1):
        problems.append("the published v1 differs from the rebuilt v1")
    current = {"config": sha256(config_path), "library": sha256(cfg["library"]),
               "background_library": sha256(cfg["background_library"]), "realism": sha256(evidence.REALISM)}
    code, manifests = {}, {}
    for role in OPEN_ROLES:
        path = manifest_path(role)
        m = json.loads(path.read_text())
        inp = m["inputs"]
        expected = {"versions.h_content_sha256": (m["versions"]["h_content_sha256"], h1["content_sha256"]),
                    "inputs.h_library.sha256": (inp["h_library"]["sha256"], v1_sha),
                    "config_file.sha256": (m["config_file"]["sha256"], current["config"]),
                    "inputs.library.sha256": (inp["library"]["sha256"], current["library"]),
                    "inputs.library.content_sha256": (inp["library"]["content_sha256"], ctx.lib["content_sha256"]),
                    "inputs.background_library.sha256": (inp["background_library"]["sha256"],
                                                         current["background_library"]),
                    "inputs.realism.sha256": (inp["realism"]["sha256"], current["realism"]),
                    "complete": (m.get("complete"), True)}
        problems += [f"{role}: {k}" for k, (a, b) in expected.items() if a != b]
        for name, want in inp["generator_code"].items():
            want = want if isinstance(want, str) else want["sha256"]
            have = code.setdefault(name, sha256(ROOT / name))
            if have != want:
                problems.append(f"{role}: {name} differs from the manifest")
        manifests[role] = {"manifest": data_relative(path), "manifest_sha256": sha256(path),
                           "records": int(m["actual_count"]), "completed_at": m["completed_at"],
                           "code_commit": m["code"]["commit"], "h_content_sha256": m["versions"]["h_content_sha256"]}
    if problems:
        raise SystemExit("H v2 not built: " + "; ".join(problems))
    return {
        "records": "H v2 applies to every record and manifest of dataset csf_g2 (recipe csf_g2_r1) whose "
                   "versions.h_content_sha256 equals h_v1.content_sha256, in all four roles. The test is bound by "
                   "this rule only: its manifest and records were not read for v2 (owner, 2026-10-27)",
        "h_v1": {"h_id": hlib.H_ID, "content_sha256": h1["content_sha256"], "file_sha256": v1_sha,
                 "file": data_relative(v1_path)},
        "generator_and_data": "unchanged since v1. No record was regenerated or modified; v2 describes the same "
                              "generation more completely. At export the configuration, library, background "
                              "library, realism rows and every generator code file listed in the manifests "
                              "(inputs.generator_code) were byte-identical to those of the manifests below, the "
                              "published v1 equalled the rebuilt v1 and the v1 builder reproduced its content_sha256",
        "manifests": manifests,
        "inputs": {"recipe_id": cfg["recipe_id"], "config_sha256": current["config"],
                   "library_file_sha256": current["library"], "library_content_sha256": ctx.lib["content_sha256"],
                   "background_library_sha256": current["background_library"], "realism_sha256": current["realism"],
                   "generator_code": dict(sorted(code.items()))},
    }


# ---- v2 --------------------------------------------------------------------------------------

def build_v2(ctx: generate.Context, cfg: dict, h1: dict, bind: dict) -> dict:
    h = copy.deepcopy({k: v for k, v in h1.items() if k != "content_sha256"})
    h["h_id"] = H_V2_ID
    rows = width_rows(ctx)
    for comp in h["components"]:
        entry = ctx.lib["entries"][comp["component_id"]]
        if len(entry["signals"]) != len(comp["signals"]):
            raise ValueError(f"{comp['component_id']}: H and library disagree on the number of signals")
        comp["proportions"] = component_proportions(comp, entry)
        for s in comp["signals"]:
            s["width"]["by_row"] = by_row(ctx, rows, s["width"]["delta_key"])
    h["h_version"] = 2
    h["proportions"] = proportion_rule(h["components"])
    h["widths"] = width_rule(ctx, rows)
    h["phase_recipe"].update(phase_rules(cfg))
    h["unknown"]["width_rule"] = unknown_width_rule()
    h["binding"] = bind
    h["changes_from_v1"] = {
        "changed": {"h_id": [hlib.H_ID, H_V2_ID]},
        "added": list(V2_TOP) + [f"phase_recipe.{k}" for k in V2_PHASE] + [
            "unknown.width_rule", "components[].proportions", "components[].signals[].width.by_row"],
        "unchanged": "every other field of v1, value for value: v2 without the added fields and with the v1 h_id is "
                     "the v1 content (checked at export)",
    }
    h["content_sha256"] = hashlib.sha256(hlib.canonical(h)).hexdigest()
    return h


def strip_v2(h2: dict) -> dict:
    """The v1 content inside v2: v2 without its additions, under the v1 id."""
    h = copy.deepcopy({k: v for k, v in h2.items() if k not in V2_TOP + ("content_sha256", "provenance")})
    h["h_id"] = hlib.H_ID
    for k in V2_PHASE:
        h["phase_recipe"].pop(k)
    h["unknown"].pop("width_rule")
    for comp in h["components"]:
        comp.pop("proportions")
        for s in comp["signals"]:
            s["width"].pop("by_row")
    return h


# ---- agreement with the records --------------------------------------------------------------

def sample_ids(count: int, n: int) -> list[int]:
    return sorted({int(round(v)) for v in np.linspace(0, count - 1, n)})


def replay_signal_phase(rng: np.random.Generator, tier: str, t: dict) -> tuple[bool, float, float]:
    if tier == "none" or rng.random() >= t["signal_phase_chance"]:
        return False, 0.0, 0.0
    return True, float(rng.uniform(*t["signal_phase0_range"])), float(rng.uniform(*t["signal_phase1_range"]))


def check_record(h2: dict, m: dict, acc: dict) -> None:
    """Compare one record with the v2 rules; mismatches are counted in acc (examples kept)."""
    comps = {c["component_id"]: c for c in h2["components"]}
    sig = {(c["component_id"], int(s["signal_index"])): s for c in h2["components"] for s in c["signals"]}
    tiers, rid = h2["phase_recipe"]["tiers"], m["record_id"]

    def fail(kind, detail):
        acc["fail"][kind] += 1
        if len(acc["examples"]) < 20:
            acc["examples"].append(f"{rid} {kind}: {detail}")

    if m["versions"]["h_content_sha256"] != h2["binding"]["h_v1"]["content_sha256"]:
        fail("versions", m["versions"]["h_content_sha256"])
    row = m["row_source"]
    info = h2["widths"]["rows"][row]
    if (info["tsp_class"], info["reference_increment_hz"]) != (m["row_tsp_class"], m["reference_increment_hz"]):
        fail("row", row)
    mets = sorted(m["metabolites_used"], key=lambda x: x["hmdb_id"])

    # widths of every metabolite signal and of TSP
    pairs = [(("TSP-d4", 0), m["standard_used"]["signals"][0])]
    pairs += [((mu["hmdb_id"], int(s["signal_index"])), s) for mu in mets for s in mu["signals"]]
    for key, s in pairs:
        w = sig[key]["width"]["by_row"][row]
        acc["n"]["width_signals"] += 1
        if (s["sigma"], s["gamma"], s["width_level"], s["lorentz_increment_hz"]) != (
                w["sigma_ppm"], w["gamma_ppm"], w["level"], w["delta_hz"]):
            fail("width", key)

    # proportion multipliers: replay of the parent's stream with the v2 rule
    rng = generate.stream(m["seed"], m["parent_spectrum_id"], "multipliers")
    for mu in mets:
        p = comps[mu["hmdb_id"]]["proportions"]
        rec = np.array([s["proportion_multiplier"] for s in mu["signals"]])
        if [int(s["signal_index"]) for s in mu["signals"]] != [int(s["signal_index"])
                                                               for s in comps[mu["hmdb_id"]]["signals"]]:
            fail("signal_order", mu["hmdb_id"])
            continue
        if p["variable_signals"]:
            sl = p["sigma_log"]
            want = np.exp(rng.normal(0.0, sl, size=len(p["variable_signals"])) - sl * sl / 2)
            acc["n"]["variable_multipliers"] += len(rec)
            lo, hi = p["multiplier_support"]
            out = int(np.sum((rec < lo) | (rec > hi)))
            acc["n"]["outside_support"] += out
            if out:
                acc["outside"].append({"record_id": rid, "hmdb_id": mu["hmdb_id"], "multipliers": rec.tolist()})
            acc["max_ratio_over_implied"] = max(acc["max_ratio_over_implied"],
                                                float(rec.max() / rec.min()) / p["ratio_range_implied_by_support"][1])
        else:
            want = np.ones(len(rec))
            acc["n"]["constant_multipliers"] += len(rec)
        if not np.array_equal(rec, want):
            fail("multiplier", mu["hmdb_id"])
        for s in mu["signals"]:
            acc["scales"][f"{(m['derivation'] or {}).get('type', 'parent')}:{s['intervention_signal_scale']:g}"] += 1
            if s["manual_signal_scale_factor"] != s["proportion_multiplier"] * s["intervention_signal_scale"]:
                fail("scale_product", mu["hmdb_id"])

    # phase: replay of the parent's physics stream with the v2 tiers
    ax = h2["frame"]["axis"]
    step = (ax["ppm_max"] - ax["ppm_min"]) / (ax["n_points"] - 1)
    rng = generate.stream(m["seed"], m["parent_spectrum_id"], "physics")
    u = float(rng.uniform(-step / 2, step / 2))
    draw, tier, cum = rng.random(), "none", 0.0
    for name in TIER_ORDER:
        cum += tiers[name]["spectrum_prob"]
        if draw < cum:
            tier = name
            break
    t = tiers.get(tier, {})
    g0 = float(rng.uniform(*t["global_phase0_range"])) if tier != "none" else 0.0
    g1 = float(rng.uniform(*t["global_phase1_range"])) if tier != "none" else 0.0
    ph = m["phase"]
    acc["tiers"][ph["tier"]] += 1
    if (u, tier, g0, g1) != (m["reference_shift"], ph["tier"], ph["global_phase0_deg"], ph["global_phase1_deg"]):
        fail("phase_global", (tier, ph["tier"]))
    replay = [replay_signal_phase(rng, tier, t)]
    recorded = [m["standard_used"]["signals"][0]] + [s for mu in mets for s in mu["signals"]]
    replay += [replay_signal_phase(rng, tier, t) for _ in recorded[1:]]
    for want, s in zip(replay, recorded):
        if want != (s["phase_applied"], s["phase0_deg"], s["phase1_deg"]):
            fail("phase_signal", s.get("target_key") or s.get("label"))
    if tier != "none":
        acc["phi1_over_bound"]["global"] = max(acc["phi1_over_bound"]["global"],
                                               abs(g1) / t["global_phase1_range"][1])
        for s in recorded:
            if s["phase_applied"]:
                acc["phi1_over_bound"]["signal"] = max(acc["phi1_over_bound"]["signal"],
                                                       abs(s["phase1_deg"]) / t["signal_phase1_range"][1])
    elif any(s["phase_applied"] for s in recorded):
        fail("tier_none", "signal phase in a none record")

    # UNKNOWN decoys: width inherited from the imitated target, factor in range; phase of the tier
    lo_k, hi_k = h2["unknown"]["width_rule"]["factor_range"]
    for d in m["decoys_used"]:
        hmdb, idx = d["imitates"].split("__sig")
        w = sig[(hmdb, int(idx))]["width"]["by_row"][row]
        s, k = d["signals"][0], d["width_factor"]
        acc["n"]["decoys"] += 1
        acc["k_range"] = [min(acc["k_range"][0], k), max(acc["k_range"][1], k)]
        ok_k = (lo_k <= k <= hi_k) if d["in_h"] else k == 1.0
        if not ok_k or (s["sigma"], s["gamma"]) != (w["sigma_ppm"] * k, w["gamma_ppm"] * k):
            fail("decoy_width", d["component_id"])
        if s["phase_applied"] and (tier == "none" or abs(s["phase0_deg"]) > t["signal_phase0_range"][1]
                                   or abs(s["phase1_deg"]) > t["signal_phase1_range"][1]):
            fail("decoy_phase", d["component_id"])


def check_records(h2: dict, n: int) -> dict:
    """Agreement of the v2 rules with n evenly spaced records of each open role (metadata only)."""
    report = {"h_id": h2["h_id"], "content_sha256": h2["content_sha256"],
              "sample": f"{n} spectrum_ids evenly spaced over each open role (round(linspace(0, count - 1, {n}))); "
                        "metadata attribute only; the test role is not opened",
              "roles": {}}
    passed = True
    for role in OPEN_ROLES:
        count = json.loads(manifest_path(role).read_text())["actual_count"]
        ids = sample_ids(count, n)
        acc = {"n": Counter(), "fail": Counter(), "examples": [], "outside": [], "tiers": Counter(),
               "scales": Counter(), "kinds": Counter(), "k_range": [np.inf, -np.inf],
               "phi1_over_bound": {"global": 0.0, "signal": 0.0}, "max_ratio_over_implied": 0.0}
        with h5py.File(DATA_ROOT / f"outputs/csf_g2/{role}/csf_g2_r1_{role}.h5", "r") as h5:
            for i in ids:
                m = json.loads(h5[f"spectrum_{i:06d}"].attrs["metadata"])
                acc["kinds"][(m["derivation"] or {}).get("type", "parent")] += 1
                check_record(h2, m, acc)
        if not acc["n"]["decoys"]:
            acc["k_range"] = None
        acc["n"]["records"] = len(ids)
        acc["expected_outside_support"] = acc["n"]["variable_multipliers"] * SUPPORT_MASS
        acc["spectrum_ids"] = ids
        passed &= not acc["fail"]
        report["roles"][role] = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in acc.items()}
    report["pass"] = bool(passed)
    return report


# ---- export ----------------------------------------------------------------------------------

def write_json(target: Path, value: dict) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    partial.write_text(json.dumps(value, indent=1, sort_keys=True, default=float) + "\n")
    partial.replace(target)
    return sha256(target)


def provenance(config: Path, cfg: dict) -> dict:
    return {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config": file_digest(config), "library_file": file_digest(cfg["library"]),
            "realism": file_digest(evidence.REALISM), "code": code_provenance(ROOT), "rows": ROWS_NOTE}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "src/config_csf_g2_r1.yaml")
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "derived/csf_g2/h")
    parser.add_argument("--h-version", type=int, choices=(1, 2), default=1)
    parser.add_argument("--check-records", type=int, default=0, metavar="N",
                        help="v2 only: records per open role checked against the rules before writing")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    target = args.out / f"{hlib.H_ID if args.h_version == 1 else H_V2_ID}.json"
    if target.exists() and not args.overwrite:
        raise SystemExit(f"{target} exists; use --overwrite deliberately")
    ctx, h1 = build_v1(cfg)
    h, report = h1, None
    if args.h_version == 2:
        h = build_v2(ctx, cfg, h1, binding(ctx, h1, cfg, args.config))
        if hlib.canonical(strip_v2(h)) != hlib.canonical({k: v for k, v in h1.items() if k != "content_sha256"}):
            raise SystemExit("H v2 without its additions differs from v1")
        if args.check_records:
            report = check_records(h, args.check_records)
            if not report["pass"]:
                print(json.dumps({r: v["fail"] for r, v in report["roles"].items()}, indent=1))
                raise SystemExit("H v2 not written: records disagree with its rules")
    h["provenance"] = provenance(args.config, cfg)
    if args.h_version == 2:
        h["provenance"].update({
            "builder": "scripts/csf_g2_export_h.py --h-version 2", "h_v1_file": file_digest(
                DATA_ROOT / h["binding"]["h_v1"]["file"]),
            "open_role_h5": {r: {"file": f"outputs/csf_g2/{r}/csf_g2_r1_{r}.h5",
                                 "bytes": (DATA_ROOT / f"outputs/csf_g2/{r}/csf_g2_r1_{r}.h5").stat().st_size}
                             for r in OPEN_ROLES},
            "check": f"{H_V2_ID}.check.json" if report else None})
    digest = write_json(target, h)
    (args.out / f"{target.name}.sha256").write_text(f"{digest}  {target.name}\n")
    if report:
        report["file_sha256"] = digest
        report["created_at"] = h["provenance"]["created_at"]
        write_json(args.out / f"{H_V2_ID}.check.json", report)
    n_sig = sum(len(c["signals"]) for c in h["components"])
    print(f"{target}: {len(h['components'])} components, {n_sig} signals, content_sha256 {h['content_sha256'][:16]}, "
          f"file sha256 {digest[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
