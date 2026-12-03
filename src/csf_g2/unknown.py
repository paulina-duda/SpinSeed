"""UNKNOWN decoys of CSF-G2 (plan section 3.4; owner decisions 5-6 and answer 3 of 2026-10-26).

- Multiplet targets: a distinguishable variant of the target signal's own lines, as realised
  in the record. The spacings about the intensity-weighted centre are scaled by s from
  [0.70, 0.85] or [1.15, 1.30]; with probability 1/2 one major line cluster (lines within
  0.5 Hz chained together, share >= 5% of the signal) is also scaled by k from
  [0.25, 0.50] or [1.50, 2.00], and the weights are renormalised to the original sum.
- Singlet targets: a doublet of two equal lines, J uniform in [3, 8] Hz.
A range pair is drawn by choosing an interval with probability proportional to its length,
then a uniform value inside it. Width: the imitated target's sigma and gamma both times k,
k uniform in [0.8, 1.2]. Phase: an own signal phase from the record's tier.
"""
from __future__ import annotations

import numpy as np

from csf_g1 import library

SPACING_RANGES = ((0.70, 0.85), (1.15, 1.30))
LINE_RANGES = ((0.25, 0.50), (1.50, 2.00))
LINE_CHANGE_PROB = 0.5
CLUSTER_HZ = 0.5
MAJOR_SHARE = 0.05
DOUBLET_J_HZ = (3.0, 8.0)
WIDTH_RANGE = (0.8, 1.2)
SINGLET_TARGETS = ("HMDB0000042__sig0", "HMDB0000064__sig0", "HMDB0000064__sig1", "HMDB0000562__sig0",
                   "HMDB0000562__sig1", "HMDB0000097__sig0", "HMDB0000123__sig0")
MULTIPLET_TARGETS = tuple(k for k in library.TARGET_KEYS if k not in SINGLET_TARGETS)


def draw_from_ranges(rng: np.random.Generator, ranges) -> float:
    lengths = np.array([b - a for a, b in ranges], dtype=float)
    k = int(rng.choice(len(ranges), p=lengths / lengths.sum()))
    return float(rng.uniform(*ranges[k]))


def clusters(positions: np.ndarray, weights: np.ndarray, f_mhz: float) -> list[np.ndarray]:
    order = np.argsort(positions)
    tol = CLUSTER_HZ / f_mhz
    groups, current = [], [int(order[0])]
    for a, b in zip(order[:-1], order[1:]):
        if positions[b] - positions[a] <= tol:
            current.append(int(b))
        else:
            groups.append(np.array(current)); current = [int(b)]
    groups.append(np.array(current))
    return groups


def multiplet_variant(positions, weights, rng: np.random.Generator, f_mhz: float) -> tuple[np.ndarray, np.ndarray, dict]:
    pos, w = np.asarray(positions, dtype=float), np.asarray(weights, dtype=float)
    c = float(np.average(pos, weights=w))
    s = draw_from_ranges(rng, SPACING_RANGES)
    out_pos = c + s * (pos - c)
    out_w = w.copy()
    info = {"construction": "multiplet_variant", "centre_ppm": c, "spacing_scale": s, "line_change": False}
    if rng.random() < LINE_CHANGE_PROB:
        groups = clusters(pos, w, f_mhz)
        shares = np.array([w[g].sum() for g in groups]) / w.sum()
        major = [g for g, sh in zip(groups, shares) if sh >= MAJOR_SHARE]
        g = major[int(rng.integers(len(major)))]
        k = draw_from_ranges(rng, LINE_RANGES)
        out_w[g] *= k
        out_w *= w.sum() / out_w.sum()
        info.update({"line_change": True, "line_scale": k, "cluster_lines": [int(i) for i in g],
                     "cluster_centre_ppm": float(np.average(pos[g], weights=w[g])),
                     "cluster_share": float(w[g].sum() / w.sum()), "major_clusters": len(major)})
    return out_pos, out_w, info


def doublet(centre: float, rng: np.random.Generator, f_mhz: float) -> tuple[np.ndarray, np.ndarray, dict]:
    j = float(rng.uniform(*DOUBLET_J_HZ))
    half = j / 2.0 / f_mhz
    return np.array([centre - half, centre + half]), np.array([0.5, 0.5]), {
        "construction": "doublet", "centre_ppm": float(centre), "j_hz": j}


def variant_for(key: str, positions, weights, centre: float, rng: np.random.Generator, f_mhz: float):
    """The UNKNOWN imitating target `key`, centred at `centre` (ppm)."""
    if key in SINGLET_TARGETS:
        return doublet(centre, rng, f_mhz)
    pos, w, info = multiplet_variant(positions, weights, rng, f_mhz)
    shift = centre - info["centre_ppm"]
    info["centre_ppm"] = float(centre)
    return pos + shift, w, info


def h_rules(targets: dict, f_mhz: float) -> dict:
    per_target = {}
    for key, s in targets.items():
        lo, hi = s["position"]["centre_support_ppm"]
        lines = np.asarray(s["position"]["prior_lines_ppm"])
        half = float(max(lines.max() - s["position"]["prior_centre_ppm"], s["position"]["prior_centre_ppm"] - lines.min()))
        if key in SINGLET_TARGETS:
            extent = DOUBLET_J_HZ[1] / 2.0 / f_mhz
            kind = "doublet"
        else:
            extent = half * SPACING_RANGES[-1][1]
            kind = "multiplet_variant"
        per_target[key] = {"kind": kind, "centre_support_ppm": [lo, hi],
                           "reachable_lines_ppm": [lo - extent, hi + extent]}
    return {
        "multiplet_variant": {
            "applies_to": list(MULTIPLET_TARGETS),
            "base": "the target signal's lines as realised in the record (positions, weights)",
            "spacing": "positions -> c + s (p - c), c = intensity-weighted centre",
            "spacing_scale_ranges": [list(r) for r in SPACING_RANGES],
            "line_change_probability": LINE_CHANGE_PROB, "line_scale_ranges": [list(r) for r in LINE_RANGES],
            "line_clusters": f"lines within {CLUSTER_HZ} Hz chained; one cluster with share >= {MAJOR_SHARE} chosen "
                             "uniformly; weights renormalised to the base sum (area preserved)",
            "range_draw": "interval chosen with probability proportional to its length, value uniform inside"},
        "doublet": {"applies_to": list(SINGLET_TARGETS), "j_hz_range": list(DOUBLET_J_HZ), "weights": [0.5, 0.5],
                    "reason": "an UNKNOWN singlet would be an exact copy of a singlet target (review R1); none in H"},
        "width": f"sigma and gamma of the imitated target in the record, both x k, k ~ U{WIDTH_RANGE}",
        "phase": "own signal phase from the record's tier, same recipe as metabolite signals; record global phase",
        "height": "set through the clean maximum: unknown_in_place and the intervention decoys take the parent "
                  "target's clean maximum; a competitor takes it times rho, log rho ~ U(log 0.5, log 2), capped at Rop",
        "placement": {
            "unknown_in_place": "base bank type 2: whole target metabolite removed, UNKNOWN centred at the parent "
                                "target's centre",
            "competitor": "base bank type 3: target kept, UNKNOWN centre drawn from the target signal's own centre "
                          "distribution restricted to within 2 FWHM (Voigt) of the target's centre",
            "decoy_at_prior": "intervention bank: target metabolite removed, UNKNOWN centred at the prior centre "
                              "+ U(-0.2, 0.2) mppm",
        },
        "per_target": per_target,
    }
