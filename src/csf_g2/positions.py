"""Signal positions of CSF-G2 (owner decisions 1-4 of 2026-10-26; docs/csf_g2_wykonanie.md).

Marginal of every position parameter: a continuous two-piece density on [a, b] with a flat
centre at c, f(x) ~ exp(-(z/0.85)^4), z = (x - c)/(c - a) left of c and (x - c)/(b - c)
right of it; at the edges the density is exp(-(1/0.85)^4) = 14.7% of the centre. No
rounding, no clip, no point mass.

- Measured parameters (a value in at least three of the 15 allowed source rows): c is the
  median of the measurements, [a, b] = [min - m, max + m] with m = (max - min)/(n - 1); the
  fits carry no standard error, so none is added.
- They are drawn jointly by an empirical copula: a random order of the 15 sources gives,
  per parameter, the first two sources that measured it; a weight w ~ U(0, 1) mixes their
  mid-ranks, a small Gaussian jitter is added, and the exact CDF of that mixture (an average
  over all source pairs of a uniform convolved with the jitter) turns the result into a
  uniform quantile, which the marginal's inverse CDF maps to a position. Each marginal is
  therefore exactly the decided one, while parameters measured in the same rows keep their
  co-variation (the creatine-creatinine CH3 gap among them) without any constraint.
- A metabolite without a measured parameter moves rigidly by one assumed translation with
  support +-max(3 mppm, documented uncertainty of its prior) (ASSUMED below).
- A signal without a measurement but with a measured sibling moves with the sibling
  (creatine and creatinine CH2 with their CH3, the beta anomer of glucose with the alpha
  one); no residual between signals of one metabolite without a measurement.
- Citrate: (nu0, D) are two measured parameters of the copula; the AB quartet is recomputed
  from them with the library J (16.188 Hz, median of 29 local spacings).
"""
from __future__ import annotations

from math import gamma as gamma_fn

import numpy as np
from scipy.special import gammainc, gammaincinv, ndtr

SHAPE_SCALE = 0.85
JITTER = 0.02          # rank units; the mid-ranks of 15 sources are 1/15 apart
MPPM = 1e-3            # ppm per mppm
MIN_MEASURED = 3

# Measured position parameters: name -> how to read it from a source row of evidence.source_rows().
MEASURED = {
    "acetate": ("centre", "acetate"),
    "formate": ("centre", "formate"),
    "lactate_d": ("centre", "lactate_d"),
    "lactate_q": ("centre", "lactate_q"),
    "creatine_ch3": ("crcrn", 0),
    "creatinine_ch3": ("crcrn", 1),
    "citrate_nu0": ("citrate", "nu0_ppm"),
    "citrate_d_hz": ("citrate", "d_hz"),
    "glucose_alpha_translation": ("glucose", "glucose_a_h1"),
}
UNITS = {"citrate_d_hz": "Hz"}

# Documented prior uncertainty (mppm) of metabolites without a measured position. The
# GISSMO-based priors (alanine, taurine, myo-inositol) take the largest error of the same
# construction (GISSMO + DSS->TSP offset) against the local measurement where one exists:
# lactate CH3 0.0, lactate CH +4.1, glucose alpha-H1 -0.3, alanine CH3 -2.9 mppm (one
# source). The legacy priors are compared with BMRB (DSS, pH 7.4, 298 K) plus the same
# offset: choline N(CH3)3 3.195 -> 3.2123 against 3.207; glycine 3.545 -> 3.5623 against
# 3.580 (an undocumented manual position of the legacy list).
GISSMO_ENVELOPE_MPPM = 4.1
ASSUMED = {
    "HMDB0000161": {"params": ("alanine_d", "alanine_q"), "uncertainty_mppm": GISSMO_ENVELOPE_MPPM,
                    "basis": "GISSMO prior; largest |GISSMO + offset - local median| of the locally measured "
                             "GISSMO signals (lactate CH +4.1 mppm; alanine CH3 -2.9 mppm in its one source)"},
    "HMDB0000097": {"params": ("choline_nme3", "choline_sig1", "choline_sig2"), "uncertainty_mppm": 5.3,
                    "basis": "BMRB bmse000285 N(CH3)3 3.195 ppm (DSS, pH 7.4, 298 K) + 0.017266 = 3.2123 "
                             "against the legacy prior 3.207"},
    "HMDB0000123": {"params": ("glycine",), "uncertainty_mppm": 17.7,
                    "basis": "BMRB bmse000089 CH2 3.545 ppm (DSS, pH 7.4, 298 K) + 0.017266 = 3.5623 against "
                             "the legacy manual prior 3.580 (undocumented)"},
    "HMDB0000251": {"params": ("taurine_translation",), "uncertainty_mppm": GISSMO_ENVELOPE_MPPM,
                    "basis": "GISSMO prior (bmse000120); same envelope as alanine; a TSP-referenced brain-extract "
                             "list (3.2689/3.4315) lies -0.4/+3.2 mppm from it"},
    "HMDB0000211": {"params": ("myo_translation",), "uncertainty_mppm": GISSMO_ENVELOPE_MPPM,
                    "basis": "GISSMO prior (bmse000103, BMRB shifts within 2.3 mppm); same envelope as alanine; "
                             "a brain-extract list (3.5416/3.6282) lies +1.7/+4.8 mppm from it, referencing unverified"},
}
LEGACY_UNCERTAINTY_MPPM = 3.0
# Unmeasured signals that follow a measured sibling: parameter -> (measured parameter).
FOLLOW = {"creatine_ch2": "creatine_ch3", "creatinine_ch2": "creatinine_ch3",
          "glucose_beta_translation": "glucose_alpha_translation"}


# ---- marginal ------------------------------------------------------------------------------

def _j(z: np.ndarray, s: float = SHAPE_SCALE) -> np.ndarray:
    """Integral of exp(-(t/s)^4) from 0 to z (z >= 0)."""
    return (s / 4.0) * gamma_fn(0.25) * gammainc(0.25, (np.asarray(z, dtype=float) / s) ** 4)


def _j_inverse(y: np.ndarray, s: float = SHAPE_SCALE) -> np.ndarray:
    p = np.clip(np.asarray(y, dtype=float) / ((s / 4.0) * gamma_fn(0.25)), 0.0, 1.0)
    return s * gammaincinv(0.25, p) ** 0.25


class Marginal:
    """Two-piece flat-top density on [a, b] with its flat centre at c."""

    def __init__(self, c: float, a: float, b: float, s: float = SHAPE_SCALE):
        if not a < c < b:
            raise ValueError(f"centre {c} not inside ({a}, {b})")
        self.c, self.a, self.b, self.s = float(c), float(a), float(b), float(s)
        self.hl, self.hr = self.c - self.a, self.b - self.c
        self.j1 = float(_j(1.0, s))
        self.pl = self.hl / (self.hl + self.hr)

    def cdf(self, x):
        x = np.clip(np.asarray(x, dtype=float), self.a, self.b)
        left = x < self.c
        zl = (self.c - x) / self.hl
        zr = (x - self.c) / self.hr
        return np.where(left, self.pl * (self.j1 - _j(np.where(left, zl, 0.0), self.s)) / self.j1,
                        self.pl + (1 - self.pl) * _j(np.where(left, 0.0, zr), self.s) / self.j1)

    def ppf(self, v):
        v = np.asarray(v, dtype=float)
        left = v < self.pl
        zl = _j_inverse(self.j1 * (1.0 - np.where(left, v, 0.0) / self.pl), self.s)
        zr = _j_inverse(self.j1 * (np.where(left, self.pl, v) - self.pl) / (1.0 - self.pl), self.s)
        return np.where(left, self.c - self.hl * zl, self.c + self.hr * zr)

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        inside = (x >= self.a) & (x <= self.b)
        z = np.where(x < self.c, (self.c - x) / self.hl, (x - self.c) / self.hr)
        return np.where(inside, np.exp(-(z / self.s) ** 4) / ((self.hl + self.hr) * self.j1), 0.0)

    def describe(self) -> dict:
        return {"shape": f"two-piece exp(-(z/{self.s})^4), flat centre", "centre": self.c, "support": [self.a, self.b],
                "edge_density_over_centre": float(np.exp(-(1.0 / self.s) ** 4)), "mass_below_centre": self.pl}


# ---- copula -----------------------------------------------------------------------------------

def _psi(z):
    """Integral of the standard normal CDF: z Phi(z) + phi(z)."""
    return z * ndtr(z) + np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)


class Copula:
    """Empirical copula over source rows: convex mixture of two rows' mid-ranks plus jitter, exact PIT."""

    def __init__(self, values: dict[str, dict[str, float]], sources: list[str], jitter: float = JITTER):
        self.sources = list(sources)
        self.jitter = float(jitter)
        self.params = list(values)
        self.ranks, self.pairs = {}, {}
        for p, vals in values.items():
            srcs = [s for s in self.sources if s in vals]
            order = np.argsort([vals[s] for s in srcs], kind="stable")
            n = len(srcs)
            r = np.empty(n)
            r[order] = (np.arange(n) + 0.5) / n
            self.ranks[p] = {s: float(r[k]) for k, s in enumerate(srcs)}
            lo, hi = [], []
            for i in range(n):
                for j in range(i + 1, n):
                    lo.append(min(r[i], r[j])); hi.append(max(r[i], r[j]))
            self.pairs[p] = (np.asarray(lo), np.asarray(hi))

    def mixture_cdf(self, p: str, x) -> np.ndarray:
        lo, hi = self.pairs[p]
        x = np.atleast_1d(np.asarray(x, dtype=float))[:, None]
        t = self.jitter
        g = t / (hi - lo) * (_psi((x - lo) / t) - _psi((x - hi) / t))
        return g.mean(axis=1)

    def sample(self, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """n joint quantile vectors at once (same law as `draw`, a different random sequence)."""
        perms = np.argsort(rng.random((n, len(self.sources))), axis=1)
        w = rng.random(n)
        eps = rng.normal(0.0, self.jitter, size=(n, len(self.params)))
        out = {}
        for k, p in enumerate(self.params):
            rank = np.array([self.ranks[p].get(s, np.nan) for s in self.sources])
            has = ~np.isnan(rank)[perms]
            first = np.argmax(has, axis=1)
            has2 = has.copy()
            has2[np.arange(n), first] = False
            second = np.argmax(has2, axis=1)
            ri, rj = rank[perms[np.arange(n), first]], rank[perms[np.arange(n), second]]
            u = w * ri + (1.0 - w) * rj + eps[:, k]
            out[p] = np.clip(np.concatenate([self.mixture_cdf(p, chunk) for chunk in np.array_split(u, max(1, n // 5000))]),
                             0.0, 1.0)
        return out

    def draw(self, rng: np.random.Generator) -> tuple[dict[str, float], dict]:
        order = [self.sources[k] for k in rng.permutation(len(self.sources))]
        w = float(rng.random())
        eps = rng.normal(0.0, self.jitter, size=len(self.params))
        out, used = {}, {}
        for k, p in enumerate(self.params):
            pair = [s for s in order if s in self.ranks[p]][:2]
            u = w * self.ranks[p][pair[0]] + (1.0 - w) * self.ranks[p][pair[1]] + float(eps[k])
            out[p] = float(np.clip(self.mixture_cdf(p, u)[0], 0.0, 1.0))
            used[p] = {"rows": pair, "u": u, "quantile": out[p]}
        return out, {"source_order": order[:4], "weight": w, "jitter_sd": self.jitter, "params": used}


# ---- the model ----------------------------------------------------------------------------------

def measured_values(rows: dict[str, dict], lib: dict) -> dict[str, dict[str, float]]:
    centre_alpha = float(lib["glucose_alpha_h1_pattern_centre_ppm"])
    out = {}
    for name, (kind, key) in MEASURED.items():
        vals = {}
        for sid, row in rows.items():
            if kind == "centre" and key in row["centre_ppm"]:
                vals[sid] = float(row["centre_ppm"][key])
            elif kind == "crcrn" and row["creatine_ch3_ppm"] is not None:
                vals[sid] = float(row["creatine_ch3_ppm"] if key == 0 else row["creatinine_ch3_ppm"])
            elif kind == "citrate" and row["citrate_ab"]:
                vals[sid] = float(row["citrate_ab"][key])
            elif kind == "glucose" and key in row["centre_ppm"]:
                vals[sid] = float(row["centre_ppm"][key]) - centre_alpha
        out[name] = vals
    return out


class PositionModel:
    """Measured marginals and copula, assumed translations and followers; draws a record's parameters."""

    def __init__(self, lib: dict, rows: dict[str, dict]):
        self.lib = lib
        self.constants = dict(lib["constants"])
        self.sources = sorted(rows)
        self.values = measured_values(rows, lib)
        self.measured, self.marginals = {}, {}
        for name, vals in self.values.items():
            v = np.array(sorted(vals.values()))
            n = v.size
            if n < MIN_MEASURED:
                raise ValueError(f"{name}: {n} measurements, below {MIN_MEASURED}")
            m = (v[-1] - v[0]) / (n - 1)
            c = float(np.median(v))
            self.marginals[name] = Marginal(c, v[0] - m, v[-1] + m)
            self.measured[name] = {"n": int(n), "min": float(v[0]), "max": float(v[-1]), "median": c, "margin": float(m),
                                   "standard_error": None, "unit": UNITS.get(name, "ppm"),
                                   "sources": sorted(vals), **self.marginals[name].describe()}
        self.copula = Copula(self.values, self.sources)
        self.assumed = {}
        for hmdb, spec in ASSUMED.items():
            h = max(3.0, float(spec["uncertainty_mppm"])) * MPPM
            self.assumed[hmdb] = {**spec, "half_width_ppm": h, "marginal": Marginal(0.0, -h, h)}
        self.legacy_ids = sorted(k for k, e in lib["entries"].items()
                                 if e["model"] == "legacy" and not any(s.get("position_param") for s in e["signals"]))
        h = LEGACY_UNCERTAINTY_MPPM * MPPM
        self.legacy_marginal = Marginal(0.0, -h, h)

    # parameters at the centre of every distribution: the priors
    def centre(self) -> tuple[dict, dict]:
        params = dict(self.constants)
        for name in self.measured:
            params[name] = self.marginals[name].c
        params["glucose_beta_translation"] = self.constants["glucose_beta_translation"]
        return params, {k: 0.0 for k in self.legacy_ids}

    def compose(self, measured: dict[str, float], assumed: dict[str, float], legacy: dict[str, float]) -> tuple[dict, dict]:
        """Library parameters of a record from its measured values and translations (ppm; Hz for D)."""
        params = dict(self.constants)
        params.update(measured)
        for hmdb, t in assumed.items():
            for p in self.assumed[hmdb]["params"]:
                params[p] = self.constants[p] + t
        for p, src in FOLLOW.items():
            params[p] = self.constants[p] + (measured[src] - self.marginals[src].c)
        return params, dict(legacy)

    def draw(self, rng: np.random.Generator) -> tuple[dict, dict, dict]:
        q, cop = self.copula.draw(rng)
        measured = {p: float(self.marginals[p].ppf(q[p])) for p in self.copula.params}
        assumed = {h: float(self.assumed[h]["marginal"].ppf(rng.random())) for h in sorted(self.assumed)}
        legacy = {h: float(self.legacy_marginal.ppf(rng.random())) for h in self.legacy_ids}
        params, legacy_t = self.compose(measured, assumed, legacy)
        meta = {"measured": measured, "assumed_translation_ppm": assumed, "copula": cop,
                "legacy_translation_ppm": legacy}
        return params, legacy_t, meta

    def describe(self) -> dict:
        return {
            "shape_scale": SHAPE_SCALE, "copula_jitter_rank_sd": JITTER, "measured": self.measured,
            "assumed": {h: {k: v for k, v in s.items() if k != "marginal"} | s["marginal"].describe()
                        for h, s in self.assumed.items()},
            "legacy": {"metabolites": len(self.legacy_ids), "half_width_ppm": LEGACY_UNCERTAINTY_MPPM * MPPM,
                       **self.legacy_marginal.describe()},
            "follow": FOLLOW, "rule": __doc__,
        }


def realize(entry: dict, params: dict, lib: dict, legacy_translation: dict) -> list[dict]:
    """render.realize plus the rigid translation of legacy entries without a position parameter."""
    from csf_g1 import render
    sigs = render.realize(entry, params, lib)
    t = legacy_translation.get(entry["hmdb_id"])
    if t:
        for s in sigs:
            s["positions"] = s["positions"] + t
    return sigs
