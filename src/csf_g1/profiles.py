"""New positive profiles of CSF-G1 from the all23 mechanism.

Audit (2026-10-21, docs/csf_g1_wykonanie.md): all23 comes from NMR-CSF
src/pipelines/generate_csf_controls_copula.py run on the 23-row anchor table
experimental/anchors_csf_presat_all23_height.csv (heights above a local baseline, TSP =
1e6, SpinSense report of 2026-03-16). With the generator's defaults the marginals of
34 of 35 columns are reproduced; taurine is not (the stored table has the 3.252 ppm
window, all23 a distribution matching the 3.418 ppm window), and the seed of all23 is
unknown, so all23 itself is not reproducible.

This module runs the same mechanism with new seeds: `prepare` repeats the generator's
`main` up to the batch loop and `draw` its loop, calling the generator's own functions
(the file is hash checked). Equivalence is tested against an unmodified run of the
original script. The only change, for the ten panel metabolites, is a presence
probability of one: their absence and trace states come from the G1 state model
(80/10/10), so the copula's Beta-smoothed zeros must not add a second absence mechanism.
The batch draws are unchanged in number, so every other column keeps the original law.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GENERATOR = Path("/home/paulina/Documents/Frameworks/NMR-CSF/src/pipelines/generate_csf_controls_copula.py")
DEFAULTS = {"alpha": 1.0, "beta": 1.0, "jitter_sigma_default": 0.10, "clip_low_factor": 0.7, "clip_high_factor": 1.3,
            "min_nonzero_for_corr": 8, "shrink_lambda": 0.3, "pca_k": 3, "outlier_quantile": 0.99,
            "oversample_factor": 1.8}


def load_generator():
    spec = importlib.util.spec_from_file_location("nmr_csf_copula", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, hashlib.sha256(GENERATOR.read_bytes()).hexdigest()


def prepare(input_path: Path, csf_list: Path, spinbase: Path, forced_presence_hmdb: set[str] | None = None,
            params: dict | None = None) -> dict:
    gen, digest = load_generator()
    p = dict(DEFAULTS, **(params or {}))
    df = pd.read_csv(input_path, sep=gen._parse_delim(input_path))
    drop_cols = {"Filename", "Label", "klasa", "class", "sample_id"}
    cols = [c for c in df.columns if c not in drop_cols and "TSP" not in str(c)]
    expected = gen._load_expected_anchor_ppm(csf_list, spinbase)
    cols, skipped = gen._filter_and_validate_anchor_columns(cols, expected)
    X = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    n, m = X.shape
    k_nonzero = (X > 0).sum(axis=0)
    p_smooth = (k_nonzero + p["alpha"]) / (n + p["alpha"] + p["beta"])
    y_lists, sigma = [], np.zeros(m)
    min_pos, max_pos = np.zeros(m), np.zeros(m)
    for j in range(m):
        s = X[:, j]; s_pos = s[s > 0]
        if s_pos.size == 0:
            y_lists.append(np.array([])); continue
        y = np.log(s_pos); y_lists.append(y)
        rstd = gen._robust_std(y) if y.size >= 3 else p["jitter_sigma_default"]
        sigma[j] = float(np.clip(rstd, 0.05, 0.20))
        min_pos[j], max_pos[j] = float(s_pos.min()), float(s_pos.max())
    core_idx = [j for j in range(m) if k_nonzero[j] >= p["min_nonzero_for_corr"]]
    K = len(core_idx)
    R = np.eye(K)
    for ai, a in enumerate(core_idx):
        for bi in range(ai + 1, K):
            b = core_idx[bi]
            mask = (X[:, a] > 0) & (X[:, b] > 0)
            corr = gen._rank_spearman(np.log(X[mask, a]), np.log(X[mask, b])) if mask.sum() >= 6 else 0.0
            R[ai, bi] = R[bi, ai] = corr
    R = gen._nearest_pd((1.0 - p["shrink_lambda"]) * R + p["shrink_lambda"] * np.eye(K))
    eps = 1e-9
    S_real, mean_real, std_real, Vt_k = gen._pca_transform(np.log(X + eps), p["pca_k"])
    cov = np.cov(S_real, rowvar=False)
    cov = gen._nearest_pd((1.0 - p["shrink_lambda"]) * cov + p["shrink_lambda"] * np.eye(cov.shape[0]))
    inv_cov = np.linalg.inv(cov)
    mu = S_real.mean(axis=0)
    d2_real = np.einsum("ij,jk,ik->i", S_real - mu, inv_cov, S_real - mu)
    headers = gen._convert_headers(cols, gen._load_name_map(csf_list))
    hmdb = [h.split("|")[0] for h in headers]
    forced = []
    if forced_presence_hmdb:
        for j, h in enumerate(hmdb):
            if h in forced_presence_hmdb:
                p_smooth[j] = 1.0; forced.append(h)
    return {"gen": gen, "generator_sha256": digest, "params": p, "X": X, "core_idx": core_idx, "p_smooth": p_smooth,
            "y_lists": y_lists, "sigma": sigma, "min_pos": min_pos, "max_pos": max_pos, "R": R,
            "pca": (mean_real, std_real, Vt_k, mu, inv_cov, float(np.quantile(d2_real, p["outlier_quantile"]))),
            "headers": headers, "hmdb": hmdb, "skipped": skipped, "forced_presence": forced}


def draw(prep: dict, num: int, seed: int) -> np.ndarray:
    gen, p = prep["gen"], prep["params"]
    rng = np.random.default_rng(seed)
    mean_real, std_real, Vt_k, mu, inv_cov, thresh = prep["pca"]
    out, it = [], 0
    while sum(a.shape[0] for a in out) < num and it < 20:
        it += 1
        batch_n = int(math.ceil((num - sum(a.shape[0] for a in out)) * p["oversample_factor"]))
        X_syn = gen.generate_batch(rng, batch_n, prep["X"], prep["core_idx"], prep["p_smooth"], prep["y_lists"],
                                   prep["sigma"], prep["min_pos"], prep["max_pos"], p["clip_low_factor"],
                                   p["clip_high_factor"], prep["R"])
        S_syn = ((np.log(X_syn + 1e-9) - mean_real) / std_real) @ Vt_k.T
        d2 = np.einsum("ij,jk,ik->i", S_syn - mu, inv_cov, S_syn - mu)
        X_syn = X_syn[d2 <= thresh]
        if X_syn.size:
            out.append(X_syn)
    if sum(a.shape[0] for a in out) < num:
        raise RuntimeError("copula draw did not reach the requested count")
    return np.vstack(out)[:num]


def to_frame(prep: dict, values: np.ndarray, ids: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(values, columns=prep["headers"])
    frame.insert(0, "sample_id", ids)
    return frame


def composition_hash(hmdb_values: dict[str, float]) -> str:
    """Canonical hash of a composition: HMDB ids sorted, values as 12 significant digits."""
    items = sorted((str(k).strip().upper(), float(v)) for k, v in hmdb_values.items())
    text = json.dumps([[k, f"{v:.12g}"] for k, v in items], separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()
