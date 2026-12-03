"""Line positions and intensities of 1H spin systems.

Two routes, as decided for D3:
- simple multiplets analytically (first-order doublet/quartet, the AB quartet);
- strongly coupled systems by diagonalising the isotropic Hamiltonian in the
  product basis, H = sum_i nu_i Iz_i + sum_{i<j} J_ij I_i.I_j (Hz), block by block
  in total Mz. Intensities are |<b|F-|a>|^2 at high temperature.

Each transition is also split into per-spin partial intensities
p_k = Re(conj(<b|F-|a>) <b|I_k-|a>), which sum to its intensity; a transition belongs
to the group of spins holding the largest share. That map is frozen in the library,
together with the shares, so mixed lines stay visible.

Units: shifts in ppm, couplings and frequencies in Hz, spectrometer frequency in MHz.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np


def first_order_multiplet(n_partners: int, j_hz: float, f_mhz: float) -> tuple[np.ndarray, np.ndarray]:
    """Lines (ppm offsets from the centre) and binomial weights summing to 1."""
    k = np.arange(n_partners + 1)
    offsets_hz = (k - n_partners / 2.0) * j_hz
    from math import comb
    weights = np.array([comb(n_partners, int(i)) for i in k], dtype=float) / 2.0 ** n_partners
    return offsets_hz / f_mhz, weights


def ab_quartet(nu0_ppm: float, d_hz: float, j_hz: float, f_mhz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """AB quartet from its centre, the distance D between the two doublet centres (Hz) and J.

    Returns positions (ppm), weights summing to 2 (one per proton), and the half each
    line belongs to (+1 upper, -1 lower). D = sqrt((F dd)^2 + J^2) must exceed |J|.
    """
    j = abs(j_hz)
    if not d_hz > j:
        raise ValueError(f"AB distance D={d_hz} Hz must exceed |J|={j} Hz")
    outer, inner = (d_hz + j) / 2.0, (d_hz - j) / 2.0
    offsets = np.array([outer, inner, -inner, -outer]) / f_mhz
    w_out, w_in = 1.0 - j / d_hz, 1.0 + j / d_hz
    weights = np.array([w_out, w_in, w_in, w_out]) / 2.0
    return nu0_ppm + offsets, weights, np.array([1, 1, -1, -1])


def _spin_ops(n: int):
    """Iz, I+ and I- for every spin of an n-spin-1/2 system, as dense matrices."""
    size = 2 ** n
    states = np.arange(size)
    # bit k = 0 means spin k is alpha (m = +1/2)
    mz = np.array([[0.5 - ((s >> k) & 1) for k in range(n)] for s in states])
    lower = []
    for k in range(n):
        op = np.zeros((size, size))
        for s in states:
            if not (s >> k) & 1:          # alpha -> beta
                op[s | (1 << k), s] = 1.0
        lower.append(op)
    return mz, lower


def hamiltonian_lines(shifts_ppm, couplings_hz: dict, f_mhz: float, groups: list[list[int]],
                      merge_hz: float = 1e-6, min_relative: float = 0.0) -> dict:
    """Transitions of one spin system.

    `couplings_hz` maps (i, j) spin-index pairs to J; `groups` lists the spin indices of
    each chemical group. Returns frequencies (ppm), intensities normalised to one per
    proton (they sum to the number of spins), the group each line belongs to and its
    group shares.
    """
    shifts = np.asarray(shifts_ppm, dtype=float)
    n = shifts.size
    nu = shifts * f_mhz                                        # Hz, absolute on the ppm scale
    mz, lower = _spin_ops(n)
    size = 2 ** n
    m_total = mz.sum(axis=1)
    diag = mz @ nu
    h = np.diag(diag).astype(float)
    for (i, j), value in couplings_hz.items():
        value = float(value)
        if value == 0.0:
            continue
        zz = mz[:, i] * mz[:, j]
        h[np.arange(size), np.arange(size)] += value * zz
        # flip-flop: 1/2 J (I+_i I-_j + I-_i I+_j)
        for s in range(size):
            bi, bj = (s >> i) & 1, (s >> j) & 1
            if bi != bj:
                t = s ^ (1 << i) ^ (1 << j)
                h[t, s] += 0.5 * value
    energies = np.zeros(size)
    vectors = np.zeros((size, size))
    for m in np.unique(m_total):
        idx = np.flatnonzero(m_total == m)
        w, v = np.linalg.eigh(h[np.ix_(idx, idx)])
        energies[idx] = w
        vectors[np.ix_(idx, idx)] = v
    # eigenstates are the columns of `vectors`, labelled by the basis indices of their block
    lower_eig = [vectors.T @ op @ vectors for op in lower]
    total_lower = sum(lower_eig)
    freq, inten, share = [], [], []
    group_of = np.full(n, -1)
    for g, members in enumerate(groups):
        group_of[list(members)] = g
    if (group_of < 0).any():
        raise ValueError("every spin must belong to a group")
    for a in range(size):
        for b in range(size):
            if m_total[b] != m_total[a] - 1:
                continue
            amp = total_lower[b, a]
            if abs(amp) < 1e-12:
                continue
            partial = np.array([float(np.real(np.conj(amp) * lower_eig[k][b, a])) for k in range(n)])
            groups_share = np.array([partial[group_of == g].sum() for g in range(len(groups))])
            freq.append(energies[a] - energies[b])
            inten.append(float(abs(amp) ** 2))
            share.append(groups_share / max(float(abs(amp) ** 2), 1e-300))
    freq, inten, share = np.array(freq), np.array(inten), np.array(share)
    order = np.argsort(freq)
    freq, inten, share = freq[order], inten[order], share[order]
    # merge degenerate transitions; shares are intensity-weighted
    merged_f, merged_i, merged_s = [], [], []
    for f, i, s in zip(freq, inten, share):
        if merged_f and abs(f - merged_f[-1]) <= merge_hz:
            total = merged_i[-1] + i
            merged_s[-1] = (merged_s[-1] * merged_i[-1] + s * i) / total
            merged_i[-1] = total
            merged_f[-1] = (merged_f[-1] * (total - i) + f * i) / total
        else:
            merged_f.append(f); merged_i.append(i); merged_s.append(s.copy())
    freq, inten, share = np.array(merged_f), np.array(merged_i), np.array(merged_s)
    inten = inten / 2.0 ** (n - 1)                          # one per proton
    keep = inten >= min_relative * inten.max()
    dropped = float(inten[~keep].sum())
    freq, inten, share = freq[keep], inten[keep], share[keep]
    assigned = np.argmax(share, axis=1)
    return {"ppm": freq / f_mhz, "intensity": inten, "group": assigned, "share": share,
            "dropped_intensity": dropped, "n_spins": n,
            "group_area": [float(inten[assigned == g].sum()) for g in range(len(groups))],
            "group_spins": [len(m) for m in groups]}


def coupling_dict(pairs) -> dict:
    return {(int(i), int(j)): float(v) for i, j, v in pairs}


def check_ab_against_hamiltonian(nu0_ppm: float, d_hz: float, j_hz: float, f_mhz: float) -> dict:
    """Largest position (Hz) and weight differences between the analytic AB and the Hamiltonian."""
    dd_ppm = np.sqrt(d_hz ** 2 - j_hz ** 2) / f_mhz
    pos, w, _ = ab_quartet(nu0_ppm, d_hz, j_hz, f_mhz)
    lines = hamiltonian_lines([nu0_ppm + dd_ppm / 2, nu0_ppm - dd_ppm / 2], {(0, 1): j_hz}, f_mhz, [[0], [1]])
    order = np.argsort(pos)
    return {"max_position_diff_hz": float(np.max(np.abs(np.sort(lines["ppm"]) - pos[order]) * f_mhz)),
            "max_weight_diff": float(np.max(np.abs(lines["intensity"][np.argsort(lines["ppm"])] - w[order]))),
            "lines": int(lines["ppm"].size)}
