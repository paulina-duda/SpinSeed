"""Role map of CSF-G2 (plan section 3.1): background sources 7/3/3/2, parents 8000/1800/3600/2000.

The 15 sources and their files are those of the CSF-G1 registry; only their roles differ.
CSF_285_7 and CSF_B_24 were train sources of G1; they serve G2 trained from scratch only.
"""
from __future__ import annotations

import hashlib

import numpy as np

from csf_g1 import registry
from csf_g2 import RECIPE_TAG

ROLE_SOURCES = {
    "train": ("CSF_286_8", "CSF_B_12", "CSF_B_6", "CSF_284_4", "CSF_288_10", "CSF_B_5", "CSF_B_23"),
    "dev_select": ("CSF_289_11", "CSF_B_10", "CSF_285_7"),
    "dev_cal": ("CSF_290_12", "CSF_B_13", "CSF_B_24"),
    "test": ("CSF_291_13", "CSF_B_11"),
}
ROLES = tuple(ROLE_SOURCES)
CAL_SPLIT_SEED = 42
CAL_FIT_PER_SOURCE = 600


def validate() -> None:
    ids = [s for v in ROLE_SOURCES.values() for s in v]
    if sorted(ids) != sorted(registry.by_id()) or len(set(ids)) != 15:
        raise ValueError("the G2 role map must use each of the 15 registry sources exactly once")
    if [len(v) for v in ROLE_SOURCES.values()] != [7, 3, 3, 2]:
        raise ValueError("role map is not 7/3/3/2")


def role_of(source: str) -> str:
    return [r for r, v in ROLE_SOURCES.items() if source in v][0]


def plan(sources, count: int, seed: int) -> list[str]:
    """Background source of every parent: equal shares (difference at most one), seeded order."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x504C414E, RECIPE_TAG]))
    sources = list(sources)
    base, extra = divmod(count, len(sources))
    lucky = set(rng.permutation(len(sources))[:extra].tolist())
    assignment = [s for k, s in enumerate(sources) for _ in range(base + (1 if k in lucky else 0))]
    return [assignment[i] for i in rng.permutation(count)]


def cal_split(parents: dict[str, str], per_source: int = CAL_FIT_PER_SOURCE, seed: int = CAL_SPLIT_SEED) -> dict[str, str]:
    """cal_fit / cal_audit of dev_cal parents: within each source, the `per_source` lowest
    sha256(f"{seed}:{record_id}") are cal_fit, the rest cal_audit (`parents`: record_id -> source)."""
    by_source: dict[str, list] = {}
    for rid, src in parents.items():
        by_source.setdefault(src, []).append((hashlib.sha256(f"{seed}:{rid}".encode()).hexdigest(), rid))
    out = {}
    for src, items in by_source.items():
        for k, (_, rid) in enumerate(sorted(items)):
            out[rid] = "cal_fit" if k < per_source else "cal_audit"
    return out
