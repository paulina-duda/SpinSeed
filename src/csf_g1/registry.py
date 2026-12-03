"""Source registry of CSF-G1: the 15 allowed experiments, their roles, series, paths and hashes.

Reads are restricted before any file is opened. Every path comes from this table; no
directory is globbed, and the pilot and excluded experiments have no path here at all.
The folder of each Bruker source was confirmed by the first line of its `title` file,
read only for these 15 folders (access log of the run, 2026-10-20).

Donor and sample identifiers are not known for any source. Disjoint names do not prove
biological disjointness; the registry records `unknown` instead of claiming it.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from spinforge_paths import DATA_ROOT

EXPERIMENT_ROOT = DATA_ROOT / "experimental/Grouped/1H_D2O_presat"

SERIES = ("2xx", "B100ul", "TXT")
BUILDER_SERIES = {"2xx": "CSF_2xx control", "B100ul": "CSF_B 100 ul D2O", "TXT": "CSF_B text export"}
ROLES = ("train", "dev_select", "dev_cal", "test")

# canonical id, title, series, role, mode, path relative to EXPERIMENT_ROOT
_TABLE = [
    ("CSF_286_8", "CSF_286_8_control_D2O_TSP_256_presat", "2xx", "train", "pdata", "CSF_286_5/pdata/1"),
    ("CSF_B_12", "CSF_B_12_norma_100ulD2O_TSP_256_presat", "B100ul", "train", "pdata", "CSF_B_12_5/pdata/1"),
    ("CSF_B_6", "CSF_B_6_norma_presat", "TXT", "train", "txt", "CSF_B_6_norma_presat.txt"),
    ("CSF_284_4", "CSF_284_4_control_D2O_TSP_256_presat", "2xx", "train", "pdata", "CSF_284_4/pdata/1"),
    ("CSF_285_7", "CSF_285_7_control_D2O_TSP_256_presat", "2xx", "train", "pdata", "CSF_285_5/pdata/1"),
    ("CSF_288_10", "CSF_288_10_control_D2O_TSP_256_presat", "2xx", "train", "pdata", "CSF_288_5/pdata/1"),
    ("CSF_B_5", "CSF_B_5_norma_presat", "TXT", "train", "txt", "CSF_B_5_norma_presat.txt"),
    ("CSF_B_23", "CSF_B_23_control_presat", "TXT", "train", "txt", "CSF_B_23_control_presat.txt"),
    ("CSF_B_24", "CSF_B_24_control_presat", "TXT", "train", "txt", "CSF_B_24_control_presat.txt"),
    ("CSF_289_11", "CSF_289_11_control_D2O_TSP_256_presat", "2xx", "dev_select", "pdata", "CSF_289_5/pdata/1"),
    ("CSF_B_10", "CSF_B_10_norma_presat", "TXT", "dev_select", "txt", "CSF_B_10_norma_presat.txt"),
    ("CSF_290_12", "CSF_290_12_control_D2O_TSP_256_presat", "2xx", "dev_cal", "pdata", "CSF_290_5/pdata/1"),
    ("CSF_B_13", "CSF_B_13_norma_100ulD2O_TSP_256_presat", "B100ul", "dev_cal", "pdata", "CSF_B_13_5/pdata/1"),
    ("CSF_291_13", "CSF_291_13_control_D2O_TSP_256_presat", "2xx", "test", "pdata", "CSF_291_5/pdata/1"),
    ("CSF_B_11", "CSF_B_11_norma_presat", "TXT", "test", "txt", "CSF_B_11_norma_presat.txt"),
]

# Earlier use of each source, from the documents and summaries read for the plan; not exhaustive.
_ALL_USES = [
    "anchor heights of 23 presat spectra behind the all23 profile table (experimental/anchors_csf_presat_all23_height.csv)",
    "csf_c2 water-background analysis (derived/csf_c2_water_background)",
    "ASLS candidates of the water-shape library v1 (derived/presat/water_shapes_asls_v1_candidates)",
    "TSP line-shape pairs v1 used by csf_c3 (derived/line_shape/tsp_voigt_pairs_v1.json)",
    "realism measurements 2026-10-19 (spinsense-ml results/csf_g1/realism_20261019/realism.json)",
]
_EXTRA_USES = {
    "CSF_286_8": ["background shape of csf_c3 (water_shapes_asls_v1.h5, water_0000)"],
    "CSF_B_12": ["background shape of csf_c3 (water_shapes_asls_v1.h5, water_0001)"],
    "CSF_B_6": ["background shape of csf_c3 (water_shapes_asls_v1.h5, water_0002)"],
}

EXCLUDED = {
    "CSF_279_1": "pilot experiment, may be tested in spinsense-ml",
    "CSF_281_3": "pilot experiment, may be tested in spinsense-ml",
    "CSF_283_5_5A": "pilot experiment, may be tested in spinsense-ml",
    "CSF_B_14": "water source in the fit trial, development data",
    "CSF_284_6_5B": "water source in the fit trial, development data",
    "CSF_287_9": "dispersive water residue; background 42% of the tallest peak",
    "CSF_280_2": "negative baseline",
    "CSF_B_15": "background 14% of the tallest peak, high water foot",
}


def sources() -> list[dict]:
    out = []
    for cid, title, series, role, mode, rel in _TABLE:
        path = EXPERIMENT_ROOT / rel
        folder = rel.split("/")[0]
        aliases = sorted({cid, title, folder, Path(rel).stem if mode == "txt" else folder})
        out.append({
            "canonical_source_id": cid, "title": title, "series": series,
            "builder_series": BUILDER_SERIES[series], "role": role, "mode": mode,
            "path": str(path), "aliases": aliases, "sample_id": "unknown", "donor_id": "unknown",
            "usage_history": list(_ALL_USES) + _EXTRA_USES.get(cid, []),
        })
    return out


def by_id() -> dict[str, dict]:
    return {s["canonical_source_id"]: s for s in sources()}


def role_sources(role: str) -> list[dict]:
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    return [s for s in sources() if s["role"] == role]


def source_files(source: dict) -> list[Path]:
    """The files a reading of the source depends on (intensities and their axis)."""
    path = Path(source["path"])
    if source["mode"] == "pdata":
        return [path / "1r", path / "procs", path / "title", path.parents[1] / "acqus"]
    return [path]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_restricted(paths: list[Path]) -> None:
    """Refuse any path that is not one of the registry's own source files."""
    allowed = {str(p) for s in sources() for p in source_files(s)}
    for path in paths:
        if str(path) not in allowed:
            raise PermissionError(f"{path} is not a registered CSF-G1 source file")


def validate() -> None:
    table = sources()
    ids = [s["canonical_source_id"] for s in table]
    if len(ids) != 15 or len(set(ids)) != 15:
        raise ValueError("registry must hold 15 distinct sources")
    counts = {r: sum(s["role"] == r for s in table) for r in ROLES}
    if counts != {"train": 9, "dev_select": 2, "dev_cal": 2, "test": 2}:
        raise ValueError(f"role map is not 9/2/2/2: {counts}")
    excluded = set(EXCLUDED)
    for s in table:
        if set(s["aliases"]) & excluded:
            raise ValueError(f"{s['canonical_source_id']} shares an alias with an excluded experiment")
