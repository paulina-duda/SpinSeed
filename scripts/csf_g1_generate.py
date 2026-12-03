#!/usr/bin/env python3
"""Generate one role of CSF-G1 (recipe in src/config_csf_g1_r1.yaml, generator src/csf_g1/generate.py).

Records are computed in chunks by worker processes; every chunk is one part HDF5 written
atomically with a key binding it to the resolved config, the code, the library, the
background library, the profile table, the seed and the T1 reference files. Running the
same command again resumes: a chunk whose part has the expected key is kept, any other
is recomputed. When all chunks exist they are gathered into one HDF5 with the manifest,
a sidecar JSON and a provenance TSV. Roles other than the trial are refused while the
config lists production blockers.
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from csf_g1 import evidence, generate, registry  # noqa: E402
from spinforge_h5 import spectrum_group_name  # noqa: E402
from spinforge_paths import DATA_ROOT, expand_data_paths  # noqa: E402
from spinforge_provenance import code_provenance, environment_versions, file_digest  # noqa: E402

T1_ROOT = Path("/home/paulina/Documents/spinsense-ml")
CTX = None
FIT = None


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def load_config(path: Path) -> dict:
    cfg = expand_data_paths(yaml.safe_load(path.read_text()))
    ms = cfg.get("manual_scales", {})
    if ms.get("path") and not Path(ms["path"]).is_absolute():
        ms["path"] = str(ROOT / ms["path"])
    return cfg


def t1_fit_tsp():
    pinned = json.loads((T1_ROOT / "scripts/csf_t2/legacy_hashes.json").read_text())
    for name, digest in pinned.items():
        if hashlib.sha256((T1_ROOT / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"pinned T1 file changed: {name}")
    if str(T1_ROOT) not in sys.path:
        sys.path.append(str(T1_ROOT))
    module = importlib.import_module("scripts.csf_t1.reference_phase")
    return module.fit_tsp, pinned


def init_worker(config: dict) -> None:
    global CTX, FIT
    CTX = generate.Context(config)
    FIT, _ = t1_fit_tsp()


def run_chunk(job: dict) -> dict:
    start = time.perf_counter()
    target = Path(job["part"])
    tmp = target.with_name(target.name + ".partial")
    summaries = []
    with h5py.File(tmp, "w") as h5:
        for index in job["indices"]:
            t0 = time.perf_counter()
            rec = generate.generate(CTX, job["role"], index, job["sources"][index], index, job["seed"], FIT)
            g = h5.create_group(spectrum_group_name(index))
            g.create_dataset("ppm", data=rec["ppm"])
            g.create_dataset("intensity", data=rec["intensity"])
            g.create_dataset("water", data=rec["water"], compression="gzip", shuffle=True)
            g.create_dataset("noise", data=rec["noise"])
            g.attrs["metadata"] = json.dumps(rec["metadata"], default=float)
            m = rec["metadata"]
            summaries.append({"spectrum_id": index, "seconds": round(time.perf_counter() - t0, 3),
                              "b8_eligible": m.get("b8", {}).get("eligible")})
        h5.attrs["chunk_key"] = job["key"]
        h5.attrs["indices"] = json.dumps(job["indices"])
        h5.attrs["complete"] = True
    os.replace(tmp, target)
    return {"part": str(target), "records": summaries, "seconds": round(time.perf_counter() - start, 2)}


def part_ok(path: Path, key: str) -> bool:
    try:
        with h5py.File(path, "r") as h5:
            return bool(h5.attrs.get("complete")) and h5.attrs.get("chunk_key") == key
    except OSError:
        return False


def inputs(cfg: dict, role_cfg: dict) -> dict:
    lib = json.loads(Path(cfg["library"]).read_text())
    with h5py.File(cfg["background_library"], "r") as h5:
        bg_meta = json.loads(h5.attrs["library_metadata"])
    return {
        "library": {**file_digest(cfg["library"]), "content_sha256": lib["content_sha256"], "library_id": lib["library_id"]},
        "background_library": file_digest(cfg["background_library"]),
        "background_sources": {r["canonical_source_id"]: r["role"] for r in bg_meta["registry"]},
        "profiles": file_digest(role_cfg["profiles"]) if role_cfg.get("profiles") else None,
        "profile_anchor_table": file_digest(cfg["profile_anchor_table"]) if cfg.get("profile_anchor_table") else None,
        "realism": file_digest(evidence.REALISM),
        "manual_scales": file_digest(cfg["manual_scales"]["path"]) if cfg.get("manual_scales", {}).get("apply") else None,
        "generator_code": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted((ROOT / "src/csf_g1").glob("*.py"))},
    }


def consolidate(out: Path, role: str, cfg: dict, role_cfg: dict, jobs: list, manifest_base: dict) -> Path:
    name = f"{cfg['recipe_id']}_{role}"
    target = out / f"{name}.h5"
    partial = target.with_name(target.name + ".partial")
    rows = []
    with h5py.File(partial, "w") as dst:
        for job in jobs:
            with h5py.File(job["part"], "r") as src:
                for index in job["indices"]:
                    group = spectrum_group_name(index)
                    src.copy(src[group], dst, name=group)
                    m = json.loads(src[group].attrs["metadata"])
                    rows.append(m)
        rows.sort(key=lambda m: m["spectrum_id"])
        manifest = dict(manifest_base, completed_at=utc(), actual_count=len(rows), complete=True,
                        counts={"b8_eligible": sum(bool(m.get("b8", {}).get("eligible")) for m in rows),
                                "b8_valid": sum(bool(m.get("b8", {}).get("valid")) for m in rows),
                                "rop_fit_failed": sum(m.get("rop_fit", {}).get("status") == "failed" for m in rows)})
        dst.attrs["dataset_metadata"] = json.dumps(manifest, default=float)
        dst.attrs["complete"] = True
    with h5py.File(partial, "r") as check:
        names = [k for k in check if k.startswith("spectrum_")]
        if len(names) != role_cfg["count"] or len(names) != len(rows):
            raise RuntimeError("consolidated file does not hold every record")
    os.replace(partial, target)
    (out / f"{name}.h5.metadata.json").write_text(json.dumps(manifest, indent=1, default=float) + "\n")
    panel = sorted(rows[0]["states"])
    with open(out / f"{name}.provenance.tsv", "w") as handle:
        cols = ["spectrum_id", "group", "record_id", "profile_id", "parent_composition_sha256",
                "final_composition_sha256", "water_source", "background_series", "row_source", "row_tsp_class",
                "phase_tier", "rop_clean", "rop_fit_height", "b8_valid", "b8_eligible", "b8_reasons", "r"] + \
               [f"state_{h}" for h in panel]
        handle.write("\t".join(cols) + "\n")
        for m in rows:
            fit = m.get("rop_fit", {})
            vals = [m["spectrum_id"], spectrum_group_name(m["spectrum_id"]), m["record_id"], m["profile_id"],
                    m["parent_composition_sha256"], m["final_composition_sha256"], m["water_source"],
                    m["background_series"], m["row_source"], m["row_tsp_class"], m["phase"]["tier"], f"{m['rop_clean']:.6f}",
                    f"{fit.get('height', float('nan'))}", m["b8"]["valid"], m["b8"]["eligible"], ";".join(m["b8"]["reasons"]),
                    f"{m['noise']['r']:.6e}"] + [m["states"][h]["state"] for h in panel]
            handle.write("\t".join(str(v) for v in vals) + "\n")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "src/config_csf_g1_r1.yaml")
    parser.add_argument("--role", required=True, choices=["trial", "train", "dev_select", "dev_cal", "test"])
    parser.add_argument("--out", type=Path, default=None, help="default: outputs/csf_g1_r1/<role>")
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--chunk-size", type=int, default=20)
    parser.add_argument("--ids", default=None, help="only these record indices, e.g. 0-9 (no consolidation)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    role_cfg = cfg["roles"][args.role]
    if args.role != "trial" and cfg.get("production_blockers"):
        print("production is blocked:\n  - " + "\n  - ".join(cfg["production_blockers"]))
        return 2
    recipe = cfg["recipe_id"]
    out = args.out or DATA_ROOT / f"outputs/{recipe}/{args.role}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(exist_ok=True)
    final = out / f"{recipe}_{args.role}.h5"
    if final.exists() and args.ids is None:
        raise SystemExit(f"{final} exists; this run would not replace it")
    role_sources = [s["canonical_source_id"] for s in registry.role_sources(role_cfg["sources"])]
    background = generate.plan(role_sources, role_cfg["count"], role_cfg["seed"])
    config_for_workers = dict(cfg, profiles=role_cfg.get("profiles"))
    code = code_provenance(ROOT)
    _, t1_hashes = t1_fit_tsp()
    ins = inputs(cfg, role_cfg)
    key_base = {"config": cfg, "role": args.role, "code_commit": code.get("commit"), "code_dirty": code.get("dirty_sha256"),
                "inputs": ins, "t1": t1_hashes}
    indices = list(range(role_cfg["count"]))
    if args.ids:
        lo, hi = (int(v) for v in args.ids.split("-"))
        indices = list(range(lo, hi + 1))
    jobs = []
    for start in range(0, len(indices), args.chunk_size):
        chunk = indices[start:start + args.chunk_size]
        key = hashlib.sha256(json.dumps({**key_base, "indices": chunk}, sort_keys=True, default=str).encode()).hexdigest()
        tag = "subset_" if args.ids else ""
        jobs.append({"role": args.role, "indices": chunk, "seed": role_cfg["seed"], "key": key,
                     "sources": {i: background[i] for i in chunk},
                     "part": str(out / "parts" / f"{tag}chunk_{chunk[0]:06d}_{chunk[-1]:06d}.h5")})
    pending = [j for j in jobs if not part_ok(Path(j["part"]), j["key"])]
    log = out / "progress.log"

    def note(text: str) -> None:
        line = f"{utc()} {args.role}: {text}"
        print(line, flush=True)
        with open(log, "a") as handle:
            handle.write(line + "\n")

    started = utc()
    t0 = time.time()
    if pending:
        note(f"{len(pending)} of {len(jobs)} chunks to compute ({sum(len(j['indices']) for j in pending)} records), "
             f"{args.workers} workers, commit {code.get('commit', '?')[:10]}{' dirty' if code.get('dirty') else ''}")
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(config_for_workers,)) as pool:
            for future in as_completed([pool.submit(run_chunk, j) for j in pending]):
                res = future.result()
                done += len(res["records"])
                rate = done / max(time.time() - t0, 1e-9)
                note(f"{done}/{sum(len(j['indices']) for j in pending)} records, {rate * 60:.1f}/min, "
                     f"chunk {Path(res['part']).name} {res['seconds']} s")
    if args.ids:
        note("subset done; not consolidating")
        return 0
    manifest = {"recipe_id": recipe, "dataset_id": cfg["dataset_id"], "role": args.role, "requested_count": role_cfg["count"],
                "seed": role_cfg["seed"], "config_file": file_digest(args.config),
                # top-level axis keys as the T1 consumer reads them (components.validate_full_axis)
                "resolved_config": dict(cfg, ppm_min=cfg["axis"]["ppm_min"], ppm_max=cfg["axis"]["ppm_max"],
                                        n_points=cfg["axis"]["n_points"]),
                "axis": cfg["axis"], "inputs": ins, "code": code, "environment": environment_versions(),
                "t1_reference_files": t1_hashes, "b8_policy": generate.B8_POLICY, "background_assignment": "equal shares, seeded",
                "row_rule": "uniform over the sources of the background series (D9)", "workers": args.workers,
                "chunk_size": args.chunk_size, "started_at": started, "wall_seconds_this_run": round(time.time() - t0, 1),
                "production_blockers": cfg.get("production_blockers", []),
                "manual_scales": cfg.get("manual_scales"), "amounts": cfg.get("amounts", {"rule": "profile_anchor_v1"}),
                "provisional": bool(cfg.get("production_blockers"))}
    target = consolidate(out, args.role, cfg, role_cfg, jobs, manifest)
    note(f"consolidated {role_cfg['count']} records into {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
