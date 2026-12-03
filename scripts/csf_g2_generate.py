#!/usr/bin/env python3
"""Generate one role of CSF-G2 (recipe src/config_csf_g2_r1.yaml, generator src/csf_g2/generate.py).

The plan of the role is fixed first and label free: background source of every parent (equal
shares), parent states, the base derivative of every parent, the intervention parents (dev_select
and test) and the cal_fit/cal_audit split (dev_cal). Parents are then computed in chunks by worker
processes; a chunk holds each parent's records (parent, derivative, interventions) and is one part
HDF5 written atomically with a key binding it to the config, code, inputs, T1 files and its plan.
Running the same command again resumes. When all chunks exist they are gathered into one HDF5 with
the manifest, a sidecar JSON and a provenance TSV. Every run touching the test role is logged.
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
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from csf_g1 import evidence, registry  # noqa: E402
from csf_g2 import CONTRACT_ID, banks, generate, roles  # noqa: E402
from spinforge_h5 import spectrum_group_name  # noqa: E402
from spinforge_paths import DATA_ROOT, expand_data_paths  # noqa: E402
from spinforge_provenance import code_provenance, environment_versions, file_digest  # noqa: E402

T1_ROOT = Path("/home/paulina/Documents/spinsense-ml")
ACCESS_LOG = DATA_ROOT / "derived/csf_g2/access/access_log.tsv"
CTX = None
FIT = None


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def load_config(path: Path) -> dict:
    return expand_data_paths(yaml.safe_load(path.read_text()))


def log_access(path, what: str, why: str) -> None:
    ACCESS_LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not ACCESS_LOG.exists()
    with open(ACCESS_LOG, "a") as handle:
        if new:
            handle.write("utc\tagent\tscript\tpath\twhat\twhy\n")
        handle.write(f"{utc()}\tClaude\t{Path(sys.argv[0]).name}\t{path}\t{what}\t{why}\n")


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
        for task in job["tasks"]:
            t0 = time.perf_counter()
            P = generate.parent_state(CTX, job["role"], task["index"], task["source"], job["seed"])
            plan = [(task["index"], None)] + [(sid, spec) for sid, spec in task["records"]]
            for sid, spec in plan:
                rec = generate.build_record(CTX, P, spec, sid, task["cal_split"], FIT)
                g = h5.create_group(spectrum_group_name(sid))
                g.create_dataset("ppm", data=rec["ppm"])
                g.create_dataset("intensity", data=rec["intensity"])
                g.create_dataset("water", data=rec["water"], compression="gzip", shuffle=True)
                g.create_dataset("noise", data=rec["noise"])
                g.attrs["metadata"] = json.dumps(rec["metadata"], default=float)
            summaries.append({"parent": task["index"], "records": len(plan), "seconds": round(time.perf_counter() - t0, 3)})
        h5.attrs["chunk_key"] = job["key"]
        h5.attrs["complete"] = True
    os.replace(tmp, target)
    return {"part": str(target), "parents": summaries, "seconds": round(time.perf_counter() - start, 2)}


def part_ok(path: Path, key: str) -> bool:
    try:
        with h5py.File(path, "r") as h5:
            return bool(h5.attrs.get("complete")) and h5.attrs.get("chunk_key") == key
    except OSError:
        return False


def build_plan(cfg: dict, role: str, role_cfg: dict, ctx_lib: dict) -> dict:
    sources = list(roles.ROLE_SOURCES[role_cfg["sources"]])
    n, seed = int(role_cfg["count"]), int(role_cfg["seed"])
    background = roles.plan(sources, n, seed)
    states = banks.parent_states(cfg, seed, n)
    derivatives = banks.assign_derivatives(background, states, seed)
    ds = cfg["dataset_id"]
    records = {i: [(n + i, derivatives[i])] for i in range(n)}
    interventions = []
    per_signal = role_cfg.get("intervention_parents_per_signal")
    if per_signal:
        next_id = 2 * n
        for parent, key in banks.select_interventions(background, states, seed, int(per_signal), sources):
            for k, typ in enumerate(banks.intervention_types(key, ctx_lib)):
                spec = {"bank": "intervention", "type": typ, "focal": key,
                        "slot": 1 + generate.INTERVENTION_TYPES.index(typ)}
                records[parent].append((next_id, spec))
                interventions.append({"spectrum_id": next_id, "parent": parent, "type": typ, "focal": key})
                next_id += 1
    cal = {}
    if role_cfg.get("cal_fit_per_source"):
        split = roles.cal_split({f"{ds}:{role}:{i:06d}": background[i] for i in range(n)}, int(role_cfg["cal_fit_per_source"]))
        cal = {i: split[f"{ds}:{role}:{i:06d}"] for i in range(n)}
    return {"sources": sources, "background": background, "states": states, "derivatives": derivatives,
            "records": records, "interventions": interventions, "cal": cal, "n": n, "seed": seed}


def slim(m: dict) -> dict:
    """The fields of a record the manifest and the provenance table need (keeps memory small)."""
    keep = ("spectrum_id", "record_id", "record_kind", "parent_spectrum_id", "derivation", "cal_split",
            "parent_composition_sha256", "final_composition_sha256", "water_source", "background_series", "row_source",
            "row_tsp_class", "rop_clean", "b8")
    out = {k: m.get(k) for k in keep}
    out["phase"] = {"tier": m["phase"]["tier"]}
    out["rop_fit"] = {k: m.get("rop_fit", {}).get(k) for k in ("height", "status")}
    out["noise"] = {"r": m["noise"]["r"]}
    out["n_decoys"] = len(m["decoys_used"])
    out["panel_states"] = {u["hmdb_id"]: u["g1_state"] for u in m["metabolites_used"] if u["panel"]}
    return out


def consolidate(out: Path, role: str, cfg: dict, plan: dict, jobs: list, manifest_base: dict) -> Path:
    name = f"{cfg['recipe_id']}_{role}"
    target = out / f"{name}.h5"
    partial = target.with_name(target.name + ".partial")
    rows = []
    with h5py.File(partial, "w") as dst:
        for job in jobs:                     # one part open at a time; group order in HDF5 is by name
            with h5py.File(job["part"], "r") as src:
                for g in src:
                    src.copy(src[g], dst, name=g)
                    rows.append(slim(json.loads(src[g].attrs["metadata"])))
        rows.sort(key=lambda m: m["spectrum_id"])
        kinds = Counter(m["record_kind"] for m in rows)
        types = Counter((m["derivation"] or {}).get("type", "parent") for m in rows)
        manifest = dict(manifest_base, completed_at=utc(), actual_count=len(rows), complete=True,
                        counts={"records": len(rows), "by_kind": dict(kinds), "by_type": dict(types),
                                "b8_eligible": sum(bool(m.get("b8", {}).get("eligible")) for m in rows),
                                "b8_valid": sum(bool(m.get("b8", {}).get("valid")) for m in rows),
                                "rop_fit_failed": sum(m["rop_fit"].get("status") == "failed" for m in rows),
                                "cal_split": dict(Counter(m["cal_split"] for m in rows if m["cal_split"]))})
        dst.attrs["dataset_metadata"] = json.dumps(manifest, default=float)
        dst.attrs["complete"] = True
    expected = plan["n"] + sum(len(v) for v in plan["records"].values())
    with h5py.File(partial, "r") as check:
        names = [k for k in check if k.startswith("spectrum_")]
        if len(names) != expected or len(rows) != expected:
            raise RuntimeError(f"consolidated file holds {len(names)} records, plan {expected}")
    os.replace(partial, target)
    (out / f"{name}.h5.metadata.json").write_text(json.dumps(manifest, indent=1, default=float) + "\n")
    panel = sorted(rows[0]["panel_states"])
    with open(out / f"{name}.provenance.tsv", "w") as handle:
        cols = ["spectrum_id", "group", "record_id", "record_kind", "parent_spectrum_id", "derivation_bank",
                "derivation_type", "focal_target_key", "stress_test", "cal_split", "parent_composition_sha256",
                "final_composition_sha256", "water_source", "background_series", "row_source", "row_tsp_class",
                "phase_tier", "rop_clean", "rop_fit_height", "b8_valid", "b8_eligible", "b8_reasons", "r",
                "n_decoys"] + [f"state_{h}" for h in panel]
        handle.write("\t".join(cols) + "\n")
        for m in rows:
            fit, d = m["rop_fit"], m["derivation"] or {}
            vals = [m["spectrum_id"], spectrum_group_name(m["spectrum_id"]), m["record_id"], m["record_kind"],
                    m["parent_spectrum_id"], d.get("bank", ""), d.get("type", ""), d.get("focal_target_key", ""),
                    d.get("stress_test", ""), m["cal_split"] or "", m["parent_composition_sha256"],
                    m["final_composition_sha256"], m["water_source"], m["background_series"], m["row_source"],
                    m["row_tsp_class"], m["phase"]["tier"], f"{m['rop_clean']:.6f}", f"{fit.get('height', float('nan'))}",
                    m["b8"]["valid"], m["b8"]["eligible"], ";".join(m["b8"]["reasons"]), f"{m['noise']['r']:.6e}",
                    m["n_decoys"]] + [m["panel_states"][h] for h in panel]
            handle.write("\t".join(str(v) for v in vals) + "\n")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "src/config_csf_g2_r1.yaml")
    parser.add_argument("--role", required=True)
    parser.add_argument("--out", type=Path, default=None, help="default: outputs/<dataset_id>/<role>")
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--chunk-size", type=int, default=10, help="parents per chunk")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.role not in cfg["roles"]:
        raise SystemExit(f"unknown role {args.role}")
    role_cfg = cfg["roles"][args.role]
    if not args.role.startswith("trial") and cfg.get("production_blockers"):
        print("production is blocked:\n  - " + "\n  - ".join(cfg["production_blockers"]))
        return 2
    roles.validate()
    registry.validate()
    out = args.out or DATA_ROOT / f"outputs/{cfg['dataset_id']}/{args.role}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(exist_ok=True)
    final = out / f"{cfg['recipe_id']}_{args.role}.h5"
    if final.exists():
        raise SystemExit(f"{final} exists; this run would not replace it")
    if role_cfg.get("closed"):
        log_access(out, "generation of the closed test role", "production run decided by the owner")
    lib = json.loads(Path(cfg["library"]).read_text())
    h = json.loads(Path(cfg["h_library"]).read_text())
    code = code_provenance(ROOT)
    cfg["_versions"] = {"contract_id": CONTRACT_ID, "recipe_id": cfg["recipe_id"], "h_id": h["h_id"],
                        "h_content_sha256": h["content_sha256"], "config_sha256": file_digest(args.config)["sha256"],
                        "library_content_sha256": lib["content_sha256"], "code_commit": code.get("commit"),
                        "code_dirty": bool(code.get("dirty"))}
    plan = build_plan(cfg, args.role, role_cfg, lib)
    _, t1_hashes = t1_fit_tsp()
    inputs = {
        "library": {**file_digest(cfg["library"]), "content_sha256": lib["content_sha256"], "library_id": lib["library_id"]},
        "background_library": file_digest(cfg["background_library"]),
        "h_library": {**file_digest(cfg["h_library"]), "h_id": h["h_id"], "content_sha256": h["content_sha256"]},
        "realism": file_digest(evidence.REALISM),
        "generator_code": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for d in ("src/csf_g1", "src/csf_g2") for p in sorted((ROOT / d).glob("*.py"))},
    }
    key_base = {"config": cfg, "role": args.role, "code_commit": code.get("commit"), "code_dirty": code.get("dirty_sha256"),
                "inputs": inputs, "t1": t1_hashes}
    parents = list(range(plan["n"]))
    jobs = []
    for start in range(0, len(parents), args.chunk_size):
        chunk = parents[start:start + args.chunk_size]
        tasks = [{"index": i, "source": plan["background"][i], "records": plan["records"][i],
                  "cal_split": plan["cal"].get(i)} for i in chunk]
        key = hashlib.sha256(json.dumps({**key_base, "tasks": tasks}, sort_keys=True, default=str).encode()).hexdigest()
        jobs.append({"role": args.role, "seed": plan["seed"], "key": key, "tasks": tasks,
                     "part": str(out / "parts" / f"chunk_{chunk[0]:06d}_{chunk[-1]:06d}.h5")})
    pending = [j for j in jobs if not part_ok(Path(j["part"]), j["key"])]
    log = out / "progress.log"

    def note(text: str) -> None:
        line = f"{utc()} {args.role}: {text}"
        print(line, flush=True)
        with open(log, "a") as handle:
            handle.write(line + "\n")

    started, t0 = utc(), time.time()
    total_records = plan["n"] + sum(len(v) for v in plan["records"].values())
    if pending:
        note(f"{len(pending)} of {len(jobs)} chunks to compute ({sum(len(j['tasks']) for j in pending)} parents, "
             f"{total_records} records in the role), {args.workers} workers, commit {code.get('commit', '?')[:10]}"
             f"{' dirty' if code.get('dirty') else ''}")
        done = recs = 0
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(cfg,)) as pool:
            for future in as_completed([pool.submit(run_chunk, j) for j in pending]):
                res = future.result()
                done += len(res["parents"])
                recs += sum(p["records"] for p in res["parents"])
                rate = recs / max(time.time() - t0, 1e-9)
                note(f"{done}/{sum(len(j['tasks']) for j in pending)} parents, {recs} records, {rate * 60:.0f} records/min")
    gen_seconds = round(time.time() - t0, 1)
    ctx = generate.Context(cfg)
    manifest = {
        "contract_id": CONTRACT_ID, "recipe_id": cfg["recipe_id"], "dataset_id": cfg["dataset_id"], "role": args.role,
        "requested_count": plan["n"], "requested_records": total_records, "seed": plan["seed"],
        "config_file": file_digest(args.config),
        "resolved_config": dict({k: v for k, v in cfg.items() if k != "_versions"}, ppm_min=cfg["axis"]["ppm_min"],
                                ppm_max=cfg["axis"]["ppm_max"], n_points=cfg["axis"]["n_points"]),
        "axis": cfg["axis"], "inputs": inputs, "code": code, "environment": environment_versions(),
        "t1_reference_files": t1_hashes, "b8_policy": generate.B8_POLICY, "versions": cfg["_versions"],
        "h": {"h_id": h["h_id"], "content_sha256": h["content_sha256"], "path": str(cfg["h_library"]),
              "file_sha256": file_digest(cfg["h_library"])["sha256"]},
        "role_map": {r: list(v) for r, v in roles.ROLE_SOURCES.items()}, "role_sources": plan["sources"],
        "background_assignment": "equal shares, seeded (src/csf_g2/roles.py plan)",
        "background_shares": dict(Counter(plan["background"])),
        "row_rule": "TSP sigma/gamma, increments and r: one row drawn uniformly over the sources of the background "
                    "series (as csf_g1_r2); positions: G2 position model (empirical copula over all 15 rows)",
        "states_planned": {h: dict(Counter(s[h]["state"] for s in plan["states"])) for h in sorted(plan["states"][0])},
        "derivative_plan": {f"{t}|{k}": c for (t, k), c in
                            sorted(Counter((d["type"], d["focal"]) for d in plan["derivatives"]).items())},
        "intervention_plan": {"parents_per_signal": role_cfg.get("intervention_parents_per_signal"),
                              "records": len(plan["interventions"]),
                              "parents": sorted({i["parent"] for i in plan["interventions"]})},
        "cal_split_rule": {"seed": roles.CAL_SPLIT_SEED, "per_source": role_cfg.get("cal_fit_per_source"),
                           "rule": "per source, the lowest sha256(f'{seed}:{record_id}') are cal_fit"} if plan["cal"] else None,
        "position_model": {**ctx.model.describe(), "sha256": generate.sha256_json(ctx.model.describe())},
        "background_statistics": {"amplitude": ctx.amplitude, "level_clip": ctx.level_clip, "per_source": ctx.bg_levels,
                                  "rule": "D11 statistics and level clip from the seven G2 train sources"},
        "statistics_provenance": {
            "rows": "15 allowed sources of the 20 non-pilot spectra in realism.json; shared by all roles, test sources "
                    "included", "pilot_used": False, "pilot_excluded": ["CSF_279_1", "CSF_281_3", "CSF_283_5_5A"],
            "realism_sha256": file_digest(evidence.REALISM)["sha256"]},
        "source_usage_history": {s["canonical_source_id"]: s["usage_history"] + ["csf_g1_r1/r2 generation (G1 roles)"]
                                 for s in registry.sources()},
        "workers": args.workers, "chunk_size_parents": args.chunk_size, "started_at": started,
        "wall_seconds_generation_this_run": gen_seconds, "production_blockers": cfg.get("production_blockers", []),
        "amounts": cfg["amounts"], "states": cfg["states"], "provisional": bool(cfg.get("production_blockers")),
    }
    if role_cfg.get("closed"):
        log_access(out, "consolidation of the closed test role (metadata of every record)", "file assembly and counts")
    target = consolidate(out, args.role, cfg, plan, jobs, manifest)
    note(f"consolidated {total_records} records into {target} (generation {gen_seconds} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
