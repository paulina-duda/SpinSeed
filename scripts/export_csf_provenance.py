#!/usr/bin/env python3
"""Where each record of a CSF Voigt dataset came from: water entry, its source, profile row
and, with `line_shape_mode: tsp_pairs`, the experiment whose TSP gave the line shape.

The generator saves the water entry with each record but not which row of the
profile table supplied the core mixture. That row follows from the seed: the
table is shuffled once with `default_rng(seed).permutation(rows)` and record i
takes entry i. This script recomputes the order, confirms every record against
the profile values the record itself saved, and writes one line per record. A
consumer needs the map to keep all records of one experimental water source, or
of one profile, on the same side of a split.
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spinforge_h5 import sorted_spectrum_keys, spectrum_index  # noqa: E402

COLUMNS = ["spectrum_id", "group", "water_id", "water_source", "water_augmented",
           "profile_row", "profile_id", "profile_values_checked", "line_shape_source"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="HDF5 written by src/spinforge_simulator.py")
    parser.add_argument("--out", type=Path, required=True, help="TSV to write; an existing file is not replaced")
    parser.add_argument("--profiles", type=Path, default=None,
                        help="profile table, if it has moved since the run (default: the path in the manifest)")
    parser.add_argument("--disjoint-from", type=Path, action="append", default=[],
                        help="provenance map of another dataset; fail if a profile is shared with it; repeatable")
    args = parser.parse_args()
    if args.out.exists():
        print(f"FAIL: {args.out} exists; choose another name or remove it deliberately")
        return 1

    lines, mismatched, unchecked = [], [], []
    with h5py.File(args.dataset, "r") as handle:
        manifest = json.loads(handle.attrs["dataset_metadata"])
        config = manifest["resolved_config"]
        table_path = args.profiles or (Path(config["input_profiles_tsv"]) if config.get("input_profiles_tsv") else None)
        table = order = ids = columns = None
        if table_path is not None:
            # Read as the generator does, so a value parses to the same float.
            table = pd.read_csv(table_path, sep="\t")
            ids = table["sample_id"].astype(str).tolist() if "sample_id" in table.columns else None
            columns = {str(c).split("|")[0].strip().upper(): c for c in table.columns if c != "sample_id"}
            shuffled = str(config.get("input_profile_order_mode", "shuffle")).strip().lower() == "shuffle"
            order = (np.random.default_rng(manifest["seed_rng"]).permutation(len(table))
                     if shuffled and len(table) > 1 else np.arange(len(table)))
            values = {hmdb: table[col].to_numpy() for hmdb, col in columns.items()}

        for key in sorted_spectrum_keys(handle):
            metadata = json.loads(handle[key].attrs["metadata"])
            index = spectrum_index(key)
            water = metadata.get("water") or {}
            row = profile_id = ""
            checked = 0
            if table is not None:
                row = int(order[index])
                profile_id = ids[row] if ids else ""
                for metabolite in metadata["metabolites_used"]:
                    if "profile_value" not in metabolite:
                        continue
                    column = values.get(str(metabolite["hmdb_id"]).upper())
                    if column is None or float(column[row]) != float(metabolite["profile_value"]):
                        mismatched.append(key)
                        break
                    checked += 1
                else:
                    if checked == 0:
                        unchecked.append(key)
            lines.append([index, key, water.get("water_id", ""), water.get("source", ""),
                          water.get("augmented", ""), row, profile_id, checked,
                          (metadata.get("line_shape") or {}).get("source", "")])

    if mismatched or unchecked:
        print(f"FAIL: {len(mismatched)} record(s) disagree with their profile row, {len(unchecked)} saved no "
              f"profile value to compare; first: {(mismatched + unchecked)[0]}")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        out.write("\t".join(COLUMNS) + "\n")
        for line in lines:
            out.write("\t".join(str(v) for v in line) + "\n")

    frame = pd.DataFrame(lines, columns=COLUMNS)
    per_source = frame.groupby("water_source").size()
    print(f"{len(frame)} records -> {args.out}")
    if table is not None:
        print(f"profile table {table_path}: {len(table)} rows; every record matches its row on "
              f"{int(frame['profile_values_checked'].min())}-{int(frame['profile_values_checked'].max())} values; "
              f"{frame['profile_row'].nunique()} distinct rows used")
    print(f"water: {frame['water_id'].nunique()} entries, {frame['water_source'].nunique()} sources; "
          f"records per source {int(per_source.min())}-{int(per_source.max())}")
    shaped = frame[frame["line_shape_source"] != ""]
    if len(shaped):
        per_shape = shaped.groupby("line_shape_source").size()
        print(f"line shape: {len(per_shape)} sources in {len(shaped)} records; "
              f"records per source {int(per_shape.min())}-{int(per_shape.max())}")

    # The map above is correct either way; what can still be wrong is the dataset.
    problems = []
    if table is not None:
        reused = len(frame) - frame["profile_row"].nunique()
        if reused:
            problems.append(f"{reused} record(s) reuse a profile row")
        own = set(frame["profile_id"].astype(str))
        for other in args.disjoint_from:
            shared = own & set(pd.read_csv(other, sep="\t", dtype=str)["profile_id"])
            print(f"profiles shared with {other.name}: {len(shared)}")
            if shared:
                problems.append(f"{len(shared)} profile(s) shared with {other.name}")
    for problem in problems:
        print(f"FAIL: {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
