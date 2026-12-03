#!/usr/bin/env python3
"""Remove from a profile table the rows an earlier dataset already used.

Two datasets drawn from the same table share core mixtures unless the second is
given a table without the first one's rows. The rows to drop come from provenance
maps written by `scripts/export_csf_provenance.py`. Kept lines are copied
byte for byte, so every value still parses to the same float and every profile
keeps its original identifier. A JSON file beside the output records what was
removed and the hashes of everything involved.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def used_ids(map_path: Path) -> set[str]:
    with open(map_path, encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        if "profile_id" not in header:
            raise ValueError(f"{map_path} has no profile_id column")
        column = header.index("profile_id")
        return {line.rstrip("\n").split("\t")[column] for line in handle if line.strip()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("table", type=Path, help="profile table whose first column is sample_id")
    parser.add_argument("--exclude", type=Path, action="append", required=True,
                        help="provenance map of a dataset whose profiles must not be reused; repeatable")
    parser.add_argument("--out", type=Path, required=True, help="filtered table; an existing file is not replaced")
    args = parser.parse_args()
    note = args.out.with_suffix(args.out.suffix + ".json")
    if args.out.exists() or note.exists():
        print(f"FAIL: {args.out} or {note.name} exists; choose another name or remove it deliberately")
        return 1

    excluded = []
    drop: set[str] = set()
    for map_path in args.exclude:
        ids = used_ids(map_path)
        excluded.append({"map": str(map_path), "sha256": sha256(map_path), "profiles": len(ids)})
        drop |= ids

    kept = removed = 0
    seen: set[str] = set()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.table, "rb") as source, open(args.out, "wb") as target:
        header = source.readline()
        if header.split(b"\t", 1)[0].strip() != b"sample_id":
            args.out.unlink()
            print("FAIL: the table's first column is not sample_id")
            return 1
        target.write(header)
        for line in source:
            if not line.strip():
                continue
            sample_id = line.split(b"\t", 1)[0].decode("utf-8").strip()
            seen.add(sample_id)
            if sample_id in drop:
                removed += 1
            else:
                target.write(line)
                kept += 1
    missing = drop - seen
    if missing or removed != len(drop):
        args.out.unlink()
        print(f"FAIL: {len(missing)} profile(s) named by the maps are not in the table, {removed} of {len(drop)} removed")
        return 1

    note.write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "rule": "rows whose sample_id appears in any listed provenance map are removed; "
                "kept rows are copied unchanged and in their original order",
        "source": {"path": str(args.table), "sha256": sha256(args.table), "rows": kept + removed},
        "excluded": excluded,
        "rows_removed": removed,
        "rows_kept": kept,
        "output": {"path": str(args.out), "sha256": sha256(args.out)},
    }, indent=2) + "\n", encoding="utf-8")
    print(f"{kept + removed} rows in, {removed} removed, {kept} kept -> {args.out}")
    print(f"description -> {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
