#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Copy HMDB peak list files for metabolites listed in data/metabolites_lists/csf_list.tsv.

Outputs all matching files (by HMDB ID prefix) to a target directory and reports
missing IDs with no files found.
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spinforge_paths import DATA_ROOT


def read_csf_ids(tsv_path: Path) -> list[str]:
    ids: list[str] = []
    with tsv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            hid = (row.get("hmdb_id") or "").strip()
            if hid:
                ids.append(hid)
    # keep order, de-dup
    seen = set()
    out = []
    for hid in ids:
        if hid in seen:
            continue
        seen.add(hid)
        out.append(hid)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--csf-list",
        default="data/metabolites_lists/csf_list.tsv",
        help="Path to csf_list.tsv",
    )
    ap.add_argument(
        "--peaklist-dir",
        default=str(DATA_ROOT / "hmdb/hmdb_nmr_peak_lists"),
        help="Directory with HMDB peak list files",
    )
    ap.add_argument(
        "--out-dir",
        default=str(DATA_ROOT / "hmdb/hmdb_nmr_peak_lists_csf"),
        help="Output directory for copied peak list files",
    )
    args = ap.parse_args()

    csf_list = Path(args.csf_list)
    peaklist_dir = Path(args.peaklist_dir)
    out_dir = Path(args.out_dir)

    if not csf_list.is_file():
        raise FileNotFoundError(csf_list)
    if not peaklist_dir.is_dir():
        raise FileNotFoundError(peaklist_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ids = read_csf_ids(csf_list)
    copied = 0
    missing = []

    for hid in ids:
        files = list(peaklist_dir.glob(f"{hid}_*.txt"))
        if not files:
            missing.append(hid)
            continue
        for fp in files:
            dest = out_dir / fp.name
            shutil.copy2(fp, dest)
            copied += 1

    print(f"Copied files: {copied}")
    print(f"Metabolites in list: {len(ids)}")
    print(f"Metabolites missing files: {len(missing)}")
    if missing:
        print("Missing HMDB IDs:")
        for hid in missing:
            print(hid)


if __name__ == "__main__":
    main()
