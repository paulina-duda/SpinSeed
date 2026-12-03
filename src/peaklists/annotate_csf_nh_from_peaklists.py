#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Annotate csf_list.tsv with nH from HMDB 1D peak lists (Table of Multiplets).

For each hmdb_id + anchor (ppm), we try to find a multiplet whose range
contains the anchor. If none, we pick the closest Shift1 (center) value.
"""
from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spinforge_paths import DATA_ROOT


R_NUMBER = r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?"


@dataclass
class Multiplet:
    shift1: float
    hs: int | None
    lb: float
    ub: float


def _is_multiplets_header(line: str) -> bool:
    return bool(re.search(r"(tab\w*|list|able).*?(multi|muli|nulti)plets", line, re.I))


def _is_multiplets_columns(line: str) -> bool:
    low = line.lower()
    return "no." in low and "shift1" in low


def _multiplets_column_indices(line: str) -> tuple[int | None, int | None]:
    # best-effort: we will still parse line content heuristically
    tokens = [re.sub(r"[^a-z0-9]+", "", t.lower()) for t in line.split()]
    shift_idx = None
    hs_idx = None
    for idx, tok in enumerate(tokens):
        if shift_idx is None and tok.startswith("shift1"):
            shift_idx = idx
        if hs_idx is None and tok == "hs":
            hs_idx = idx
    return shift_idx, hs_idx


def parse_multiplets(fp: Path) -> list[Multiplet]:
    multiplets: list[Multiplet] = []
    in_mults = False
    shift_idx = None
    hs_idx = None

    for raw in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = raw.strip()
        if _is_multiplets_header(ln):
            in_mults = True
            continue
        if _is_multiplets_columns(ln):
            in_mults = True
            shift_idx, hs_idx = _multiplets_column_indices(ln)
            continue
        if not in_mults or not ln or "no." in ln.lower():
            continue

        rng = re.search(r"(?P<lb>\d+\.\d+)\s*\.\.\s*(?P<ub>\d+\.\d+)$", ln)
        if not rng:
            continue
        lb, ub = float(rng.group("lb")), float(rng.group("ub"))
        parts = ln[: rng.start()].split()
        if len(parts) < 4:
            continue

        # heuristic parse: find shift1 (first float), then type token, then hs as nearest int before type
        shift1 = None
        hs_val = None

        # explicit indices if reliable
        if shift_idx is not None and len(parts) > shift_idx:
            try:
                shift1 = float(parts[shift_idx])
            except ValueError:
                shift1 = None

        tokens = parts
        if shift1 is None:
            nums = [float(m.group()) for m in re.finditer(R_NUMBER, " ".join(tokens))]
            shift1 = nums[0] if nums else (lb + ub) / 2.0

        type_set = {"s", "d", "t", "q", "dd", "dt", "dq", "m", "br", "br."}
        type_idx = None
        for i, tok in enumerate(tokens):
            clean = re.sub(r"[^a-z.]+", "", tok.lower())
            if clean in type_set:
                type_idx = i
                break

        if hs_idx is not None and len(tokens) > hs_idx:
            try:
                hs_val = int(float(tokens[hs_idx]))
            except ValueError:
                hs_val = None

        if hs_val is None and type_idx is not None:
            # scan backwards for integer before type token
            for j in range(type_idx - 1, -1, -1):
                try:
                    hs_val = int(float(tokens[j]))
                    break
                except ValueError:
                    continue

        multiplets.append(Multiplet(shift1=shift1, hs=hs_val, lb=lb, ub=ub))

    return multiplets


def read_csf_rows(tsv_path: Path) -> list[dict]:
    rows = []
    with tsv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows.append(row)
    return rows


def pick_nh(multiplets: list[Multiplet], anchor: float) -> tuple[int | None, str]:
    if not multiplets:
        return None, "no_multiplets"

    in_range = [m for m in multiplets if m.lb <= anchor <= m.ub]
    if in_range:
        # if multiple, choose closest shift1
        best = min(in_range, key=lambda m: abs(anchor - m.shift1))
        return best.hs, "range"

    # fallback: closest shift1
    best = min(multiplets, key=lambda m: abs(anchor - m.shift1))
    return best.hs, "closest"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csf-list", default="data/metabolites_lists/csf_list.tsv")
    ap.add_argument("--peaklist-dir", default=str(DATA_ROOT / "hmdb/hmdb_nmr_peak_lists_csf"))
    ap.add_argument("--out", default=None, help="Output TSV (default: overwrite csf list)")
    args = ap.parse_args()

    csf_path = Path(args.csf_list)
    peaklist_dir = Path(args.peaklist_dir)
    out_path = Path(args.out) if args.out else csf_path

    if not csf_path.is_file():
        raise FileNotFoundError(csf_path)
    if not peaklist_dir.is_dir():
        raise FileNotFoundError(peaklist_dir)

    rows = read_csf_rows(csf_path)
    header = list(rows[0].keys()) if rows else []
    if "nH" not in header:
        header.append("nH")

    # build map hmdb_id -> files
    files_by_id: dict[str, list[Path]] = {}
    for fp in peaklist_dir.glob("HMDB*_*.txt"):
        hid = fp.name.split("_")[0]
        files_by_id.setdefault(hid, []).append(fp)

    missing_files = []
    parsed = 0
    missing_nh = []

    for row in rows:
        hid = (row.get("hmdb_id") or "").strip()
        if not hid:
            continue
        anchor_raw = row.get("anchor", "")
        try:
            anchor = float(anchor_raw)
        except ValueError:
            row["nH"] = ""
            missing_nh.append((hid, "bad_anchor"))
            continue

        files = files_by_id.get(hid, [])
        if not files:
            row["nH"] = ""
            missing_files.append(hid)
            continue

        # only 1D proton files
        candidates = [f for f in files if "_nmroned" in f.name.lower()]
        if not candidates:
            row["nH"] = ""
            missing_nh.append((hid, "no_nmroned"))
            continue

        best_hs = None
        best_reason = "no_multiplets"
        best_delta = 1e9

        for fp in candidates:
            mults = parse_multiplets(fp)
            if not mults:
                continue
            hs, reason = pick_nh(mults, anchor)
            if hs is None:
                continue
            delta = min(abs(anchor - m.shift1) for m in mults)
            if delta < best_delta:
                best_delta = delta
                best_hs = hs
                best_reason = reason

        if best_hs is None:
            row["nH"] = ""
            missing_nh.append((hid, "no_hs"))
        else:
            row["nH"] = str(best_hs)
            parsed += 1

    # write
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Rows total: {len(rows)}")
    print(f"Rows with nH filled: {parsed}")
    print(f"Missing peaklist files (unique IDs): {len(set(missing_files))}")
    if missing_files:
        print("Missing files for IDs:")
        for hid in sorted(set(missing_files)):
            print(hid)
    print(f"Rows without nH after parse: {len(missing_nh)}")
    if missing_nh:
        print("Examples of missing nH:")
        for hid, reason in missing_nh[:20]:
            print(f"{hid}: {reason}")


if __name__ == "__main__":
    main()
