#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _load_metadata(h5_path: Path, spectrum_index: int | None = None) -> list[tuple[str, dict[str, Any]]]:
    try:
        import h5py
    except Exception as exc:
        raise RuntimeError("Brak biblioteki h5py.") from exc

    out: list[tuple[str, dict[str, Any]]] = []
    with h5py.File(h5_path, "r") as h5f:
        keys = sorted(k for k in h5f.keys() if k.startswith("spectrum_"))
        if spectrum_index is not None:
            key = f"spectrum_{int(spectrum_index):04d}"
            if key not in h5f:
                raise ValueError(f"{key} nie istnieje w {h5_path}")
            keys = [key]
        for key in keys:
            raw_meta = h5f[key].attrs.get("metadata")
            if raw_meta is None:
                continue
            if isinstance(raw_meta, bytes):
                raw_meta = raw_meta.decode("utf-8")
            out.append((key, json.loads(raw_meta)))
    return out


def _artifact_rows(entries: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spectrum_key, metadata in entries:
        artifacts = metadata.get("artifacts") or []
        for artifact in artifacts:
            rows.append(
                {
                    "spectrum_id": metadata.get("spectrum_id"),
                    "spectrum_key": spectrum_key,
                    "hmdb_id": artifact.get("hmdb_id"),
                    "name": artifact.get("name"),
                    "biospecimen": artifact.get("biospecimen"),
                    "source_min_uM": artifact.get("source_min_uM"),
                    "source_max_uM": artifact.get("source_max_uM"),
                    "sampled_concentration_uM": artifact.get("sampled_concentration_uM"),
                    "effective_concentration_sim": artifact.get("effective_concentration_sim"),
                    "peak_max": artifact.get("peak_max"),
                    "integral": artifact.get("integral"),
                    "anchor": artifact.get("anchor"),
                    "sampling_mode": artifact.get("sampling_mode"),
                    "present_in_saved_region": artifact.get("present_in_saved_region"),
                }
            )
    return rows


def _artifact_metabolite_rows(entries: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spectrum_key, metadata in entries:
        metabolites = metadata.get("metabolites_used") or []
        for metabolite in metabolites:
            if not bool(metabolite.get("artifact", False)):
                continue
            rows.append(
                {
                    "spectrum_id": metadata.get("spectrum_id"),
                    "spectrum_key": spectrum_key,
                    "hmdb_id": metabolite.get("hmdb_id"),
                    "name": metabolite.get("name"),
                    "concentration": metabolite.get("concentration"),
                    "peak_max": metabolite.get("peak_max"),
                    "integral": metabolite.get("integral"),
                    "anchor": metabolite.get("anchor"),
                    "n_signals": len(metabolite.get("signals") or []),
                }
            )
    return rows


def _write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Eksport metadanych artefaktów z H5.")
    ap.add_argument("--h5", required=True, help="Plik H5, np. examples/csf_v8.h5")
    ap.add_argument("--spectrum-index", type=int, default=None, help="Opcjonalnie tylko jedno widmo")
    ap.add_argument("--output-prefix", default="artifact_metadata", help="Prefix plików wynikowych bez rozszerzenia")
    args = ap.parse_args()

    h5_path = Path(args.h5)
    if not h5_path.is_file():
        raise FileNotFoundError(h5_path)

    entries = _load_metadata(h5_path, args.spectrum_index)
    artifacts = _artifact_rows(entries)
    artifact_metabolites = _artifact_metabolite_rows(entries)

    prefix = Path(args.output_prefix)
    _write_tsv(prefix.with_name(prefix.name + "_artifacts.tsv"), artifacts)
    _write_tsv(prefix.with_name(prefix.name + "_artifact_metabolites.tsv"), artifact_metabolites)
    prefix.with_name(prefix.name + "_artifacts.json").write_text(
        json.dumps(
            {
                "h5": str(h5_path),
                "spectrum_index": args.spectrum_index,
                "artifacts": artifacts,
                "artifact_metabolites": artifact_metabolites,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[INFO] Exported artifacts: {len(artifacts)}")
    print(f"[INFO] Exported artifact metabolites: {len(artifact_metabolites)}")


if __name__ == "__main__":
    main()
