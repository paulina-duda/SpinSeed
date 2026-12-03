#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import h5py


def parse_source(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("source must have the form PREFIX=/path/to/file.h5")
    prefix, raw_path = value.split("=", 1)
    prefix = prefix.strip()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", prefix):
        raise argparse.ArgumentTypeError(f"invalid source prefix: {prefix!r}")
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"source HDF5 does not exist: {path}")
    return prefix, path


def spectrum_keys(h5: h5py.File) -> list[str]:
    keys = [key for key in h5.keys() if re.fullmatch(r"spectrum_\d+", key)]
    return sorted(keys, key=lambda key: int(key.rsplit("_", 1)[1]))


def embedded_deeppicker_ok(group: h5py.Group) -> bool:
    raw = group.attrs.get("metadata")
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if not isinstance(raw, str):
        return False
    try:
        metadata = json.loads(raw)
    except json.JSONDecodeError:
        return False
    deeppicker = metadata.get("deeppicker")
    return isinstance(deeppicker, dict) and deeppicker.get("status") == "ok"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a lightweight HDF5 collection from external links to spectrum groups."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source",
        type=parse_source,
        action="append",
        required=True,
        metavar="PREFIX=H5",
        help="Source HDF5 and unique collection-key prefix; repeat for every source.",
    )
    parser.add_argument(
        "--require-deeppicker-ok",
        action="append",
        default=[],
        metavar="PREFIX",
        help="For this source prefix, include only spectra with embedded DeepPicker status=ok.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    prefixes = [prefix for prefix, _ in args.source]
    if len(prefixes) != len(set(prefixes)):
        parser.error("source prefixes must be unique")
    unknown_required = sorted(set(args.require_deeppicker_ok) - set(prefixes))
    if unknown_required:
        parser.error(f"--require-deeppicker-ok references unknown prefixes: {', '.join(unknown_required)}")
    if args.output.exists() and not args.overwrite:
        parser.error(f"output already exists: {args.output}; pass --overwrite to replace it")

    source_rows: list[dict[str, object]] = []
    source_keys: list[tuple[str, Path, list[str]]] = []
    for prefix, path in args.source:
        with h5py.File(path, "r") as h5:
            keys = spectrum_keys(h5)
            original_count = len(keys)
            if prefix in args.require_deeppicker_ok:
                keys = [key for key in keys if embedded_deeppicker_ok(h5[key])]
        if not keys:
            parser.error(f"no spectrum_N groups found in {path}")
        source_keys.append((prefix, path, keys))
        source_rows.append(
            {
                "prefix": prefix,
                "hdf5": str(path),
                "num_spectra": len(keys),
                "excluded_spectra": original_count - len(keys),
                "require_deeppicker_ok": prefix in args.require_deeppicker_ok,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".partial")
    temporary.unlink(missing_ok=True)
    try:
        with h5py.File(temporary, "w") as output:
            for prefix, path, keys in source_keys:
                for key in keys:
                    output[f"{prefix}_{key}"] = h5py.ExternalLink(str(path), f"/{key}")
            metadata = {
                "format": "spinforge_external_h5_collection_v1",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "num_spectra": sum(len(keys) for _, _, keys in source_keys),
                "sources": source_rows,
            }
            output.attrs["metadata"] = json.dumps(metadata)
        temporary.replace(args.output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    print(f"[OK] wrote {metadata['num_spectra']} external spectrum links to {args.output}")
    for row in source_rows:
        print(
            f"[INFO] {row['prefix']}: {row['num_spectra']} from {row['hdf5']} "
            f"(excluded={row['excluded_spectra']})"
        )


if __name__ == "__main__":
    main()
