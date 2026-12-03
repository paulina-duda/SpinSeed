#!/usr/bin/env python3
"""Create a lightweight external-link HDF5 collection from liver datasets.

The output does not copy spectra. Each group is an HDF5 ExternalLink to a
source spectrum, so a 3k + 7k collection takes only metadata-sized storage.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import h5py


ROOT = Path(__file__).resolve().parent.parent


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (ROOT / path).resolve()


def parse_source(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Source must have the form PREFIX=/absolute/or/relative/file.h5")
    prefix, raw_path = value.split("=", 1)
    prefix = prefix.strip()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", prefix):
        raise argparse.ArgumentTypeError(f"Invalid source prefix: {prefix!r}")
    path = resolve(Path(raw_path.strip()))
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"HDF5 source does not exist: {path}")
    return prefix, path


def spectrum_keys(handle: h5py.File) -> list[str]:
    return sorted(
        key
        for key in handle.keys()
        if re.fullmatch(r"spectrum_\d+", key) and isinstance(handle[key], h5py.Group)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        type=parse_source,
        metavar="PREFIX=H5",
        help="May be repeated; output groups are named PREFIX_spectrum_XXXX.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    sources: list[tuple[str, Path]] = args.source
    prefixes = [prefix for prefix, _ in sources]
    if len(prefixes) != len(set(prefixes)):
        raise ValueError("Each --source prefix must be unique")
    output = resolve(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {output}; pass --overwrite to replace it")
    output.parent.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, str]] = []
    with h5py.File(output, "w") as target:
        for prefix, source in sources:
            with h5py.File(source, "r") as handle:
                for key in spectrum_keys(handle):
                    collection_key = f"{prefix}_{key}"
                    target[collection_key] = h5py.ExternalLink(str(source), key)
                    entries.append(
                        {
                            "collection_key": collection_key,
                            "source_prefix": prefix,
                            "source_hdf5": str(source),
                            "source_key": key,
                        }
                    )
        target.attrs["metadata"] = json.dumps(
            {
                "type": "liver_external_link_collection",
                "num_spectra": len(entries),
                "sources": [
                    {"prefix": prefix, "hdf5": str(source)}
                    for prefix, source in sources
                ],
                "entries": entries,
            },
            ensure_ascii=False,
        )

    print(f"[OK] wrote {len(entries)} external spectrum links to {output}")
    for prefix, source in sources:
        print(f"[INFO] {prefix}: {source}")


if __name__ == "__main__":
    main()
