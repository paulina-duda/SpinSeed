"""Naming and lookup of spectrum groups in generated HDF5 files.

The width is defined once here. Scattering the format string was what let the
padding fall short of the dataset size without anything noticing: at 20000
spectra a four-digit pad produces both `spectrum_9999` and `spectrum_10000`, so
sorting group names as text no longer matches their order.

Six digits keep name order and numeric order identical up to 1,000,000 spectra
(indices 0-999999). Beyond that the names grow a digit and text sorting breaks
again, so sort with `sorted_spectrum_keys` rather than relying on the padding.
"""
import re

SPECTRUM_PREFIX = "spectrum_"
SPECTRUM_INDEX_WIDTH = 6

_INDEX = re.compile(rf"^{SPECTRUM_PREFIX}(\d+)$")


def spectrum_group_name(index: int) -> str:
    """The group name a new record is written under."""
    return f"{SPECTRUM_PREFIX}{int(index):0{SPECTRUM_INDEX_WIDTH}d}"


def spectrum_index(name: str) -> int | None:
    """The integer index in a group name, or None if it does not carry one."""
    match = _INDEX.match(str(name))
    return int(match.group(1)) if match else None


def sorted_spectrum_keys(handle) -> list[str]:
    """Spectrum group names in numeric order, whatever padding they use.

    Prefer this over `sorted(handle)`: datasets written before the width change
    mix four- and five-digit names, which text sorting puts in the wrong order.
    """
    keys = [k for k in handle if str(k).startswith(SPECTRUM_PREFIX)]
    return sorted(keys, key=lambda k: (spectrum_index(k) is None, spectrum_index(k) or 0, k))


def find_spectrum_group(handle, spectrum_id) -> str | None:
    """Resolve a spectrum to its group name, tolerating older padding widths.

    Accepts an index or a literal group name. Returns None when absent, so the
    caller can report what is available.
    """
    text = str(spectrum_id).strip()
    # Only names that carry an index resolve; a literal like "water" is not a
    # spectrum, and returning it would let a caller read the wrong dataset.
    if spectrum_index(text) is not None and text in handle:
        return text
    if not text.isdigit():
        return None
    wanted = int(text)
    candidate = spectrum_group_name(wanted)
    if candidate in handle:
        return candidate
    # Older files used narrower padding; match on the parsed index instead.
    for key in handle:
        if spectrum_index(key) == wanted:
            return str(key)
    return None
