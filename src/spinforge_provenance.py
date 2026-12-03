"""Run provenance for generated datasets: input hashes, code state, environment.

Paths are informational; the hashes are what identifies an input. A dataset
whose manifest carries these can be checked after the inputs move.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

_CHUNK = 1 << 20


def file_digest(path: str | os.PathLike) -> dict | None:
    """sha256 and size of one file, or None when it is not a readable file."""
    try:
        resolved = Path(path)
        if not resolved.is_file():
            return None
        digest = hashlib.sha256()
        with resolved.open("rb") as handle:
            while chunk := handle.read(_CHUNK):
                digest.update(chunk)
        return {"sha256": digest.hexdigest(), "bytes": resolved.stat().st_size,
                "path": str(resolved)}
    except OSError:
        return None


def input_hashes(config: dict, extra: dict[str, str] | None = None) -> dict:
    """Hash every resolved config value that names an existing file.

    Config values are already expanded, so this records what the run actually
    read rather than what the template asked for.
    """
    digests: dict[str, dict] = {}
    for key, value in sorted((config or {}).items()):
        if isinstance(value, str) and value.strip():
            digest = file_digest(value)
            if digest is not None:
                digests[key] = digest
    for key, value in sorted((extra or {}).items()):
        digest = file_digest(value)
        if digest is not None:
            digests[key] = digest
    return digests


def _git(repo_root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(("git", "-C", str(repo_root)) + args,
                                capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def code_provenance(repo_root: str | os.PathLike | None = None) -> dict:
    """Commit, branch and a digest of uncommitted changes.

    `dirty_sha256` identifies the working tree that actually ran, which a commit
    alone does not. Absent keys mean git was unavailable, not a clean tree.
    """
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parent.parent
    commit = _git(root, "rev-parse", "HEAD")
    if commit is None:
        return {"available": False}
    status = _git(root, "status", "--porcelain") or ""
    diff = _git(root, "diff", "HEAD") or ""
    untracked = _git(root, "ls-files", "--others", "--exclude-standard") or ""
    return {
        "available": True,
        "commit": commit,
        "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status),
        "dirty_sha256": hashlib.sha256(diff.encode()).hexdigest() if status else None,
        "untracked_files": untracked.splitlines() if untracked else [],
    }


def environment_versions() -> dict:
    """Interpreter and the versions of the packages that shape the output."""
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("numpy", "scipy", "h5py", "pandas", "yaml"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[name] = None
    return versions


def run_provenance(config: dict, extra_inputs: dict[str, str] | None = None,
                   repo_root: str | os.PathLike | None = None) -> dict:
    return {
        "inputs": input_hashes(config, extra_inputs),
        "code": code_provenance(repo_root),
        "environment": environment_versions(),
    }


if __name__ == "__main__":
    print(json.dumps(run_provenance({}), indent=2))
