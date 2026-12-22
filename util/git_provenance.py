"""Git provenance for a run: the commit an artifact was produced at, and whether
the tree was dirty. Stored in per-image prediction meta (and reusable elsewhere)
so a result is traceable to the exact code that produced it.

Best-effort: outside a git checkout, or if git is unavailable, returns ``None``
fields rather than raising — provenance is a nicety, not a hard dependency.
"""
from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


@lru_cache(maxsize=8)
def git_provenance(root: str | Path | None = None) -> dict:
    """``{"commit": <sha|None>, "dirty": <bool|None>, "branch": <name|None>}``.

    ``root`` defaults to this file's repository. Cached per root — the commit
    does not change within a run.
    """
    base = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    commit = _git(base, "rev-parse", "HEAD")
    branch = _git(base, "rev-parse", "--abbrev-ref", "HEAD")
    status = _git(base, "status", "--porcelain")
    dirty = None if status is None else (status != "")
    return {"commit": commit, "branch": branch, "dirty": dirty}
