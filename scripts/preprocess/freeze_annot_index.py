"""Freeze the current key set of an annotation store into an index file.

A store that is still being written to (e.g. an annotation
pipeline that is still running) makes trainings incomparable: two runs a week apart see different
data. This script scans an annotation tree once, optionally validates that
every JSON parses (a live pipeline can leave half-written files), and writes
the sorted key list to a plain-text index — one key per line, ``#`` header
comments. Training then pins the snapshot via
``data.api_annotations_key_index`` (see ``datasets/api_annotations.py``).

Keys are paths relative to ``annotations_root`` without the ``.json`` suffix,
exactly as ``ApiAnnotationSource`` scans them, so the index file must be
generated from the same root the data config later uses as
``api_annotations_root``.

The index is a comparability contract: once runs reference it, never rewrite
it (``freeze.overwrite`` guards against accidents). Freeze a NEW dated index
instead when you deliberately want a bigger snapshot.

Run (from project root):
    python scripts/preprocess/freeze_annot_index.py \\
        freeze.annotations_root='${path.data}/strap/annots/cc3m' \\
        freeze.out_path='${path.data}/strap/indexes/cc3m_full.frozen.txt'
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig

from util.path_config import setup

_log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="freeze_annot_index")
def main(cfg: DictConfig) -> None:
    setup(cfg)
    fcfg = cfg.freeze
    root = Path(fcfg.annotations_root)
    out_path = Path(fcfg.out_path)
    if not root.is_dir():
        raise FileNotFoundError(f"freeze.annotations_root not found: {root}")
    if out_path.exists() and not fcfg.overwrite:
        raise FileExistsError(
            f"{out_path} already exists. A frozen index is a comparability "
            f"contract and should not be rewritten; freeze a new dated index, "
            f"or pass freeze.overwrite=true if you really mean to replace it."
        )

    sample_size = int(fcfg.sample_size) if fcfg.sample_size else None
    files = sorted(p for p in root.rglob("*.json") if not p.name.startswith("_"))
    if not files:
        raise FileNotFoundError(f"No annotation JSONs found under {root}")
    _log.info("Scanning %d annotation files under %s", len(files), root)

    keys: list[str] = []
    bad: list[tuple[Path, str]] = []
    for p in files:
        if fcfg.validate_json:
            try:
                value = json.loads(p.read_text())
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                bad.append((p, f"{type(exc).__name__}: {exc}"))
                continue
            if fcfg.require_dict and not isinstance(value, dict):
                bad.append((p, f"not a dict ({type(value).__name__})"))
                continue
        keys.append(str(p.relative_to(root).with_suffix("")))

    for p, why in bad[:20]:
        _log.warning("excluded %s: %s", p, why)
    if len(bad) > 20:
        _log.warning("... and %d more excluded files", len(bad) - 20)
    if not keys:
        raise ValueError(f"All {len(files)} files under {root} failed validation")

    if sample_size is not None:
        if sample_size > len(keys):
            raise ValueError(
                f"freeze.sample_size={sample_size} exceeds {len(keys)} valid keys "
                f"found under {root}."
            )
        import random
        rng = random.Random(int(fcfg.sample_seed))
        keys = sorted(rng.sample(keys, sample_size))

    header = [
        "# frozen annotation key index (scripts/preprocess/freeze_annot_index.py)",
        f"# root: {root}",
        f"# generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"# kept {len(keys)} keys; excluded {len(bad)} invalid files"
        + (f"; sampled from {len(keys) + len(bad)} valid via seed={fcfg.sample_seed}" if sample_size is not None else ""),
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text("\n".join(header + keys) + "\n")
    tmp.replace(out_path)
    _log.info("Wrote %d keys -> %s (%d excluded)", len(keys), out_path, len(bad))


if __name__ == "__main__":
    main()
