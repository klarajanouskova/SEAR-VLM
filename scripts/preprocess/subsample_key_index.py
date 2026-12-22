"""Deterministically subsample a frozen annotation key index.

Reads a freeze_annot_index-format index (one key per line, optional ``#``
header comment lines — see scripts/preprocess/freeze_annot_index.py), draws
exactly ``n`` keys with ``random.Random(seed)`` over the SORTED key list (so
the draw is independent of input ordering), and writes a new frozen index.
Fail-fast: refuses short inputs and existing outputs. Prints sha256 of the
output for provenance records.

Run (from project root):
    python scripts/preprocess/subsample_key_index.py \\
        index='${path.data}/strap/indexes/<full_cc3m_qwen_index>.frozen.txt' \\
        out='${path.data}/strap/indexes/cc3m_qwen_aaai_1m.frozen.txt' \\
        n=1000000 seed=0
"""
from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig

from util.path_config import setup


def run_subsample(index: str, out: str, n: int, seed: int) -> Path:
    src, dst = Path(index), Path(out)
    # freeze_annot_index.py-format indexes prepend '#' header comment lines
    # (root/generated/kept-count metadata) ahead of the one-key-per-line body;
    # those must never be treated as keys, only real, non-blank lines are.
    keys = sorted({
        k for k in src.read_text().splitlines()
        if k.strip() and not k.startswith("#")
    })
    if len(keys) < n:
        raise ValueError(f"index {src} has {len(keys)} keys < requested n={n}")
    if dst.exists():
        raise ValueError(f"refusing to overwrite existing frozen index {dst}")
    picked = sorted(random.Random(seed).sample(keys, n))
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Atomic write: stage to a sibling temp file, then rename into place.
    # A kill mid-write (e.g. a job timeout) leaves only the temp file, never
    # a truncated dst -- mirrors the pattern in freeze_annot_index.py.
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_text("\n".join(picked) + "\n")
    tmp.replace(dst)
    digest = hashlib.sha256(dst.read_bytes()).hexdigest()
    print(f"wrote {n} keys -> {dst}\nsha256 {digest}")
    return dst


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="subsample_key_index")
def main(cfg: DictConfig) -> None:
    setup(cfg)  # loads cfg.path, so ``${path.data}`` in index=/out= resolves
    run_subsample(index=cfg.index, out=cfg.out, n=int(cfg.n), seed=int(cfg.seed))


if __name__ == "__main__":
    main()
