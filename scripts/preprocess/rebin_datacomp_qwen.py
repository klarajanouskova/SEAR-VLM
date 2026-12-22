"""Re-bin the live DataComp qwen object_parts store onto the recap-image keying.

The qwen3.6-35b ``datacomp_1b/object_parts`` store is laid out as
``<src_root>/<SHARD8>/<MEMBER9>.json`` (~776k files; ``SHARD8 == MEMBER9 // 10``,
so the shard dir is redundant). The recap-datacomp-1b-wds images — the SAME
underlying images, verified — live at
``recap-datacomp-1b-wds-extracted/train/<TAR5>/<MEMBER9>.jpg`` where each recap
tar holds a 10000-member range, i.e. ``TAR5 == MEMBER9 // 10000``.

The ``RecapDataComp`` loader (the CC3M loader over the extracted JPEG tree)
derives an annotation key ``"<prompt_name>/<img.parent.name>/<img.stem>"``, so a
recap image ``train/<TAR5>/<MEMBER9>.jpg`` with ``prompt_name=object_parts``
resolves to the key ``object_parts/<TAR5>/<MEMBER9>``. This script therefore
re-keys every qwen annotation to that layout, writing a FROZEN SNAPSHOT COPY
(``shutil.copy2`` — NOT a symlink, because the live store is not append-only and
files vanish) to ``<dst_root>/object_parts/<TAR5>/<MEMBER9>.json``.

Resume-safe / idempotent: a key whose destination already exists is skipped
(unless ``rebin.overwrite=true``). A ``_rebin_summary.json`` with copied/skipped/
error counts and a non-gating recap-image coverage hit-rate is written to
``dst_root``. Freeze the resulting tree with ``freeze_annot_index.py`` (walks
``dst_root``, strips ``.json`` → keys ``object_parts/<TAR5>/<MEMBER9>``).

Run (from project root):
    python scripts/preprocess/rebin_datacomp_qwen.py \\
        rebin.src_root='${path.data}/strap/raw/datacomp/object_parts' \\
        rebin.dst_root='${path.data}/strap/annots/datacomp'
"""
from __future__ import annotations

import json
import logging
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig

from util.path_config import setup

_log = logging.getLogger(__name__)


def recap_tar5(stem: str) -> str:
    """Recap tar bin for a qwen member stem: ``f"{int(stem) // 10000:05d}"``.

    Each recap tar holds a 10000-member range, so member ``000000050`` →
    ``"00000"``, ``003629650`` → ``"00362"``, ``000010002`` → ``"00001"``.
    """
    return f"{int(stem) // 10000:05d}"


def _iter_source_files(src_root: Path) -> Iterator[Path]:
    """Yield ``<src_root>/<SHARD8>/<MEMBER9>.json`` files (``_``-prefixed skipped)."""
    for p in src_root.rglob("*.json"):
        if p.name.startswith("_"):
            continue
        yield p


def rebin_store(
    *,
    src_root: Path,
    dst_root: Path,
    overwrite: bool = False,
    sample_size: int = 2000,
    rng: random.Random | None = None,
) -> tuple[dict, list[tuple[str, str]]]:
    """Copy every qwen annotation to ``<dst_root>/object_parts/<TAR5>/<stem>.json``.

    Returns ``(counts, reservoir)`` where ``counts`` holds source/copied/skipped/
    error totals and ``reservoir`` is a uniform random sample of ``(tar5, stem)``
    keys (for the recap-image coverage check).
    """
    if not src_root.is_dir():
        raise FileNotFoundError(f"rebin.src_root not found: {src_root}")
    rng = rng if rng is not None else random.Random(0)
    dst_op = dst_root / "object_parts"

    n_source = n_copied = n_skipped = n_errors = 0
    reservoir: list[tuple[str, str]] = []
    for src in _iter_source_files(src_root):
        n_source += 1
        stem = src.stem
        tar5 = recap_tar5(stem)
        # Reservoir sampling — a uniform sample without holding all 776k keys.
        if sample_size > 0:
            if len(reservoir) < sample_size:
                reservoir.append((tar5, stem))
            else:
                j = rng.randint(0, n_source - 1)
                if j < sample_size:
                    reservoir[j] = (tar5, stem)

        dst = dst_op / tar5 / src.name
        if dst.exists() and not overwrite:
            n_skipped += 1
        else:
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                n_copied += 1
            except OSError as exc:
                _log.warning("failed to copy %s -> %s: %s", src, dst, exc)
                n_errors += 1

        if n_source % 100_000 == 0:
            _log.info("%d scanned (%d copied, %d skipped, %d errors)",
                      n_source, n_copied, n_skipped, n_errors)

    counts = {
        "n_source_files": n_source,
        "n_copied": n_copied,
        "n_skipped_existing": n_skipped,
        "n_errors": n_errors,
    }
    return counts, reservoir


def sample_recap_coverage(
    *,
    reservoir: list[tuple[str, str]],
    recap_images_root: Path,
) -> dict:
    """Report the fraction of sampled keys whose recap image exists (NON-gating)."""
    if not reservoir:
        return {
            "coverage_sample": 0,
            "coverage_recap_hits": 0,
            "coverage_hit_rate": None,
            "recap_images_root": str(recap_images_root),
        }
    hits = sum(
        1 for tar5, stem in reservoir
        if (recap_images_root / tar5 / f"{stem}.jpg").is_file()
    )
    return {
        "coverage_sample": len(reservoir),
        "coverage_recap_hits": hits,
        "coverage_hit_rate": hits / len(reservoir),
        "recap_images_root": str(recap_images_root),
    }


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="rebin_datacomp_qwen")
def main(cfg: DictConfig) -> None:
    setup(cfg)
    rc = cfg.rebin
    src_root = Path(rc.src_root)
    dst_root = Path(rc.dst_root)
    if not src_root.is_dir():
        raise FileNotFoundError(f"rebin.src_root not found: {src_root}")

    _log.info("Re-binning qwen object_parts %s -> %s/object_parts", src_root, dst_root)
    counts, reservoir = rebin_store(
        src_root=src_root,
        dst_root=dst_root,
        overwrite=bool(rc.overwrite),
        sample_size=int(rc.coverage_sample),
    )
    coverage = sample_recap_coverage(
        reservoir=reservoir,
        recap_images_root=Path(rc.recap_images_root),
    )

    summary = {
        "src_root": str(src_root),
        "dst_root": str(dst_root),
        **counts,
        **coverage,
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": (
            "qwen3.6-35b datacomp_1b/object_parts re-keyed onto recap-datacomp "
            "image binning (TAR5 = MEMBER9 // 10000); frozen snapshot COPY of a "
            "non-append-only live store. Coverage is a non-gating report."
        ),
    }
    dst_root.mkdir(parents=True, exist_ok=True)
    (dst_root / "_rebin_summary.json").write_text(json.dumps(summary, indent=2))
    _log.info(
        "%d source files → %d copied, %d skipped, %d errors; recap coverage %s/%s (%s); summary at %s",
        counts["n_source_files"], counts["n_copied"], counts["n_skipped_existing"],
        counts["n_errors"], coverage["coverage_recap_hits"], coverage["coverage_sample"],
        coverage["coverage_hit_rate"], dst_root / "_rebin_summary.json",
    )


if __name__ == "__main__":
    main()
