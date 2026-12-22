"""Extract annotated images from a WebDataset tar store into a CC3M-style tree.

The qwen3.6-35b CC3M annotations were generated from the ``cc3m-wds`` tars,
which are a DIFFERENT img2dataset download than the extracted
``cc3m/images/train`` tree: the stem→image mapping is incompatible (the same
9-digit stem names a different source image in each store). The annotated
images therefore need their own extracted tree; merging them into
``cc3m/images/train`` would silently corrupt both the qwen and the gpt-5.4
annotation pairings.

For every key in a frozen annotation index (see
``scripts/preprocess/freeze_annot_index.py``) this script pulls the matching
``<stem>.jpg`` / ``.txt`` / ``.json`` members out of the tars and writes them
to ``<out_root>/<stem[:5]>/`` — the same ``<shard>/<stem>`` layout the CC3M
loader and the annotation keys use.

Tars are streamed sequentially (member stems ascend globally across the
sorted tar list), so the pass early-stops once every wanted stem is found or
the stream moves past the largest wanted stem. ``overwrite=false`` skips
stems whose ``.jpg`` already exists, making a re-run a cheap resume. Stems
never found in the store are written to ``<out_root>/_missing_stems.txt`` and
reported — they are a data gap, not an error (``only_annotated`` filtering
drops them at load time).

Run (from project root):
    python scripts/preprocess/extract_wds_annotated.py               # full
    python scripts/preprocess/extract_wds_annotated.py extract.limit=50   # smoke
"""
from __future__ import annotations

import logging
import sys
import tarfile
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig

from util.path_config import setup

_log = logging.getLogger(__name__)


def _read_index_stems(index_path: Path) -> set[str]:
    """Stems (basename of each key) from a frozen key-index file."""
    if not index_path.is_file():
        raise FileNotFoundError(f"extract.key_index not found: {index_path}")
    stems = set()
    with open(index_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                stems.add(line.rsplit("/", 1)[-1])
    if not stems:
        raise ValueError(f"extract.key_index {index_path} contains no keys")
    return stems


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="extract_wds_annotated")
def main(cfg: DictConfig) -> None:
    setup(cfg)
    ecfg = cfg.extract
    wds_dir = Path(ecfg.wds_dir)
    out_root = Path(ecfg.out_root)
    suffixes = set(ecfg.suffixes)

    tars = sorted(wds_dir.glob(ecfg.tar_glob))
    if not tars:
        raise FileNotFoundError(f"No tars matching {ecfg.tar_glob!r} under {wds_dir}")

    stems = _read_index_stems(Path(ecfg.key_index))
    if ecfg.limit and ecfg.limit > 0:
        stems = set(sorted(stems)[: ecfg.limit])
    if not ecfg.overwrite:
        already = {s for s in stems if (out_root / s[:5] / f"{s}.jpg").is_file()}
        if already:
            _log.info("Resume: %d of %d stems already extracted, skipping them", len(already), len(stems))
        stems -= already
    if not stems:
        _log.info("Nothing to do — all stems already extracted.")
        return
    max_stem = max(stems)
    _log.info("Extracting %d stems (max %s) from %d tars -> %s", len(stems), max_stem, len(tars), out_root)

    n_files = 0
    # Per-stem set of suffixes still to extract; a stem is done when it empties.
    # (Members arrive as <stem>.jpg/.json/.txt in sequence, so removing the stem
    # on the first hit would skip its sidecars.)
    remaining: dict[str, set[str]] = {s: set(suffixes) for s in stems}
    for tar_path in tars:
        if not remaining:
            break
        past_max = False
        with tarfile.open(tar_path, "r|") as tf:
            for member in tf:
                name = Path(member.name)
                stem = name.stem
                if stem > max_stem:
                    past_max = True
                    break
                todo = remaining.get(stem)
                if todo is None or name.suffix not in todo:
                    continue
                payload = tf.extractfile(member)
                if payload is None:
                    continue
                dest_dir = out_root / stem[:5]
                dest_dir.mkdir(parents=True, exist_ok=True)
                (dest_dir / member.name).write_bytes(payload.read())
                n_files += 1
                todo.discard(name.suffix)
                if not todo:
                    del remaining[stem]
        _log.info("%s done: %d/%d stems extracted (%d files)",
                  tar_path.name, len(stems) - len(remaining), len(stems), n_files)
        if past_max:
            _log.info("Stream passed max wanted stem %s at %s — stopping.", max_stem, tar_path.name)
            break

    wanted = {s for s, todo in remaining.items() if ".jpg" in todo}
    if wanted:
        missing_file = out_root / "_missing_stems.txt"
        missing_file.parent.mkdir(parents=True, exist_ok=True)
        missing_file.write_text("\n".join(sorted(wanted)) + "\n")
        _log.warning(
            "%d stems were not found in the WDS store — written to %s. "
            "only_annotated filtering will drop them at load time.",
            len(wanted), missing_file,
        )
    _log.info("DONE: %d stems (%d files) extracted, %d missing.",
              len(stems) - len(remaining), n_files, len(wanted))


if __name__ == "__main__":
    main()
