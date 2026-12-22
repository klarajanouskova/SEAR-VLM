"""ImageNet val re-labelled to MULTIPLE coarse named-split levels at once.

Built for the per-level zero-shot eval (``evaluation/tasks/hierarchy.py``,
run via ``scripts/eval/run.py task=hierarchy``): the FULL ImageNet val is
gathered once (so the eval encodes each model's images once), and every
requested named split is exposed as a level via :meth:`level_names` /
:meth:`level_labels` — mirroring ``ImageNetF``'s interface.

A leaf wnid not covered by a level gets label ``ORPHAN`` (``-1``); the eval masks
those out when scoring that level (WordNet coarse levels drop a few leaves, and
BREEDS splits cover only a curated subset of leaves by design).

Used for two dataset configs that differ only in their ``levels`` list:
``imagenet_hier`` (WordNet levels) and ``breeds`` (BREEDS superclass tasks).
"""
from __future__ import annotations

from pathlib import Path

from datasets.base_dataset import BaseDataset
from datasets.imagenet.hierarchy_data.custom_levels import load_named_split
from datasets.imagenet.imagenet1k import IMG_EXTENSIONS

_HIER_DIR = Path(__file__).parent / "hierarchy_data" / "named_splits"
# Same definition of "an ImageNet image" as ImageNet1k — a private extension
# set here would make the two loaders disagree on the val sample set.
_IMG_EXTS = frozenset(IMG_EXTENSIONS)
ORPHAN = -1


class ImageNetHier(BaseDataset):
    """ImageNet val with per-image labels at several coarse named-split levels.

    Args:
        levels: ordered list of named-split names (e.g. ``["fine", "level_3",
            "very_coarse"]``); each resolves to
            ``hierarchy_data/named_splits/<level>.yaml``.
        named_splits_dir: optional override of the named-splits directory (tests).
        + everything BaseDataset accepts (root, split, transform, ...). ``split``
          must be ``"test"`` (the official ImageNet val).
    """

    def __init__(self, *, levels, named_splits_dir: str | None = None, **base_kwargs):
        if base_kwargs.get("split") != "test":
            raise ValueError(
                f"ImageNetHier only supports split='test' (ImageNet val); "
                f"got {base_kwargs.get('split')!r}."
            )
        if not levels:
            raise ValueError("ImageNetHier requires a non-empty `levels` list.")
        self._levels = tuple(levels)
        d = Path(named_splits_dir) if named_splits_dir else _HIER_DIR
        self._splits = {}
        for level in self._levels:
            p = d / f"{level}.yaml"
            if not p.exists():
                raise FileNotFoundError(
                    f"Named split {level!r} not found at {p}. Available: "
                    f"{sorted(q.stem for q in d.glob('*.yaml'))}."
                )
            self._splits[level] = load_named_split(p)
        super().__init__(**base_kwargs)

    def _gather_samples(self) -> list[tuple[str, int, dict]]:
        val_dir = Path(self.root) / "imagenet_pytorch" / "val"
        if not val_dir.is_dir():
            raise FileNotFoundError(
                f"ImageNet val tree not found at {val_dir}. ImageNetHier expects the "
                f"standard imagenet_pytorch/val/<wnid>/*.JPEG layout."
            )
        wnids = sorted(p.name for p in val_dir.iterdir() if p.is_dir())
        wnid_to_idx = {w: i for i, w in enumerate(wnids)}
        out: list[tuple[str, int, dict]] = []
        for w in wnids:
            for img in sorted((val_dir / w).iterdir()):
                if img.suffix.lower() in _IMG_EXTS:
                    out.append((str(img), wnid_to_idx[w], {"wnid": w}))
        if not out:
            raise RuntimeError(f"ImageNetHier gathered 0 samples under {val_dir}.")
        return out

    @property
    def levels(self) -> tuple[str, ...]:
        return self._levels

    def level_names(self, level: str) -> dict[int, str]:
        """``{coarse_idx: display_name}`` for ``level`` (keys are contiguous 0..K-1)."""
        if level not in self._splits:
            raise ValueError(f"level must be one of {self._levels}; got {level!r}.")
        return dict(enumerate(self._splits[level].classnames))

    def level_labels(self, level: str) -> list[int]:
        """Per-image coarse label at ``level`` (``ORPHAN`` = -1 if the image's leaf
        is not covered), aligned with ``self.paths`` (loader order)."""
        if level not in self._splits:
            raise ValueError(f"level must be one of {self._levels}; got {level!r}.")
        leaf_to_idx = self._splits[level].leaf_to_coarse_idx
        return [leaf_to_idx.get(m["wnid"], ORPHAN) for m in self._sample_meta]
