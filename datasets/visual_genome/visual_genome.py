"""Visual Genome image dataset loader.

Images live under two flat subfolders::

    <root>/VG_100K/    64 346 images   (high numeric IDs, e.g. 107899.jpg)
    <root>/VG_100K_2/  43 903 images   (lower numeric IDs, e.g. 1000.jpg)

IDs do not overlap across the two folders.

Splits
------
``split`` selects which subfolder(s) to load:

* ``"VG_100K"``  — first subfolder only
* ``"VG_100K_2"`` — second subfolder only
* ``"all"``       — both (default)

There are no official train/val/test partitions.

Annotation key
--------------
API annotations are stored under a parallel tree whose structure mirrors
the image subfolders::

    <api_annotations_root>/VG_100K/objects_parts_structured/107899.json
    <api_annotations_root>/VG_100K_2/objects_parts_structured/1000.json

``ApiAnnotationSource`` scanned from ``<api_annotations_root>`` produces
keys of the form ``VG_100K_2/objects_parts_structured/1000``.  The
``_annotation_key`` override below generates exactly that form so the
lookup succeeds without any data restructuring.

__getitem__ returns
-------------------
``(img, label, meta)`` where:

* ``img``        — PIL Image (RGB), transform applied if supplied
* ``label``      — always ``None``; VG has no class taxonomy
* ``meta``       — dict with keys:
    image_path, image_name, class_name (always None)
"""
from __future__ import annotations

from pathlib import Path

from datasets.base_dataset import BaseDataset

_SUBFOLDERS = ("VG_100K", "VG_100K_2")


class VisualGenome(BaseDataset):
    """Visual Genome image loader.

    Args:
        root:        Directory containing the ``VG_100K`` and ``VG_100K_2``
                     subfolders (typically ``<data_root>/visual_genome/images``).
        split:       Which subfolder(s) to load: ``"VG_100K"``, ``"VG_100K_2"``,
                     or ``"all"`` (default).
        prompt_name: Prompt subdirectory name embedded in the annotation key,
                     e.g. ``"objects_parts_structured"`` (default).  This must
                     match the directory name used when the annotation files
                     were generated so that ``_annotation_key`` produces the
                     correct lookup path.
    """

    def __init__(
        self,
        root: str,
        split: str = "all",
        transform=None,
        prompt_name: str = "objects_parts_structured",
        **kwargs,
    ):
        if split not in (*_SUBFOLDERS, "all"):
            raise ValueError(
                f"Unknown Visual Genome split {split!r}. "
                f"Expected one of {_SUBFOLDERS} or 'all'."
            )
        self._prompt_name = prompt_name
        super().__init__(root=root, split=split, transform=transform, **kwargs)

    def _verify_annotation_coverage(self) -> None:
        """Catch silent ``prompt_name`` mismatches.

        Overrides :meth:`BaseDataset._verify_annotation_coverage` (called from
        ``BaseDataset.__init__``) with a VG-specific check: VG annotation keys
        all contain ``/<prompt_name>/`` as their middle component, so if no
        indexed key matches that marker, the configured ``prompt_name`` is wrong
        (or the annotation root is).  Raising here is clearer than silently
        producing 0% coverage downstream.

        ``BaseDataset.__init__`` runs this *before* any ``only_annotated``
        filtering, and it checks the source's ``annotated_keys`` directly — so
        the ``prompt_name`` diagnostic fires regardless of ``only_annotated``.
        """
        if self._api_annotations is None:
            return
        keys = self._api_annotations.annotated_keys
        if not keys:
            return
        marker = f"/{self._prompt_name}/"
        if not any(marker in k for k in keys):
            raise ValueError(
                f"VisualGenome: no annotation key contains '/{self._prompt_name}/'. "
                f"Indexed {len(keys)} keys; sample: {next(iter(keys))!r}. "
                f"Likely cause: prompt_name does not match the annotation subdirectory on disk."
            )

    def _gather_samples(self) -> list[tuple[str, None]]:
        root = Path(self.root)
        folders = (
            [root / sf for sf in _SUBFOLDERS]
            if self.split == "all"
            else [root / self.split]
        )
        samples: list[tuple[str, None]] = []
        for folder in folders:
            if not folder.is_dir():
                raise FileNotFoundError(
                    f"Visual Genome image folder not found: {folder}"
                )
            for p in sorted(folder.glob("*.jpg")):
                samples.append((str(p), None))
        return samples

    def _annotation_key(self, img_path: str) -> str:
        """Key matching the parallel API-annotation tree.

        e.g. ``.../VG_100K_2/1000.jpg`` → ``VG_100K_2/<prompt_name>/1000``
        """
        p = Path(img_path)
        return f"{p.parent.name}/{self._prompt_name}/{p.stem}"
