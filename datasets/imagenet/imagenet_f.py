"""ImageNet-F (Free-Grained Hierarchical Recognition) loader.

Reads the official FreeGrainLearning split lists (``imagenet-F-{val,train}.txt``)
and resolves each image against the existing ImageNet 2012 tree. No images are
downloaded — ImageNet-F is a 505-class subset of ImageNet-1k, so the images are
exactly the ones ``ImageNet1k`` already uses.

Layout: the split lists live in their own writable ``dataset_folder``
(``ImageNetF``) — ``<root>/imagenet-F-<split>.txt`` — because the shared
``ImageNet`` folder is frequently a read-only symlink. Images are resolved from
the sibling ImageNet folder: ``<root>/../<imagenet_folder>/imagenet_pytorch/
{train,val}/<wnid>/<file>.JPEG`` (``imagenet_folder`` defaults to ``ImageNet``).

Sample tuples are ``(image_path, fine_label, extra_meta)``:

* ``fine_label`` — the FreeGrain fine class id (0–504), used as the default
  integer label so the loader behaves like a flat classifier.
* ``extra_meta`` — carries the full 3-level supervision: ``basic_label`` /
  ``subord_label`` / ``fine_label`` (+ names), the source ``wnid``, and
  ``given_label`` for the train split (the free-grained training signal).

The split list itself is NOT bundled here: obtain the official
``imagenet-F-<split>.txt`` from the FreeGrainLearning release and place it at
``<root>/imagenet-F-<split>.txt`` (``<root>`` = the ``ImageNetF`` dataset folder).
Each row is ``<rel_path> <basic_id> <subord_id> <fine_id> [given_id]``. The
id→name dictionaries (``imagenet-3L-id_*_dic.json``) DO ship, under
``hierarchy_data/freegrain/``.
"""
from __future__ import annotations

import json
from pathlib import Path

from datasets.base_dataset import BaseDataset

_FREEGRAIN_DIR = Path(__file__).parent / "hierarchy_data" / "freegrain"
_BASIC_DIC = _FREEGRAIN_DIR / "imagenet-3L-id_basic_dic.json"
_SUBORD_DIC = _FREEGRAIN_DIR / "imagenet-3L-id_subord_dic.json"
_FINE_DIC = _FREEGRAIN_DIR / "imagenet-3L-id_finegrained_dic.json"

_SUPPORTED_SPLITS = ("val", "train")


def _load_id_name(path: Path) -> dict[int, str]:
    raw = json.loads(Path(path).read_text())
    return {int(k): str(v) for k, v in raw.items()}


class ImageNetF(BaseDataset):
    """ImageNet-F: 505-class, 3-level subset of ImageNet-1k.

    Args:
        imagenet_folder: name of the sibling folder (under the data root) that
            holds the ImageNet 2012 ``imagenet_pytorch`` tree. Defaults to
            ``"ImageNet"``.
        split_file: optional explicit path to the split list (used by tests);
            defaults to ``<root>/imagenet-F-<split>.txt``.
        + everything BaseDataset accepts (root, split, transform,
          api_annotations, only_annotated).
    """

    def __init__(
        self,
        *,
        imagenet_folder: str = "ImageNet",
        split_file: str | None = None,
        **base_kwargs,
    ):
        split = base_kwargs.get("split")
        if split not in _SUPPORTED_SPLITS:
            raise ValueError(
                f"ImageNetF supports splits {_SUPPORTED_SPLITS}; got {split!r}."
            )
        root = Path(base_kwargs["root"])
        self._imagenet_folder = imagenet_folder
        self._split_file = (
            Path(split_file) if split_file
            else root / f"imagenet-F-{split}.txt"
        )
        if not self._split_file.exists():
            raise FileNotFoundError(
                f"ImageNet-F split file not found at {self._split_file}. Place the "
                f"official FreeGrainLearning `imagenet-F-{split}.txt` list there "
                f"(the images themselves are reused from the existing ImageNet tree "
                f"and are not downloaded)."
            )
        self.basic_names = _load_id_name(_BASIC_DIC)
        self.subord_names = _load_id_name(_SUBORD_DIC)
        self.fine_names = _load_id_name(_FINE_DIC)
        # categories: fine_id -> display name (used by _get_metadata, like ImageNet1k).
        self.categories = self.fine_names
        self.n_classes = len(self.fine_names)  # 505
        super().__init__(**base_kwargs)

    def _gather_samples(self) -> list[tuple[str, int, dict]]:
        img_root = Path(self.root).parent / self._imagenet_folder / "imagenet_pytorch"
        if not img_root.is_dir():
            raise FileNotFoundError(
                f"ImageNet image tree not found at {img_root}. ImageNet-F reuses "
                f"the existing ImageNet 2012 images; expected a sibling "
                f"{self._imagenet_folder!r} folder with the imagenet_pytorch layout."
            )
        out: list[tuple[str, int, dict]] = []
        for line in self._split_file.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            rel = parts[0]
            basic, subord, fine = int(parts[1]), int(parts[2]), int(parts[3])
            given = int(parts[4]) if len(parts) >= 5 else None
            wnid = Path(rel).parent.name   # <split>/<wnid>/<file> -> <wnid>, robust to prefix
            path = img_root / rel
            if not path.exists():
                raise FileNotFoundError(
                    f"ImageNet-F image missing: {path} "
                    f"(referenced by {self._split_file.name}). Expected the "
                    f"standard imagenet_pytorch/{{train,val}} layout."
                )
            meta = {
                "wnid": wnid,
                "basic_label": basic,
                "subord_label": subord,
                "fine_label": fine,
                "basic_name": self.basic_names.get(basic),
                "subord_name": self.subord_names.get(subord),
                "fine_name": self.fine_names.get(fine),
            }
            if given is not None:
                meta["given_label"] = given
            out.append((str(path), fine, meta))
        if not out:
            raise RuntimeError(
                f"ImageNetF gathered 0 samples from {self._split_file}."
            )
        return out

    def _get_metadata(self, img_path, img_size, label):
        meta = super()._get_metadata(img_path, img_size, label)
        labels = label if isinstance(label, list) else [label]
        meta["class_name"] = " / ".join(self.categories.get(int(l), "?") for l in labels)
        return meta

    _LEVELS = ("basic", "subord", "fine")

    @property
    def levels(self) -> tuple[str, ...]:
        """Hierarchy levels this dataset exposes (coarse→fine display order is
        chosen by the consumer). Uniform with ``ImageNetHier.levels`` so the
        per-level eval can read ``dataset.levels`` regardless of dataset."""
        return self._LEVELS

    def level_labels(self, level: str) -> list[int]:
        """Per-image integer label at ``level`` (basic/subord/fine), aligned
        with ``self.paths`` / ``self.labels`` (loader order)."""
        if level not in self._LEVELS:
            raise ValueError(f"level must be one of {self._LEVELS}; got {level!r}.")
        key = f"{level}_label"
        return [int(m[key]) for m in self._sample_meta]

    def level_names(self, level: str) -> dict[int, str]:
        """``{id: display_name}`` vocabulary at ``level`` (the FreeGrain dic)."""
        if level not in self._LEVELS:
            raise ValueError(f"level must be one of {self._LEVELS}; got {level!r}.")
        return {"basic": self.basic_names,
                "subord": self.subord_names,
                "fine": self.fine_names}[level]
