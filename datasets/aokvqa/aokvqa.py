"""A-OKVQA dataset loader.

Annotations live under::

    <root>/annotations/aokvqa_v1p0_{split}.json

Images live under::

    <root>/images/{split}2017/{image_id:012d}.jpg

One record per image is returned.  All VQA questions for that image are
bundled as a list in ``meta["questions"]``.

Splits
------
* ``"train"``  — 17 056 questions over 16 540 images
* ``"val"``    — 1 145 questions over 1 122 images
* ``"test"``   — 6 702 questions over 6 030 images (no gold answers)

__getitem__ returns
-------------------
``(img, label, meta)`` where:

* ``img``   — PIL Image (RGB), transform applied if supplied
* ``label`` — always ``None``; A-OKVQA has no class taxonomy
* ``meta``  — dict with keys:

    image_path, image_name, class_name (always None),
    image_id (int), split (str),
    questions (list[dict]), each dict containing:

        question_id (str), question (str), choices (list[str]),
        correct_choice_idx (int | None), direct_answers (list[str] | None),
        difficult_direct_answer (bool | None), rationales (list[str] | None)

    Fields marked ``None`` are absent in the test split.

Future API-generated VQA
------------------------
Pass an ``api_annotations`` source keyed by ``str(image_id)`` (zero-padded
to 12 digits, the image filename stem).  The annotation will be attached to
``meta["api_annotation"]`` and ``meta["annotation"]`` as usual.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from datasets.base_dataset import BaseDataset

_VALID_SPLITS = ("train", "val", "test")


class AOKVQA(BaseDataset):
    """A-OKVQA: Augmented OK-VQA dataset loader.

    Args:
        root:   Directory containing ``annotations/`` and ``images/``
                (typically ``<data_root>/A-OKVQA``).
        split:  One of ``"train"``, ``"val"``, ``"test"``.
    """

    def __init__(self, root: str, split: str = "val", transform=None, **kwargs):
        if split not in _VALID_SPLITS:
            raise ValueError(
                f"Unknown A-OKVQA split {split!r}. Expected one of {_VALID_SPLITS}."
            )
        super().__init__(root=root, split=split, transform=transform, **kwargs)

    def _gather_samples(self) -> list[tuple[str, None, dict]]:
        root = Path(self.root)
        ann_file = root / "annotations" / f"aokvqa_v1p0_{self.split}.json"
        if not ann_file.exists():
            raise FileNotFoundError(f"A-OKVQA annotation file not found: {ann_file}")

        with ann_file.open() as f:
            records = json.load(f)

        img_dir = root / "images" / f"{self.split}2017"
        if not img_dir.is_dir():
            raise FileNotFoundError(f"A-OKVQA image directory not found: {img_dir}")

        grouped: dict[int, list[dict]] = defaultdict(list)
        for rec in records:
            grouped[rec["image_id"]].append({
                "question_id": rec["question_id"],
                "question": rec["question"],
                "choices": rec["choices"],
                "correct_choice_idx": rec.get("correct_choice_idx"),
                "direct_answers": rec.get("direct_answers"),
                "difficult_direct_answer": rec.get("difficult_direct_answer"),
                "rationales": rec.get("rationales"),
            })

        samples: list[tuple[str, None, dict]] = []
        for image_id in sorted(grouped):
            img_path = img_dir / f"{image_id:012d}.jpg"
            meta = {
                "image_id": image_id,
                "split": self.split,
                "questions": grouped[image_id],
            }
            samples.append((str(img_path), None, meta))

        return samples
