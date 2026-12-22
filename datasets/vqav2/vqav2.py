"""VQA v2.0 dataset loader.

Questions live under::

    <root>/questions/v2_OpenEnded_mscoco_{split_tag}_questions.json

Annotations (train and val only) live under::

    <root>/annotations/v2_mscoco_{split_tag}_annotations.json

Images live under::

    <root>/images/{img_dir}/COCO_{img_dir}_{image_id:012d}.jpg

One record per image is returned.  All VQA questions for that image are
bundled as a list in ``meta["questions"]``.

Splits
------
======== ============ =========== ========== =======================
Split    Questions    Annotations Images     Image dir
======== ============ =========== ========== =======================
train    443 757      443 757     82 783     train2014
val      214 354      214 354     40 504     val2014
test     447 793      —           81 434     test2015
test-dev 107 394      —           subset of test2015
======== ============ =========== ========== =======================

__getitem__ returns
-------------------
``(img, label, meta)`` where:

* ``img``   — PIL Image (RGB), transform applied if supplied
* ``label`` — always ``None``; VQAv2 has no class taxonomy
* ``meta``  — dict with keys:

    image_path, image_name, class_name (always None),
    image_id (int), split (str),
    questions (list[dict]), each dict containing:

        question_id (int), question (str),
        multiple_choice_answer (str | None), answers (list[dict] | None),
        answer_type (str | None), question_type (str | None)

    Fields marked ``None`` are absent in the test / test-dev splits
    (no ground-truth annotations released).

Future API-generated VQA
------------------------
Pass an ``api_annotations`` source keyed by the image filename stem
(``COCO_{img_dir}_{image_id:012d}``).  The annotation will be attached to
``meta["api_annotation"]`` and ``meta["annotation"]`` as usual.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from datasets.base_dataset import BaseDataset

# Maps split name → (question file tag, annotation file tag | None, image dir)
_SPLIT_MAP: dict[str, tuple[str, str | None, str]] = {
    "train":    ("train2014",    "train2014",    "train2014"),
    "val":      ("val2014",      "val2014",      "val2014"),
    "test":     ("test2015",     None,            "test2015"),
    "test-dev": ("test-dev2015", None,            "test2015"),
}


class VQAv2(BaseDataset):
    """VQA v2.0 dataset loader.

    Args:
        root:   Directory containing ``questions/``, ``annotations/``, and
                ``images/`` (typically ``<data_root>/VQAv2``).
        split:  One of ``"train"``, ``"val"``, ``"test"``, ``"test-dev"``.
    """

    def __init__(self, root: str, split: str = "val", transform=None, **kwargs):
        if split not in _SPLIT_MAP:
            raise ValueError(
                f"Unknown VQAv2 split {split!r}. "
                f"Expected one of {sorted(_SPLIT_MAP)}."
            )
        super().__init__(root=root, split=split, transform=transform, **kwargs)

    def _gather_samples(self) -> list[tuple[str, None, dict]]:
        root = Path(self.root)
        q_tag, ann_tag, img_dir_name = _SPLIT_MAP[self.split]

        q_file = root / "questions" / f"v2_OpenEnded_mscoco_{q_tag}_questions.json"
        if not q_file.exists():
            raise FileNotFoundError(f"VQAv2 questions file not found: {q_file}")

        with q_file.open() as f:
            questions = json.load(f)["questions"]

        annotations_by_qid: dict[int, dict] = {}
        if ann_tag is not None:
            ann_file = root / "annotations" / f"v2_mscoco_{ann_tag}_annotations.json"
            if not ann_file.exists():
                raise FileNotFoundError(f"VQAv2 annotations file not found: {ann_file}")
            with ann_file.open() as f:
                for ann in json.load(f)["annotations"]:
                    annotations_by_qid[ann["question_id"]] = ann

        img_dir = root / "images" / img_dir_name
        if not img_dir.is_dir():
            raise FileNotFoundError(f"VQAv2 image directory not found: {img_dir}")

        grouped: dict[int, list[dict]] = defaultdict(list)
        for q in questions:
            image_id = q["image_id"]
            ann = annotations_by_qid.get(q["question_id"])
            grouped[image_id].append({
                "question_id": q["question_id"],
                "question": q["question"],
                "multiple_choice_answer": ann["multiple_choice_answer"] if ann else None,
                "answers": ann["answers"] if ann else None,
                "answer_type": ann["answer_type"] if ann else None,
                "question_type": ann["question_type"] if ann else None,
            })

        samples: list[tuple[str, None, dict]] = []
        prefix = f"COCO_{img_dir_name}_"
        for image_id in sorted(grouped):
            img_path = img_dir / f"{prefix}{image_id:012d}.jpg"
            meta = {
                "image_id": image_id,
                "split": self.split,
                "questions": grouped[image_id],
            }
            samples.append((str(img_path), None, meta))

        return samples
