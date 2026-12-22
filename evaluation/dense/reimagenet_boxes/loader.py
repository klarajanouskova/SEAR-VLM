"""ReImageNet box-level ground-truth loader — direct JSONL parsing.

``reannotation.jsonl`` (the ``vrg-prague/ReImageNet`` reannotation of the
ImageNet-1k val set, gated on HF) carries two annotation layers per row:
image-level ``reannotated_labels`` (already consumed by the whole-image
``test_reimagenet`` split, see ``datasets/imagenet/imagenet1k.py``) and
per-object ``bboxes``, each with its own ``labels`` list — occasionally 2-3
valid classes for the same physical box. This loader consumes the second
layer, feeding the generic ``region_recognition`` task (the same task COCO
and SACo-Gold already use) as a third dataset.

**KNOWN LIMITATIONS — read before interpreting results**: this loader (and the
``region_recognition`` task it feeds) can only ever credit a model with
"matched one of this box's admissible labels." It cannot answer "did the
model, across all boxes of one image, produce every one of that image's
``reannotated_labels``" — a box with 2 valid labels only lets the model get
credit for one of them, so full multi-label *image* coverage is **not**
validated here and remains unsolved / future work.

Filtering rules (verified directly against the released annotation file):

- ``-1`` is a "Not Sure" sentinel, not a class index — dropped from both the
  image-level and per-box label lists (mirrors ``imagenet1k.py``'s handling).
- A box left with zero labels after dropping ``-1`` (a pure "Not Sure" box,
  ~3,930 of ~99,534) carries no signal to score against and is excluded.
- Images with an empty (post-filter) ``reannotated_labels`` ("category N": no
  valid ImageNet label at all) are skipped entirely — verified redundant with
  the per-box rule above (every box in such an image already has ``-1`` as
  its only label) but kept as an explicit guard rather than an implicit
  side effect.
- ``group`` is not a cross-box merge key (verified: of 437 distinct non-null
  group ids, 436 have exactly one member) — ignored.
- ``crowd_flag`` boxes are included by default; pass ``exclude_crowd_boxes``
  (surfaced as a fail-fast, explicit bench-entry key — see
  ``conf/eval/dense_bench.yaml``) to drop them instead.

Coordinate convention: ``coordinates`` is pixel ``xyxy`` in the *original*
image's pixel space (ReImageNet ships no width/height per row, unlike
COCO/SACo-Gold's JSON), so this loader opens each image once to read its
size and normalises boxes to ``GTInstance.box_xywh_norm`` here.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image

from datasets.imagenet.imagenet1k import check_reimagenet_label_order
from datasets.imagenet.imagenet_prompts import get_imagenet_classnames
from datasets.sampling import stratified_subset_indices
from evaluation.dense.samples import EvalSample, GTInstance

_ONE_VALID_SPLIT = "test_reimagenet"


def _take(rows: list, limit: int, seed: int) -> list:
    """Deterministic shuffle-and-truncate (``limit < 0`` keeps everything)."""
    if limit is not None and limit >= 0 and len(rows) > limit:
        rng = random.Random(seed)
        rows = list(rows)
        rng.shuffle(rows)
        rows = rows[:limit]
    return rows


def equivalent_classes(root: Path, *, required: bool = False) -> dict[int, frozenset[int]]:
    """ImageNet-1k's genuinely duplicate class ids -> ``id -> its whole group``.

    ImageNet-1k contains ids that name the same thing, and ReImageNet enumerates
    them in ``ReImageNet/class_update_config.json`` under ``eq_classes`` (13
    groups: laptop=620/681, sunglasses=836/837, husky=248/250, corn=987/998, ...).
    Auditing all 50k images: of the
    3,468 labels the image-level annotation has that the box labels lack, **88.1%
    are exactly this** — a duplicate id equivalent to one already boxed.

    Ids not in any group map to their own singleton. A missing file is only
    tolerated when ``required=False`` (opportunistic use); a caller whose CONFIG
    asked for the expansion (``expand_equivalents: true``) must pass
    ``required=True`` so the request fails loudly instead of silently scoring
    without the duplicate-id credit it asked for (fail-fast: no hidden no-ops).
    """
    cfg_path = root / "class_update_config.json"
    if not cfg_path.is_file():
        if required:
            raise FileNotFoundError(
                f"expand_equivalents=true but the equivalence list is missing: "
                f"{cfg_path}. Download ReImageNet's class_update_config.json into "
                "the annotation directory (it ships with the reannotation), or "
                "set expand_equivalents=false to score box labels only."
            )
        return {}
    with open(cfg_path) as fh:
        groups = (json.load(fh).get("eq_classes") or {}).values()
    out: dict[int, frozenset[int]] = {}
    for group in groups:
        ids = frozenset(int(i) for i in group)
        for i in ids:
            out[i] = ids
    return out


def load_reimagenet_boxes(
    root: Path,
    images_root: Path,
    *,
    split: str,
    limit: int = 10,
    seed: int = 0,
    exclude_crowd_boxes: bool = False,
    min_distinct_classes: int = 0,
    expand_equivalents: bool = False,
    stratified: bool = False,
) -> tuple[list[EvalSample], list[str]]:
    """Load ReImageNet's per-box annotations as region-recognition GT.

    Args:
        root: ``<cfg.path.data>/ReImageNet`` (holds ``reannotation.jsonl``).
        images_root: the ImageNet-1k val image tree
            (``<cfg.path.data>/ImageNet/imagenet_pytorch/val``) that
            ``file_path`` resolves under — supplied explicitly by the bench
            entry rather than assumed (ReImageNet's images live in a different
            dataset tree than its annotations).
        split: must be ``"test_reimagenet"`` — ReImageNet reannotates only
            the ImageNet-1k validation set; there is no other split.
        limit / seed: deterministic subset (``limit < 0`` keeps everything).
        exclude_crowd_boxes: drop boxes with ``crowd_flag`` set.
        min_distinct_classes: keep only images with at least this many distinct
            NON-CROWD primary box classes (the detect->refine hard multi-class
            subset — images a single global embedding cannot address). ``0`` (the
            default) keeps everything.
        expand_equivalents: also credit ImageNet's duplicate-id siblings — a box
            labelled 620 ("laptop computer") admits 681 ("notebook computer") too
            (see :func:`equivalent_classes`). ``False`` (the default) credits only
            the box's own annotated labels.
        stratified: draw the ``limit`` subset CLASS-STRATIFIED (over each image's
            representative primary class — the smallest box label, matching the
            ``min_distinct_classes`` key) rather than a seeded shuffle-truncate.
            Used for the non-hard (``min_distinct_classes=0``) ReImageNet-whole
            precompute subset, so a random 5k is balanced across classes rather
            than at the mercy of the raw class frequencies. ``False`` (the
            default) keeps the seeded shuffle-truncate — see
            ``feedback_stratified_sampling``.

    Returns:
        ``(samples, category_names)`` — ``category_names`` is the full
        1000-class ImageNet vocabulary (index-aligned with the box label
        indices, verified by ``imagenet1k.py``'s
        ``_verify_reimagenet_label_order``), used as every sample's candidate
        set via ``EvalSample.candidate_labels``'s fixed-vocabulary branch
        (the same path COCO's 80-class vocabulary already exercises).
    """
    if split != _ONE_VALID_SPLIT:
        raise ValueError(
            f"ReImageNet has exactly one split, {_ONE_VALID_SPLIT!r}; got {split!r}"
        )
    ann_path = root / "reannotation.jsonl"
    if not ann_path.is_file():
        raise FileNotFoundError(f"ReImageNet reannotation file not found: {ann_path}")

    # Fail fast if the box label indices are not aligned with our classname order
    # (the same check the whole-image test_reimagenet split runs) — a silent
    # misalignment would score every box against the wrong class.
    label_names_path = root / "label_names.json"
    if not label_names_path.is_file():
        raise FileNotFoundError(f"ReImageNet label_names.json not found: {label_names_path}")
    with open(label_names_path) as fh:
        check_reimagenet_label_order(json.load(fh), source_path=label_names_path)

    classnames = get_imagenet_classnames("categories")
    equivalents = equivalent_classes(root, required=True) if expand_equivalents else {}

    def _admissible_names(label_ids: list[int]) -> list[int]:
        """Box label ids -> admissible ids, order-preserving, deduped. With
        ``expand_equivalents`` each id also drags in its whole eq-class group."""
        out: list[int] = []
        for i in label_ids:
            for j in ([i] if not equivalents else sorted(equivalents.get(i, {i}))):
                if j not in out:
                    out.append(j)
        return out

    rows = []
    with open(ann_path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"ReImageNet reannotation file has no rows: {ann_path}")

    def _qualifies(row: dict) -> bool:
        """Row-level filter, applied BEFORE the subset draw so ``limit`` counts
        images that actually qualify. Drawing first and filtering after would
        silently shrink the subset by the filter's pass rate — at
        ``min_distinct_classes=2`` (~29% of rows) a ``limit=300`` eval would
        quietly become ~88 images. Labels-only: no image is opened here.
        """
        if not any(int(x) >= 0 for x in row["reannotated_labels"]):
            return False  # category N: no valid ImageNet label for this image
        distinct_non_crowd: set[int] = set()
        any_box = False
        for box in row["bboxes"]:
            if exclude_crowd_boxes and box.get("crowd_flag"):
                continue
            labels = [int(x) for x in box["labels"] if int(x) >= 0]
            if not labels:
                continue  # pure "Not Sure" box
            any_box = True
            if not box.get("crowd_flag"):
                # min = the sorted-set primary the instance loop below uses.
                distinct_non_crowd.add(min(labels))
        return any_box and len(distinct_non_crowd) >= min_distinct_classes

    def _primary(row: dict) -> int:
        """Per-image stratification key: the smallest primary (min box label)
        across the image's boxes — one well-defined class for ReImageNet's
        multi-label boxes, mirroring ``_qualifies``' primary key."""
        return min(
            min(int(x) for x in box["labels"] if int(x) >= 0)
            for box in row["bboxes"]
            if any(int(x) >= 0 for x in box["labels"])
        )

    qualifying = [r for r in rows if _qualifies(r)]
    if stratified and 0 <= limit < len(qualifying):
        keep = stratified_subset_indices([_primary(r) for r in qualifying], limit, seed)
        chosen = [qualifying[i] for i in keep]
    else:
        chosen = _take(qualifying, limit, seed)

    samples: list[EvalSample] = []
    for row in chosen:
        image_labels = {int(x) for x in row["reannotated_labels"] if int(x) >= 0}
        if not image_labels:
            continue  # category N: no valid ImageNet label for this image

        raw_boxes = [
            box for box in row["bboxes"]
            if not (exclude_crowd_boxes and box.get("crowd_flag"))
        ]
        if not raw_boxes:
            continue
        image_path = str(images_root / row["file_path"])
        w, h = Image.open(image_path).size

        instances: list[GTInstance] = []
        for box in raw_boxes:
            box_labels = sorted({int(x) for x in box["labels"] if int(x) >= 0})
            if not box_labels:
                continue  # pure "Not Sure" box
            names = [classnames[i] for i in _admissible_names(box_labels)]
            crowd = bool(box.get("crowd_flag", False))
            x0, y0, x1, y1 = box["coordinates"]
            instances.append(
                GTInstance(
                    label=names[0],
                    extra_labels=names[1:],
                    box_xywh_norm=(x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h),
                    mask=None,
                    iscrowd=crowd,
                )
            )
        if not instances:
            continue
        # min_distinct_classes (the detect->refine hard subset) was enforced by
        # _qualifies BEFORE the subset draw — see its docstring; no re-check here.

        samples.append(
            EvalSample(
                image_id=row["file_path"],
                image_path=image_path,
                width=w,
                height=h,
                instances=instances,
            )
        )

    return samples, classnames
