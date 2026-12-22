"""SACo-Gold dataset wrapper.

SACo-Gold is a benchmark for promptable concept segmentation (PCS): each
sample is an (image, noun-phrase) pair, with exhaustive instance masks for
all object instances matching the phrase. Released by Meta alongside SAM 3.

- Card: https://huggingface.co/datasets/facebook/SACo-Gold
- README / eval scripts: https://github.com/facebookresearch/sam3/tree/main/scripts/eval/gold

The HuggingFace repo only ships the COCO-format JSON annotations. Images
must be obtained separately:
  - 6 of 7 domains use MetaCLIP images (Roboflow)
  - the ``sa1b`` domain uses SA-1B images (Roboflow or
    https://ai.meta.com/datasets/segment-anything-downloads/, file
    ``sa_co_gold.tar``)

See ``docs/datasets.md`` for the download sources.

The benchmark has 7 annotation domains, each independently annotated by
3 human annotators (a/b/c) — so 21 JSON files total. Splits in this
wrapper are encoded as ``"<domain>_<a|b|c>"`` (e.g. ``"metaclip_a"``,
``"fg_sports_equipment_c"``).

Sample format (BaseDataset interface):

    img, label, meta

where ``label`` is binary (1 = positive NP / concept present,
0 = negative NP / concept absent) and ``meta`` carries the noun phrase,
bounding boxes, RLE masks, and exhaustiveness flags.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets.base_dataset import BaseDataset


DOMAINS: tuple[str, ...] = (
    "metaclip",
    "sa1b",
    "attributes",
    "crowded",
    "wiki_common",
    "fg_food",
    "fg_sports_equipment",
)
ANNOTATORS: tuple[str, ...] = ("a", "b", "c")

# Domains whose images come from the MetaCLIP source. The remaining domain
# (``sa1b``) uses SA-1B images.
_METACLIP_DOMAINS: frozenset[str] = frozenset(DOMAINS) - {"sa1b"}

SPLITS: tuple[str, ...] = tuple(f"{d}_{a}" for d in DOMAINS for a in ANNOTATORS)


def _annotation_filename(domain: str, annotator: str) -> str:
    return f"gold_{domain}_merged_{annotator}_release_test.json"


class SACoGold(BaseDataset):
    """SACo-Gold benchmark wrapper.

    Args:
        annotations_dir: Override for the JSON annotations directory.
            Defaults to ``<root>/annotations``.
        images_metaclip_dir: Override for the MetaCLIP image root.
            Defaults to ``<root>/images_metaclip``.
        images_sa1b_dir: Override for the SA-1B image root.
            Defaults to ``<root>/images_sa1b``.
        **base_kwargs: forwarded to ``BaseDataset`` (``root``, ``split``,
            ``transform``).
    """

    DOMAINS = DOMAINS
    ANNOTATORS = ANNOTATORS
    SPLITS = SPLITS

    def __init__(
        self,
        annotations_dir: str | Path | None = None,
        images_metaclip_dir: str | Path | None = None,
        images_sa1b_dir: str | Path | None = None,
        **base_kwargs,
    ):
        self.domain, self.annotator = self._parse_split(base_kwargs["split"])

        root = Path(base_kwargs["root"])
        self.annotations_dir = (
            Path(annotations_dir) if annotations_dir is not None else root / "annotations"
        )
        self.images_metaclip_dir = (
            Path(images_metaclip_dir)
            if images_metaclip_dir is not None
            else root / "images_metaclip"
        )
        self.images_sa1b_dir = (
            Path(images_sa1b_dir) if images_sa1b_dir is not None else root / "images_sa1b"
        )

        self.images_dir = (
            self.images_metaclip_dir if self.domain in _METACLIP_DOMAINS else self.images_sa1b_dir
        )

        self.json_path = self.annotations_dir / _annotation_filename(self.domain, self.annotator)
        if not self.json_path.is_file():
            raise FileNotFoundError(
                f"SACo-Gold annotation file not found: {self.json_path}. "
                "See docs/datasets.md for the download sources."
            )

        with open(self.json_path) as f:
            coco: dict[str, Any] = json.load(f)
        self._image_entries_by_id: dict[int, dict] = {e["id"]: e for e in coco["images"]}
        self._anns_by_image_id: dict[int, list[dict]] = {}
        for ann in coco.get("annotations", []):
            self._anns_by_image_id.setdefault(ann["image_id"], []).append(ann)
        self._ordered_image_ids: list[int] = [e["id"] for e in coco["images"]]

        super().__init__(**base_kwargs)

    @classmethod
    def _parse_split(cls, split: str) -> tuple[str, str]:
        if not isinstance(split, str) or not split.endswith(("_a", "_b", "_c")):
            raise ValueError(
                f"SACo-Gold split must be '<domain>_<a|b|c>'; got {split!r}. "
                f"Available domains: {list(cls.DOMAINS)}."
            )
        domain, annotator = split[:-2], split[-1]
        if domain not in cls.DOMAINS:
            raise ValueError(
                f"Unknown SACo-Gold domain {domain!r}. Available: {list(cls.DOMAINS)}."
            )
        return domain, annotator

    def _gather_samples(self):
        samples: list[tuple[str, int, dict]] = []
        for image_id in self._ordered_image_ids:
            entry = self._image_entries_by_id[image_id]
            img_path = self.images_dir / entry["file_name"]
            anns = self._anns_by_image_id.get(image_id, [])
            label = 1 if anns else 0
            meta = {
                "image_id": image_id,
                "text_input": entry["text_input"],
                "is_instance_exhaustive": bool(entry.get("is_instance_exhaustive", 0)),
                "is_pixel_exhaustive": bool(entry.get("is_pixel_exhaustive", 0)),
                "domain": self.domain,
                "annotator": self.annotator,
                "bboxes": [ann["bbox"] for ann in anns],
                "masks_rle": [ann["segmentation"] for ann in anns],
                "is_crowd": [bool(ann.get("iscrowd", 0)) for ann in anns],
            }
            samples.append((str(img_path), label, meta))
        return samples

    @property
    def img_dir(self):
        return self.images_dir
