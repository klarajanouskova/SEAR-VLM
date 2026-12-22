"""Image-level COCO semantic-segmentation source dataset.

The loader deliberately exposes source paths in ``extra_meta`` and leaves
label-map construction to the evaluation layer.  This keeps dataset loading
through :func:`datasets.factory.get_dataset` while avoiding thousands of eager
mask decodes during dataset construction.
"""

from __future__ import annotations

from pathlib import Path

from datasets.base_dataset import BaseDataset


class CocoSemantic(BaseDataset):
    """All COCO images that have a COCO-Stuff pixelmap."""

    def __init__(self, *, year: int, **base_kwargs):
        self.year = int(year)
        split = base_kwargs.get("split")
        if split not in ("train", "val"):
            raise ValueError(
                f"CocoSemantic split must be 'train' or 'val'; got {split!r}"
            )
        super().__init__(**base_kwargs)

    def _gather_samples(self):
        root = Path(self.root)
        split_year = f"{self.split}{self.year}"
        image_dir = root / split_year
        stuff_dir = root / f"stuff_{split_year}_pixelmaps"
        instances_path = root / "annotations" / f"instances_{split_year}.json"
        for required in (image_dir, stuff_dir, instances_path):
            if not required.exists():
                raise FileNotFoundError(f"Required COCO semantic source not found: {required}")

        stuff_paths = sorted(stuff_dir.glob("*.png"))
        if not stuff_paths:
            raise ValueError(f"No COCO-Stuff pixelmaps found under {stuff_dir}")

        samples = []
        for stuff_path in stuff_paths:
            image_path = image_dir / f"{stuff_path.stem}.jpg"
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"COCO image for pixelmap {stuff_path.name} not found: {image_path}"
                )
            samples.append(
                (
                    str(image_path),
                    None,
                    {
                        "image_id": stuff_path.stem,
                        "stuff_map_path": str(stuff_path),
                        "instances_path": str(instances_path),
                    },
                )
            )
        return samples
