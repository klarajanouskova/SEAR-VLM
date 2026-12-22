from pathlib import Path
from typing import Any, Callable
from torch.utils.data import Dataset
from PIL import Image

from datasets.annotations import AnnotationSource
from datasets.api_schema.objects_parts_structured import from_dict as _annotation_from_dict


class BaseDataset(Dataset):
    """Base dataset class.

    Subclasses implement :meth:`_gather_samples`, which returns one entry per
    sample.  Each entry is either:

    * ``(image_path, label)`` — the common case, or
    * ``(image_path, label, extra_meta)`` — when the subclass already has
      per-sample metadata (captions, questions, bounding boxes, …) in hand at
      gather time.  ``extra_meta`` is a dict that :meth:`__getitem__` merges
      into the sample's ``meta``.

    The parallel lists :attr:`paths`, :attr:`labels`, and ``_sample_meta`` are
    the *single source of truth* for sample ordering.  Subclasses must NOT keep
    their own ``idx``-parallel lists: such a list would silently desync from
    :attr:`paths` when ``only_annotated=True`` filtering runs.  Put per-sample
    data in the ``extra_meta`` dict returned by :meth:`_gather_samples` instead.
    """

    def __init__(
            self,
            root: str | Path,
            split: str | None,
            transform: Callable[[Image.Image], Any] | None = None,
            api_annotations: AnnotationSource | None = None,
            only_annotated: bool = False,
            refinement=None,
    ):
        self.root = root
        self.split = split
        self.transform = transform
        self._api_annotations = api_annotations
        self._refinement = refinement

        self.paths, self.labels, self._sample_meta = self._unpack_samples(
            self._gather_samples()
        )

        if api_annotations is not None:
            # Coverage check runs first, against the full (unfiltered) sample
            # set — so its diagnostic fires regardless of only_annotated.
            # (Otherwise _filter_to_annotated could raise "removed every
            # sample" first, masking a more specific coverage error.)
            self._verify_annotation_coverage()
            if only_annotated:
                self._filter_to_annotated()

    @staticmethod
    def _unpack_samples(samples):
        """Split ``_gather_samples()`` output into parallel paths/labels/meta lists."""
        paths: list = []
        labels: list = []
        sample_meta: list[dict] = []
        for sample in samples:
            if len(sample) == 3:
                path, label, meta = sample
            elif len(sample) == 2:
                path, label = sample
                meta = {}
            else:
                raise ValueError(
                    "_gather_samples() entries must be (path, label) or "
                    f"(path, label, meta) tuples; got {sample!r}"
                )
            paths.append(path)
            labels.append(label)
            sample_meta.append(dict(meta))
        return paths, labels, sample_meta

    def _filter_to_annotated(self) -> None:
        """Drop samples with no API annotation (used when ``only_annotated=True``).

        Filters all three parallel lists in lockstep so ``idx`` stays a valid
        index into every one of them.
        """
        annotated = self._api_annotations.annotated_keys
        keep = [i for i, p in enumerate(self.paths) if self._annotation_key(p) in annotated]
        if self.paths and not keep:
            sample_key = self._annotation_key(self.paths[0])
            sample_ann = next(iter(annotated), None)
            raise ValueError(
                "only_annotated=True removed every sample. "
                f"Example dataset annotation key: {sample_key!r}; "
                f"example available annotation key: {sample_ann!r}. "
                "Check the annotation root and key mapping."
            )
        self.paths = [self.paths[i] for i in keep]
        self.labels = [self.labels[i] for i in keep]
        self._sample_meta = [self._sample_meta[i] for i in keep]

    def _verify_annotation_coverage(self) -> None:
        """Fail fast when an annotation source is configured but matches no sample.

        Catches silent key-format mismatches (wrong annotation root, wrong key
        convention) that would otherwise yield 0% coverage with no error.
        Subclasses with a richer key scheme (e.g. VisualGenome's ``prompt_name``)
        may override for a more specific message.
        """
        if self._api_annotations is None:
            return
        keys = self._api_annotations.annotated_keys
        if not keys or not self.paths:
            return
        if not any(self._annotation_key(p) in keys for p in self.paths):
            raise ValueError(
                f"{self.name}: annotation source indexed {len(keys)} keys but "
                f"none match any sample. Example dataset key: "
                f"{self._annotation_key(self.paths[0])!r}; example annotation "
                f"key: {next(iter(keys))!r}. "
                "Check api_annotations_root and the key mapping."
            )

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        label = self.labels[idx]
        img = self.load_image(img_path)
        meta = self._get_metadata(img_path, img.size, label)
        extra = self._sample_meta[idx]
        if extra:
            meta.update(extra)
        if self.transform is not None:
            img = self.transform(img)
        return img, label, meta

    def sample_extra_meta(self, idx: int) -> dict:
        """Per-sample extra_meta (as returned by _gather_samples) WITHOUT loading the image.

        For cheap dataset-wide filtering (e.g. by GT-box count) before __getitem__.
        Returns the stored dict itself — treat it as read-only.
        """
        return self._sample_meta[idx]

    def __len__(self):
        return len(self.paths)

    def text_meta(self, idx: int):
        """``(label, meta)`` for sample *idx* WITHOUT decoding the image.

        Everything a text-only pass (e.g. concept extraction) needs from
        ``util.caption_source.caption_of``: the image name, the API annotation
        when configured, and the gather-time ``extra_meta`` caption fields.
        Image-derived keys (``image_path`` size effects) are intentionally
        absent — callers that need pixels use ``__getitem__``.
        """
        img_path = self.paths[idx]
        label = self.labels[idx]
        meta = {"image_name": self._get_img_name(img_path), "class_name": None}
        if self._api_annotations is not None:
            self._attach_api_annotation(meta, self._annotation_key(img_path))
        extra = self._sample_meta[idx]
        if extra:
            meta.update(extra)
        text_extra = self._text_only_extra(img_path)
        if text_extra:
            meta.update(text_extra)
        return label, meta

    def _text_only_extra(self, img_path) -> dict:
        """Image-free metadata (e.g. a sidecar caption) for :meth:`text_meta`.

        Subclasses that load caption/text fields lazily in :meth:`_get_metadata`
        from a sidecar — rather than via ``extra_meta`` in :meth:`_gather_samples`
        — override this so a text-only pass (concept extraction) sees them
        without decoding the image. Default: nothing (COCO-style captions already
        arrive via ``_sample_meta``).
        """
        return {}

    def _get_metadata(self, img_path, img_size, label):
        """Build the per-sample meta dict.

        ``class_name`` defaults to ``None``; subclasses with a class taxonomy
        (e.g. ImageNet1k) should override and set the human-readable name.
        Per-sample metadata supplied via the ``extra_meta`` element of
        :meth:`_gather_samples` is merged on top of this in :meth:`__getitem__`.
        """
        meta = {
            "image_path": img_path,
            "image_name": self._get_img_name(img_path),
            "image_size": tuple(img_size),   # original (W, H), pre-transform
            "class_name": None,
        }
        if self._api_annotations is not None:
            self._attach_api_annotation(meta, self._annotation_key(img_path))
        if self._refinement is not None:
            # SAM-refined boxes/masks, keyed identically to the API annotation.
            # Masks decode lazily, so attaching the typed object here is cheap.
            meta["refinement"] = self._refinement.lookup(self._annotation_key(img_path))
        return meta

    def _attach_api_annotation(self, meta: dict, key: str) -> None:
        """Look up the raw annotation for *key* and attach both views to *meta*.

        Sets:
            meta["api_annotation"] — raw dict, or None if no annotation file.
            meta["annotation"]     — typed annotation object, or None.
        """
        raw = self._api_annotations.lookup(key)
        meta["api_annotation"] = raw
        meta["annotation"] = self._parse_raw(raw, key)

    def _parse_raw(self, raw, key: str):
        """Convert raw annotation dict to typed object using the source's schema.

        If the annotation source exposes a ``parse(raw) -> annotation`` method
        (e.g. ClassifyOwAnnotationSource), it is used.  Otherwise the result is
        parsed as an objects_parts_structured ImageAnnotation (strict mode, so
        malformed files surface early).
        """
        if raw is None:
            return None
        if hasattr(self._api_annotations, "parse"):
            return self._api_annotations.parse(raw)
        return _annotation_from_dict(raw, image_key=key)

    def _get_img_name(self, img_path):
        return Path(img_path).name

    def _annotation_key(self, img_path: str) -> str:
        """Image stem used as the annotation filename (without extension)."""
        return Path(img_path).stem

    def annotation_key(self, idx: int) -> str:
        """Public annotation key for sample *idx*.

        Same value used to look up API annotations and refinements; the export
        script uses it to write each image's refinement to the parallel tree.
        """
        return self._annotation_key(self.paths[idx])

    def get_annotation(self, idx: int):
        """Typed annotation for sample *idx* without loading the image.

        Returns None when no annotation source is configured or no file exists.
        Type depends on the configured annotation source (e.g. ImageAnnotation
        for objects_parts_structured, ClassifyOwAnnotation for classify_ow).
        """
        if self._api_annotations is None:
            return None
        key = self._annotation_key(self.paths[idx])
        return self._parse_raw(self._api_annotations.lookup(key), key)

    def get_annotation_by_key(self, key: str):
        """Typed annotation looked up by its annotation key (filename stem)."""
        if self._api_annotations is None:
            return None
        return self._parse_raw(self._api_annotations.lookup(key), key)

    def _gather_samples(self):
        """Implemented by subclasses to gather samples.

        Returns a list of ``(image_path, label)`` or ``(image_path, label,
        extra_meta)`` tuples — see the class docstring.
        """
        raise NotImplementedError

    @property
    def img_dir(self):
        return self.root

    @property
    def name(self):
        return self.__class__.__name__

    @staticmethod
    def load_image(path):
        with Image.open(path) as img:
            return img.convert("RGB")
