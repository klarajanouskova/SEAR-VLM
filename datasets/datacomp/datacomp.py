"""DataComp-1B sharded-dataset loader.

Reads webdataset-style tar shards produced by img2dataset, using a
pre-built index file that pins exact (shard, member) pairs.

Index format
------------
One line per image, absolute path with tar#member suffix::

    /abs/path/NNN.tar#MMM.jpg

Each tar shard contains triples {key}.jpg, {key}.txt, {key}.json.
The .json sidecar holds DataComp's per-image metadata: uid, caption,
url, sha256, original_width, original_height, face_bboxes, …

Split / index resolution
------------------------
Either pass ``index_path`` directly, or pass ``root`` + ``split`` and let
the dataset resolve ``<root>/index_<split>.txt``.

Examples::

    DataComp(root="<data_root>/datacomp", split="<split>")
    DataComp(index_path="<data_root>/datacomp/index_<split>.txt")

The loader honours absolute paths stored in the manifest — no re-rooting
under ``root`` — because these manifests already embed absolute paths.

__getitem__ returns
-------------------
``(img, label, meta)`` where:

* ``img``   — PIL Image (RGB), transform applied if one was passed
* ``label`` — always ``None``; DataComp has no integer class labels
* ``meta``  — dict with keys:
    image_path, image_name, class_name (always None — DataComp has no class taxonomy),
    caption, uid, face_bboxes
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from datasets.annotations import AnnotationSource
from datasets.base_dataset import BaseDataset
from datasets.shard_io import ShardReader, ShardRef, load_index, load_index_meta, parse_ref


class DataComp(BaseDataset):
    """DataComp-1B subset stored as tar shards with an index manifest.

    Args:
        root:             Directory that contains the index file.  Used only
                          when *index_path* is not given.
        split:            Index name, e.g. ``'allx16_seed42'``; resolves to
                          ``<root>/index_<split>.txt``.  Used only when
                          *index_path* is not given.
        transform:        Torchvision-style transform applied to each PIL image.
        index_path:       Absolute path to a ``.txt`` manifest; overrides the
                          ``root`` + ``split`` lookup when supplied.
        api_annotations:  Optional :class:`~datasets.annotations.AnnotationSource`
                          providing per-image structured annotations.
        only_annotated:   When True (with ``api_annotations``), drop samples
                          that have no annotation file.
        shard_cache_size: Number of tar files to keep open simultaneously
                          (LRU; default 2 covers a sorted index efficiently).
        extracted_root:   When set, read pre-extracted ``<root>/<shard>/<stem>.jpg``
                          files (one open per image) instead of random-seeking
                          into the NFS tar shards (one tar scan per image —
                          pathological under shuffled access at large batch).
                          ``None`` (default) reads from the tars.
    """

    def __init__(
        self,
        root: str | None = None,
        split: str | None = None,
        transform=None,
        index_path: str | None = None,
        api_annotations: AnnotationSource | None = None,
        only_annotated: bool = False,
        shard_cache_size: int = 2,
        allow_missing_sidecars: bool = False,
        extracted_root: str | None = None,
        refinement=None,
    ):
        if index_path is not None:
            resolved_index = Path(index_path)
        elif root is not None and split is not None:
            resolved_index = Path(root) / f"index_{split}.txt"
        else:
            raise ValueError(
                "DataComp requires either `index_path`, or both `root` and `split`."
            )

        self._index_path = resolved_index
        self._index_meta: dict | None = load_index_meta(resolved_index)
        self._reader = ShardReader(cache_size=shard_cache_size)
        self._allow_missing_sidecars = allow_missing_sidecars
        # Pre-extracted-JPEG mode (see class docstring): only the pixel source
        # changes; the index still drives the sample list / annotation keys.
        # Fail fast on a missing tree — otherwise every __getitem__ raises
        # FileNotFoundError, which skip-tolerant wrappers downgrade to warnings
        # and the run silently trains on nothing.
        self._extracted_root = Path(extracted_root) if extracted_root else None
        if self._extracted_root is not None and not self._extracted_root.is_dir():
            raise FileNotFoundError(
                f"extracted_root does not exist: {self._extracted_root} — extract the "
                "images there (see docs/datasets.md for the download sources) or "
                "set it to null to read from the tar shards."
            )

        # Derive a meaningful root for BaseDataset.root even when index_path was used.
        resolved_root = root if root is not None else str(resolved_index.parent)

        # BaseDataset.__init__ calls _gather_samples(), so everything above
        # must be set before this call.
        super().__init__(
            root=resolved_root,
            split=split,
            transform=transform,
            api_annotations=api_annotations,
            only_annotated=only_annotated,
            refinement=refinement,
        )

    # ------------------------------------------------------------------
    # BaseDataset contract
    # ------------------------------------------------------------------

    def _gather_samples(self) -> list[tuple[str, None]]:
        refs = load_index(self._index_path)
        return [(ref, None) for ref in refs]

    def load_image(self, ref: str):
        if self._extracted_root is not None:
            with Image.open(self._extracted_path(ref)) as img:
                return img.convert("RGB")
        return self._reader.extract_image(parse_ref(ref))

    def _extracted_path(self, ref: str) -> Path:
        """``<extracted_root>/<shard>/<stem>.jpg`` for a shard ref — the same
        ``<shard>/<stem>`` key used for annotation lookup."""
        return self._extracted_root / f"{self._annotation_key(ref)}.jpg"

    def _resolve_caption(self, ref: str) -> tuple[str, dict]:
        """``(caption, sidecar_dict)`` for *ref*, read image-free from the tar
        sidecar (never decodes the image). Shared by :meth:`_get_metadata` (image
        path) and :meth:`_text_only_extra` (text-only concept-extraction pass).

        Extracted-image mode never opens the tar, so there is no shard sidecar to
        read → ``("", {})`` (captions, when needed, come from the API annotation
        attached by BaseDataset; the original DataComp alt-text/uid are gone).
        """
        if self._extracted_root is not None:
            return "", {}

        shard_ref: ShardRef = parse_ref(ref)
        sidecar: dict = {}
        caption: str = ""
        try:
            sidecar = self._reader.extract_json(shard_ref)
            caption = sidecar.get("caption") or ""
        except KeyError as exc:
            if not self._allow_missing_sidecars:
                raise KeyError(f"Missing JSON sidecar for shard ref {ref!r}") from exc

        if not caption:
            try:
                caption = self._reader.extract_text(shard_ref)
            except KeyError as exc:
                if not self._allow_missing_sidecars:
                    raise KeyError(f"Missing caption sidecar for shard ref {ref!r}") from exc
        return caption, sidecar

    def _get_metadata(self, ref: str, img_size, label) -> dict:
        caption, sidecar = self._resolve_caption(ref)
        meta = super()._get_metadata(ref, img_size, label)
        meta.update({
            "caption": caption,
            "uid": sidecar.get("uid"),
            "face_bboxes": sidecar.get("face_bboxes", []),
        })
        return meta

    def _text_only_extra(self, ref: str) -> dict:
        """The DataComp alt-text caption, read image-free from the tar sidecar,
        so map-style ``caption.source=sidecar`` concept extraction sees it."""
        caption, _sidecar = self._resolve_caption(ref)
        return {"caption": caption}

    def _get_img_name(self, ref: str) -> str:
        """Short display name: 'NNN.tar#MMM.jpg' (strips the long absolute prefix)."""
        shard_ref = parse_ref(ref)
        return f"{Path(shard_ref.tar_path).name}#{shard_ref.member}"

    def _annotation_key(self, ref: str) -> str:
        """Relative annotation path for the nested shard layout.

        e.g. '/p/00004222.tar#000015580032.jpg' → '00004222/000015580032'.

        The directory is the **tar shard stem**, not ``member[:8]``: img2dataset
        member ids are run-local sequential ids, so the shard a member lands in
        is *not* ``member // 10000``. The API annotations are stored under
        ``<tar_shard>/<member>.json`` (directory mirrors the tar), so keying by
        the member prefix mispairs every image whose tar != ``member[:8]``
        (~20% of this index) with a different image's annotation.
        """
        sref = parse_ref(ref)
        return f"{Path(sref.tar_path).stem}/{Path(sref.member).stem}"

    # ------------------------------------------------------------------
    # Extra properties
    # ------------------------------------------------------------------

    @property
    def img_dir(self) -> str:
        # Not meaningful for tar-based storage; return the index directory.
        return str(self._index_path.parent)

    @property
    def index_meta(self) -> dict | None:
        """Parsed sidecar metadata (seed, entries, shard_root, …), or None."""
        return self._index_meta
