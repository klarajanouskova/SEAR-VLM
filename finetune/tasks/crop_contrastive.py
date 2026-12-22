"""Crop-image ↔ generated-label contrastive task (multi-dataset).

Thin specialisation of :class:`InBatchContrastiveTask`: identical objective
(image features ↔ frozen-text-tower label features, in-batch SigLIP loss). The
data is a ``ConcatDataset`` of ``HierarchyCrops`` datasets (one per
``cfg.train_datasets`` node) — object crops from API-annotated images, each
supervised by its object's brief description (``meta["crops"][i]["captions"][0]``,
flattened by ``collate_hierarchy_crops``). The crop-validation set is either a
held-out ``cfg.data.val.dataset`` node (built separately, sliced, never trained)
or a slice carved from a ``cfg.data.val.source`` train node (see
``_split_train_val``). Validation also runs a real ImageNet-train zero-shot eval
(the checkpoint monitor ``val/in1k_top1``).
"""
from __future__ import annotations

import logging
import tarfile
from typing import TYPE_CHECKING

import torch
from accelerate import Accelerator
from omegaconf import DictConfig
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset

from datasets.hierarchy_crops.collate import (
    group_crop_global_pairs,
    iter_crop_global_pairs,
    make_skipped_sample,
)
from finetune.tasks.common import (
    SkipBadSamples,
    apply_monitor_override,
    build_train_val_sets,
    holdout_indices as _holdout_indices,  # noqa: F401 — re-export (tests/scripts)
    resolve_global_loss_weight as _resolve_global_loss_weight,  # noqa: F401 — re-export
    split_train_val as _split_train_val,
)
from finetune.tasks.inbatch_contrastive import InBatchContrastiveTask

if TYPE_CHECKING:
    from models.finetune_adapter import FinetuneAdapter

logger = logging.getLogger(__name__)

# Per-item load failures that should skip a sample rather than crash training.
# Covers corrupt/empty/truncated images and missing tar members (mirrors
# LaionMini's ``_LOAD_FAILURES``), plus corrupt / wrong-schema annotation JSONs
# (the annotation source raises ``ValueError`` on a non-dict payload, and
# ``json.JSONDecodeError`` is itself a ``ValueError``). A *systemic* problem
# still surfaces loudly: if every sample skips, ``collate_hierarchy_crops``
# raises "batch produced zero crops". Every skip is logged.
_LOAD_FAILURES = (
    FileNotFoundError,
    KeyError,
    OSError,
    tarfile.TarError,
    UnidentifiedImageError,
    ValueError,
    Image.DecompressionBombError,   # rare oversized source image (> PIL's pixel cap)
)


def _SkipBadImages(base: Dataset) -> SkipBadSamples:  # noqa: N802 — historic name
    """Wrap a crops dataset so an unreadable image yields an empty-crops sample.

    The training collate (``collate_hierarchy_crops``) drops zero-crop items, so
    a corrupt file is skipped instead of killing the run.
    """
    return SkipBadSamples(
        base, exceptions=_LOAD_FAILURES, sentinel=make_skipped_sample,
        log_label="crop dataset",
    )


class CropContrastiveTask(InBatchContrastiveTask):
    # Multi-process validation runs collective-free on a replicated (full,
    # unsharded) val loader — see _group_retrieval and TrainingTask.
    replicated_val_loader_under_ddp = True

    # Crops select on the ImageNet-train zero-shot health check by default (unlike
    # the in-batch parent, whose default is val/loss). A config overrides via
    # monitor/monitor_mode through the shared apply_monitor_override helper.
    monitor = "val/in1k_top1"
    monitor_mode = "max"

    @classmethod
    def from_config(cls, cfg: DictConfig, adapter: "FinetuneAdapter") -> "CropContrastiveTask":
        task = super().from_config(cfg, adapter)
        task._cfg = cfg
        # cfg.monitor / cfg.monitor_mode override the class defaults above; the pair
        # must travel together (setting monitor without a mode raises, so a loss
        # metric can't silently checkpoint the worst model on the default "max").
        apply_monitor_override(task, cfg)
        task._in1k_cache = {}
        # Cached WordNet hierarchy-level probe bank (label resolution + concept
        # text embeddings), built once on the first hier eval and reused so no
        # WordNet runs at validation steps.
        task._hier_pbank = None

        eval_cfg = cfg.get("eval", {}) or {}
        in1k_enabled = bool((eval_cfg.get("in1k", {}) or {}).get("enabled", True))
        if task.monitor == "val/in1k_top1" and not in1k_enabled:
            raise ValueError(
                "monitor='val/in1k_top1' but eval.in1k.enabled=false; the monitored "
                "metric would never be produced. Set a different `monitor` (e.g. "
                "monitor=val/crop_loss monitor_mode=min) or enable eval.in1k."
            )
        data_cfg = cfg.get("data", {}) or {}
        task._include_global = bool(data_cfg.get("include_global", False))
        task._global_loss_weight = _resolve_global_loss_weight(cfg)
        # Held-out crop-val dataset name, surfaced as a wandb metric-key group so
        # val/{name}/* always identifies which dataset the crop-val metrics
        # (retrieval / hier / multilabel) were scored on — see _ns_val_dataset.
        task._val_name = _val_dataset_name(cfg)
        return task

    def _group_loss(self, group: dict) -> "torch.Tensor":
        """In-batch SigLIP loss for one {pixel_values, text_labels} group.

        Under DDP the per-rank image/text features are all-gathered
        (differentiably, size-aware — group sizes vary per rank) before the
        logit matrix is built, so the loss sees the FULL cross-rank pool of
        ``world_size × per-rank`` pairs: N GPUs genuinely multiply the
        contrastive batch, not just throughput (see finetune.dist_utils for
        the gradient-correctness argument). Single-process runs are untouched
        (the gathers are identity).

        ``text_labels`` are passed as ``text_keys`` so the loss's ``soft_match``
        mode (when enabled) treats crops sharing an identical caption as
        positives instead of false negatives — important for attribute captions,
        where many crops in a batch collapse to the same short caption. With
        ``soft_match=false`` the keys are ignored (identity-matrix target), and
        the (CPU-synchronizing) object gather of the keys is skipped.
        """
        from finetune.dist_utils import gather_features, gather_keys

        img = gather_features(self._encode_image(group))
        txt = gather_features(self._encode_text(group))
        keys = (
            gather_keys(group["text_labels"])
            if getattr(self.loss_fn, "soft_match", False)
            else group["text_labels"]
        )
        return self.loss_fn(self.scaler(img, txt), text_keys=keys)

    def forward(self, batch: dict) -> "torch.Tensor":
        """Weighted crop+global loss. Either group may be ``None`` (then the
        present group's loss is returned unweighted).

        Under DDP, group presence is AND-ed across ranks first: a group is
        used only when every rank carries it this step, since the gathers in
        ``_group_loss`` are collectives that all ranks must enter together.
        With shuffle-buffer batches of hundreds of items a missing group is
        vanishingly rare; an all-rank skip of one group for one step is
        harmless. (No-op outside DDP.)
        """
        from finetune.dist_utils import gather_group_presence, world_size

        crop, glob = batch.get("crop"), batch.get("global")
        if world_size() > 1:
            device = (crop or glob)["pixel_values"].device
            has_crop, has_global = gather_group_presence(
                bool(crop), bool(glob), device
            )
            crop, glob = (crop if has_crop else None), (glob if has_global else None)
            if crop is None and glob is None:
                raise RuntimeError(
                    "No group is present on every rank this step — the batch "
                    "stream is systemically producing crop-only AND global-only "
                    "batches on different ranks. Check the collator/stream."
                )
        l_crop = self._group_loss(crop) if crop else None
        l_global = self._group_loss(glob) if glob else None
        if l_crop is not None and l_global is not None:
            return combine_losses(l_crop, l_global, self._global_loss_weight)
        return l_crop if l_crop is not None else l_global

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, accelerator: Accelerator) -> dict[str, float]:
        eval_cfg = self._cfg.get("eval", {}) or {}
        hier_cfg = eval_cfg.get("hier", {}) or {}
        mlc_cfg = eval_cfg.get("val_metrics", {}) or {}
        want_hier = bool(hier_cfg.get("enabled", False))
        want_mlc = bool(mlc_cfg.get("enabled", False))

        # Crop retrieval. When the hier probe is on, capture the rank-local raw
        # crop image features + labels from this same pass and reuse them —
        # avoids a *second* crop encode (R3).
        crop_img, crop_labels = None, []
        if want_hier:
            cropval, crop_img, crop_labels = self._group_retrieval(
                loader, accelerator, "crop", return_features=True
            )
        else:
            cropval = self._group_retrieval(loader, accelerator, "crop")

        if self._include_global:
            cropval.update(self._group_retrieval(loader, accelerator, "global"))
        if want_hier:
            cropval.update(self._hier_scalars(crop_img, crop_labels, hier_cfg))
        if want_mlc:
            # Whole-image multilabel over the held-out val images (global image
            # embedding vs the image's object-label set) — does its own pass.
            cropval.update(self._multilabel_scalars(loader, accelerator, mlc_cfg))
        # Everything above is scored on the held-out crop-val dataset → group it
        # under that dataset's name for wandb. The in1k eval below runs on its
        # own (fixed) dataset and keeps its self-identifying val/in1k_* keys.
        metrics = _ns_val_dataset(cropval, self._val_name)

        metrics.update(self.in1k_metrics(accelerator, default_enabled=True))
        return metrics

    def _group_retrieval(self, loader, accelerator, group: str, *, return_features=False):
        """Retrieval metrics for one group (``crop``/``global``), keys prefixed
        ``val/{group}_*``. Batches whose group is ``None`` are skipped.
        Returns ``{}`` (skips the group) when no batch carries it, instead of
        letting ``inbatch_retrieval`` fail on an empty feature stack.

        Single-process runs use the gathered path of ``inbatch_retrieval``
        as-is. Under DDP the loader is REPLICATED (the trainer keeps the val
        loader unsharded and every rank iterates the full set — see
        ``Trainer.__init__``), and ``replicated=True`` turns every cross-rank
        collective in ``inbatch_retrieval`` off: variable per-batch feature
        counts and the ``present()`` skipping below are then safe (nothing to
        desync), at the cost of each rank scoring the val set redundantly.
        Metrics are rank-identical by construction.

        With ``return_features`` (used for the crop group when the hier probe is
        on), also returns the rank-local raw image features and per-crop labels
        from this pass as ``(metrics, img, labels)`` so the probe can score them
        without re-encoding the crops."""
        from finetune.evaluator import inbatch_retrieval

        replicated = accelerator.num_processes > 1
        n_seen = 0

        def present():
            nonlocal n_seen
            for b in loader:
                if b.get(group):
                    n_seen += 1
                    yield b

        enc_img = lambda b: self._encode_image(b[group])  # noqa: E731
        enc_txt = lambda b: self._encode_text(b[group])   # noqa: E731
        label_fn = (lambda b: b[group]["text_labels"]) if return_features else None
        with accelerator.autocast():
            try:
                raw = inbatch_retrieval(
                    enc_img, enc_txt, self.scaler, self.loss_fn, present(), accelerator,
                    label_fn=label_fn, return_features=return_features,
                    replicated=replicated,
                )
            except ValueError:
                if n_seen == 0:
                    logger.warning("no %s pairs in val loader; skipping %s retrieval", group, group)
                    return ({}, None, []) if return_features else {}
                raise
        if return_features:
            metrics, img_local, labels = raw
            return _prefix_val_metrics(metrics, group), img_local, labels
        return _prefix_val_metrics(raw, group)

    def _hier_scalars(self, crop_img, crop_labels, hier_cfg) -> dict[str, float]:
        """Per-level WordNet hierarchy scalars from the crop features already
        encoded for crop retrieval — no second crop encode (R3).

        ``crop_img`` are the rank-local raw image features and ``crop_labels`` the
        matching per-crop labels captured by :meth:`_group_retrieval`. The probe
        bank (label->WordNet chain + concept text embeddings) is built once and
        cached on the task, so subsequent (step-based) evals re-run only the
        matmul — never WordNet, never the ViT.
        """
        from evaluation.hierarchy.open_vocab.hier_levels.probe import (
            DEFAULT_DROP_SYNSETS, ProbeConfig, build_probe_bank,
            result_to_scalars, score_image_embeddings,
        )
        from evaluation.hierarchy.open_vocab.hier_levels.runner import make_text_encoder

        if crop_img is None or not crop_labels:
            logger.warning("no crop features captured for hier probe; skipping hier scalars")
            return {}

        drop = hier_cfg.get("drop_synsets")
        probe_cfg = ProbeConfig(
            min_depth=int(hier_cfg.get("min_depth", 0)),
            drop_synsets=tuple(drop) if drop is not None else DEFAULT_DROP_SYNSETS,
            max_rungs=hier_cfg.get("max_rungs"),
            prompt_template=str(hier_cfg.get("prompt_template", "This is a photo of {label}.")),
        )
        image_emb = crop_img.detach().float().cpu().numpy()
        if self._hier_pbank is None:
            self._hier_pbank = build_probe_bank(
                crop_labels, make_text_encoder(self.adapter), probe_cfg
            )
        result = score_image_embeddings(image_emb, crop_labels, self._hier_pbank)
        return result_to_scalars(result)

    def _multilabel_scalars(self, loader, accelerator, mlc_cfg) -> dict[str, float]:
        """Whole-image multilabel classification over the held-out val images.

        Loads each held-out validation **whole image**, takes its object-label set
        from the per-image annotation (the distinct object captions — only the
        labels are used; crops are never encoded), encodes the **global image**
        once, and scores it against the label vocabulary with the trained scaler
        (``sigmoid(logit_scale*cos + logit_bias)``). Reports above-threshold +
        top-k + best-F1 metrics (see :mod:`evaluation.metrics.multilabel` — the
        same metric objects the offline eval runner uses). Keys are prefixed
        ``val/mlc_*`` (then namespaced under the val dataset name).

        Validation-only: ``loader.dataset`` is the seeded held-out val carve
        (never training images); ``eval.val_metrics.num_images`` caps it to a
        small subset. Text is encoded through the task's own ``_encode_text`` so
        it honours a frozen vs. text-LoRA tower. Single-process: every rank holds
        the full (unsharded) val dataset, so scoring it rank-locally is
        rank-identical without a gather.
        """
        from datasets.hierarchy_crops.collate import is_skipped
        from datasets.transforms import build_transform
        from evaluation.metrics import build_metrics, compute_all
        from evaluation.scoring import subset_indices

        ds = getattr(loader, "dataset", None)
        if ds is None or len(ds) == 0:
            logger.warning("val_metrics: empty val dataset; skipping mlc scalars")
            return {}
        n_max = int(mlc_cfg.get("num_images", 500))
        idx = subset_indices(len(ds), n_max, int(self._cfg.get("seed", 0)))

        tf = build_transform(self.adapter.vlm.processor, train=False)
        images, label_sets = [], []
        for i in idx:
            global_img, _label, meta = ds[i]
            if is_skipped(meta):
                continue
            crops = meta.get("crops", []) if isinstance(meta, dict) else []
            labels = sorted({c for crop in crops for c in (crop.get("captions") or [])})
            if not labels:
                continue
            images.append(tf(global_img))
            label_sets.append(labels)
        if not images:
            logger.warning("val_metrics: no labeled val images; skipping mlc scalars")
            return {}

        vocab = sorted({lab for ls in label_sets for lab in ls})
        vidx = {v: i for i, v in enumerate(vocab)}

        chunk = int(mlc_cfg.get("eval_batch_size", 64))
        img_parts = []
        with accelerator.autocast():
            for s in range(0, len(images), chunk):
                px = torch.stack(images[s:s + chunk]).to(accelerator.device)
                img_parts.append(self._encode_image({"pixel_values": px}).float())
            txt = self._encode_text({"text_labels": vocab}).float()
        img_emb = torch.cat(img_parts, dim=0)
        probs = torch.sigmoid(self.scaler(img_emb, txt)).float().cpu()  # (N, V)

        target = torch.zeros(len(label_sets), len(vocab), dtype=torch.bool)
        for i, ls in enumerate(label_sets):
            for lab in ls:
                target[i, vidx[lab]] = True

        thresholds = [float(t) for t in mlc_cfg.get("thresholds", [0.01, 0.05, 0.1, 0.2, 0.3, 0.5])]
        top_ks = [int(k) for k in mlc_cfg.get("top_ks", [1, 3, 5])]
        metrics = build_metrics(
            [
                {"name": "counts"},
                {"name": "threshold_prf1", "thresholds": thresholds},
                {"name": "best_f1"},
                {"name": "topk_prf", "ks": top_ks},
                {"name": "image_map"},
                {"name": "top_score_stats"},
            ]
        )
        for metric in metrics.values():
            metric.update(probs, target)
        return {f"val/mlc_{k}": v for k, v in compute_all(metrics).items()}

    @classmethod
    def build_dataloaders(
        cls,
        cfg: DictConfig,
        adapter: "FinetuneAdapter",
        *,
        worker_init_fn=None,
        generator=None,
    ) -> tuple[DataLoader, DataLoader]:
        """Train + val loaders over a ConcatDataset of HierarchyCrops datasets.

        One ``HierarchyCrops`` per ``cfg.train_datasets`` node is built through
        ``get_dataset`` (single entry point) with ``transform=None`` — crops stay
        PIL and the per-split transform is applied in ``collate_hierarchy_crops``.
        The crop-val is either a held-out ``cfg.data.val.dataset`` node (built
        separately, sliced by num_images/fraction, never trained — the DataComp
        config uses ``crops_vg_100k_2``) or a slice carved from a
        ``cfg.data.val.source`` train node with its remainder kept in training
        (the multi-dataset config). Exactly one must be set. ``batch_size`` counts
        images, so the effective contrastive batch is the flattened crop count.
        """
        from functools import partial
        from omegaconf import OmegaConf

        from datasets.factory import get_dataset
        from datasets.transforms import build_transform
        from datasets.utils import make_dataloader

        proc = adapter.vlm.processor
        train_tf = build_transform(proc, train=True)
        eval_tf = build_transform(proc, train=False)
        include_global = bool((cfg.get("data", {}) or {}).get("include_global", False))

        # Grounded crop stream (CC3M caption-grounding store): the node IS an
        # IterableDataset emitting ShuffledCropStream-shaped items, so it
        # bypasses the map-style ConcatDataset/val-slicing machinery; val is
        # the dataset's own tar-level holdout (data.role/val_shards).
        nodes = list(cfg.train_datasets.values())
        if any(n.get("dataset") == "CC3MGroundedWebDataset" for n in nodes):
            if len(nodes) != 1:
                raise ValueError(
                    "CC3MGroundedWebDataset (grounded crops) must be the ONLY "
                    "train_datasets node — it cannot concat with map-style crop views."
                )
            node = nodes[0]
            if str(node.get("emit")) != "crops":
                raise ValueError("grounded crop finetuning needs the data node to set emit=crops")
            sub_cfg = OmegaConf.create({"data": node, "path": cfg.path})
            stream = get_dataset(sub_cfg, split=node.get("split"), transform=None)
            val_sub = OmegaConf.merge(sub_cfg, {"data": {"role": "val"}})
            val_stream = get_dataset(val_sub, split=node.get("split"), transform=None)
            train_loader = make_dataloader(
                stream,
                batch_size=int(cfg.data.batch_size),
                shuffle=False,                    # IterableDataset owns shuffling
                num_workers=int(cfg.data.get("num_workers", 4)),
                drop_last=True,
                persistent_workers=False,
                collate_fn=partial(collate_shuffled, transform=train_tf),
                worker_init_fn=worker_init_fn,
                generator=generator,
            )
            val_loader = make_dataloader(
                val_stream,
                batch_size=int(cfg.data.get("eval_batch_size", cfg.data.batch_size)),
                shuffle=False,
                num_workers=int(cfg.data.get("num_workers", 4)),
                drop_last=True,
                persistent_workers=False,
                collate_fn=partial(collate_shuffled, transform=eval_tf),
                worker_init_fn=worker_init_fn,
            )
            return train_loader, val_loader

        # Crop-val is specified one of two ways (exactly one; fail-fast in
        # split_train_val):
        #   data.val.dataset — a held-out data node (e.g. crops_vg_100k_2) built
        #       separately and sliced; never trained (datacomp config).
        #   data.val.source  — carve a slice out of a train_datasets node and
        #       train the remainder (multidataset config).
        def dataset_of(node):
            sub = OmegaConf.create({"data": node, "path": cfg.path})
            return _SkipBadImages(
                get_dataset(sub, split=node.get("split"), transform=None)
            )

        train_set, val_set = build_train_val_sets(cfg, dataset_of)

        if bool((cfg.get("data", {}) or {}).get("shuffle_crops", False)):
            from datasets.hierarchy_crops.shuffle_stream import ShuffledCropStream

            stream = ShuffledCropStream(
                train_set, include_global=include_global,
                buffer_size=int(cfg.data.get("shuffle_buffer_size", 8192)),
                items_per_image=_stream_items_per_image(
                    cfg.train_datasets, include_global
                ),
                seed=int(cfg.get("seed", 0)),
            )
            train_loader = make_dataloader(
                stream,
                batch_size=int(cfg.data.batch_size),
                shuffle=False,                       # IterableDataset owns shuffling
                num_workers=int(cfg.data.get("num_workers", 4)),
                drop_last=True,
                # Persistent workers hold a fork-time copy of the stream and
                # never observe Trainer's set_epoch() bump — every epoch would
                # replay the epoch-0 shuffle order. Respawn workers per epoch.
                persistent_workers=False,
                collate_fn=partial(collate_shuffled, transform=train_tf),
                worker_init_fn=worker_init_fn,
                generator=generator,
            )
        else:
            train_loader = make_dataloader(
                train_set,
                batch_size=int(cfg.data.batch_size),
                shuffle=True,
                num_workers=int(cfg.data.get("num_workers", 4)),
                drop_last=True,
                collate_fn=partial(collate_hierarchy_crops, transform=train_tf, include_global=include_global),
                worker_init_fn=worker_init_fn,
                generator=generator,
            )
        val_loader = make_dataloader(
            val_set,
            batch_size=int(cfg.data.get("eval_batch_size", cfg.data.batch_size)),
            shuffle=False,
            num_workers=int(cfg.data.get("num_workers", 4)),
            # Intentional on the val loader: in-batch retrieval metrics depend
            # on a fixed batch size, so a smaller trailing batch would make
            # val/* incomparable across eval_batch_size settings.
            drop_last=True,
            collate_fn=partial(collate_hierarchy_crops, transform=eval_tf, include_global=include_global),
            worker_init_fn=worker_init_fn,
        )
        return train_loader, val_loader


def combine_losses(l_crop, l_global, weight: float):
    """Weighted sum of the two in-batch losses: ``weight*global + (1-weight)*crop``."""
    return weight * l_global + (1.0 - weight) * l_crop


def _prefix_val_metrics(metrics: dict, prefix: str) -> dict:
    """Rename ``val/X`` keys to ``val/{prefix}_X`` (e.g. ``val/loss`` -> ``val/crop_loss``)."""
    return {k.replace("val/", f"val/{prefix}_", 1): v for k, v in metrics.items()}


def _ns_val_dataset(metrics: dict, name: str) -> dict:
    """Group held-out crop-val metrics under the val dataset name: ``val/X`` ->
    ``val/{name}/X`` (e.g. ``val/crop_loss`` -> ``val/vg_100k_2/crop_loss``).

    wandb renders the ``/`` as a panel section, so every crop-val chart
    (retrieval, hier, multilabel) shows which dataset it was scored on. A falsy
    ``name`` is a no-op. Monitors written flat (e.g. ``val/global_loss``) still
    resolve after this rename via the trainer's unique-leaf fallback.
    """
    if not name:
        return dict(metrics)
    return {k.replace("val/", f"val/{name}/", 1): v for k, v in metrics.items()}


def _val_dataset_name(cfg) -> str:
    """Human-readable name of the held-out crop-val dataset, for wandb grouping.

    ``data.val.source`` (carve mode) is a train_datasets node key (e.g.
    ``vg_100k_2``). ``data.val.dataset`` (held-out mode) is an anonymous data
    node, so fall back to ``{dataset}_{split}`` (e.g. ``VisualGenome_VG_100K_2``).
    Slashes are squashed so the name stays a single wandb group level.
    """
    val_cfg = (cfg.get("data", {}) or {}).get("val", {}) or {}
    source = val_cfg.get("source")
    if source:
        name = str(source)
    else:
        node = val_cfg.get("dataset") or {}
        parts = [str(p) for p in (node.get("dataset"), node.get("split")) if p]
        name = "_".join(parts) if parts else "val"
    return name.replace("/", "_").strip() or "val"


def _stream_items_per_image(train_datasets, include_global: bool) -> int:
    """Estimated items (crops + optional whole image) per source image.

    Used only to size :class:`ShuffledCropStream.__len__` — which calibrates
    the cosine-scheduler horizon and the ``evals_per_epoch`` boundaries.
    ``n_crops=0`` views emit only the whole-image item, so the global-only
    estimate must be 1: an inflated estimate silently stretches the LR
    schedule and pushes intra-epoch evals past the real epoch end. Fails fast
    when the stream would be empty (all views crop-less and no global pairs).
    """
    ncs = [int((n.get("view", {}) or {}).get("n_crops", 4))
           for n in train_datasets.values()]
    items_per_image = max(ncs, default=0) + (1 if include_global else 0)
    if items_per_image < 1:
        raise ValueError(
            "shuffle_crops stream would be empty: every train view has "
            "n_crops=0 and data.include_global is false — nothing to train on."
        )
    return items_per_image


def collate_shuffled(items, transform):
    """Group buffer-shuffled ``{kind, image, text}`` items into the
    ``{crop, global}`` batch format (same output as ``collate_hierarchy_crops``
    so the task forward/eval are unchanged). ``transform`` is applied to each PIL.
    Raises on an empty batch."""
    pairs = ((it["kind"], it["image"], it["text"]) for it in items)
    return group_crop_global_pairs(pairs, transform)


def collate_hierarchy_crops(batch, transform, include_global: bool = False):
    """Flatten per-image HierarchyCrops items into a grouped contrastive batch.

    Returns ``{"crop": group | None, "global": group | None}`` where each
    ``group`` is ``{"pixel_values": (M,3,H,W), "text_labels": [M]}``:

    * ``crop`` — one (crop, ``captions[0]``) pair per crop across all items.
    * ``global`` — built only when ``include_global``: each item's whole image
      paired with ``meta["global_caption"]`` (the API ``image_summary``). Items
      with an empty/None global caption or a ``_SkipBadImages`` sentinel are
      skipped; the group is ``None`` if none survive.

    Selection lives in ``iter_crop_global_pairs`` (shared with the shuffle
    stream); ``transform`` (train or eval) is applied to every crop PIL and whole
    image here, so datasets are built ``transform=None``. Fails fast only when a
    batch contributes no pairs at all (no crops and no globals).
    """
    pairs = (
        pair
        for img, _label, meta in batch
        for pair in iter_crop_global_pairs(img, meta, include_global=include_global)
    )
    return group_crop_global_pairs(pairs, transform)
