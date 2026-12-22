"""Whole-image multilabel classification task.

Two target modes, selected per dataset spec (``spec.tasks.multilabel.target``):

``multihot``
    A registry dataset whose labels are class indices over a fixed vocabulary
    — lists (ImageNet1k ``test_reimagenet``, CocoInstances) or plain ints
    (single-positive diagnostics, e.g. the ImageNet top-score baseline).
    Batched: ``collate_image_multihot`` targets vs calibrated scores over the
    encoded class-prompt bank.

``per_image_candidates``
    Datasets where each image carries its own candidate label set
    (SACo-Gold: present phrases + verified-absent hard negatives). Images are
    encoded in batches; each row is scored against its own candidates using a
    text bank pre-encoded once over the split's distinct labels, and metrics
    are updated row-by-row (the metric package is ragged-safe).

To support a new per-image-candidates dataset, add a builder to
``CANDIDATE_BUILDERS`` returning
``[{"image_path", "positives", "negatives"}, ...]``.
"""
from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import DictConfig
from PIL import Image

from datasets.utils import collate_image_multihot, make_dataloader
from evaluation.metrics import compute_all, update_all
from evaluation.predictions import topk_record
from evaluation.scoring import (
    contrastive_scores,
    effective_calibration,
    format_prompts,
)
from evaluation.tasks.base import (
    EvalTask,
    build_spec_dataset,
    limit_indices,
    make_result,
    ordered_ids,
    resolve_classnames,
    task_metrics,
)


def _saco_gold_candidates(spec: DictConfig, cfg: DictConfig) -> list[dict]:
    from datasets.factory import get_dataset_view

    opts = spec.tasks.multilabel
    if "max_negatives" not in opts:
        raise ValueError(
            "saco_gold candidates builder requires tasks.multilabel.max_negatives "
            "in the dataset spec (no silent default)."
        )
    loader = get_dataset_view("saco_gold", "multilabel_candidates")
    return loader(
        Path(cfg.path.data) / str(spec.data.dataset_folder),
        str(spec.split),
        max_negatives=int(opts.max_negatives),
        seed=int(cfg.seed),
    )


CANDIDATE_BUILDERS = {
    "saco_gold": _saco_gold_candidates,
}


class _TextBank:
    """Templated label features, encoded once per distinct label and cached
    on CPU (the cache grows with the split's label vocabulary — keeping it
    off the accelerator bounds GPU memory; per-image scoring happens on CPU
    where the metric states live anyway)."""

    def __init__(self, model, template: str):
        self._model = model
        self._template = template
        self._cache: dict[str, torch.Tensor] = {}

    def precompute(self, labels: list[str]) -> None:
        """Encode all distinct labels up front (chunked by the adapter) —
        avoids thousands of tiny text-tower forwards during scoring."""
        missing = sorted({l for l in labels if l not in self._cache})
        if missing:
            feats = self._model.encode_texts(format_prompts(missing, self._template))
            for label, feat in zip(missing, feats):
                self._cache[label] = feat.detach().float().cpu()

    def features(self, labels: list[str]) -> torch.Tensor:
        self.precompute(labels)
        return torch.stack([self._cache[l] for l in labels], dim=0)


class MultilabelEval(EvalTask):
    name = "multilabel"
    OPTION_KEYS = frozenset({"target", "candidates", "max_negatives"})
    SUPPORTS_PREDICTIONS = True

    def run(self, model, ds_name: str, spec: DictConfig, cfg: DictConfig,
            *, records: list | None = None) -> dict:
        target_mode = str(spec.tasks.multilabel.target)
        if target_mode == "multihot":
            n_images, score_space, results = self._run_multihot(model, spec, cfg, records)
        elif target_mode == "per_image_candidates":
            n_images, score_space, results = self._run_per_image(model, spec, cfg, records)
        else:
            raise ValueError(
                f"Unknown multilabel target mode {target_mode!r}; use "
                "'multihot' or 'per_image_candidates'."
            )
        return make_result(
            self, ds_name, model, spec, cfg,
            n_images=n_images, score_space=score_space, metrics=results,
        )

    def _run_multihot(self, model, spec: DictConfig, cfg: DictConfig, records=None):
        dataset = build_spec_dataset(spec, cfg, model.transform)
        classnames = resolve_classnames(spec, dataset)
        txt_features = model.encode_texts(
            format_prompts(classnames, str(spec.prompt_template))
        )
        scale, bias = effective_calibration(*model.calibration)

        metrics = task_metrics(spec, cfg, self.name, num_classes=len(classnames))
        loader = make_dataloader(
            dataset,
            batch_size=int(cfg.eval_batch_size),
            shuffle=False,
            num_workers=int(cfg.num_workers),
            drop_last=False,
            collate_fn=collate_image_multihot(len(classnames)),
        )

        ids = ordered_ids(dataset) if records is not None else None
        topk = int(cfg.predictions.topk) if records is not None else 0

        n_images = 0
        score_space = "cosine"
        for batch in loader:
            img_features = model.encode_images(batch["pixel_values"])
            scores, score_space = contrastive_scores(
                img_features, txt_features, logit_scale=scale, logit_bias=bias
            )
            if records is not None:
                multihot = batch["label_multihot"]
                for j in range(scores.shape[0]):
                    pos = [int(i) for i in multihot[j].nonzero(as_tuple=True)[0].tolist()]
                    records.append(topk_record(
                        ids[n_images + j], scores[j], pos, topk=topk,
                    ))
            n_images += scores.shape[0]
            update_all(metrics, scores, batch["label_multihot"])
        return n_images, score_space, compute_all(metrics)

    def _run_per_image(self, model, spec: DictConfig, cfg: DictConfig, records=None):
        builder_name = str(spec.tasks.multilabel.candidates)
        if builder_name not in CANDIDATE_BUILDERS:
            raise ValueError(
                f"Unknown candidates builder {builder_name!r}; "
                f"available: {sorted(CANDIDATE_BUILDERS)}"
            )
        samples = CANDIDATE_BUILDERS[builder_name](spec, cfg)
        keep = limit_indices(len(samples), cfg)
        samples = [samples[i] for i in keep]

        bank = _TextBank(model, str(spec.prompt_template))
        bank.precompute(
            [l for s in samples for l in (*s["positives"], *s["negatives"])]
        )
        scale, bias = effective_calibration(*model.calibration)
        metrics = task_metrics(spec, cfg, self.name)

        n_images = 0
        score_space = "cosine"
        batch_size = int(cfg.eval_batch_size)
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            pixel_values = torch.stack(
                [
                    model.transform(Image.open(s["image_path"]).convert("RGB"))
                    for s in chunk
                ],
                dim=0,
            )
            # Rows are scored on CPU: candidate banks are cached there and the
            # per-image matmuls are tiny (1 x ~30 candidates).
            img_features = model.encode_images(pixel_values).detach().float().cpu()
            for row, sample in zip(img_features, chunk):
                candidates = sorted(set(sample["positives"]) | set(sample["negatives"]))
                txt_features = bank.features(candidates)
                scores, score_space = contrastive_scores(
                    row.unsqueeze(0), txt_features, logit_scale=scale, logit_bias=bias
                )
                positives = set(sample["positives"])
                target = torch.tensor([[c in positives for c in candidates]])
                if records is not None:
                    pos_idx = [i for i, c in enumerate(candidates) if c in positives]
                    records.append(topk_record(
                        sample["image_path"], scores[0], pos_idx,
                        topk=int(cfg.predictions.topk), candidates=candidates,
                    ))
                n_images += 1
                update_all(metrics, scores, target)
        return n_images, score_space, compute_all(metrics)
