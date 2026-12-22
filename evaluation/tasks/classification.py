"""Zero-shot single-label classification task.

Dataset contract: integer labels via ``collate_image_label``. The model's
class-text bank is built once from the spec's class names + prompt template;
per batch, calibrated contrastive scores feed the configured metrics
(``accuracy`` needs the ``num_classes`` context). ``real_accuracy`` does NOT
fit here — it needs multi-hot ``(B, C)`` admissible-set targets, which this
task's ``(B,)`` int labels fail ``_validate`` on; use the multilabel task's
multi-hot path for ReaL-style scoring.
"""
from __future__ import annotations

from omegaconf import DictConfig

from datasets.utils import collate_image_label, make_dataloader
from evaluation.metrics import compute_all, update_all
from evaluation.predictions import topk_record
from evaluation.scoring import contrastive_scores, effective_calibration, format_prompts
from evaluation.tasks.base import (
    EvalTask,
    build_spec_dataset,
    make_result,
    ordered_ids,
    resolve_classnames,
    task_metrics,
)


class ClassificationEval(EvalTask):
    name = "classification"
    SUPPORTS_PREDICTIONS = True

    def run(self, model, ds_name: str, spec: DictConfig, cfg: DictConfig,
            *, records: list | None = None) -> dict:
        dataset = build_spec_dataset(spec, cfg, model.transform)
        classnames = resolve_classnames(spec, dataset)
        prompts = format_prompts(classnames, str(spec.prompt_template))
        txt_features = model.encode_texts(prompts)
        scale, bias = effective_calibration(*model.calibration)

        metrics = task_metrics(spec, cfg, self.name, num_classes=len(classnames))
        loader = make_dataloader(
            dataset,
            batch_size=int(cfg.eval_batch_size),
            shuffle=False,
            num_workers=int(cfg.num_workers),
            drop_last=False,
            collate_fn=collate_image_label,
        )
        # shuffle=False + drop_last=False -> batch order is dataset order, so the
        # running offset indexes ``ids`` (the per-image store key).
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
                labels = batch["label"].tolist()
                for j in range(scores.shape[0]):
                    records.append(topk_record(
                        ids[n_images + j], scores[j], int(labels[j]), topk=topk,
                    ))
            n_images += scores.shape[0]
            update_all(metrics, scores, batch["label"])

        return make_result(
            self, ds_name, model, spec, cfg,
            n_images=n_images, score_space=score_space, metrics=compute_all(metrics),
        )
