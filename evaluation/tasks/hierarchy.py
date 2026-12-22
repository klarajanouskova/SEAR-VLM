"""Per-level zero-shot hierarchical classification task.

Dataset contract (uniform across ``ImageNetF`` and ``ImageNetHier``):

* ``dataset.levels`` — tuple of level names;
* ``dataset.level_names(level)`` — ``{id: display_name}`` vocabulary;
* ``dataset.level_labels(level)`` — per-image integer label at that level,
  aligned with loader order; ``-1`` marks an *orphan* (a leaf the level does
  not cover — WordNet coarse levels and BREEDS tasks do this by design).

Images are encoded **once** per batch; every level scores the same image
features against its own class-prompt bank. Orphan rows are masked out of a
level's metrics; each level reports its covered count as ``<level>/n``.

Multi-lemma WordNet class names ("animal, animate being, beast, …") read
unnaturally as prompts and depress coarse-level zero-shot; the spec's
``tasks.hierarchy.classname_lemma`` option (``first`` | ``full``) controls
whether only the first lemma is used.
"""
from __future__ import annotations

import torch
from omegaconf import DictConfig

from datasets.utils import collate_image_label, make_dataloader
from evaluation.metrics import compute_all, update_all
from evaluation.scoring import contrastive_scores, effective_calibration, format_prompts
from evaluation.tasks.base import (
    EvalTask,
    build_spec_dataset,
    make_result,
    task_metrics,
    unwrap_subset,
)


def classname_lemma(name: str, mode: str) -> str:
    """``first`` keeps just the first WordNet lemma ("animal"); ``full`` keeps
    the whole comma-joined string."""
    if mode == "first":
        return name.split(",")[0].strip()
    if mode == "full":
        return name
    raise ValueError(f"classname_lemma must be 'first' or 'full'; got {mode!r}.")


class HierarchyEval(EvalTask):
    name = "hierarchy"
    OPTION_KEYS = frozenset({"classname_lemma"})

    def run(self, model, ds_name: str, spec: DictConfig, cfg: DictConfig,
            *, records: list | None = None) -> dict:
        # records: not populated — hierarchy scores per WordNet level, so there is
        # no single (scores, target) per image (SUPPORTS_PREDICTIONS is False).
        dataset = build_spec_dataset(spec, cfg, model.transform)
        base, indices = unwrap_subset(dataset)
        opts = spec.tasks[self.name] or {}
        if "classname_lemma" not in opts:
            raise ValueError(
                "hierarchy task requires tasks.hierarchy.classname_lemma "
                "('first' or 'full') in the dataset spec."
            )
        lemma_mode = str(opts.classname_lemma)
        scale, bias = effective_calibration(*model.calibration)

        # Per level: prompt bank (encoded once), subset-aligned labels
        # (re-indexed to the sorted-id space, -1 = orphan), metric set.
        levels = {}
        for level in base.levels:
            names = base.level_names(level)
            ids_sorted = sorted(names)
            id_to_idx = {cid: i for i, cid in enumerate(ids_sorted)}
            prompts = format_prompts(
                [classname_lemma(names[cid], lemma_mode) for cid in ids_sorted],
                str(spec.prompt_template),
            )
            full_labels = [int(l) for l in base.level_labels(level)]
            # Orphanhood (-1) is a dataset-level statement; any OTHER id
            # missing from the level vocabulary is a loader bug and must not
            # be silently masked out as if it were an orphan.
            unknown = {l for l in full_labels if l != -1 and l not in id_to_idx}
            if unknown:
                raise ValueError(
                    f"{type(base).__name__} level {level!r} emits label ids "
                    f"{sorted(unknown)[:5]}... absent from level_names() — "
                    "label space and vocabulary are misaligned."
                )
            levels[level] = {
                "txt": model.encode_texts(prompts),
                "labels": torch.tensor(
                    [id_to_idx.get(full_labels[i], -1) for i in indices],
                    dtype=torch.long,
                ),
                "metrics": task_metrics(spec, cfg, self.name, num_classes=len(ids_sorted)),
                "n_covered": 0,
            }

        loader = make_dataloader(
            dataset,
            batch_size=int(cfg.eval_batch_size),
            shuffle=False,
            num_workers=int(cfg.num_workers),
            drop_last=False,
            collate_fn=collate_image_label,
        )

        n_images = 0
        score_space = "cosine"
        offset = 0
        for batch in loader:
            img_features = model.encode_images(batch["pixel_values"])
            b = img_features.shape[0]
            for state in levels.values():
                y = state["labels"][offset : offset + b].to(img_features.device)
                covered = y >= 0
                if not bool(covered.any()):
                    continue
                scores, score_space = contrastive_scores(
                    img_features[covered], state["txt"],
                    logit_scale=scale, logit_bias=bias,
                )
                state["n_covered"] += int(covered.sum())
                update_all(state["metrics"], scores, y[covered])
            offset += b
            n_images += b

        metrics: dict[str, float] = {}
        for level, state in levels.items():
            metrics[f"{level}/n"] = float(state["n_covered"])
            for key, value in compute_all(state["metrics"]).items():
                metrics[f"{level}/{key}"] = value

        return make_result(
            self, ds_name, model, spec, cfg,
            n_images=n_images, score_space=score_space, metrics=metrics,
        )
