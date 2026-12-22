"""Optional SAM3 / OWLv2-grounding handles shared by predicted region sources
(``evaluation.dense.region_source``) and the ``detector_recognition`` task.

Two *different* OWLv2 roles already exist in this package — ``encoders.
owlv2_detector`` (the HF reference detector merged into the ``detection``
table, :mod:`evaluation.dense.detection.owlv2_ref`) and ``encoders.owlv2_seg``
(a per-token dense encoder column). This module adds a THIRD, independent role
— OWLv2 as a **class-agnostic grounding proposer** — plus SAM3. All three roles
are only *views*: the weights come from the repo's single OWLv2 loader
(:func:`localization.owlv2.load_owlv2`, the same backend the CC3M
grounding/box-refinement pipelines use) and single SAM3 loader
(:func:`localization.sam3.load_sam3`). Neither handle here is a `DenseEncoder`
column; both are lazily-built and threaded through
:class:`~evaluation.dense.runner._TaskCtx` so the region-source resolver and the
detector-recognition runner can share them.

Loading is expensive (multi-GB checkpoints), so
:func:`requested_localizers` inspects ``cfg.benchmarks`` up front — a config
that never asks for a predicted ``region_source`` or a ``detector_recognition``
detector never triggers a SAM3 / OWLv2-grounding load. There is deliberately NO
separate ``encoders.sam3.enabled`` / ``encoders.owlv2_grounding.enabled`` flag:
whether to build is fully determined by the task options a benchmark declares,
so there is exactly one place (the ``tasks:`` block) to say "use OWLv2
grounding" — a redundant second flag could drift out of sync with the tasks
that actually need it.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Localizers:
    """Loaded SAM3 / OWLv2-grounding backends — either may be absent (``None``
    model = not requested by any benchmark entry in this run).

    ``sam3_model_id`` / ``owlv2_model_id`` name the loaded checkpoints; they are
    part of the persistent :class:`localization.detection_store.DetectionStore`
    ``detect_config`` validation (a record computed with a different checkpoint
    must never be reused), stamped by :func:`build_localizers`.
    """

    sam3_processor: object | None = None
    sam3_model: object | None = None
    sam3_device: str = "cpu"
    sam3_model_id: str = ""

    owlv2_processor: object | None = None
    owlv2_model: object | None = None
    owlv2_device: str = "cpu"
    owlv2_model_id: str = ""
    owlv2_objectness_top_k: int = 80
    owlv2_nms_iou: float = 0.5

    @property
    def has_sam3(self) -> bool:
        return self.sam3_model is not None

    @property
    def has_owlv2(self) -> bool:
        return self.owlv2_model is not None

    def require_sam3(self, context: str) -> None:
        if not self.has_sam3:
            raise RuntimeError(
                f"{context} needs SAM3 but no SAM3 localizer was built — set "
                "encoders.sam3 (model_id) and make sure a benchmark task actually "
                "requests it (a region_source with a sam3 detector or a SAM3 mask "
                "refine — sam3_*, *_sam3_mask — or detector_recognition.detectors "
                "including 'sam3')."
            )

    def require_owlv2(self, context: str) -> None:
        if not self.has_owlv2:
            raise RuntimeError(
                f"{context} needs OWLv2 grounding but no OWLv2 localizer was "
                "built — set encoders.owlv2_grounding (model_id) and make sure a "
                "benchmark task actually requests it (region_source: "
                "owlv2_*, or detector_recognition.detectors including 'owlv2')."
            )


# --------------------------------------------------------------------------- #
# Usage scan: does ANY benchmark entry actually need SAM3 / OWLv2 grounding?
# --------------------------------------------------------------------------- #

def requested_localizers(cfg) -> tuple[bool, bool]:
    """Scan ``cfg.benchmarks`` for task options that need SAM3 / OWLv2 grounding.

    Returns ``(needs_sam3, needs_owlv2)``. Looks at every benchmark entry's
    ``region_recognition`` / ``region_multilabel`` ``region_source`` and every
    ``detector_recognition.detectors`` list — the only two features that
    consume these handles.
    """
    # Derived from the region-source spec registry, so the "which localizer does
    # this source need" logic lives in exactly one place (lazy import: region_source
    # imports Localizers from here, so a top-level import would cycle).
    from evaluation.dense.region_source import OWLV2_REGION_SOURCES, SAM3_REGION_SOURCES

    needs_sam3 = False
    needs_owlv2 = False
    for bench in cfg.benchmarks:
        tasks = bench.get("tasks") or {}
        for tname in ("region_recognition", "region_multilabel"):
            opts = tasks.get(tname)
            if not opts:
                continue
            rs = str(opts.get("region_source", "gt"))
            needs_sam3 = needs_sam3 or rs in SAM3_REGION_SOURCES
            needs_owlv2 = needs_owlv2 or rs in OWLV2_REGION_SOURCES
        dopts = tasks.get("detector_recognition")
        if dopts:
            dets = {str(d) for d in (dopts.get("detectors") or [])}
            needs_sam3 = needs_sam3 or "sam3" in dets
            needs_owlv2 = needs_owlv2 or "owlv2" in dets
    return needs_sam3, needs_owlv2


# --------------------------------------------------------------------------- #
# Builders — called by scripts/eval/dense_bench.py only when requested
# --------------------------------------------------------------------------- #

def build_sam3_localizer(cfg, device: torch.device) -> tuple[object, object]:
    """Load SAM3 from ``cfg.encoders.sam3`` (must be declared in the config)."""
    from localization.sam3 import load_sam3

    scfg = cfg.encoders.sam3
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    cache_dir = cfg.models.get("cache_dir") or str(cfg.path.ckpt)
    return load_sam3(
        str(scfg.model_id), str(device), scfg.get("hf_token"), dtype, cache_dir=cache_dir,
    )


def build_owlv2_grounding_localizer(cfg, device: torch.device) -> tuple[object, object]:
    """Load OWLv2 (grounding role) from ``cfg.encoders.owlv2_grounding``."""
    from localization.owlv2 import load_owlv2

    ocfg = cfg.encoders.owlv2_grounding
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    cache_dir = cfg.models.get("cache_dir") or str(cfg.path.ckpt)
    return load_owlv2(str(ocfg.model_id), str(device), dtype, cache_dir=cache_dir)


def build_localizers(
    cfg, device: torch.device, *, needs: tuple[bool, bool] | None = None,
) -> Localizers:
    """Build exactly the requested localizers; untouched fields stay ``None``.

    By default the request is derived by scanning ``cfg.benchmarks`` (the
    ``dense_bench`` path — :func:`requested_localizers`). The task-based
    ``scripts/eval/run.py`` path has no ``benchmarks`` list (one region_source
    per run, declared in the dataset spec), so it passes ``needs=(needs_sam3,
    needs_owlv2)`` explicitly — the loader config (``cfg.encoders.sam3`` /
    ``cfg.encoders.owlv2_grounding``) is read the same way in both."""
    needs_sam3, needs_owlv2 = needs if needs is not None else requested_localizers(cfg)
    loc = Localizers()
    if needs_sam3:
        proc, model = build_sam3_localizer(cfg, device)
        loc.sam3_processor, loc.sam3_model, loc.sam3_device = proc, model, str(device)
        loc.sam3_model_id = str(cfg.encoders.sam3.model_id)
    if needs_owlv2:
        proc, model = build_owlv2_grounding_localizer(cfg, device)
        ocfg = cfg.encoders.owlv2_grounding
        loc.owlv2_processor, loc.owlv2_model, loc.owlv2_device = proc, model, str(device)
        loc.owlv2_model_id = str(ocfg.model_id)
        loc.owlv2_objectness_top_k = int(ocfg.get("objectness_top_k", 80))
        loc.owlv2_nms_iou = float(ocfg.get("nms_iou", 0.5))
    return loc
