"""Result containers shared by every dense-benchmark task."""

from __future__ import annotations

from dataclasses import dataclass, field

# metrics.json schema. Bumped to 2 when the task keys were renamed
# (owl_localization -> detection; zeroshot_seg_<mode> -> zeroshot_segmentation
# + variant) and the metric swaps landed (mIoU_oracle, region_top5 over C>5,
# torchmetrics AP) — downstream tooling can detect the discontinuity.
METRICS_SCHEMA_VERSION = 2


@dataclass
class VizItem:
    title: str
    caption: str
    panels: list[tuple[str, str]]  # (panel label, base64 png)


@dataclass
class TaskResult:
    task: str
    dataset: str  # human display label, e.g. "SACo-Gold (metaclip_a)"
    metrics: dict[str, dict[str, float]]  # encoder name -> {metric: value}
    note: str = ""
    viz: list[VizItem] = field(default_factory=list)
    variant: str = ""  # sub-flavour of the task (e.g. seg readout mode)
    seconds: float = 0.0  # wall-clock of the task's dispatch on this benchmark
    # (set by the driver; shared across a task's variant rows — a task that fans
    # out to box+mask+histogram results stamps the same total on each).
    dataset_key: str = ""  # registry key, e.g. "saco_gold" (set by the driver).
    # `dataset` is prose meant for a report heading; this is the stable identifier
    # to build metric names from (finetune.dense_val emits val/dev/<key>/<metric>).
