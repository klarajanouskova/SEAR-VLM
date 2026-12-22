"""Per-instance JSONL sidecar for failure-case analysis.

``region_recognition``/``detector_recognition`` can each optionally dump one
JSON record per (matched) GT instance — the raw material a *separate*,
not-yet-built gallery script uses to render failure cases. This module only
writes the records; it does no filtering (that is the gallery script's job —
every matched instance is emitted, not just the wrong ones, so the same file
also serves calibration/uncertainty analyses later) and no rendering.

Both task runners share a core schema so a downstream script can ``JOIN`` the
two files on ``(uid, instance_idx)``:

    uid, instance_idx, image_path, dataset, gt_label, box_xywh_norm (GT box),
    candidates, matched, match_iou, det_box_xyxy_px, det_score

plus task-specific fields (``encoder_*`` for region_recognition,
``detector_*`` for detector_recognition — see each runner's ``runner.py``).

Nothing here is imported/executed unless a task runner is actually given a
``save_failures_dir`` (``scripts/eval/dense_bench.py``'s ``save_failures``
config knob, default ``false``) — off by default, zero cost when unset.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

_SLUG_RE = re.compile(r"[^a-zA-Z0-9]+")


def slug(text: str) -> str:
    """Filesystem-safe stem, e.g. ``"SACo-Gold (metaclip_a)"`` -> ``"SACo_Gold_metaclip_a"``."""
    return _SLUG_RE.sub("_", text).strip("_")


def write_failure_jsonl(save_failures_dir: Path, filename_stem: str, records: list[dict]) -> Path:
    """Write ``records`` as one JSON object per line to
    ``<save_failures_dir>/<filename_stem>.jsonl``.

    Creates ``save_failures_dir`` (``mkdir(parents=True, exist_ok=True)``) —
    any failure here (bad permissions, a plain file occupying the path, ...)
    propagates rather than being swallowed, per the repo's fail-fast
    convention. Called only when the caller has already decided to emit
    (region_recognition additionally gates this on ``region_source``; see
    ``evaluation.dense.region_recognition.runner``).
    """
    save_failures_dir.mkdir(parents=True, exist_ok=True)
    path = save_failures_dir / f"{filename_stem}.jsonl"
    body = "\n".join(json.dumps(r) for r in records)
    path.write_text(f"{body}\n" if records else "", encoding="utf-8")
    return path
