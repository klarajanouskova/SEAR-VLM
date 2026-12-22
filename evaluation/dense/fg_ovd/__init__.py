"""FG-OVD fine-grained caption-ranking benchmark (Bianchi et al., CVPR 2024).

GT-box ranking of an object's positive caption against its attribute-substituted
hard negatives, over the 8 FG-OVD tracks (PACO-LVIS imagery). The COCO-detection
mAP FG-OVD leaderboards is degenerate under GT boxes (hard negatives are never
ground truth), so this task reports per-object *ranking* metrics — median rank /
rank@1 / a retrieval ``map`` — per track and macro-averaged. See
``evaluation/dense/fg_ovd/metrics.py``.
"""

from evaluation.dense.fg_ovd.loader import (
    TRACK_DISPLAY,
    TRACK_FILES,
    TRACK_ORDER,
    FgOvdInstance,
    FgOvdSample,
    load_fg_ovd,
)
from evaluation.dense.fg_ovd.metrics import FgOvdRankMeter, macro_over_tracks
from evaluation.dense.fg_ovd.runner import task_fg_ovd_ranking

__all__ = [
    "FgOvdInstance",
    "FgOvdSample",
    "FgOvdRankMeter",
    "TRACK_DISPLAY",
    "TRACK_FILES",
    "TRACK_ORDER",
    "load_fg_ovd",
    "macro_over_tracks",
    "task_fg_ovd_ranking",
]
