"""Visual Genome dev-val: object naming, attribute grounding, region-caption retrieval.

See ``schema.py`` for why this exists (in-domain annotation-store validation does
not rank checkpoints) and what each probe measures.
"""

from evaluation.dense.visual_genome.loader import load_visual_genome, shard_path
from evaluation.dense.visual_genome.runner import (
    task_attribute_recognition,
    task_region_caption,
)
from evaluation.dense.visual_genome.schema import (
    ATTRIBUTE_FAMILIES,
    VG_TRAIN_FOLDER,
    VG_VAL_FOLDER,
    CaptionRegion,
    VGInstance,
    VGSample,
    VGVocabulary,
)

__all__ = [
    "ATTRIBUTE_FAMILIES",
    "VG_TRAIN_FOLDER",
    "VG_VAL_FOLDER",
    "CaptionRegion",
    "VGInstance",
    "VGSample",
    "VGVocabulary",
    "load_visual_genome",
    "shard_path",
    "task_attribute_recognition",
    "task_region_caption",
]
