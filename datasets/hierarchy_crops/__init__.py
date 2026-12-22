"""Hierarchy-crops dataset: global image + caption plus region crops with
hierarchy-augmented local captions, for SigLIP hierarchy/calibration finetuning.
"""
from datasets.hierarchy_crops.collate import HierarchyCropsCollator
from datasets.hierarchy_crops.hierarchy_crops import HierarchyCrops
from datasets.hierarchy_crops.sample import HierarchyConfig, build_sample

__all__ = ["HierarchyCrops", "HierarchyConfig", "HierarchyCropsCollator", "build_sample"]
