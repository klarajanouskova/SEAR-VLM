"""Detector-as-recognizer: an open-vocab detector (SAM3 / OWLv2) used as a
per-object recognizer, with NO SigLIP encoder involved. See ``runner.py`` for
the matching rule and ``metrics.py`` for the scoring."""

from evaluation.dense.detector_recognition.runner import task_detector_recognition

__all__ = ["task_detector_recognition"]
