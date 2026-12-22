"""Detector-recognition scoring — pure metric math (no model / no I/O).

Mirrors the ``<task>/metrics.py`` + ``<task>/runner.py`` split used elsewhere
in the package (e.g. ``region_recognition``). One :class:`DetectorRecognitionMeter`
per detector accumulates over every GT instance of a benchmark.
"""
from __future__ import annotations


class DetectorRecognitionMeter:
    """Accumulate detector-recognition tallies for ONE detector across images.

    A GT instance is "localized" when the detector produced at least one
    detection whose IoU against the GT box clears ``match_iou`` (regardless of
    its predicted class); "correct" (``top1``) requires BOTH localization and
    a matching class. ``acc_among_localized`` isolates the classification
    error from the (usually larger, detector-specific) localization error.
    """

    def __init__(self) -> None:
        self.n = 0
        self.n_correct = 0
        self.n_localized = 0
        self.n_correct_among_localized = 0

    def update(
        self, admissible_labels: "tuple[str, ...] | list[str]", pred_label: str | None,
        *, matched: bool,
    ) -> bool:
        """Record one GT instance. Returns whether the prediction was correct
        (for viz).

        ``admissible_labels`` is EVERY name that is correct for this instance —
        ``(label, *extra_labels)``, the same ReaL-style admissible set
        ``region_recognition`` scores the encoder against. The detector must get
        the identical credit: on a box annotated ``[African elephant, tusker]`` a
        detector answering "tusker" is right, exactly as the encoder is —
        otherwise the encoder-vs-detector comparison is biased against the
        detector on precisely the boxes with several true names. Single-name
        datasets pass a one-element tuple, where this reduces to plain equality.
        """
        if isinstance(admissible_labels, str):
            # A bare string would make `pred in admissible` a SUBSTRING test
            # ("cat" in "wildcat wildcat") — silently wrong. Fail fast instead.
            raise TypeError(
                "admissible_labels must be a tuple/list of names, not a bare "
                f"string ({admissible_labels!r}); pass (label, *extra_labels)."
            )
        self.n += 1
        correct = pred_label is not None and pred_label in admissible_labels
        if matched:
            self.n_localized += 1
            if correct:
                self.n_correct_among_localized += 1
        if correct:
            self.n_correct += 1
        return correct

    def compute(self) -> dict[str, float]:
        n = max(1, self.n)
        out: dict[str, float] = {
            "top1": self.n_correct / n,
            "localized_rate": self.n_localized / n,
            "n_gt": float(self.n),
        }
        if self.n_localized:
            out["acc_among_localized"] = self.n_correct_among_localized / self.n_localized
        return out
