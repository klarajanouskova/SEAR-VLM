"""Task-based evaluation entry point.

Runs one task (classification, multilabel, …) for one model over every
dataset spec that supports it — or an explicit subset::

    python scripts/eval/run.py task=multilabel
    python scripts/eval/run.py task=classification 'datasets_filter=[imagenet]'
    python scripts/eval/run.py task=multilabel 'datasets_filter=[reimagenet]' \\
        model.kind=checkpoint model.ckpt_dir=<path.ckpt>/<run>/last model.label=<run>

Config: ``conf/eval/run.yaml`` (see ``docs/evaluation.md``). Results:
``<path.out>/<out_subdir>/<task>/<dataset>/<model.label>/results.json``.
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig

from util.path_config import setup


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="eval/run")
def main(cfg: DictConfig) -> None:
    setup(cfg, _PROJECT_ROOT)

    from evaluation.runner import run_eval

    run_eval(cfg)


if __name__ == "__main__":
    main()
