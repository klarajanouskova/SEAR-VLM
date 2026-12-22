"""Run threshold-free joint COCO-Stuff/Object evaluation from cached proposals."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig

from evaluation.dense.ovseg.evaluator import evaluate
from util.path_config import setup


@hydra.main(
    version_base=None,
    config_path=str(_PROJECT_ROOT / "conf"),
    config_name="eval/ovseg_joint",
)
def main(cfg: DictConfig) -> None:
    setup(cfg, _PROJECT_ROOT)
    result, output_path = evaluate(cfg, _PROJECT_ROOT)
    summary = {
        encoder: {
            benchmark: values["mIoU"]
            for benchmark, values in benchmarks.items()
        }
        for encoder, benchmarks in result["metrics"].items()
    }
    print(json.dumps(summary, indent=2))
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
