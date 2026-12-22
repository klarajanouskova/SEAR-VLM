"""Merge the per-dataset MaskInversion region jsons into one results file.

A job-array run of the MaskInversion region suite uses one task per dataset,
each writing ``maskinversion_region_<dataset>.json``, because the eval's own
results-json merge is read-then-write and would race across concurrent tasks.
This recombines them into ``maskinversion_region.json`` — the file the report
tooling reads — after the array finishes.

    python scripts/eval/merge_maskinversion_region.py

Fails loudly on a shard whose row set or MaskInversion hyperparameters differ
from the others: mixing two protocols into one ``datasets`` block would produce a
table whose columns are silently not comparable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig

from util.path_config import setup


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="eval/maskinversion_region")
def main(cfg: DictConfig) -> None:
    setup(cfg, _PROJECT_ROOT)

    from util.path_config import report_out_dir

    out_dir = report_out_dir(cfg, str(cfg.out_subdir))
    shards = sorted(out_dir.glob("maskinversion_region_*.json"))
    if not shards:
        raise FileNotFoundError(
            f"no per-dataset shards (maskinversion_region_*.json) under {out_dir}"
        )

    merged: dict | None = None
    for path in shards:
        blk = json.loads(path.read_text())
        if merged is None:
            merged = {k: v for k, v in blk.items() if k != "datasets"}
            merged["datasets"] = {}
        else:
            for key in ("rows", "mask_inversion", "prompt_template", "resize_mode"):
                if blk.get(key) != merged.get(key):
                    raise ValueError(
                        f"{path.name} disagrees on {key!r}:\n"
                        f"  shard:  {blk.get(key)}\n  merged: {merged.get(key)}\n"
                        "Refusing to merge non-comparable protocols into one table."
                    )
        for name, entry in blk["datasets"].items():
            if name in merged["datasets"]:
                raise ValueError(f"dataset {name!r} appears in more than one shard")
            merged["datasets"][name] = entry
        print(f"  + {path.name}: {', '.join(blk['datasets'])}")

    dest = out_dir / str(cfg.get("out_name", "maskinversion_region.json"))
    dest.write_text(json.dumps(merged, indent=2))
    print(f"\nwrote {dest}  ({len(merged['datasets'])} datasets: "
          f"{', '.join(sorted(merged['datasets']))})")


if __name__ == "__main__":
    main()
