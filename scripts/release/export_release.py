"""Export a paper checkpoint as a release folder holding only the learned tensors.

Builds the task from the checkpoint's training recipe exactly as training and
evaluation do (:func:`finetune.build.build_task_from_recipe`), checks that the
checkpoint's frozen trunk equals the freshly built one, and writes the
trainable tensors and buffers with metadata (:mod:`finetune.release`):

    python scripts/release/export_release.py recipe=aaai_s1_qwen_large_hn \\
        ckpt_dir=<ckpt root>/finetune/aaai/aaai_s1_qwen_large_hn/best \\
        expected_step=24875

All paper models, with the selected steps from docs/provenance.md::

    CKPT=<ckpt root>/finetune/aaai
    while read run step; do
        python scripts/release/export_release.py recipe=$run \\
            ckpt_dir=$CKPT/$run/best expected_step=$step
    done <<'EOF'
    aaai_s1_qwen_large_hn 24875
    aaai_s1_qwen_large_loraall_hn 83248
    aaai_s1_qwen_clip_hn 12194
    aaai_s1_qwen_clip_loraall_hn 40323
    aaai_s1_qwen_dino_hn 28777
    aaai_s1_qwen_dino_loraall_hn 33167
    aaai_s1_qwen_eva02_hn 18207
    aaai_s1_qwen_eva02_loraall_hn 13169
    aaai_s1_qwen_eva02_large_hn 10730
    EOF

The checkpoint directory is only read. The pretrained backbone is loaded the
same way training loads it, so it comes from the same cache (``path.ckpt``) and
needs the same access (DINOv3 weights are gated).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig, OmegaConf

from util.path_config import setup


def _backbone_metadata(recipe_cfg: DictConfig, cache_dir) -> dict:
    """Which pretrained model the trunk is, for the release marker."""
    from finetune.release import hf_cached_revisions
    from models import backbone_spec

    alias, wrapper, kwargs = backbone_spec(str(recipe_cfg.models.default_backbone))
    model_id = kwargs.get("model_id")
    info = {
        "alias": alias,
        "wrapper": wrapper,
        "kwargs": {k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
                   for k, v in kwargs.items()},
        "input_resolution": OmegaConf.select(recipe_cfg, "models.input_resolution"),
    }
    if isinstance(model_id, str) and model_id.count("/") == 1 and not model_id.startswith("/"):
        info["hf_repo"] = model_id
        info["hf_cached_revisions"] = hf_cached_revisions(model_id, cache_dir)
    return info


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="release/export")
def main(cfg: DictConfig) -> None:
    setup(cfg, _PROJECT_ROOT)

    from finetune.build import build_task_from_recipe, compose_recipe
    from finetune.release import export_release, release_config_yaml
    from models import backbone_spec
    from util.git_provenance import git_provenance

    recipe = str(cfg.recipe)
    overrides = [str(o) for o in (cfg.recipe_overrides or [])]
    ckpt_dir = Path(str(cfg.ckpt_dir)).expanduser()
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint dir not found: {ckpt_dir}")
    out_dir = (
        Path(str(cfg.out_dir)).expanduser() if cfg.out_dir
        else Path(cfg.path.out) / "release" / recipe
    )

    recipe_cfg = compose_recipe(f"finetune/{recipe}", path_cfg=cfg.path, overrides=overrides)
    # fp32 build, as the dense evaluation loader builds it. export_release casts
    # the fresh trunk to the checkpoint's storage dtype before comparing.
    built = build_task_from_recipe(
        recipe_cfg, preload_dtype=None, for_training=False, device=str(cfg.models.device)
    )
    task = built.task.eval()

    cache_dir = cfg.models.get("cache_dir") or cfg.path.get("ckpt")
    meta = export_release(
        task,
        ckpt_dir,
        out_dir,
        recipe=recipe,
        config_yaml=release_config_yaml(recipe_cfg),
        metadata={
            "recipe_overrides": overrides,
            "backbone": _backbone_metadata(recipe_cfg, cache_dir),
            "code": git_provenance(_PROJECT_ROOT),
        },
        expected_step=cfg.expected_step,
        frozen_atol=float(cfg.frozen_atol),
        overwrite=bool(cfg.overwrite),
        wrapper=backbone_spec(str(recipe_cfg.models.default_backbone))[1],
    )
    if meta["code"].get("dirty"):
        print("[release] warning: the repository has uncommitted changes.")
    size_mb = (out_dir / meta["weights_file"]).stat().st_size / 1e6
    print(json.dumps({
        "recipe": recipe,
        "step": meta["step"],
        "out_dir": str(out_dir),
        "weights_mb": round(size_mb, 1),
        "kept_params_M": round(meta["kept"]["num_params"] / 1e6, 2),
        "kept_tensors": meta["kept"]["num_tensors"],
        "frozen_tensors": meta["frozen"]["num_tensors"],
        "frozen_dtype": meta["frozen"]["dtype"] if isinstance(meta["frozen"]["dtype"], str) else "mixed",
        "base": meta["backbone"].get("hf_repo", meta["backbone"]["alias"]),
        "base_revisions": meta["backbone"].get("hf_cached_revisions"),
    }, indent=1))


if __name__ == "__main__":
    main()
