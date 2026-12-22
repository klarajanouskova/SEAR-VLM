"""Every shipped Hydra config composes, and every reference to a training recipe
points at a recipe that exists.

Evaluation configs rebuild trained checkpoints by composing their training
recipe (``config_name: finetune/<recipe>`` in an encoder column, or
``model.recipe`` for the task runner). A reference to a missing recipe only
fails when that column is reached at run time, so this test checks them all
up front.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, ListConfig, OmegaConf

import util.path_config  # noqa: F401  (registers the resolvers the eval configs use)

ROOT = Path(__file__).resolve().parents[1]
CONF = ROOT / "conf"
# Recipes reference ${path.data}; the entry points fill it from the path
# profile at run time, so composition-only tests provide a placeholder root.
_PATH = ["+path.data=/data", "+path.out=/out", "+path.ckpt=/ckpt",
         "+path.report=/report", "+path.predictions=/pred"]


def _primary_configs() -> list[str]:
    """Config names a user passes to ``--config-name``.

    Top-level files of conf/, conf/eval/, conf/finetune/, conf/report_gen/ and
    conf/download/. Files in subfolders of those (checkpoint groups, dataset and
    task groups, path profiles, the shared fragments in conf/eval/_shared/) are
    config groups or includes, not entry points.
    """
    names = [p.stem for p in CONF.glob("*.yaml")]
    for group in ("eval", "finetune", "report_gen", "download"):
        names += [f"{group}/{p.stem}" for p in (CONF / group).glob("*.yaml")]
    return sorted(names)


def _compose(name: str, overrides: list[str] | None = None) -> DictConfig:
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        try:
            return compose(config_name=name, overrides=_PATH + list(overrides or []))
        except Exception:
            # Configs that already define `path` reject the `+path.*` appends.
            return compose(config_name=name, overrides=list(overrides or []))


def _recipe_exists(recipe: str) -> bool:
    return (CONF / "finetune" / f"{recipe.removeprefix('finetune/')}.yaml").is_file()


def _finetuned_recipes(cfg: DictConfig) -> list[str]:
    encoders = cfg.get("encoders")
    if not isinstance(encoders, DictConfig):
        return []
    finetuned = encoders.get("finetuned")
    if finetuned is None:
        return []
    assert isinstance(finetuned, ListConfig)
    return [str(e.config_name) for e in finetuned if e.get("config_name")]


PRIMARY = _primary_configs()
CKPT_GROUPS = sorted(p.stem for p in (CONF / "eval" / "aaai_ckpt").glob("*.yaml"))
SHARED_FRAGMENTS = sorted(p.stem for p in (CONF / "eval" / "_shared").glob("*.yaml"))


@pytest.mark.parametrize("name", PRIMARY)
def test_config_composes(name):
    cfg = _compose(name)
    for recipe in _finetuned_recipes(cfg):
        assert _recipe_exists(recipe), f"{name}: encoder column needs missing recipe {recipe}"
    model = cfg.get("model")
    if isinstance(model, DictConfig) and model.get("recipe"):
        assert _recipe_exists(str(model.recipe)), f"{name}: model.recipe {model.recipe} is missing"


@pytest.mark.parametrize("group", CKPT_GROUPS)
def test_checkpoint_group_points_at_a_recipe(group):
    cfg = OmegaConf.load(CONF / "eval" / "aaai_ckpt" / f"{group}.yaml")
    for entry in cfg.encoders.get("finetuned") or []:
        assert _recipe_exists(str(entry.config_name)), (
            f"aaai_ckpt/{group}: recipe {entry.config_name} is missing"
        )
        assert str(entry.label) == group, "a checkpoint column is labelled after its group"


@pytest.mark.parametrize("group", CKPT_GROUPS)
def test_checkpoint_group_selects_into_a_benchmark(group):
    cfg = _compose("eval/aaai_lvis", [f"eval/aaai_ckpt@aaai_ckpt={group}"])
    for recipe in _finetuned_recipes(cfg):
        assert _recipe_exists(recipe)


@pytest.mark.parametrize("fragment", SHARED_FRAGMENTS)
def test_shared_fragment_is_used(fragment):
    # A fragment no primary config selects is dead protocol text that can drift.
    users = [p.name for p in (CONF / "eval").glob("*.yaml")
             if f"- _shared/{fragment}\n" in p.read_text()]
    assert users, f"conf/eval/_shared/{fragment}.yaml is not selected by any eval config"


EVAL_CONFIGS = sorted(f"eval/{p.stem}" for p in (CONF / "eval").glob("*.yaml"))


@pytest.mark.parametrize("name", EVAL_CONFIGS)
def test_dense_benchmark_config_validates(name):
    # The dense runner validates before building any model; run the same check
    # on every shipped config that declares a benchmark matrix.
    from evaluation.dense.config import validate_eval_config

    cfg = _compose(name)
    if "benchmarks" not in cfg:
        pytest.skip("not a dense benchmark config")
    validate_eval_config(cfg)


def test_training_entry_point_default_recipe_exists():
    src = (ROOT / "scripts" / "finetune" / "finetune.py").read_text()
    assert 'config_name="finetune/aaai_s1_qwen_large_hn"' in src
    _compose("finetune/aaai_s1_qwen_large_hn")


def _entry_point_configs() -> list[tuple[str, str]]:
    import re

    found = []
    for script in sorted((ROOT / "scripts").rglob("*.py")):
        src = script.read_text()
        names = re.findall(r'config_name\s*=\s*"([^"]+)"', src)
        paths = re.findall(r'config_path\s*=\s*"([^"]+)"', src)
        for name in names:
            # Every entry point resolves config_path relative to its own file.
            sub = ""
            if paths:
                conf_dir = (script.parent / paths[0]).resolve()
                sub = str(conf_dir.relative_to(CONF)) if conf_dir != CONF else ""
            found.append((str(script.relative_to(ROOT)), f"{sub}/{name}" if sub else name))
    return found


@pytest.mark.parametrize(("script", "name"), _entry_point_configs())
def test_entry_point_default_config_composes(script, name):
    assert (CONF / f"{name}.yaml").is_file(), f"{script} needs conf/{name}.yaml"
    _compose(name)


def test_region_grid_uses_the_paper_saco_negative_cap():
    # The paper scores SACo-Gold regions against up to 20 verified-absent negatives.
    cfg = _compose("eval/sear_region")
    assert int(cfg.datasets.saco_gold.max_negatives) == 20
