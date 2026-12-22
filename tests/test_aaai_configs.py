"""Config-contract tests for the paper training recipes.

These lock the recipe values the released checkpoints were trained with: a
change here changes what a rerun trains.

Three families:
  aaai_s1_*       grounded-concept pretrain (fresh, 8 epochs)
  aaai_s2_*       qwen finish, warm-started from the matching s1 best/ (3 epochs)
  aaai_s1_qwen_*  single-stage STRAP training, the paper's SEAR models: the s2
                  recipe+data from a COLD start (8 epochs, no warm start)
"""
import pytest
from hydra import compose, initialize

# Recipes reference ${path.data}; the training entry point fills it from the path
# profile at run time, so composition-only tests provide a placeholder root.
_PATH = "+path.data=/data"

RUNS = {
    "aaai_s1_base":   dict(backbone="siglip2_base_384",  epochs=8, hn=False, resume=None),
    "aaai_s1_large":  dict(backbone="siglip2_large_384", epochs=8, hn=False, resume=None),
    "aaai_s2_base_hn":   dict(backbone="siglip2_base_384",  epochs=3, hn=True,  resume="???"),
    "aaai_s2_base_nohn": dict(backbone="siglip2_base_384",  epochs=3, hn=False, resume="???"),
    "aaai_s2_large_hn":  dict(backbone="siglip2_large_384", epochs=3, hn=True,  resume="???"),
    "aaai_s1_qwen_base_hn":   dict(backbone="siglip2_base_384",  epochs=8, hn=True,  resume=None),
    "aaai_s1_qwen_base_nohn": dict(backbone="siglip2_base_384",  epochs=8, hn=False, resume=None),
    "aaai_s1_qwen_large_hn":  dict(backbone="siglip2_large_384", epochs=8, hn=True,  resume=None),
}

# The two frozen stage-2 qwen snapshots. Both the s2 runs and the
# single-stage controls must train on EXACTLY these — that identity is the whole
# point of the comparison.
QWEN_KEY_INDEXES = {
    "cc3m_longsv": "cc3m_qwen_aaai_1m.frozen.txt",
    "datacomp_recapdiverse": "datacomp_qwen_aaai_1m.frozen.txt",
}


@pytest.mark.parametrize("name,exp", RUNS.items())
def test_aaai_config_contract(name, exp):
    with initialize(version_base=None, config_path="../conf"):
        cfg = compose(config_name=f"finetune/{name}",
                      overrides=[_PATH, "run_name=test", "resume_from=/tmp/x"] if exp["resume"] else [_PATH, "run_name=test"])
    assert cfg.adapter.name == "pool_head"
    assert cfg.models.default_backbone == exp["backbone"]
    assert cfg.epochs == exp["epochs"]
    assert cfg.region.hard_negatives is exp["hn"]
    assert cfg.region.max_hard_negatives_per_region == 2
    assert cfg.region.selection == "random"
    assert cfg.region.max_regions_per_image == 6
    assert cfg.text.source == "random_form"
    assert cfg.loss.kwargs.soft_match is False
    assert cfg.monitor == "val/dev/mean" and cfg.monitor_mode == "max"
    assert cfg.evals_per_epoch == 8 and cfg.eval_at_start is True
    assert cfg.optim.lr == 5e-4 and cfg.scheduler.warmup_steps == 500
    # Val carve for the train_datasets path lives under data.val (read by
    # build_train_val_sets, which needs a `source` naming a train node — a bare
    # fraction is rejected). Diagnostic only; best/ selects on val/dev/mean.
    assert cfg.seed == 0
    assert cfg.data.val.source == "cc3m_longsv"
    assert cfg.data.val.num_images == 2000
    assert cfg.logging.enabled is False and cfg.logging.entity is None
    assert cfg.project_line == "aaai"
    assert cfg.data.persistent_workers is False
    # The two train_datasets KEYS are override SLOTS shared by all three
    # families (aaai_s2 swaps what they hold, not their names), so the key set
    # alone cannot tell the stage-1 data from the qwen data — assert the node
    # contents for that.
    assert set(cfg.train_datasets) == {"datacomp_recapdiverse", "cc3m_longsv"}
    if name.startswith("aaai_s1_qwen"):
        # Single-stage control: qwen data (as s2) but a COLD start. resume_mode
        # must be back to base.yaml's fresh-run setting — leaving aaai_s2's
        # `weights` here would trip the trainer's "weights needs resume_from"
        # guard, or worse, silently train from an unintended checkpoint.
        assert cfg.resume_mode == "full"
        assert cfg.resume_from is None
        for slot, index_name in QWEN_KEY_INDEXES.items():
            assert cfg.train_datasets[slot].api_annotations_key_index.endswith(index_name)
    elif name.startswith("aaai_s2"):
        assert cfg.resume_mode == "weights"
        for slot, index_name in QWEN_KEY_INDEXES.items():
            assert cfg.train_datasets[slot].api_annotations_key_index.endswith(index_name)
    else:
        for slot, index_name in QWEN_KEY_INDEXES.items():
            assert not str(cfg.train_datasets[slot].get("api_annotations_key_index") or "").endswith(index_name)


def test_s2_hn_and_nohn_differ_only_in_hard_negatives():
    with initialize(version_base=None, config_path="../conf"):
        a = compose(config_name="finetune/aaai_s2_base_hn",  overrides=[_PATH, "run_name=x", "resume_from=/tmp/x"])
        b = compose(config_name="finetune/aaai_s2_base_nohn", overrides=[_PATH, "run_name=x", "resume_from=/tmp/x"])
    a.region.hard_negatives = b.region.hard_negatives
    from omegaconf import OmegaConf
    assert OmegaConf.to_yaml(a) == OmegaConf.to_yaml(b)


def test_s1_qwen_hn_and_nohn_differ_only_in_hard_negatives():
    with initialize(version_base=None, config_path="../conf"):
        a = compose(config_name="finetune/aaai_s1_qwen_base_hn",   overrides=[_PATH, "run_name=x"])
        b = compose(config_name="finetune/aaai_s1_qwen_base_nohn", overrides=[_PATH, "run_name=x"])
    a.region.hard_negatives = b.region.hard_negatives
    from omegaconf import OmegaConf
    assert OmegaConf.to_yaml(a) == OmegaConf.to_yaml(b)


@pytest.mark.parametrize("control,warm", [
    ("aaai_s1_qwen_base_hn",   "aaai_s2_base_hn"),
    ("aaai_s1_qwen_base_nohn", "aaai_s2_base_nohn"),
    ("aaai_s1_qwen_large_hn",  "aaai_s2_large_hn"),
    ("aaai_s1_qwen_clip_hn",         "aaai_s2_clip_hn"),
    ("aaai_s1_qwen_dino_hn",         "aaai_s2_dino_hn"),
])
def test_s1_qwen_control_matches_s2_except_epochs_and_resume(control, warm):
    """The control arm is the stage-2 run 'run as phase 1' — nothing else.

    If any other knob drifts between the two, the single-stage vs. two-stage
    comparison stops being about the stage-1 pretrain, so pin it: after
    normalising ONLY the epoch budget (8) and the warm-start
    fields, the two configs must be byte-identical.
    """
    from omegaconf import OmegaConf
    with initialize(version_base=None, config_path="../conf"):
        a = compose(config_name=f"finetune/{control}", overrides=[_PATH, "run_name=x"])
        b = compose(config_name=f"finetune/{warm}",    overrides=[_PATH, "run_name=x"])
    a.epochs = b.epochs
    a.resume_mode = b.resume_mode
    a.resume_from = b.resume_from
    assert OmegaConf.to_yaml(a) == OmegaConf.to_yaml(b)


def test_eva02_qwen_control_config_contract():
    """aaai_s1_qwen_eva02_{hn,loraall_hn} have no aaai_s2_eva02_hn sibling to
    diff against (no two-stage curriculum was built for this backbone — only
    the single-stage qwen control), so this asserts the key fields directly
    instead of the "matches s2 except epochs/resume" identity check the other
    backbones get.
    """
    with initialize(version_base=None, config_path="../conf"):
        hn = compose(config_name="finetune/aaai_s1_qwen_eva02_hn", overrides=[_PATH, "run_name=x"])
        loraall = compose(config_name="finetune/aaai_s1_qwen_eva02_loraall_hn", overrides=[_PATH, "run_name=x"])

    for cfg in (hn, loraall):
        assert cfg.models.default_backbone == "eva02_clip_base_16_224"
        assert cfg.loss.name == "in_batch_infonce"
        assert cfg.region.hard_negatives is True
        assert cfg.resume_from is None
        assert cfg.resume_mode == "full"
        for slot, index_name in QWEN_KEY_INDEXES.items():
            assert cfg.train_datasets[slot].api_annotations_key_index.endswith(index_name)

    # Both use the paper's 8-epoch budget; the released hn checkpoint is the
    # best development checkpoint of the 8-epoch run.
    assert hn.epochs == 8
    assert loraall.epochs == 8

    assert hn.adapter.name == "pool_head"
    assert loraall.adapter.name == "lora"
    assert loraall.adapter.kwargs.num_last_layers == 11
    assert loraall.adapter.kwargs.skip_last_layers == 1
    assert loraall.adapter.kwargs.map_head == "full"


def test_eva02_large_qwen_control_config_contract():
    """aaai_s1_qwen_eva02_large_hn: same single-stage qwen control contract as
    aaai_s1_qwen_eva02_hn (no aaai_s2 sibling to diff against), just the
    ViT-L/14@336px EVA02-CLIP arm instead of ViT-B/16@224px.
    """
    with initialize(version_base=None, config_path="../conf"):
        cfg = compose(config_name="finetune/aaai_s1_qwen_eva02_large_hn", overrides=[_PATH, "run_name=x"])

    assert cfg.models.default_backbone == "eva02_clip_large_14_336"
    assert cfg.loss.name == "in_batch_infonce"
    assert cfg.region.hard_negatives is True
    assert cfg.resume_from is None
    assert cfg.resume_mode == "full"
    assert cfg.epochs == 8
    assert cfg.adapter.name == "pool_head"
    for slot, index_name in QWEN_KEY_INDEXES.items():
        assert cfg.train_datasets[slot].api_annotations_key_index.endswith(index_name)


def test_s2_resume_from_resolves_null_without_explicit_launch_override():
    """Documents WHY the trainer's resume_mode=weights guard is required.

    aaai_s2 sets resume_mode=weights and intends resume_from to be mandatory,
    but it CANNOT be declared ``???`` here: OmegaConf merge never lets a ``???``
    overwrite base.yaml's concrete ``resume_from: null``. So a stage-2 config
    composed without an explicit launch override resolves resume_from to null
    (NOT missing-mandatory) — which is exactly the silent-skip trap the trainer
    guard (tests/test_finetune_trainer.py::TestResumeModeGuard) catches. The
    launcher always passes resume_from at launch; this test pins the merge
    behavior so the guard's necessity is never silently removed.
    """
    from omegaconf import OmegaConf
    with initialize(version_base=None, config_path="../conf"):
        cfg = compose(config_name="finetune/aaai_s2_base_hn", overrides=[_PATH, "run_name=x"])
    assert cfg.resume_mode == "weights"
    assert OmegaConf.is_missing(cfg, "resume_from") is False
    assert cfg.resume_from is None


def test_s1_build_train_val_sets_carves_diagnostic_val():
    """Regression: build_train_val_sets must carve the in-store val from the
    cc3m_longsv node without crashing.

    The original configs put val at top-level `val:`; the train_datasets path
    reads cfg.data.val and split_train_val requires a `source`/`dataset` — so a
    bare/absent data.val crashed the real dataloader build (the contract tests
    only composed configs and never exercised this). This test runs the exact
    failing path with stub datasets.
    """
    from finetune.tasks.common import build_train_val_sets
    with initialize(version_base=None, config_path="../conf"):
        cfg = compose(config_name="finetune/aaai_s1_base", overrides=[_PATH, "run_name=x"])

    def dataset_of(_node):
        return list(range(5000))  # any sized dataset; carve is by train_datasets KEY

    train_set, val_set = build_train_val_sets(cfg, dataset_of)
    assert len(val_set) == 2000                     # num_images carve from cc3m_longsv
    assert len(train_set) == 5000 + (5000 - 2000)   # datacomp full + cc3m remainder
