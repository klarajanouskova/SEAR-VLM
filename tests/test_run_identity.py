from omegaconf import OmegaConf

from finetune.run_identity import build_run_name
from finetune.run_identity import _labeltype_norm, _caption_source_norm


def _crop_cfg(**over):
    base = {
        "run_name": "siglip2_lora_crop_datacomp",
        "seed": 0,
        "epochs": 2,
        "grad_accum_steps": 1,
        "models": {"default_backbone": "siglip2_base"},
        "optim": {"head_lr": 1e-4, "lora_lr": 1e-4},
        "data": {"batch_size": 384, "include_global": True},
        "adapter": {"name": "lora", "kwargs": {"r": 16, "alpha": 32, "num_last_layers": 3, "map_head": "full"}},
        "train_datasets": {"datacomp": {"view": {"sample_label_level": "finest", "caption_source": "attributes"}}},
        "logging": {"run_name": "siglip2_lora_crop_datacomp", "name_with_hparams": True},
    }
    cfg = OmegaConf.create(base)
    cfg.merge_with(OmegaConf.create(over))
    return cfg


def test_run_name_dense_fixed_order():
    cfg = _crop_cfg()
    assert build_run_name(cfg) == (
        "siglip2_lora_crop_datacomp__hlr0.0001_llr0.0001_bs384_r16_a32_L3_mhfull_lvlFINEST_s0"
    )


def test_run_name_none_when_no_base():
    cfg = _crop_cfg()
    cfg.logging.run_name = None
    cfg.run_name = None
    assert build_run_name(cfg) is None


def test_run_name_plain_when_hparams_disabled():
    cfg = _crop_cfg()
    cfg.logging.name_with_hparams = False
    assert build_run_name(cfg) == "siglip2_lora_crop_datacomp"


def test_labeltype_attr_from_attributes():
    cfg = _crop_cfg()
    assert _labeltype_norm(cfg) == "attr"
    assert _caption_source_norm(cfg) == "attributes"


def test_labeltype_general_from_brief():
    cfg = _crop_cfg()
    cfg.train_datasets.datacomp.view.caption_source = "brief"
    assert _labeltype_norm(cfg) == "general"


def test_labeltype_na_when_no_views():
    cfg = _crop_cfg()
    cfg.train_datasets = {}
    assert _labeltype_norm(cfg) == "n/a"


def test_labeltype_mixed_on_disagreement():
    cfg = _crop_cfg()
    cfg.train_datasets.other = {"view": {"caption_source": "brief"}}
    assert _labeltype_norm(cfg) == "mixed"


import pytest

from finetune.run_identity import build_tags


def test_identity_tags_full():
    cfg = _crop_cfg()
    assert set(build_tags(cfg)) == {
        "model:siglip2", "method:lora+maphead-full", "task:crop+image",
        "data:datacomp", "labeltype:attr", "labellevel:finest",
    }


def test_method_plain_lora_when_head_frozen():
    cfg = _crop_cfg()
    cfg.adapter.kwargs.map_head = "none"
    assert "method:lora" in build_tags(cfg)


def test_task_crop_only_without_global():
    cfg = _crop_cfg()
    cfg.data.include_global = False
    assert "task:crop" in build_tags(cfg)


def test_data_tag_multi_same_dataset_uses_dataset_name():
    # Two VG split-nodes (one base dataset) -> data:vg, not data:multi. This is
    # the global-only VG run (lora_siglip2_global_vg): vg_100k_2 + vg_100k.
    cfg = _crop_cfg()
    cfg.train_datasets = {
        "vg_100k_2": {"dataset": "VisualGenome", "view": {"caption_source": "brief"}},
        "vg_100k": {"dataset": "VisualGenome", "view": {"caption_source": "brief"}},
    }
    assert "data:vg" in build_tags(cfg)
    assert "data:multi" not in build_tags(cfg)


def test_data_tag_multi_mixed_datasets_stays_multi():
    # Genuinely mixed sources still collapse to data:multi.
    cfg = _crop_cfg()
    cfg.train_datasets = {
        "datacomp": {"dataset": "DataComp", "view": {"caption_source": "brief"}},
        "vg_100k_2": {"dataset": "VisualGenome", "view": {"caption_source": "brief"}},
    }
    assert "data:multi" in build_tags(cfg)


def test_campaign_and_axis_tags():
    cfg = _crop_cfg()
    cfg.logging.exp = "sweep4"
    cfg.logging.phase = "sweep"
    cfg.logging.sweep_axis = "rank"
    tags = set(build_tags(cfg))
    assert {"exp:sweep4", "phase:sweep", "axis:rank", "rank:16"} <= tags


def test_unknown_namespace_in_logging_tags_raises():
    cfg = _crop_cfg()
    cfg.logging.tags = ["bogus:1"]
    with pytest.raises(ValueError, match="unknown tag namespace"):
        build_tags(cfg)


def test_unknown_sweep_axis_raises():
    cfg = _crop_cfg()
    cfg.logging.sweep_axis = "nonsense"
    with pytest.raises(ValueError, match="unknown sweep_axis"):
        build_tags(cfg)


from finetune.run_identity import run_config_columns


def test_config_columns_typed():
    cfg = _crop_cfg()
    cfg.logging.exp = "sweep5"
    cfg.logging.phase = "sweep"
    cols = run_config_columns(cfg)
    assert cols["label_level_mode"] == "finest"
    assert cols["label_type"] == "attr"
    assert cols["caption_source"] == "attributes"
    assert cols["map_head_mode"] == "full"
    assert cols["task_mode"] == "crop+image"
    assert cols["data_mode"] == "datacomp"
    assert cols["lora_rank"] == 16
    assert cols["num_last_layers"] == 3
    assert cols["batch_size"] == 384
    assert cols["seed"] == 0
    assert cols["exp"] == "sweep5"
    assert cols["phase"] == "sweep"


def test_config_columns_drop_none():
    cfg = _crop_cfg()
    # no exp/phase set → not present (not None-valued)
    assert "exp" not in run_config_columns(cfg)


def test_axis_on_identity_namespace_no_duplicate():
    cfg = _crop_cfg()
    cfg.logging.sweep_axis = "labellevel"
    tags = build_tags(cfg)
    # no duplicates, and the labellevel value tag appears exactly once
    assert len(tags) == len(set(tags))
    assert tags.count("labellevel:finest") == 1
    assert "axis:labellevel" in tags


def test_method_unknown_map_head_raises():
    cfg = _crop_cfg()
    cfg.adapter.kwargs.map_head = "bogus"
    with pytest.raises(ValueError, match="unknown map_head"):
        build_tags(cfg)
