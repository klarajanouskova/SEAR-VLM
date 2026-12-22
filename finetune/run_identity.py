"""Single source of truth for W&B run identity: name, tags, config columns.

Everything wandb shows for a run is derived here from the Hydra ``cfg`` so the
three channels never drift apart:

* :func:`build_run_name` — dense, fixed-order hyperparameter fingerprint.
* :func:`build_tags` — namespaced ``key:value`` tags (controlled vocabulary).
* :func:`run_config_columns` — typed columns for group-by / sort.

The controlled vocabulary is :data:`ALLOWED_NAMESPACES`, the set
:func:`build_tags` validates against.
"""
from __future__ import annotations

from typing import NamedTuple

from omegaconf import DictConfig


def _fmt_hparam(value) -> str:
    """Compact hyperparameter rendering: floats via ``%g``, else ``str``."""
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _akw(cfg) -> dict:
    """``adapter.kwargs`` as a plain mapping (empty if absent)."""
    return ((cfg.get("adapter") or {}).get("kwargs")) or {}


def build_run_name(cfg: DictConfig) -> str | None:
    """Dense, self-describing run name: ``<base>__<tok>_<tok>...``.

    The base comes from ``cfg.logging.run_name`` (falling back to ``cfg.run_name``)
    and is the run's identity prefix. The hyperparameter block after ``__`` lists
    key hparams in a fixed canonical order, each token emitted only when its
    config key is present, so names line up column-wise when scanned.

    Returns ``None`` when no base is configured (``cfg.logging.run_name`` null or
    ``"???"``) so wandb keeps its own auto name. Disable the suffix with
    ``logging.name_with_hparams=false``.
    """
    base = cfg.logging.get("run_name") or cfg.get("run_name")
    if base is None or base == "???":
        return None
    if not cfg.logging.get("name_with_hparams", True):
        return base

    parts: list[str] = []
    optim = cfg.get("optim") or {}
    if optim.get("head_lr") is not None and optim.get("lora_lr") is not None:
        parts.append(f"hlr{_fmt_hparam(optim['head_lr'])}")
        parts.append(f"llr{_fmt_hparam(optim['lora_lr'])}")
    elif optim.get("lr") is not None:
        parts.append(f"lr{_fmt_hparam(optim['lr'])}")
    data = cfg.get("data") or {}
    if data.get("batch_size") is not None:
        parts.append(f"bs{data['batch_size']}")
    if cfg.get("grad_accum_steps", 1) and int(cfg.get("grad_accum_steps", 1)) > 1:
        parts.append(f"ga{cfg['grad_accum_steps']}")
    akw = _akw(cfg)
    if akw.get("r") is not None:
        parts.append(f"r{akw['r']}")
    if akw.get("alpha") is not None:
        parts.append(f"a{akw['alpha']}")
    if akw.get("num_last_layers") is not None:
        parts.append(f"L{akw['num_last_layers']}")
    if akw.get("text_num_last_layers") is not None:
        parts.append(f"tL{akw['text_num_last_layers']}")
    map_head = akw.get("map_head")
    if map_head and map_head != "none":
        parts.append(f"mh{str(map_head).replace('_', '')}")
    lvl_token = _LABEL_LEVELS[_label_level_norm(cfg)].run_name_token
    if lvl_token:
        parts.append(lvl_token)
    if cfg.get("seed") is not None:
        parts.append(f"s{cfg['seed']}")

    if not parts:
        return base
    return f"{base}__" + "_".join(parts)


# --- label level (moved from trainer.py, unchanged semantics) ---------------

def _label_level_norm(cfg) -> str:
    """Normalized crop caption-noun policy across all ``train_datasets`` views.

    One of ``basic`` / ``sample`` / ``finer`` / ``finest``, ``"n/a"`` when no
    train view exposes ``view.sample_label_level``, or ``"mixed"`` on disagreement.
    """
    from datasets.hierarchy_crops.sample import normalize_label_level

    train_datasets = cfg.get("train_datasets") or {}
    flags = [
        (ds.get("view") or {}).get("sample_label_level")
        for ds in train_datasets.values()
    ]
    flags = [f for f in flags if f is not None]
    if not flags:
        return "n/a"
    modes = {normalize_label_level(f) for f in flags}
    return modes.pop() if len(modes) == 1 else "mixed"


class _LabelLevel(NamedTuple):
    """One crop caption-noun ladder rung, in its three surface encodings."""

    display: str                 # dashboard/config token (label_level_mode)
    run_name_token: str | None   # run-name suffix (None = omitted)
    wandb_tag: str | None        # labellevel:<tag> value (None = no tag)


# THE crop caption-noun ladder — the single source the run name, the dashboard
# display and the wandb tag all derive from (they used to be three hand-synced
# tables). Keys are the normalized levels from
# ``hierarchy_crops.sample.normalize_label_level``.
_LABEL_LEVELS: dict[str, _LabelLevel] = {
    "basic":  _LabelLevel("base",      "lvlOFF",    "base"),
    "sample": _LabelLevel("base+fine", "lvlON",     "sample"),
    "finer":  _LabelLevel("fine",      "lvlFINER",  "finer"),
    "finest": _LabelLevel("finest",    "lvlFINEST", "finest"),
    "n/a":    _LabelLevel("n/a",       None,        None),
    "mixed":  _LabelLevel("mixed",     None,        "mixed"),
}


def _label_level_mode(cfg) -> str:
    """Dashboard token for the crop caption-noun policy (``base``/``base+fine``/...)."""
    return _LABEL_LEVELS[_label_level_norm(cfg)].display


# --- label type (caption source: attr vs general) ---------------------------

def _caption_source_norm(cfg) -> str | None:
    """The single ``view.caption_source`` across train views, ``"mixed"`` if they
    differ, or ``None`` when no train view sets it."""
    train_datasets = cfg.get("train_datasets") or {}
    srcs = {(ds.get("view") or {}).get("caption_source") for ds in train_datasets.values()}
    srcs.discard(None)
    if not srcs:
        return None
    return srcs.pop() if len(srcs) == 1 else "mixed"


def _labeltype_norm(cfg) -> str:
    """Crop caption *source* axis: ``attr`` (generated from attributes),
    ``general`` (plain ``brief``/``template`` label), ``"mixed"`` on disagreement,
    or ``"n/a"`` when no train view sets ``caption_source``."""
    train_datasets = cfg.get("train_datasets") or {}
    kinds = set()
    for ds in train_datasets.values():
        src = (ds.get("view") or {}).get("caption_source")
        if src is None:
            continue
        kinds.add("attr" if src == "attributes" else "general")
    if not kinds:
        return "n/a"
    return kinds.pop() if len(kinds) == 1 else "mixed"


# Controlled vocabulary: every emitted tag's namespace must be in this set.
# The tests lock this set.
ALLOWED_NAMESPACES = {
    # identity
    "model", "method", "task", "data", "labeltype", "labellevel",
    # campaign / sweep
    "exp", "phase", "axis",
    # full-image (global) caption source, e.g. imgcap:rewritten-finest-all
    "imgcap",
    # swept-axis value namespaces (the value tag emitted alongside axis:<name>)
    "rank", "alpha", "layers", "maphead", "headlr", "loralr", "bs", "epochs", "seed",
}

_BACKBONE_TO_MODEL = {
    "siglip2_base": "siglip2", "siglip2": "siglip2",
    "siglip_base": "siglip", "clip_base": "clip", "dinov2": "dinov2",
}

def _model_value(cfg) -> str | None:
    backbone = (cfg.get("models") or {}).get("default_backbone")
    if backbone is None:
        return None
    return _BACKBONE_TO_MODEL.get(backbone, backbone)


def _method_value(cfg) -> str | None:
    adapter = cfg.get("adapter") or {}
    base = adapter.get("name")
    if base is None:
        return None
    suffix = {"none": "", "full": "+maphead-full", "lora_mlp": "+maphead-lora"}
    map_head = _akw(cfg).get("map_head", "none")
    if map_head not in suffix:
        raise ValueError(
            f"unknown map_head {map_head!r}; expected one of {sorted(suffix)}"
        )
    return f"{base}{suffix[map_head]}"


def _task_value(cfg) -> str:
    name = str(((cfg.get("task") or {}).get("name") or "")).lower()
    if name in ("owl_detection", "owl", "dense_detection"):
        owl = cfg.get("owl") or {}
        mode = "detect" if str(owl.get("mode", "detection")) == "detection" else "ground"
        variant = str(owl.get("semantic_variant", "")).replace("_", "")
        return f"owl-{mode}-{variant}" if variant else f"owl-{mode}"
    return "crop+image" if bool((cfg.get("data") or {}).get("include_global", False)) else "crop"


# Base image-dataset name (the `dataset` field of a train node) -> short data
# tag. Lets a config with several split-nodes of ONE dataset (e.g. the two VG
# split-nodes vg_100k_2 + vg_100k) tag as `data:vg` instead of generic
# `data:multi`. Unknown datasets fall back to a lower-cased name.
_DATASET_TO_TAG = {
    "VisualGenome": "vg",
    "DataComp": "datacomp",
    "CC3M": "cc3m",
    "LaionMini": "laion",
    "ImageNet1k": "in1k",
}


def _data_value(cfg) -> str | None:
    train_datasets = cfg.get("train_datasets") or {}
    keys = list(train_datasets.keys())
    if not keys:
        return None
    if len(keys) == 1:
        return keys[0]
    # Several train nodes: if they all wrap the SAME base image dataset, tag by
    # that dataset (e.g. two VG split-nodes -> "vg") rather than a generic
    # "multi"; genuinely mixed sources (DataComp+CC3M+...) stay "multi".
    bases = {(train_datasets[k] or {}).get("dataset") for k in keys}
    if len(bases) == 1 and None not in bases:
        base = next(iter(bases))
        return _DATASET_TO_TAG.get(base, str(base).lower())
    return "multi"


def _labellevel_value(cfg) -> str | None:
    return _LABEL_LEVELS[_label_level_norm(cfg)].wandb_tag


def _fmt_tag_val(value) -> str | None:
    if value is None:
        return None
    return _fmt_hparam(value)


# axis name -> getter for the value tag emitted alongside ``axis:<name>``.
_AXIS_GETTERS = {
    "rank": lambda cfg: _akw(cfg).get("r"),
    "alpha": lambda cfg: _akw(cfg).get("alpha"),
    "layers": lambda cfg: _akw(cfg).get("num_last_layers"),
    "textlayers": lambda cfg: _akw(cfg).get("text_num_last_layers"),
    "maphead": lambda cfg: _akw(cfg).get("map_head"),
    "headlr": lambda cfg: (cfg.get("optim") or {}).get("head_lr"),
    "loralr": lambda cfg: (cfg.get("optim") or {}).get("lora_lr"),
    "textloralr": lambda cfg: (cfg.get("optim") or {}).get("text_lora_lr"),
    "bs": lambda cfg: (cfg.get("data") or {}).get("batch_size"),
    "epochs": lambda cfg: cfg.get("epochs"),
    "seed": lambda cfg: cfg.get("seed"),
    "labellevel": _labellevel_value,
    "labeltype": lambda cfg: None if _labeltype_norm(cfg) == "n/a" else _labeltype_norm(cfg),
    "task": _task_value,
}


def build_tags(cfg: DictConfig) -> list[str]:
    """Namespaced ``key:value`` tags for this run, validated against the
    controlled vocabulary. Raises ``ValueError`` on an unknown namespace or
    sweep axis (fail-fast: no silent unknown tags)."""
    tags: list[str] = []

    def add(ns: str, val) -> None:
        if val is not None and val != "":
            tags.append(f"{ns}:{val}")

    add("model", _model_value(cfg))
    add("method", _method_value(cfg))
    add("task", _task_value(cfg))
    add("data", _data_value(cfg))
    lt = _labeltype_norm(cfg)
    if lt != "n/a":
        add("labeltype", lt)
    add("labellevel", _labellevel_value(cfg))

    logging = cfg.get("logging") or {}
    add("exp", logging.get("exp"))
    add("phase", logging.get("phase"))
    axis = logging.get("sweep_axis")
    if axis:
        if axis not in _AXIS_GETTERS:
            raise ValueError(f"unknown sweep_axis {axis!r}; known: {sorted(_AXIS_GETTERS)}")
        add("axis", axis)
        add(axis, _fmt_tag_val(_AXIS_GETTERS[axis](cfg)))

    # Merge any explicit, already-namespaced tags the user passed via logging.tags.
    for t in list(logging.get("tags", []) or []):
        if t not in tags:
            tags.append(str(t))

    # De-duplicate, preserving first-seen order (an axis on an identity
    # namespace, e.g. sweep_axis=labellevel, would otherwise repeat its tag).
    seen: set[str] = set()
    tags = [t for t in tags if not (t in seen or seen.add(t))]

    for t in tags:
        ns = t.split(":", 1)[0]
        if ns not in ALLOWED_NAMESPACES:
            raise ValueError(
                f"unknown tag namespace {ns!r} in tag {t!r}; "
                f"allowed: {sorted(ALLOWED_NAMESPACES)}"
            )
    return tags


def run_config_columns(cfg: DictConfig) -> dict:
    """Typed, dashboard-friendly columns for group-by / sort. ``None`` values are
    dropped so absent fields don't create empty columns. ``label_level_mode`` is
    kept under its historical name for continuity with existing runs."""
    akw = _akw(cfg)
    optim = cfg.get("optim") or {}
    data = cfg.get("data") or {}
    logging = cfg.get("logging") or {}
    owl = cfg.get("owl") or {}
    lt = _labeltype_norm(cfg)
    cols = {
        # OWL/dense-detection axes (None when not an owl run → dropped below).
        "owl_mode": owl.get("mode"),
        "semantic_variant": owl.get("semantic_variant"),
        "pool_box_source": owl.get("pool_box_source"),
        "box_source": owl.get("box_source"),
        "label_level_mode": _label_level_mode(cfg),
        "label_type": None if lt == "n/a" else lt,
        "caption_source": _caption_source_norm(cfg),
        "map_head_mode": akw.get("map_head"),
        "task_mode": _task_value(cfg),
        "data_mode": _data_value(cfg),
        "lora_rank": akw.get("r"),
        "lora_alpha": akw.get("alpha"),
        "num_last_layers": akw.get("num_last_layers"),
        "text_num_last_layers": akw.get("text_num_last_layers"),
        "head_lr": optim.get("head_lr"),
        "lora_lr": optim.get("lora_lr"),
        "text_lora_lr": optim.get("text_lora_lr"),
        "batch_size": data.get("batch_size"),
        "grad_accum_steps": cfg.get("grad_accum_steps"),
        "epochs": cfg.get("epochs"),
        "seed": cfg.get("seed"),
        "exp": logging.get("exp"),
        "phase": logging.get("phase"),
    }
    return {k: v for k, v in cols.items() if v is not None}


def label_level_tag(cfg) -> str | None:
    """Deprecated flat tag ``labellevel-<mode>``; kept for back-compat. New runs
    use the namespaced ``labellevel:<value>`` from :func:`build_tags`."""
    norm = _label_level_norm(cfg)
    return None if norm == "n/a" else f"labellevel-{norm}"
