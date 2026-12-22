"""VLM model registry."""

# Apply HuggingFace stack compatibility shims (PEP-604 union validation on the
# pinned hub 1.2.4 + Transformers 5.0 combo) before importing any backbone that
# constructs a processor. See models/_hf_compat.py for the full rationale.
from models import _hf_compat as _hf_compat  # noqa: F401

from models.base_vlm import BaseVLM
from models.siglip2 import SigLIP2
from models.clip import CLIP
from models.alphaclip import AlphaCLIP
from models.eva02clip import EVA02CLIP
from models.eva_clip import EvaClip
from models.dinov2 import DINOv2
from models.dinov3 import DINOv3
from models.dinotxt import DinoTxt
from models.dinov3txt import DINOv3Txt
from models.eva02_checkpoints import EVA02_ALIASES, EVA02_CHECKPOINTS

__all__ = [
    "BaseVLM", "SigLIP2", "CLIP", "AlphaCLIP", "EVA02CLIP", "EvaClip",
    "DINOv2", "DINOv3", "DinoTxt", "DINOv3Txt", "load_model", "backbone_aliases", "backbone_spec",
]


def _eva02_entry(wrapper: str, variant: str) -> tuple[str, dict]:
    """Constructor arguments for one EVA02-CLIP alias (the wrappers differ)."""
    if wrapper == "EvaClip":
        return wrapper, {"model_id": EVA02_CHECKPOINTS[variant]}
    if wrapper == "EVA02CLIP":
        return wrapper, {"variant": variant}
    raise ValueError(f"Unknown EVA02-CLIP wrapper {wrapper!r}.")


# canonical alias -> (wrapper class name in this module, constructor arguments).
# The class is looked up by name when a model is loaded.
_BACKBONES: dict[str, tuple[str, dict]] = {
    "clip_base": ("CLIP", {"model_id": CLIP.CLIP_BASE_32}),
    "clip_base_16": ("CLIP", {"model_id": CLIP.CLIP_BASE_16}),
    "clip_large_336": ("CLIP", {"model_id": CLIP.CLIP_LARGE_336}),
    "alphaclip_l14_336": ("AlphaCLIP", {"variant": "l14_336"}),
    "alphaclip_l14": ("AlphaCLIP", {"variant": "l14"}),
    "alphaclip_b16": ("AlphaCLIP", {"variant": "b16"}),
    # Two wrappers per EVA02-CLIP checkpoint; see models/eva02_checkpoints.py.
    **{alias: _eva02_entry(wrapper, variant) for alias, (wrapper, variant) in EVA02_ALIASES.items()},
    "siglip_base": ("SigLIP2", {"model_id": SigLIP2.SIGLIP_V1_BASE}),
    "siglip2_base": ("SigLIP2", {"model_id": SigLIP2.SIGLIP_V2_BASE}),
    "siglip2_base_384": ("SigLIP2", {"model_id": SigLIP2.SIGLIP_V2_BASE_384}),
    "siglip2_base_512": ("SigLIP2", {"model_id": SigLIP2.SIGLIP_V2_BASE_512}),
    "siglip2_large_384": ("SigLIP2", {"model_id": SigLIP2.SIGLIP_V2_LARGE_384}),
    "siglip2-so400m": ("SigLIP2", {"model_id": SigLIP2.SIGLIP_V2_SO400M}),
    "dinov2": ("DINOv2", {"model_id": DINOv2.DINOV2_BASE}),
    "dinov2-small": ("DINOv2", {"model_id": DINOv2.DINOV2_SMALL}),
    "dinov2-large": ("DINOv2", {"model_id": DINOv2.DINOV2_LARGE}),
    "dinov2-giant": ("DINOv2", {"model_id": DINOv2.DINOV2_GIANT}),
    "dinov3": ("DINOv3", {"model_id": DINOv3.DINOV3_BASE}),
    "dinov3-small": ("DINOv3", {"model_id": DINOv3.DINOV3_SMALL}),
    "dinov3-large": ("DINOv3", {"model_id": DINOv3.DINOV3_LARGE}),
    "dinotxt": ("DinoTxt", {}),
    "dinov3txt": ("DINOv3Txt", {}),
}

# alternative spelling -> canonical alias.
_ALTERNATIVE_SPELLINGS: dict[str, str] = {
    "clip": "clip_base",
    "clip_base_32": "clip_base",
    "clip_base16": "clip_base_16",
    "clip-base-16": "clip_base_16",
    "clip-large-336": "clip_large_336",
    "alphaclip": "alphaclip_l14_336",
    "alphaclip-l14-336": "alphaclip_l14_336",
    "alphaclip-l14": "alphaclip_l14",
    "alphaclip-b16": "alphaclip_b16",
    "eva02-clip-base-16-224": "eva02_clip_base_16_224",
    "eva02-clip-large-14-336": "eva02_clip_large_14_336",
    "eva02-b16": "eva02_b16",
    "eva02-l14-336": "eva02_l14_336",
    "siglip": "siglip_base",
    "siglip2": "siglip2_base",
    "siglip2-base-384": "siglip2_base_384",
    "siglip2-base-512": "siglip2_base_512",
    "siglip2-large-384": "siglip2_large_384",
}


def backbone_aliases() -> list[str]:
    """The canonical backbone aliases :func:`load_model` accepts."""
    return list(_BACKBONES)


def backbone_spec(backbone: str) -> tuple[str, str, dict]:
    """``(canonical alias, wrapper class name, constructor arguments)`` of a backbone.

    Accepts the same spellings as :func:`load_model`. Used to record which
    pretrained model a released checkpoint was trained on.
    """
    name = backbone.lower()
    name = _ALTERNATIVE_SPELLINGS.get(name, name)
    if name not in _BACKBONES:
        raise ValueError(
            f"Unknown backbone '{backbone}'. Choose from: {', '.join(_BACKBONES)}."
        )
    wrapper, kwargs = _BACKBONES[name]
    return name, wrapper, dict(kwargs)


def load_model(backbone: str = "siglip2_base", cfg: dict | None = None, torch_dtype=None, **kwargs) -> BaseVLM:
    """
    Factory for VLM backbones.

    Reads ``cache_dir`` and ``device`` from ``cfg["models"]`` when those values
    are not provided through ``**kwargs``. ``device`` is required. ``cache_dir``
    is optional: when ``cfg.models.cache_dir`` is unset it falls back to the
    configured checkpoint dir ``cfg.path.ckpt``, and only when that is also
    absent does it default to HuggingFace's normal cache.

    Args:
        backbone: A backbone alias (case-insensitive). :func:`backbone_aliases`
            lists the canonical ones; hyphenated spellings of them are accepted
            too.
        cfg: Optional config dictionary; required when ``device`` is not
            provided in ``kwargs``.
        **kwargs: Passed to the model constructor (e.g. ``device="cuda"``).

    Returns:
        Initialised :class:`BaseVLM` instance.
    """
    if "device" not in kwargs:
        if cfg is None:
            raise ValueError("load_model requires `device` either in kwargs or cfg.models.device.")
        kwargs["device"] = cfg["models"]["device"]
    # Resolve cache_dir even when the caller passed an explicit ``cache_dir=None``
    # (e.g. ``cache_dir=cfg.models.cache_dir`` with the key unset). Fall back to
    # the configured checkpoint dir (cfg.path.ckpt) so HF downloads land in the
    # shared ckpt location rather than the default ~/.cache/huggingface.
    if kwargs.get("cache_dir") is None:
        cache_dir = None if cfg is None else cfg["models"].get("cache_dir")
        if cache_dir is None and cfg is not None:
            path_cfg = cfg.get("path")
            if path_cfg is not None:
                cache_dir = path_cfg.get("ckpt")
        kwargs["cache_dir"] = cache_dir
    if torch_dtype is not None:
        kwargs["torch_dtype"] = torch_dtype

    name = backbone.lower()
    name = _ALTERNATIVE_SPELLINGS.get(name, name)
    if name not in _BACKBONES:
        raise ValueError(
            f"Unknown backbone '{backbone}'. Choose from: {', '.join(_BACKBONES)}."
        )
    wrapper, wrapper_kwargs = _BACKBONES[name]

    # Optional HF attention backend for the SigLIP towers. Resolve from
    # ``cfg.models.attn_implementation`` when the caller did not pass one;
    # ``None`` lets the SigLIP2 constructor apply its memory-efficient default
    # (``sdpa``). Only the SigLIP backbones consume this kwarg.
    if wrapper == "SigLIP2" and "attn_implementation" not in kwargs and cfg is not None:
        attn_impl = cfg["models"].get("attn_implementation")
        if attn_impl is not None:
            kwargs["attn_implementation"] = attn_impl

    return globals()[wrapper](**wrapper_kwargs, **kwargs)
