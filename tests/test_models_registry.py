"""Backbone registry tests for models/__init__.py's load_model dispatch."""


def test_siglip2_large_registered():
    from models.siglip2 import SigLIP2

    assert SigLIP2.SIGLIP_V2_LARGE_384 == "google/siglip2-large-patch16-384"


def test_load_model_dispatches_large(monkeypatch):
    import models
    captured = {}

    class FakeSigLIP2:
        def __init__(self, model_id, **kw):
            captured["id"] = model_id

    # load_model looks the wrapper class up by name in the models namespace when
    # a model is loaded, so patch it there, not in models.siglip2.
    monkeypatch.setattr(models, "SigLIP2", FakeSigLIP2)
    models.load_model("siglip2_large_384", device="cpu")
    assert captured["id"] == "google/siglip2-large-patch16-384"


def test_eva02_aliases_pick_the_intended_wrapper(monkeypatch):
    """Two wrappers load the same EVA02-CLIP weights, and the alias decides which.

    ``eva02_clip_*`` is the SEAR training backbone (:class:`models.eva_clip.EvaClip`,
    last block used as the region pooling head). ``eva02_*`` without ``clip`` is
    the frozen crop baseline
    (:class:`models.eva02clip.EVA02CLIP`). A SEAR-EVA-CLIP checkpoint loaded
    through the baseline wrapper would be scored with the wrong readout, so the
    mapping is pinned here.
    """
    import models
    from models.eva_clip import EvaClip as RealEvaClip

    built = []

    class FakeEvaClip:
        def __init__(self, model_id, **kw):
            built.append(("EvaClip", model_id))

    class FakeEVA02CLIP:
        def __init__(self, variant, **kw):
            built.append(("EVA02CLIP", variant))

    monkeypatch.setattr(models, "EvaClip", FakeEvaClip)
    monkeypatch.setattr(models, "EVA02CLIP", FakeEVA02CLIP)

    for alias in ("eva02_clip_base_16_224", "eva02_clip_large_14_336",
                  "eva02_b16", "eva02_l14_336"):
        models.load_model(alias, device="cpu")

    assert built == [
        ("EvaClip", RealEvaClip.EVA02_BASE_16_224),
        ("EvaClip", RealEvaClip.EVA02_LARGE_14_336),
        ("EVA02CLIP", "b16"),
        ("EVA02CLIP", "l14_336"),
    ]


def test_both_eva02_wrappers_load_the_same_checkpoints():
    """One checkpoint table serves both wrappers, so they cannot drift apart."""
    from models.eva02_checkpoints import EVA02_ALIASES, EVA02_CHECKPOINTS
    from models.eva02clip import EVA02CLIP
    from models.eva_clip import EvaClip

    assert EVA02CLIP._VARIANTS is EVA02_CHECKPOINTS
    assert EvaClip.EVA02_BASE_16_224 == EVA02_CHECKPOINTS["b16"]
    assert EvaClip.EVA02_LARGE_14_336 == EVA02_CHECKPOINTS["l14_336"]
    # every alias names a wrapper and a checkpoint that exist
    for wrapper, variant in EVA02_ALIASES.values():
        assert wrapper in {"EvaClip", "EVA02CLIP"}
        assert variant in EVA02_CHECKPOINTS


def test_backbone_table_is_consistent():
    """Every alias resolves to a wrapper class, and spellings point at real aliases."""
    import models

    for alias, (wrapper, kwargs) in models._BACKBONES.items():
        assert alias == alias.lower()
        assert isinstance(getattr(models, wrapper), type), alias
        assert set(kwargs) <= {"model_id", "variant"}
    for spelling, alias in models._ALTERNATIVE_SPELLINGS.items():
        assert alias in models._BACKBONES, spelling
        assert spelling not in models._BACKBONES, spelling
    assert models.backbone_aliases() == list(models._BACKBONES)


def test_unknown_backbone_lists_the_aliases():
    import pytest

    import models

    with pytest.raises(ValueError, match="Unknown backbone 'nope'.*eva02_clip_base_16_224"):
        models.load_model("nope", device="cpu")
