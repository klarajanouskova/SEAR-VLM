"""SigLIP2 text tokenization must truncate (not crash) on over-long captions.

The text tower has a fixed 64-token context. A caption above that limit must be
truncated to the limit (matching how SigLIP was trained) and a warning logged —
never raise ``ValueError`` and never silently swallow the event.

Run:
    python -m pytest tests/test_siglip_text_truncation.py -v
"""
import logging
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))

from models import load_model

# Loads real SigLIP2 weights from the Hugging Face Hub.
pytestmark = pytest.mark.weights

# A caption comfortably over 64 tokens (built from API-style attribute dumps).
LONG_CAPTION = (
    "a long row of red check-in counters on the left side of a bright airport "
    "terminal interior, colored red and gray, made of metal plastic and glass, "
    "stationary, with numbered bays and an airline branding strip along the top "
    "edge, arranged in a long row near the windows and the walkway and the "
    "seating area beyond, while travelers queue in front and staff stand behind "
    "the glass partitions and service openings at each numbered bay position."
)


def test_encode_text_truncates_instead_of_raising():
    model = load_model("siglip2", device="cpu")
    n_tok = len(model.processor.tokenizer(LONG_CAPTION)["input_ids"])
    assert n_tok > model._text_max_length, "test caption must exceed the limit"

    # Must not raise, must return an L2-normalised (embed_dim,) vector.
    emb = model.encode_text(LONG_CAPTION)
    assert emb.ndim == 1
    assert torch.allclose(emb.norm(), torch.tensor(1.0), atol=1e-4)


def test_truncated_matches_manual_prefix():
    """encode_text(long) must equal encoding the manually-truncated prefix."""
    model = load_model("siglip2", device="cpu")
    tok = model.processor.tokenizer
    ids = tok(LONG_CAPTION)["input_ids"][: model._text_max_length]
    prefix = tok.decode(ids, skip_special_tokens=True)

    emb_long = model.encode_text(LONG_CAPTION)
    emb_prefix = model.encode_text(prefix)
    assert F.cosine_similarity(emb_long, emb_prefix, dim=0).item() > 0.999


def test_warns_on_truncation(caplog):
    model = load_model("siglip2", device="cpu")
    with caplog.at_level(logging.WARNING, logger="models.siglip2"):
        model.encode_text(LONG_CAPTION)
    assert any("trunc" in r.message.lower() for r in caplog.records), \
        "expected a truncation warning"


def test_no_warning_on_short_caption(caplog):
    model = load_model("siglip2", device="cpu")
    with caplog.at_level(logging.WARNING, logger="models.siglip2"):
        model.encode_text("a red check-in counter")
    assert not any("trunc" in r.message.lower() for r in caplog.records)


if __name__ == "__main__":
    test_encode_text_truncates_instead_of_raising()
    test_truncated_matches_manual_prefix()
    print("ok")
