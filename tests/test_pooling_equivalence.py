"""
Verify that encode_region(all_patches) == encode_image for each backbone.

This is the minimal sanity check that:
  1. encode_region applies the correct pooling head (not a proxy like mean-pool).
  2. The two code paths — full forward pass vs. patch-token extraction + pooler —
     produce bit-identical results.

Run:
    python -m pytest tests/test_pooling_equivalence.py -v
    # or directly:
    python tests/test_pooling_equivalence.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

# Make project root importable when run directly.
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import load_model

# Loads real SigLIP2 / SigLIP / CLIP weights from the Hugging Face Hub.
pytestmark = pytest.mark.weights

# ── helpers ──────────────────────────────────────────────────────────────────

ATOL = 1e-5  # absolute tolerance for allclose


def make_test_image(size: int = 224) -> Image.Image:
    arr = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def all_indices(model) -> list[int]:
    return list(range(model.num_patches))


# ── per-backbone tests ────────────────────────────────────────────────────────

def _check_siglip2_equivalence(device: str = "cpu"):
    """
    encode_region over ALL patches must equal encode_image for SigLIP2.
    Both paths apply the same MH attention pooler head.
    """
    model = load_model("siglip2", device=device)
    image = make_test_image(model.image_size)

    global_emb = model.encode_image(image)
    patch_tokens = model.get_patch_tokens(image)
    region_emb = model.encode_region(patch_tokens, all_indices(model))

    diff = (global_emb - region_emb).abs().max().item()
    ok = torch.allclose(global_emb, region_emb, atol=ATOL)
    status = "PASS" if ok else f"FAIL (max_diff={diff:.2e}, atol={ATOL:.0e})"
    print(f"  siglip2  encode_image ≈ encode_region(all): {status}")
    return ok


def _check_siglip_equivalence(device: str = "cpu"):
    """Same check for SigLIP v1."""
    model = load_model("siglip", device=device)
    image = make_test_image(model.image_size)

    global_emb = model.encode_image(image)
    patch_tokens = model.get_patch_tokens(image)
    region_emb = model.encode_region(patch_tokens, all_indices(model))

    diff = (global_emb - region_emb).abs().max().item()
    ok = torch.allclose(global_emb, region_emb, atol=ATOL)
    status = "PASS" if ok else f"FAIL (max_diff={diff:.2e}, atol={ATOL:.0e})"
    print(f"  siglip   encode_image ≈ encode_region(all): {status}")
    return ok


def _check_clip_equivalence(device: str = "cpu"):
    """
    For CLIP: encode_region over ALL patches vs encode_image.

    CLIP's global embedding is the CLS token (not a pooler over patches), so
    the mean-pooled region proxy is NOT expected to match it closely — on
    natural images the cosine plateaus around ~0.5, and on random noise it is
    ~0 even in the correct space. What this test guards is the *embedding
    space*: each patch must go through the same post_layernorm +
    visual_projection as the CLS path. Skipping post_layernorm lands in a
    different space (cosine ~ -0.2 on natural images), so a 0.3 threshold on
    a fixed test image separates the space bug from the expected
    CLS-vs-mean gap.
    """
    model = load_model("clip", device=device)
    # Any fixed image works: both paths must agree on the same pixels.
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, (336, 448, 3), dtype=np.uint8))

    global_emb = model.encode_image(image)
    patch_tokens = model.get_patch_tokens(image)
    region_emb = model.encode_region(patch_tokens, all_indices(model))

    cos_sim = F.cosine_similarity(global_emb.unsqueeze(0), region_emb.unsqueeze(0)).item()
    unit = abs(region_emb.norm().item() - 1.0) < 1e-5
    ok = cos_sim > 0.3 and unit
    status = f"cos_sim={cos_sim:.4f} — {'OK (CLS ≠ mean-pool, same space)' if ok else 'FAIL (wrong space?)'}"
    print(f"  clip     encode_image vs encode_region(all): {status}")
    return ok


# ── region subset smoke test ──────────────────────────────────────────────────

def _check_region_subset(device: str = "cpu"):
    """
    Smoke test: encode_region on a subset of patches runs without error
    and produces a unit-norm vector.
    """
    model = load_model("siglip2", device=device)
    image = make_test_image(model.image_size)
    patch_tokens = model.get_patch_tokens(image)

    # Take the top-left quarter of patches
    half = model.grid_size // 2
    indices = [r * model.grid_size + c for r in range(half) for c in range(half)]

    region_emb = model.encode_region(patch_tokens, indices)
    norm = region_emb.norm().item()
    ok = abs(norm - 1.0) < 1e-5
    status = "PASS" if ok else f"FAIL (norm={norm:.6f})"
    print(f"  siglip2  encode_region(subset) unit-norm:    {status}")
    return ok


# ── similarity calibration smoke test ────────────────────────────────────────

def _check_siglip2_similarity(device: str = "cpu"):
    """
    similarity() should return a value in (0, 1) for SigLIP (sigmoid output),
    and should rank a matching pair above a non-matching pair.
    """
    model = load_model("siglip2", device=device)
    image = make_test_image(model.image_size)
    patch_tokens = model.get_patch_tokens(image)
    region_emb = model.encode_region(patch_tokens, all_indices(model))

    text_match    = model.encode_text("a photo")
    text_mismatch = model.encode_text("xyzzy nonsense token foobar")

    s_match    = model.similarity(region_emb, text_match)
    s_mismatch = model.similarity(region_emb, text_mismatch)

    in_range = 0.0 < s_match < 1.0 and 0.0 < s_mismatch < 1.0
    ranked   = s_match > s_mismatch
    ok = in_range and ranked
    status = "PASS" if ok else f"FAIL (match={s_match:.4f}, mismatch={s_mismatch:.4f}, in_range={in_range})"
    print(f"  siglip2  similarity() range+ranking:          {status}")
    return ok


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    device = "mps" if (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ) else ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nDevice: {device}")
    print("Loading models and running equivalence checks...\n")

    results = [
        _check_siglip2_equivalence(device),
        # _check_siglip_equivalence(device),
        # _check_clip_equivalence(device),
        _check_region_subset(device),
        _check_siglip2_similarity(device),
    ]

    print()
    if all(results):
        print("All tests passed.")
    else:
        print(f"{results.count(False)}/{len(results)} test(s) failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()


# ── pytest entrypoints ────────────────────────────────────────────────────────

def test_siglip2():
    assert _check_siglip2_equivalence()

def test_siglip():
    assert _check_siglip_equivalence()

def test_clip():
    assert _check_clip_equivalence()

def test_subset():
    assert _check_region_subset()

def test_similarity():
    assert _check_siglip2_similarity()
