"""MaskInversion (arXiv:2407.20034) + zero-shot region baselines on HF backbones.

Training-free region-embedding readouts for the region benchmark, from weakest
to strongest machinery: the baselines in :mod:`maskinversion.baselines`
(global / crop / masked crop / FGVP / red circle / masked attention pooling)
and per-mask test-time optimisation in :mod:`maskinversion.inversion` driven
by the LeGrad engines in :mod:`maskinversion.legrad`.
"""

from maskinversion.legrad import (
    ClipLeGrad,
    LeGradCapture,
    SiglipLeGrad,
    build_legrad,
    preprocess_image,
)
from maskinversion.inversion import (
    KeyBiasConfig,
    KeyBiasResult,
    MaskInversionConfig,
    MaskInversionResult,
    run_key_bias_pooling,
    run_mask_inversion,
    soft_dice_loss,
)

__all__ = [
    "ClipLeGrad",
    "SiglipLeGrad",
    "LeGradCapture",
    "build_legrad",
    "preprocess_image",
    "MaskInversionConfig",
    "MaskInversionResult",
    "KeyBiasConfig",
    "KeyBiasResult",
    "run_key_bias_pooling",
    "run_mask_inversion",
    "soft_dice_loss",
]
