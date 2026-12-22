"""The EVA02-CLIP checkpoints and the backbone aliases that load them.

Two wrappers load the same open_clip EVA02-CLIP weights for different purposes:

- :class:`models.eva_clip.EvaClip` is the SEAR-EVA-CLIP training backbone. Its
  last vision block is the region pooling head, and it has the finetuning
  adapters.
- :class:`models.eva02clip.EVA02CLIP` is the frozen baseline: the ``crop``
  readout rows.

The checkpoint identifiers and the alias of each wrapper are defined once here,
so the two wrappers cannot drift to different weights and a backbone alias
cannot be registered for the wrong wrapper.

Both wrappers report under the same result label (``base_EVA02-B-16``) because
they are the same model. They fill different readout columns of that row:
``EvaClip`` the pooled region column, ``EVA02CLIP`` the ``crop`` column.
"""

from __future__ import annotations

#: variant -> (open_clip model name, pretrained tag).
EVA02_CHECKPOINTS: dict[str, tuple[str, str]] = {
    "b16": ("EVA02-B-16", "merged2b_s8b_b131k"),          # ViT-B/16 at 224 px
    "l14_336": ("EVA02-L-14-336", "merged2b_s6b_b61k"),   # ViT-L/14 at 336 px
}

#: backbone alias -> (wrapper class name in :mod:`models`, variant).
EVA02_ALIASES: dict[str, tuple[str, str]] = {
    "eva02_clip_base_16_224": ("EvaClip", "b16"),
    "eva02_clip_large_14_336": ("EvaClip", "l14_336"),
    "eva02_b16": ("EVA02CLIP", "b16"),
    "eva02_l14_336": ("EVA02CLIP", "l14_336"),
}
