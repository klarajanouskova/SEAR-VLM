# Vendored: Alpha-CLIP

Source: https://github.com/SunzeY/AlphaCLIP (the `alpha_clip/` package)
Upstream commit: `ef9262bc539728bf8ef2dfe9c402ae12bbfcd9ff`
License: Apache-2.0 (see `LICENSE`).

Vendored verbatim except for two local patches in `model.py`. First, the
top-level `import loralib as lora` is made optional (`try/except ModuleNotFoundError`).
`loralib` is only referenced on the `lora_adapt=True` code paths; the released
**full-finetune** checkpoints (`*_fultune_*.pth`) are loaded with
`lora_adapt=False`, so LoRA layers are never constructed and the dependency is
not needed for evaluation. Second, an optional fused
`scaled_dot_product_attention` path in `Attention`, off by default
(`USE_SDPA_ATTENTION = False`), so the upstream computation is used.

Used by the `models/alphaclip.py` wrapper (`AlphaCLIP`). Do not edit these files
to add project logic — keep the wrapper's behaviour in `models/alphaclip.py`.
