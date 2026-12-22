"""Parameter-update strategies — what's trainable, what's frozen.

Four regimes today:

- :func:`freeze_backbone` — backbone fully frozen; only the head trains.
  The classic "linear probe" setup.
- :func:`full_finetune` — every backbone parameter is trainable. Memory-heavy
  but gives the highest ceiling.
- :func:`apply_lora` — wraps the backbone's vision tower (and, with
  ``text_num_last_layers``, the text tower's last N layers) with PEFT LoRA
  adapters; original weights stay frozen, only the low-rank deltas train.
- :func:`freeze_except_pool_head` — freezes the entire backbone except the
  attention-pooling head that produces the global image embedding
  (``vision_model.head`` for SigLIP/SigLIP2). Lets the model re-aim its
  pooler at the supervised target without touching the encoder itself.

Each function operates in-place on a ``FinetuneAdapter`` and returns it (or
a PEFT-wrapped replacement) so the caller can chain.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from models.finetune_adapter import FinetuneAdapter


#: Valid ``map_head`` modes — how the SigLIP attention-pooling (MAP) head is
#: trained, orthogonal to the last-N-layer LoRA selection:
#:   "none"     — head left frozen.
#:   "lora_mlp" — LoRA the head MLP (fc1/fc2) + full-train the fused-MHA pooler.
#:   "full"     — full-train the entire head (attention/probe/layernorm/mlp); no
#:                LoRA on the head.
MAP_HEAD_MODES = ("none", "lora_mlp", "full")


def _resolve_lora_targets(
    tower: nn.Module,
    base_names: list[str],
    num_last_layers: int | None,
    map_head: str,
    *,
    tower_desc: str = "vision tower",
    skip_last_layers: int = 0,
    block_container: str = "encoder.layers",
    attn_attr: str = "self_attn",
) -> list[str]:
    """Fully-qualified LoRA target module names, relative to ``tower``.

    Selects the last ``num_last_layers`` transformer blocks under
    ``block_container`` (a dotted path, default ``"encoder.layers"`` — HF
    SigLIP/CLIP; other backbones override via
    :attr:`FinetuneAdapter.lora_block_container`) and emits
    ``{block_container}.{i}.{attn_attr}.{name}`` for each base name that is an
    ``nn.Linear`` on that block. Works for any tower with that layout — SigLIP's
    vision *and* text encoders both qualify (``tower_desc`` only labels error
    messages). When ``map_head`` is ``"lora_mlp"``, also targets the pooling
    head's LoRA-able MLP linears (``head.mlp.fc1`` / ``head.mlp.fc2``); the
    head's fused-MHA pooler cannot be LoRA'd (it runs a functional forward) and
    is handled by :func:`_unfreeze_map_head_pooler` instead. ``"none"`` and
    ``"full"`` add no head LoRA targets (the head is left frozen, or trained as
    plain weights via :func:`_unfreeze_full_map_head`, respectively).

    ``skip_last_layers`` LoRAs the ``num_last_layers`` blocks ending ``skip``
    blocks before the tower's end, leaving the final ``skip`` blocks untouched.
    It exists for backbones whose pooling head IS a trailing encoder block
    (e.g. CLIP's final vision block, see ``CLIPFinetuneAdapter.pooling_head``):
    ``skip_last_layers=1`` LoRAs the trunk feeding that block rather than the
    block itself, so it can be handled separately via ``map_head="full"``
    without the two paths overlapping. ``skip_last_layers=0`` (default) is the
    plain last-N path.

    Fails fast (``ValueError``) when the structure is missing or
    ``num_last_layers`` is out of range.
    """
    layers = tower
    for part in block_container.split("."):
        layers = getattr(layers, part, None)
        if layers is None:
            break
    if layers is None:
        raise ValueError(
            f"{tower_desc} has no '{block_container}'; cannot target last-N layers for LoRA."
        )
    n_layers = len(layers)
    if num_last_layers is None:
        num_last_layers = n_layers
    if not (1 <= num_last_layers <= n_layers):
        raise ValueError(
            f"num_last_layers={num_last_layers} out of range for a {tower_desc} with "
            f"{n_layers} encoder layers (expected 1..{n_layers})."
        )
    skip = int(skip_last_layers)
    if skip < 0 or num_last_layers + skip > n_layers:
        raise ValueError(
            f"num_last_layers={num_last_layers} + skip_last_layers={skip} exceeds the "
            f"{tower_desc}'s {n_layers} encoder layers."
        )

    targets: list[str] = []
    for i in range(n_layers - num_last_layers - skip, n_layers - skip):
        attn = getattr(layers[i], attn_attr, None)
        if attn is None:
            continue
        for name in base_names:
            if isinstance(getattr(attn, name, None), nn.Linear):
                targets.append(f"{block_container}.{i}.{attn_attr}.{name}")
    if not targets:
        raise ValueError(
            f"Resolved zero LoRA targets in the last {num_last_layers} layers of the "
            f"{tower_desc}; check base_names {base_names} against the attention module."
        )

    if map_head == "lora_mlp":
        head = getattr(tower, "head", None)
        mlp = getattr(head, "mlp", None) if head is not None else None
        if mlp is None:
            raise ValueError(
                f"map_head='lora_mlp' but the {tower_desc} has no 'head.mlp'; "
                "check the tower structure."
            )
        for name in ("fc1", "fc2"):
            if isinstance(getattr(mlp, name, None), nn.Linear):
                targets.append(f"head.mlp.{name}")

    return targets


def merged_plain_state_dict(module: nn.Module) -> dict:
    """State dict of ``module`` with PEFT LoRA layers folded into plain weights.

    A module that went through ``get_peft_model`` (e.g. the pooling head in
    ``map_head="lora_mlp"`` mode) carries ``*.base_layer.weight`` +
    ``*.lora_A/lora_B`` keys, and the LoRA delta lives *outside* the base
    weights — a strict ``load_state_dict`` into a vanilla module fails, and a
    tolerant one silently loads pre-finetune weights. This merges each LoRA
    layer (``W + B@A·scaling``) on a deep copy and renames keys back to the
    vanilla layout, so the result loads into an unwrapped module and
    reproduces the finetuned forward. Modules without LoRA keys pass through
    unchanged.
    """
    sd = module.state_dict()
    if not any(".lora_A." in k or ".lora_B." in k for k in sd):
        return sd
    import copy

    merged = copy.deepcopy(module)
    for sub in merged.modules():
        # Duck-typed PEFT LoraLayer check (stable across peft versions).
        if hasattr(sub, "base_layer") and callable(getattr(sub, "merge", None)):
            sub.merge(safe_merge=True)
    out = {}
    for k, v in merged.state_dict().items():
        if ".lora_A." in k or ".lora_B." in k:
            continue
        out[k.replace(".base_layer.", ".")] = v
    return out


def freeze_backbone(adapter: FinetuneAdapter) -> FinetuneAdapter:
    """Freeze every parameter inside ``adapter.vlm`` (backbone)."""
    for p in adapter.vlm.model.parameters():
        p.requires_grad = False
    adapter._backbone_frozen = True
    adapter.vlm.model.eval()
    return adapter


def full_finetune(adapter: FinetuneAdapter) -> FinetuneAdapter:
    """All backbone parameters trainable. (Default state after construction.)"""
    for p in adapter.vlm.model.parameters():
        p.requires_grad = True
    adapter._backbone_frozen = False
    adapter.vlm.model.train()
    return adapter


def apply_lora(
    adapter: FinetuneAdapter,
    *,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    target_modules: list[str] | None = None,
    bias: str = "none",
    num_last_layers: int | None = None,
    skip_last_layers: int = 0,
    map_head: str = "none",
    text_num_last_layers: int | None = None,
    **legacy: Any,
) -> FinetuneAdapter:
    """Wrap the vision tower with PEFT LoRA adapters; freeze everything else.

    By default only the *vision* tower is wrapped and the text encoder stays
    frozen; ``text_num_last_layers`` additionally LoRA-wraps the text tower.

    Args:
        adapter: a :class:`FinetuneAdapter`. Mutated in-place; the inner
            ``vision_model`` is replaced with a ``PeftModel``.
        r, alpha, dropout: standard LoRA hyperparameters.
        target_modules: explicit override of which sub-module names get LoRA.
            When ``None`` (default), targets are derived: all layers via
            ``adapter.lora_target_modules`` when ``num_last_layers`` is ``None``,
            or only the last ``num_last_layers`` encoder layers (plus the head
            MLP when ``map_head == "lora_mlp"``) otherwise.
        bias: PEFT's ``bias`` flag — "none", "all", or "lora_only".
        num_last_layers: restrict LoRA to the final N encoder layers. ``None``
            keeps the legacy whole-tower behaviour.
        skip_last_layers: leave the final N encoder blocks un-LoRA'd — for
            backbones whose pooling head IS a trailing encoder block (CLIP),
            so that block can be handled separately via ``map_head="full"``
            without overlapping the LoRA-wrapped trunk. ``0`` (default) is the
            plain last-N path. See :func:`_resolve_lora_targets`.
        map_head: how the SigLIP attention-pooling (MAP) head is trained —
            ``"none"`` (frozen), ``"lora_mlp"`` (LoRA the head MLP + full-train
            the fused-MHA pooler), or ``"full"`` (full-train the entire head;
            no LoRA on it). Both non-"none" modes require ``num_last_layers``
            (or an explicit ``target_modules``) since the head is only touched
            on the last-N-layer path.
        text_num_last_layers: also LoRA the last N *text*-encoder layers
            (same r/alpha/dropout, attention projections only). ``None``
            (default) keeps the text tower fully frozen. Tasks pick the
            grad-enabled text path when this is on (see
            ``FinetuneAdapter.text_tower_trainable``); ``optim.text_lora_lr``
            can give these params their own LR bucket.
    """
    from peft import LoraConfig, get_peft_model

    if "include_map_head" in legacy:
        raise ValueError(
            "apply_lora no longer accepts 'include_map_head'; use "
            "map_head='lora_mlp' (the old include_map_head=True) or "
            "map_head='full' (full-train the whole MAP head)."
        )
    if legacy:
        raise TypeError(f"apply_lora got unexpected kwargs: {sorted(legacy)}")
    if map_head not in MAP_HEAD_MODES:
        raise ValueError(
            f"map_head={map_head!r} invalid; choose one of {MAP_HEAD_MODES}."
        )

    if map_head != "none" and num_last_layers is None and target_modules is None:
        raise ValueError(
            f"map_head={map_head!r} requires num_last_layers to be set (or an "
            "explicit target_modules list); the legacy whole-tower path does not "
            "touch the pooling head."
        )

    vision = adapter._vision_tower()
    if target_modules is None:
        # Always resolve to fully-qualified encoder-layer names (None = all
        # layers). Passing the bare suffixes straight to PEFT would also
        # suffix-match the MAP head's nn.MultiheadAttention ``out_proj`` —
        # which runs a *functional* forward that bypasses the injected
        # lora_A/B (dead, never-trained params that additionally break DDP's
        # find_unused_parameters=False).
        target_modules = _resolve_lora_targets(
            vision,
            adapter.lora_target_modules,
            None if num_last_layers is None else int(num_last_layers),
            map_head,
            skip_last_layers=skip_last_layers,
            block_container=adapter.lora_block_container,
            attn_attr=adapter.lora_attn_attr,
        )

    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias=bias,
    )

    # Resolve text targets BEFORE any wrapping/freezing so a bad
    # text_num_last_layers fails fast with the tower still in its vanilla shape.
    text_targets: list[str] | None = None
    if text_num_last_layers is not None:
        text_targets = _resolve_lora_targets(
            _text_tower(adapter),
            adapter.lora_target_modules,
            int(text_num_last_layers),
            "none",
            tower_desc="text tower",
        )

    # Freeze everything outside the LoRA-wrapped towers.
    for p in adapter.vlm.model.parameters():
        p.requires_grad = False

    wrapped = get_peft_model(vision, config)
    _replace_vision_tower(adapter, wrapped)

    if text_targets is not None:
        text_config = LoraConfig(
            r=r,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=text_targets,
            bias=bias,
        )
        adapter.vlm.model.text_model = get_peft_model(_text_tower(adapter), text_config)

    if map_head == "lora_mlp":
        # The head MLP is LoRA-adapted; the rest of the head (fused-MHA pooler,
        # learned probe, layernorm) cannot be hooked by LoRA, so train it
        # directly. ``head.mlp`` is left LoRA-only.
        _unfreeze_pool_head(adapter, map_head, lora_submodules=frozenset({"mlp"}))
    elif map_head == "full":
        # Whole head trained as ordinary (non-LoRA) weights.
        _unfreeze_pool_head(adapter, map_head, lora_submodules=frozenset())

    # The base tower is frozen — keep it in eval mode across the trainer's
    # .train() calls (no base dropout), but keep the configured LoRA dropout
    # active: it sits on the trainable delta path, not the frozen base.
    # (The trained MAP-head params have no dropout/BN, so eval mode does not
    # change their forward; gradients flow regardless of train/eval mode.)
    adapter._train_when_frozen = [
        m for n, m in wrapped.named_modules()
        if "lora_dropout" in n and isinstance(m, nn.Dropout)
    ]
    adapter._backbone_frozen = True
    adapter.train()
    return adapter


def _unfreeze_pool_head(
    adapter: FinetuneAdapter, map_head: str, *, lora_submodules: frozenset[str]
) -> None:
    """Re-enable grads on pooling-head params that LoRA cannot hook.

    ``get_peft_model`` freezes everything, so the pooling head's directly-trained
    params must be re-enabled by hand. Rather than string-match SigLIP-specific
    fully-qualified names from the wrapped tower (which leaks backbone structure
    into this adapter layer), this iterates the head's OWN parameters via the
    typed :meth:`BaseVLM.pooling_head` accessor and classifies by the head's
    top-level submodule name. Params under a submodule named in
    ``lora_submodules`` stay frozen (LoRA trains them through its injected A/B
    factors); every other head param is unfrozen as a plain weight.
    """
    head = adapter.vlm.pooling_head()
    if head is None:
        raise RuntimeError(
            f"map_head={map_head!r} needs a pooling head, but "
            f"{type(adapter.vlm).__name__}.pooling_head() returned None."
        )
    n = 0
    for name, p in head.named_parameters():
        if name.split(".", 1)[0] in lora_submodules:
            continue
        p.requires_grad = True
        n += 1
    if n == 0:
        kept = sorted(lora_submodules)
        raise RuntimeError(
            f"map_head={map_head!r} but pooling_head() exposed no trainable "
            f"params outside {kept}. Check the backbone head structure."
        )


def _text_tower(adapter: FinetuneAdapter) -> nn.Module:
    """The text sub-module that text LoRA should target.

    For SigLIP/CLIP the attribute is always ``text_model``. If a future
    backbone uses a different name, extend this function (mirror of
    :func:`_replace_vision_tower`).
    """
    text = getattr(adapter.vlm.model, "text_model", None)
    if text is None:
        raise AttributeError(
            f"{type(adapter.vlm.model).__name__} has no attribute 'text_model'; "
            "text_num_last_layers is not supported for this backbone."
        )
    return text


def _replace_vision_tower(adapter: FinetuneAdapter, new_module: nn.Module) -> None:
    """Swap ``adapter.vlm.model.<vision_tower_attr>`` for ``new_module``.

    For SigLIP/CLIP the attribute is ``vision_model`` (the base-class default);
    other backbones override :attr:`FinetuneAdapter.vision_tower_attr`
    (e.g. DINOv3.txt's ``visual_model``).
    """
    attr = adapter.vision_tower_attr
    if not hasattr(adapter.vlm.model, attr):
        raise AttributeError(
            f"{type(adapter.vlm.model).__name__} has no attribute {attr!r}; "
            "override FinetuneAdapter.vision_tower_attr for this backbone."
        )
    setattr(adapter.vlm.model, attr, new_module)


def freeze_except_pool_head(adapter: FinetuneAdapter) -> FinetuneAdapter:
    """Freeze the backbone everywhere except the attention-pooling head.

    For SigLIP/SigLIP2 the global image embedding is produced by an
    attention-pooling head — a multi-head attention module that turns patch
    tokens into one vector. Training only this module lets the backbone
    "re-aim" the pooler at the supervised target while leaving the encoder
    weights (and the text tower) untouched, which preserves the pretrained
    image-text alignment for the rest of the encoder.

    The pool head is resolved through :meth:`BaseVLM.pooling_head` — the
    typed accessor that the save sidecar also routes through. Backbones
    that don't ship a pool head (CLIP, DINOv2) return ``None`` and this
    function fails fast with a clear error rather than ``AttributeError``-ing
    on an HF-SigLIP-specific path.

    Implementation note on train/eval mode: ``_backbone_frozen`` is set to
    True so that :meth:`FinetuneAdapter.train` keeps the entire backbone in
    eval mode (no encoder dropout). Gradients still flow through the pool
    head because PyTorch's ``requires_grad`` is independent of train/eval
    mode — the pool head's weights update normally, but with deterministic
    forward passes.
    """
    for p in adapter.vlm.model.parameters():
        p.requires_grad = False
    pool_head = adapter.vlm.pooling_head()
    if pool_head is None:
        raise RuntimeError(
            f"freeze_except_pool_head: {type(adapter.vlm).__name__} does not "
            "expose a pooling head (BaseVLM.pooling_head() returned None). "
            "Pool-head finetuning isn't supported on this backbone."
        )
    n_pool = 0
    for p in pool_head.parameters():
        p.requires_grad = True
        n_pool += 1
    if n_pool == 0:
        raise RuntimeError(
            "freeze_except_pool_head: pooling head has no parameters. "
            "The adapter is misconfigured."
        )
    adapter._backbone_frozen = True
    adapter.vlm.model.eval()
    return adapter


def freeze_except_class_head(adapter: FinetuneAdapter) -> FinetuneAdapter:
    """Freeze the backbone everywhere except OWLv2's ``class_head``.

    OWLv2-specific (``Owlv2FinetuneAdapter``): freezes the vision tower, text
    tower, ``box_head``, and ``objectness_head``, then unfreezes only
    ``class_head`` (its three Linears — ``dense0``, ``logit_shift``,
    ``logit_scale``, i.e. the whole open-vocabulary classification head) so
    the finetune targets fine-grained semantic discrimination without
    touching localisation or the pretrained image-text alignment elsewhere.

    Same train/eval-mode note as :func:`freeze_except_pool_head`:
    ``_backbone_frozen`` keeps the whole backbone in eval mode (no dropout);
    gradients still flow through ``class_head`` since ``requires_grad`` is
    independent of train/eval mode.
    """
    for p in adapter.vlm.model.parameters():
        p.requires_grad = False
    class_head = getattr(adapter.vlm.model, "class_head", None)
    if class_head is None:
        raise RuntimeError(
            f"freeze_except_class_head: {type(adapter.vlm.model).__name__} has "
            "no 'class_head' attribute — this strategy is OWLv2-specific."
        )
    n = 0
    for p in class_head.parameters():
        p.requires_grad = True
        n += 1
    if n == 0:
        raise RuntimeError(
            "freeze_except_class_head: class_head has no parameters. "
            "The adapter is misconfigured."
        )
    adapter._backbone_frozen = True
    adapter.vlm.model.eval()
    return adapter


def apply_lora_dual_pool_head(adapter: FinetuneAdapter, **kwargs) -> FinetuneAdapter:
    """LoRA the vision tower (as :func:`apply_lora`) **and** split the MAP head in two.

    The shared trunk is LoRA-adapted exactly as ``apply_lora`` would do it — so
    every ``apply_lora`` kwarg (``r``, ``alpha``, ``num_last_layers``,
    ``map_head``, ``text_num_last_layers`` …) applies. On top of that, the
    attention-pooling head is *cloned*: the backbone keeps ``vision_model.head``
    as the **global** image-embedding head, and a deep copy is installed on the
    adapter as the **region**-pooling head (:meth:`FinetuneAdapter.install_region_pool_head`).
    Both heads start as the pretrained MAP head and train as full plain weights,
    so they specialise — global on the global-caption term, region on region
    pooling — while sharing the LoRA-adapted encoder and the (frozen) text tower.

    Requires ``map_head='full'`` (the head must be plain trainable weights to
    clone cleanly); ``install_region_pool_head`` fails fast otherwise.
    """
    apply_lora(adapter, **kwargs)
    adapter.install_region_pool_head()
    return adapter


def apply_dual_pool_head_text_lora(
    adapter: FinetuneAdapter,
    *,
    text_num_last_layers: int,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    bias: str = "none",
) -> FinetuneAdapter:
    """Frozen vision encoder + two MAP heads + LoRA on the text tower.

    The complement of :func:`apply_lora_dual_pool_head`: the vision encoder is
    fully frozen (shared, untouched), the attention-pooling head is split into a
    global head (``vision_model.head``) and a cloned region head — both trained
    as plain weights — and only the last ``text_num_last_layers`` *text*-encoder
    blocks are LoRA-adapted, so the text tower co-adapts to the region/global
    (hierarchy) captions while the image side stays fixed.

    Pairs with ``RegionContrastiveTask``, which routes text through the
    grad-enabled path once :meth:`FinetuneAdapter.text_tower_trainable` is True.
    ``text_num_last_layers`` is mandatory (this recipe exists to train the text
    tower); it fails fast on a tower without the expected encoder-layer layout.
    """
    from peft import LoraConfig, get_peft_model

    if text_num_last_layers is None:
        raise ValueError(
            "dual_pool_head_text_lora requires adapter.kwargs.text_num_last_layers "
            "(the number of text-encoder blocks to LoRA-adapt)."
        )
    # Resolve text targets BEFORE freezing/wrapping so a bad value fails fast on
    # the vanilla tower (mirrors apply_lora's ordering).
    text_targets = _resolve_lora_targets(
        _text_tower(adapter),
        adapter.lora_target_modules,
        int(text_num_last_layers),
        "none",
        tower_desc="text tower",
    )
    # Freeze the whole backbone (vision + text); re-enable only the heads and the
    # text LoRA deltas below.
    for p in adapter.vlm.model.parameters():
        p.requires_grad = False
    # Unfreeze the global MAP head (plain weights), then clone the region head.
    pool_head = adapter.vlm.pooling_head()
    if pool_head is None:
        raise RuntimeError(
            f"dual_pool_head_text_lora: {type(adapter.vlm).__name__}.pooling_head() "
            "returned None; this recipe needs an attention-pooling head."
        )
    for p in pool_head.parameters():
        p.requires_grad = True
    adapter.install_region_pool_head()
    # LoRA-wrap the text tower's last-N layers (vision stays frozen & unwrapped).
    text_config = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=text_targets, bias=bias,
    )
    adapter.vlm.model.text_model = get_peft_model(_text_tower(adapter), text_config)
    # Keep the frozen backbone in eval mode across the trainer's .train() calls,
    # but keep the text LoRA dropout (on the trainable delta path) active.
    adapter._train_when_frozen = [
        m for n, m in adapter.vlm.model.text_model.named_modules()
        if "lora_dropout" in n and isinstance(m, nn.Dropout)
    ]
    adapter._backbone_frozen = True
    adapter.train()
    return adapter


def enable_gradient_checkpointing(adapter: FinetuneAdapter) -> FinetuneAdapter:
    """Recompute transformer-block activations during backward instead of storing them.

    Trades ~30-40% extra compute per step for a large activation-memory saving.
    The saving only exists where gradients actually flow: a frozen tower stores no
    activations to begin with, so this is only worth enabling when the backbone
    itself trains (e.g. LoRA over many blocks), where retained activations — not
    parameters — are what caps the batch size.

    ``use_reentrant=False`` is REQUIRED, not a preference: the reentrant
    implementation needs an input that requires grad, and here the ViT input is a
    frozen pixel tensor (the trainable params are LoRA deltas *inside* the blocks),
    so reentrant checkpointing would silently drop gradients for the checkpointed
    blocks. The non-reentrant path has no such requirement.

    Fails fast when the backbone does not support it rather than silently training
    at the un-checkpointed memory footprint (the caller asked for it precisely
    because the un-checkpointed footprint does not fit).
    """
    model = adapter.vlm.model
    if not hasattr(model, "gradient_checkpointing_enable"):
        raise ValueError(
            f"gradient_checkpointing requested but {type(model).__name__} has no "
            "gradient_checkpointing_enable(); it is an HF-transformers API."
        )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    return adapter


def apply_strategy(adapter: FinetuneAdapter, name: str, **kwargs) -> FinetuneAdapter:
    """Dispatch by name — used by the trainer to honour ``cfg.adapter.name``.

    ``gradient_checkpointing`` is popped here rather than threaded through the
    individual strategies: it is orthogonal to *which* params train, so every
    strategy gets it for free and no strategy signature has to grow a knob it
    does not own. It is applied AFTER the strategy so the module tree (including
    any PEFT wrapping) is final.
    """
    grad_ckpt = bool(kwargs.pop("gradient_checkpointing", False))
    name = name.lower()
    if name in ("frozen", "freeze", "linear_probe"):
        out = freeze_backbone(adapter)
    elif name in ("full", "full_finetune"):
        out = full_finetune(adapter)
    elif name == "lora":
        out = apply_lora(adapter, **kwargs)
    elif name in ("lora_dual_pool_head", "dual_pool_head_lora"):
        out = apply_lora_dual_pool_head(adapter, **kwargs)
    elif name in ("dual_pool_head_text_lora", "text_lora_dual_pool_head"):
        out = apply_dual_pool_head_text_lora(adapter, **kwargs)
    elif name in ("pool_head", "head_only", "attention_pool"):
        out = freeze_except_pool_head(adapter)
    elif name in ("class_head_only", "owlv2_class_head"):
        out = freeze_except_class_head(adapter)
    else:
        raise ValueError(
            f"Unknown adapter strategy '{name}'. "
            "Choose: frozen, full, lora, lora_dual_pool_head, dual_pool_head_text_lora, "
            "pool_head, class_head_only."
        )
    if grad_ckpt:
        enable_gradient_checkpointing(out)
    return out
