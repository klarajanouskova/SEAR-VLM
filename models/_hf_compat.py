"""Compatibility shims for a pinned HuggingFace stack.

The tested environment pairs **Transformers 5.0.0**
with **huggingface-hub 1.2.4**. Transformers 5.0 declares its processor kwargs
(e.g. ``return_tensors``) as ``Annotated`` strict-dataclass fields typed with
PEP-604 unions such as ``str | TensorType | None``. huggingface-hub 1.2.4's
strict-dataclass validator only registered the *legacy* ``typing.Union`` in its
``_BASIC_TYPE_VALIDATORS`` table — **not** ``types.UnionType``, which is the
``get_origin(...)`` of a PEP-604 ``X | Y`` annotation. Its ``type_validator``
therefore falls through to ``raise TypeError("Unsupported type ...")`` for those
fields, so *every* processor ``__call__`` dies with::

    StrictDataclassFieldValidationError: Unsupported type for field
    'return_tensors': str | TensorType | None

regardless of the value passed — breaking SigLIP2 / CLIP image+text
preprocessing (it surfaced as the dense-detection finetune crashing on its first
forward pass). Newer hub releases register ``types.UnionType`` and need no shim.

We cannot bump the pinned module — it is chosen so SAM3 gets Transformers >= 5.0
(see the ``project_transformers_sam3`` note) — so we register the missing
validator at import time. The existing ``_validate_union`` iterates
``get_args(expected_type)``, which returns the same tuple for ``typing.Union``
and ``types.UnionType``, so pointing ``types.UnionType`` at it is exactly
correct. The patch is idempotent and a no-op on hub versions that already
handle PEP-604 unions or whose internals have moved.
"""

import logging
import types

_log = logging.getLogger(__name__)


def patch_hf_union_validator() -> bool:
    """Teach huggingface-hub's strict-dataclass validator about PEP-604 unions.

    Returns ``True`` if the patch was applied, ``False`` if it was unnecessary
    (already present / newer hub) or could not be applied (internals moved).
    """
    try:
        import huggingface_hub.dataclasses as hd
    except ImportError:
        return False

    table = getattr(hd, "_BASIC_TYPE_VALIDATORS", None)
    validate_union = getattr(hd, "_validate_union", None)
    if not isinstance(table, dict) or validate_union is None:
        # Internal layout changed (likely a newer hub) — nothing to do.
        return False
    if types.UnionType in table:
        return False  # already handled

    table[types.UnionType] = validate_union
    _log.debug(
        "Registered types.UnionType in huggingface_hub strict-dataclass "
        "validator (PEP-604 union compat for Transformers 5.0 processors)."
    )
    return True


patch_hf_union_validator()
