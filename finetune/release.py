"""Release checkpoints: only the learned tensors of a trained SEAR model.

A paper ``best/`` directory is a full Accelerate checkpoint: ``model.safetensors``
holds the whole task, including the frozen pretrained trunk, which is most of
its size. A release folder keeps only what training changed, so it is tens of
MB rather than GBs and never redistributes the base model's weights:

``sear_weights.safetensors``
    The task state-dict entries a recipe cannot rebuild: the trainable
    parameters (pool/MAP heads, LoRA deltas, the logit scale/bias scaler) and
    all buffers. The key split is :func:`finetune.trainer.partition_state_keys`,
    the same one lean ``last/`` checkpoints use. Deliberately not named
    ``model.safetensors``, so no full-checkpoint loader mistakes a release
    folder for a full checkpoint.
``config.yaml``
    The training recipe as composed at export, without the machine-specific
    ``path`` node and with interpolations left unresolved.
``sear_release.json``
    Written last, so its presence marks a complete export. Records the recipe,
    the backbone (alias, wrapper, constructor arguments, cached Hugging Face
    revisions where known), the training step, the kept keys and, for the
    omitted frozen tensors, their storage dtype and fingerprints.

``LICENSE`` and ``NOTICE``
    The license the weights are released under (:mod:`finetune.licensing`).

Loading a release (:func:`load_release_weights`): the task is built from the
recipe exactly as :func:`finetune.build.build_task_from_recipe` does, each frozen
tensor is cast to the recorded ``frozen.dtype`` and checked against
``frozen.fingerprints``, and the kept tensors are loaded on top. Training stored
the trunk in bf16, so the cast reproduces the exact trunk the paper numbers were
evaluated with. The result equals a strict load of the full checkpoint.

:func:`resolve_checkpoint` turns what a user configures (a run directory, a
release folder, or ``hf://<org>/<repo>``) into the local directory to load, and
:func:`load_release` builds a ready task from a release folder alone.

The export refuses to write anything unless every frozen tensor in the
checkpoint equals the freshly built trunk (after the cast). This catches a base
model that changed since training and also any tensor that was trained but is
frozen in the rebuilt task, which would otherwise be silently dropped.
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter, OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

from finetune.trainer import (
    fingerprint_mismatches,
    partition_state_keys,
    tensor_fingerprints,
)
from util.torch_compat import configure_sdpa_backends

logger = logging.getLogger(__name__)

#: Marker + metadata of a release folder; written last.
RELEASE_MARKER_FILE = "sear_release.json"
#: The kept tensors.
RELEASE_WEIGHTS_FILE = "sear_weights.safetensors"
#: The recipe as composed at export (no ``path`` node, unresolved).
RELEASE_CONFIG_FILE = "config.yaml"
#: Bumped when the release layout changes.
RELEASE_FORMAT_VERSION = 1
#: ``format`` value in the marker and in the safetensors header metadata.
RELEASE_FORMAT = "sear-release"
#: TrainState custom checkpoint the trainer registers (step / epoch / best).
_TRAIN_STATE_FILE = "custom_checkpoint_0.pkl"

# Absolute paths that would leak a machine layout into a published config.
_ABS_PATH = re.compile(r"(?<![\w$.{])/(?:mnt|home|scratch|data|Users|storage|nfs)/\S*")


@dataclass
class ReleaseSplit:
    """The result of :func:`select_release_state`."""

    kept: "OrderedDict[str, torch.Tensor]"
    frozen_keys: list[str]
    #: Fingerprints of the frozen tensors as a loader will rebuild them.
    frozen_fingerprints: dict[str, dict[str, Any]]
    #: Storage dtype of the frozen tensors: one name, or per key when mixed.
    frozen_dtype: str | dict[str, str]
    #: Largest |checkpoint - fresh build| over the frozen tensors (0.0 = exact).
    frozen_max_abs_diff: float


def select_release_state(
    task: torch.nn.Module,
    ckpt_state: dict[str, torch.Tensor],
    *,
    frozen_atol: float = 0.0,
) -> ReleaseSplit:
    """Split a full checkpoint's state dict into the release tensors.

    ``task`` must be freshly built from the checkpoint's recipe (no weights
    loaded), so its frozen tensors are the pretrained trunk. Raises
    ``ValueError`` when the checkpoint does not map onto the task key-for-key
    and shape-for-shape, or when a frozen tensor in the checkpoint differs from
    the fresh build by more than ``frozen_atol``, after casting the fresh tensor
    to the checkpoint's dtype.
    """
    kept_keys, frozen_keys, unsupported = partition_state_keys(task)
    if unsupported is not None:
        raise ValueError(f"Cannot export a release: {unsupported}.")

    own = task.state_dict()
    missing = sorted(set(own) - set(ckpt_state))
    unexpected = sorted(set(ckpt_state) - set(own))
    if missing or unexpected:
        raise ValueError(
            "The checkpoint does not match the task built from its recipe: "
            f"{len(missing)} key(s) missing (e.g. {missing[:3]}), "
            f"{len(unexpected)} unexpected (e.g. {unexpected[:3]}). "
            "Check the recipe name and recipe_overrides."
        )
    wrong_shape = [k for k in own if tuple(own[k].shape) != tuple(ckpt_state[k].shape)]
    if wrong_shape:
        raise ValueError(
            f"{len(wrong_shape)} tensor(s) have a different shape in the checkpoint "
            f"than in the task built from its recipe (e.g. {wrong_shape[:3]}). "
            "Check models.input_resolution and the recipe overrides."
        )

    rebuilt: dict[str, torch.Tensor] = {}
    bad: list[tuple[str, float]] = []
    max_diff = 0.0
    for key in frozen_keys:
        stored = ckpt_state[key]
        fresh = own[key].detach().to(device=stored.device, dtype=stored.dtype)
        rebuilt[key] = fresh
        if torch.equal(fresh, stored):
            continue
        diff = float((fresh.double() - stored.double()).abs().max())
        max_diff = max(max_diff, diff)
        if not diff <= frozen_atol:  # also true for NaN
            bad.append((key, diff))
    if bad:
        worst = sorted(bad, key=lambda kv: -kv[1])[:3]
        raise ValueError(
            f"{len(bad)} frozen tensor(s) in the checkpoint differ from the freshly "
            f"built trunk (largest: {worst}). Either the pretrained base model changed "
            "since training, or these tensors were trained but are frozen in the "
            "rebuilt task and would be dropped from the release. Nothing was written."
        )

    dtypes = {k: str(ckpt_state[k].dtype).removeprefix("torch.") for k in frozen_keys}
    unique = set(dtypes.values())
    frozen_dtype: str | dict[str, str] = unique.pop() if len(unique) == 1 else dtypes
    kept = OrderedDict((k, ckpt_state[k].detach().contiguous()) for k in kept_keys)
    return ReleaseSplit(
        kept=kept,
        frozen_keys=frozen_keys,
        # What a loader reproduces: the fresh build cast to the stored dtype.
        # Identical to the stored tensors when frozen_max_abs_diff == 0.
        frozen_fingerprints=tensor_fingerprints(rebuilt),
        frozen_dtype=frozen_dtype,
        frozen_max_abs_diff=max_diff,
    )


def read_train_step(ckpt_dir: Path) -> int | None:
    """The optimizer step a full checkpoint was saved at, or ``None`` if unknown.

    Read from the trainer's ``TrainState`` custom checkpoint. Best-effort:
    older checkpoints may store a different layout.
    """
    path = ckpt_dir / _TRAIN_STATE_FILE
    if not path.is_file():
        return None
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001 - provenance only
        logger.warning("Could not read %s: %s", path, exc)
        return None
    step = state.get("step") if isinstance(state, dict) else getattr(state, "step", None)
    return int(step) if step is not None else None


def hf_cached_revisions(repo_id: str, cache_dir: str | Path | None) -> list[str]:
    """Commit hashes of ``repo_id`` in the local Hugging Face cache (best-effort).

    Records which upstream snapshot the export's trunk came from. The frozen
    fingerprints are the binding check; this is for humans.
    """
    try:
        from huggingface_hub import scan_cache_dir

        info = scan_cache_dir(cache_dir) if cache_dir else scan_cache_dir()
    except Exception:  # noqa: BLE001 - provenance only
        return []
    return sorted(
        rev.commit_hash
        for repo in info.repos
        if repo.repo_id == repo_id and repo.repo_type == "model"
        for rev in repo.revisions
    )


def release_config_yaml(recipe_cfg: DictConfig) -> str:
    """The recipe for ``config.yaml``: no ``path`` node, interpolations kept."""
    container = OmegaConf.to_container(recipe_cfg, resolve=False)
    container.pop("path", None)
    text = OmegaConf.to_yaml(OmegaConf.create(container))
    leaks = sorted(set(_ABS_PATH.findall(text)))
    if leaks:
        logger.warning(
            "config.yaml contains absolute paths that will be published: %s", leaks
        )
    return text


def _prepare_out_dir(out_dir: Path, overwrite: bool) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"{out_dir} is not empty. Pass overwrite=true to replace a previous export."
            )
        if not (out_dir / RELEASE_MARKER_FILE).is_file() and not (
            out_dir / RELEASE_WEIGHTS_FILE
        ).is_file():
            raise FileExistsError(
                f"{out_dir} is not empty and does not look like a release folder; "
                "refusing to overwrite it."
            )
        for name in (RELEASE_MARKER_FILE, RELEASE_WEIGHTS_FILE, RELEASE_CONFIG_FILE,
                     "LICENSE", "NOTICE"):
            (out_dir / name).unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)


def export_release(
    task: torch.nn.Module,
    ckpt_dir: Path,
    out_dir: Path,
    *,
    recipe: str,
    config_yaml: str,
    metadata: dict[str, Any] | None = None,
    expected_step: int | None = None,
    frozen_atol: float = 0.0,
    overwrite: bool = False,
    wrapper: str | None = None,
) -> dict[str, Any]:
    """Export the full checkpoint in ``ckpt_dir`` to a release folder ``out_dir``.

    ``task`` is the task freshly built from ``recipe`` (see
    :func:`select_release_state`). ``metadata`` is merged into the marker (the
    caller adds backbone and repository provenance). ``expected_step`` is the
    selected step from ``docs/provenance.md``: a checkpoint saved at another
    step is refused. ``wrapper`` is the backbone wrapper class name and selects the
    ``LICENSE`` and ``NOTICE`` files (:mod:`finetune.licensing`); ``None`` writes
    neither. Returns the marker contents.
    """
    from safetensors.torch import load_file, save_file

    from finetune.build import full_weights_file
    from finetune.licensing import license_for, write_license_files

    if wrapper is not None:
        license_for(wrapper)  # refuse an unknown backbone before any work

    ckpt_dir = Path(ckpt_dir)
    out_dir = Path(out_dir)
    if out_dir.resolve() == ckpt_dir.resolve():
        raise ValueError("out_dir must not be the checkpoint directory.")

    step = read_train_step(ckpt_dir)
    if expected_step is not None:
        if step is None:
            raise ValueError(
                f"expected_step={expected_step}, but the step of {ckpt_dir} could not be "
                f"read from {_TRAIN_STATE_FILE}. Pass expected_step=null to skip the check."
            )
        if step != int(expected_step):
            raise ValueError(
                f"{ckpt_dir} was saved at step {step}, expected {expected_step}. "
                "Is this the right run's best/ directory?"
            )

    ckpt_state = load_file(str(full_weights_file(ckpt_dir)))
    split = select_release_state(task, ckpt_state, frozen_atol=frozen_atol)
    del ckpt_state

    _prepare_out_dir(out_dir, overwrite)
    save_file(
        dict(split.kept),
        str(out_dir / RELEASE_WEIGHTS_FILE),
        metadata={"format": RELEASE_FORMAT, "recipe": recipe},
    )
    (out_dir / RELEASE_CONFIG_FILE).write_text(config_yaml)
    license_id = None
    if wrapper is not None:
        license_id = write_license_files(out_dir, wrapper)

    n_kept = sum(t.numel() for t in split.kept.values())
    meta: dict[str, Any] = {
        "format": RELEASE_FORMAT,
        "format_version": RELEASE_FORMAT_VERSION,
        "weights_file": RELEASE_WEIGHTS_FILE,
        "config_file": RELEASE_CONFIG_FILE,
        "recipe": recipe,
        "step": step,
        "license": license_id,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # Run name and subdir only: the absolute path is machine-specific.
        "source_checkpoint": f"{ckpt_dir.parent.name}/{ckpt_dir.name}",
        "kept": {
            "num_tensors": len(split.kept),
            "num_params": int(n_kept),
            "dtypes": dict(Counter(str(t.dtype).removeprefix("torch.") for t in split.kept.values())),
            "keys": list(split.kept),
        },
        "frozen": {
            "num_tensors": len(split.frozen_keys),
            "dtype": split.frozen_dtype,
            "max_abs_diff_to_fresh_build": split.frozen_max_abs_diff,
            "fingerprints": split.frozen_fingerprints,
        },
    }
    for key, value in (metadata or {}).items():
        if key in meta:
            raise ValueError(f"metadata key {key!r} would overwrite a release field.")
        meta[key] = value

    tmp = out_dir / f"{RELEASE_MARKER_FILE}.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(out_dir / RELEASE_MARKER_FILE)
    logger.info(
        "Exported %s (step %s): %d tensors, %.1fM params -> %s",
        recipe, step, len(split.kept), n_kept / 1e6, out_dir,
    )
    return meta


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

#: Prefix of a release hosted on the Hugging Face Hub: ``hf://<org>/<repo>``,
#: optionally followed by ``/<subfolder>`` and ``@<revision>``.
HF_PREFIX = "hf://"


def is_release_dir(path: str | Path) -> bool:
    """True for a complete release folder (the marker is written last)."""
    return (Path(path) / RELEASE_MARKER_FILE).is_file()


def download_release(source: str, cache_dir: str | Path | None = None) -> Path:
    """Download ``hf://<org>/<repo>[/<subfolder>][@<revision>]``; return the local folder."""
    from huggingface_hub import snapshot_download

    spec, _, revision = source.removeprefix(HF_PREFIX).partition("@")
    parts = [p for p in spec.split("/") if p]
    if len(parts) < 2:
        raise ValueError(
            f"{source!r} is not a Hub release. Use {HF_PREFIX}<org>/<repo>, "
            "optionally followed by /<subfolder> and @<revision>."
        )
    subfolder = "/".join(parts[2:])
    prefix = f"{subfolder}/" if subfolder else ""
    names = (RELEASE_MARKER_FILE, RELEASE_WEIGHTS_FILE, RELEASE_CONFIG_FILE, "LICENSE", "NOTICE")
    root = snapshot_download(
        "/".join(parts[:2]),
        revision=revision or None,
        cache_dir=None if cache_dir is None else str(cache_dir),
        allow_patterns=[prefix + n for n in names],
    )
    folder = Path(root) / subfolder
    if not is_release_dir(folder):
        raise FileNotFoundError(f"{source} has no {RELEASE_MARKER_FILE}: not a SEAR release.")
    return folder


def resolve_checkpoint(ckpt_dir: str | Path, subdir: str | None = None) -> Path:
    """The local directory to load for a configured checkpoint.

    ``ckpt_dir`` is a Hub release (``hf://...``, downloaded here), a local release
    folder, or a training run directory. ``subdir`` (``best`` / ``last``) applies
    only to a run directory, because a release holds one checkpoint.
    """
    if str(ckpt_dir).startswith(HF_PREFIX):
        return download_release(str(ckpt_dir))
    path = Path(str(ckpt_dir)).expanduser()
    if is_release_dir(path) or not subdir:
        return path
    return path / subdir


def read_release_metadata(release_dir: str | Path) -> dict[str, Any]:
    """The contents of ``sear_release.json``, checked for a supported format."""
    path = Path(release_dir) / RELEASE_MARKER_FILE
    meta = json.loads(path.read_text())
    found = (meta.get("format"), meta.get("format_version"))
    if found != (RELEASE_FORMAT, RELEASE_FORMAT_VERSION):
        raise ValueError(
            f"{path} has format {found}, this code reads "
            f"{(RELEASE_FORMAT, RELEASE_FORMAT_VERSION)}."
        )
    return meta


def load_release_weights(task: torch.nn.Module, release_dir: str | Path) -> dict[str, Any]:
    """Load a release folder into ``task`` in place; return the release metadata.

    ``task`` must be freshly built from the release's recipe, so its frozen
    tensors are the pretrained trunk. They are cast to the dtype training stored
    them in, checked against the recorded fingerprints, and written back in the
    task's own dtype, which is what a strict load of the full checkpoint does.
    Everything is checked before the task is modified.
    """
    from safetensors.torch import load_file

    release_dir = Path(release_dir)
    meta = read_release_metadata(release_dir)
    kept = load_file(str(release_dir / meta["weights_file"]))
    fingerprints = meta["frozen"]["fingerprints"]
    own = task.state_dict()

    if set(kept) != set(meta["kept"]["keys"]):
        raise ValueError(
            f"{release_dir / meta['weights_file']} does not hold the tensors listed in "
            f"{RELEASE_MARKER_FILE}. The download is incomplete or the files are mixed up."
        )
    expected = set(kept) | set(fingerprints)
    if expected != set(own):
        raise ValueError(
            f"The release (recipe {meta['recipe']!r}) does not match the task it is loaded "
            f"into: {len(expected - set(own))} release tensor(s) unknown to the task "
            f"(e.g. {sorted(expected - set(own))[:3]}), {len(set(own) - expected)} task "
            f"tensor(s) not in the release (e.g. {sorted(set(own) - expected)[:3]}). "
            "Check the recipe and its overrides."
        )
    wrong_shape = [k for k, v in kept.items() if tuple(v.shape) != tuple(own[k].shape)]
    if wrong_shape:
        raise ValueError(
            f"{len(wrong_shape)} release tensor(s) have another shape than the task "
            f"(e.g. {wrong_shape[:3]}). Check models.input_resolution and the recipe."
        )

    dtype = meta["frozen"]["dtype"]
    trunk = {}
    for key in fingerprints:
        name = dtype if isinstance(dtype, str) else dtype[key]
        trunk[key] = own[key].detach().to(getattr(torch, name))
    bad = fingerprint_mismatches(fingerprints, tensor_fingerprints(trunk))
    if bad:
        raise ValueError(
            f"{len(bad)} pretrained tensor(s) differ from the ones this release was trained "
            f"on (e.g. {bad[:3]}). Either the base model on the Hub changed (the release "
            f"used {meta.get('backbone', {}).get('hf_cached_revisions') or 'an unrecorded revision'}), "
            "or the backbone was loaded in a lower precision than it was trained in. "
            "Nothing was loaded."
        )

    with torch.no_grad():
        for key, value in {**trunk, **kept}.items():
            own[key].copy_(value)
    return meta


def load_release(
    source: str | Path, *, device: str | torch.device = "cpu", cache_dir: str | Path | None = None
):
    """Build the task of a release from its own ``config.yaml`` and load its weights.

    ``source`` is a release folder or ``hf://<org>/<repo>``. No Hydra context or
    path profile is needed. Pretrained backbones download to ``cache_dir``
    (default: the usual Hugging Face cache). Returns ``(task, metadata)`` with the
    task on ``device`` in eval mode.
    """
    from finetune.build import build_task_from_recipe

    # Hydra entry points turn this guard on in update_path_config; a release can be
    # loaded without them (SEAR.from_pretrained), and on Blackwell GPUs the
    # unguarded attention returns wrong embeddings.
    configure_sdpa_backends()
    folder = resolve_checkpoint(source)
    if not is_release_dir(folder):
        raise FileNotFoundError(f"{folder} is not a release folder (no {RELEASE_MARKER_FILE}).")
    meta = read_release_metadata(folder)
    cfg = OmegaConf.load(folder / meta["config_file"])
    cache = None if cache_dir is None else str(cache_dir)
    # The published config has no machine paths; only the backbone cache is read.
    cfg.path = {"data": None, "out": None, "ckpt": cache, "report": None, "predictions": None}
    if cache is not None:
        cfg.models.cache_dir = cache
    built = build_task_from_recipe(cfg, preload_dtype=None, for_training=False, device="cpu")
    load_release_weights(built.task, folder)
    task = built.task.to(device).eval()
    built.adapter.vlm.device = torch.device(device)
    return task, meta
