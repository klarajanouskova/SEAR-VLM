"""Accelerate-based, task-agnostic training loop.

The loop is plain PyTorch: a ``for batch in dataloader`` body that reads
from a config. Accelerate handles device placement, mixed precision,
DDP, gradient accumulation, and tracker integration (wandb / tensorboard
/ csv) without imposing a loop structure.

Paradigm-specific behaviour lives in a :class:`~finetune.tasks.base.TrainingTask`
the trainer takes by reference: the task's ``forward(batch)`` *is* the
training step (so DDP's ``forward`` hook fires and gradients sync
correctly), and the task's ``evaluate(loader, accelerator)`` returns a
flat metrics dict that the trainer logs and uses for best-checkpoint
selection.

Build a trainer with :class:`Trainer(cfg, task=task, ...)`, then call
:meth:`Trainer.fit`. The config schema is documented in
``conf/finetune/base.yaml``.
"""
from __future__ import annotations

import json
import logging
import math
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch
from accelerate import Accelerator, DataLoaderConfiguration, skip_first_batches
from accelerate.utils import DistributedDataParallelKwargs
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, IterableDataset

from finetune.optim import build_optimizer, build_scheduler, count_parameters, named_trainable_params, trainable_params
from finetune.repro import seed_everything
# Run identity (name / tags / columns) lives in one module; re-export the names
# other code historically imported from here.
from finetune.run_identity import (  # noqa: E402
    build_run_name,
    build_tags,
    run_config_columns,
    label_level_tag,
)
from finetune.tasks.base import TrainingTask

logger = logging.getLogger(__name__)


def compatible_state_subset(
    ckpt_state: dict[str, "torch.Tensor"],
    own_state: dict[str, "torch.Tensor"],
    skip_keys: "list[str] | tuple[str, ...]" = (),
) -> tuple[dict[str, "torch.Tensor"], list[str], list[str], list[str], list[str]]:
    """Partition a checkpoint state dict against the live model's state dict.

    Used by the ``weights_partial`` warm-start to load every tensor that is
    name- and shape-compatible while leaving the rest at the freshly-built
    model's initialisation. The motivating case is a resolution change
    (384 → 512): SigLIP's learned absolute position-embedding table is sized
    ``grid**2`` (576 vs 1024 entries), so it mismatches in shape and is *kept
    native* (the higher-res checkpoint already ships pos-embeds trained at that
    grid) while the resolution-independent learned parts — detection heads,
    LoRA deltas, the contrastive scaler, the attention pooling head — transfer.

    ``skip_keys`` is a list of substrings; any checkpoint key containing one is
    *explicitly* left native (not loaded). Use it to keep a component the
    higher-res checkpoint already has natively when the source one would be a bad
    graft — e.g. the SigLIP attention-pooling head for a frozen-pool (per_token)
    warm-start, where grafting the 384 pool head onto the 512 tower wrecks the
    global image embedding.

    Returns ``(loadable, skipped_shape, missing_in_ckpt, unexpected_in_ckpt,
    skipped_explicit)``; ``loadable`` is safe for ``load_state_dict(strict=False)``.
    """
    skip = tuple(skip_keys or ())

    def _skip(k: str) -> bool:
        return any(s in k for s in skip)

    loadable = {
        k: v for k, v in ckpt_state.items()
        if k in own_state and own_state[k].shape == v.shape and not _skip(k)
    }
    skipped_shape = sorted(
        k for k, v in ckpt_state.items()
        if k in own_state and own_state[k].shape != v.shape and not _skip(k)
    )
    skipped_explicit = sorted(k for k in ckpt_state if _skip(k))
    missing_in_ckpt = sorted(k for k in own_state if k not in ckpt_state)
    unexpected_in_ckpt = sorted(
        k for k in ckpt_state if k not in own_state and not _skip(k)
    )
    return loadable, skipped_shape, missing_in_ckpt, unexpected_in_ckpt, skipped_explicit


# ---------------------------------------------------------------------------
# Checkpoint formats
# ---------------------------------------------------------------------------
#
# ``full`` is a plain ``accelerator.save_state`` directory: ``model.safetensors``
# (the whole task state dict, frozen trunk included), ``optimizer.bin``,
# ``scheduler.bin``, ``random_states_<rank>.pkl``, ``custom_checkpoint_0.pkl``
# (TrainState), plus the task's ``on_save`` sidecars (``pool_head.pt``). It is
# what evaluation and ``resume_mode=weights`` load.
#
# ``lean`` is the same directory WITHOUT ``model.safetensors``. In its place,
# ``trainable_state.safetensors`` holds every state-dict entry that is not a
# parameter frozen for the whole run (trainable parameters + all buffers), and
# ``lean_checkpoint.json`` (written last, so its presence marks a complete
# save) records the key list and a fingerprint of every omitted frozen tensor.
# A lean resume rebuilds the frozen tensors from the recipe (the pretrained
# trunk), verifies them against that fingerprint, and loads the rest. Only
# ``resume_mode=full``/``extend`` accept it.

#: Marker + metadata of a lean checkpoint; its presence selects the lean loader.
LEAN_MARKER_FILE = "lean_checkpoint.json"
#: Tensors a lean checkpoint keeps (trainable parameters + buffers).
LEAN_WEIGHTS_FILE = "trainable_state.safetensors"
#: Bumped when the lean layout changes; older lean checkpoints are refused.
LEAN_FORMAT_VERSION = 1
#: Weights file of a full Accelerate checkpoint (what evaluation loads).
FULL_WEIGHTS_FILE = "model.safetensors"
#: Values of ``cfg.last_checkpoint_format``.
LAST_CHECKPOINT_FORMATS = ("lean", "full")

# Frozen-tensor fingerprint: per tensor, float64 sum, sum of squares and a
# position-weighted sum (weights 1..PERIOD repeating), reduced in chunks so the
# float64 temporaries stay small on the GPU. Not a cryptographic hash: it detects
# a different trunk (other weights, dtype or shape) or in-run drift, not a
# single flipped low-order bit.
_FINGERPRINT_CHUNK = 1 << 20
_FINGERPRINT_PERIOD = 997.0
# Relative tolerance against an upper bound on each statistic's magnitude; only
# absorbs float64 reduction-order differences between devices.
_FINGERPRINT_RTOL = 1e-9


def tensor_fingerprints(tensors: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    """Cheap, device-side fingerprint of each tensor (see ``_FINGERPRINT_*``).

    All reductions stay on the tensors' device (Apple GPUs excepted); there is
    one host sync at the end. The result is JSON-serialisable.
    """
    accs = []
    for t in tensors.values():
        flat = t.detach().reshape(-1)
        if flat.device.type == "mps":  # no float64 on Apple GPUs
            flat = flat.cpu()
        acc = torch.zeros(3, dtype=torch.float64, device=flat.device)
        for start in range(0, flat.numel(), _FINGERPRINT_CHUNK):
            chunk = flat[start:start + _FINGERPRINT_CHUNK].to(torch.float64)
            weight = torch.arange(
                start, start + chunk.numel(), dtype=torch.float64, device=chunk.device
            ).remainder_(_FINGERPRINT_PERIOD).add_(1.0)
            acc += torch.stack(
                (chunk.sum(), (chunk * chunk).sum(), (chunk * weight).sum())
            )
        accs.append(acc)
    stats = (
        torch.stack([a.to(accs[0].device) for a in accs]).tolist() if accs else []
    )
    return {
        key: {
            "dtype": str(t.dtype),
            "shape": list(t.shape),
            "numel": int(t.numel()),
            "sum": s,
            "sumsq": q,
            "wsum": w,
        }
        for (key, t), (s, q, w) in zip(tensors.items(), stats)
    }


def _stat_close(a: float, b: float, tol: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= tol


def fingerprint_mismatches(
    expected: dict[str, dict[str, Any]], actual: dict[str, dict[str, Any]]
) -> list[str]:
    """Keys of ``expected`` whose fingerprint ``actual`` lacks or does not match."""
    bad = []
    for key, e in expected.items():
        a = actual.get(key)
        if a is None or a["dtype"] != e["dtype"] or list(a["shape"]) != list(e["shape"]):
            bad.append(key)
            continue
        sumsq = max(e["sumsq"], a["sumsq"])
        # Cauchy–Schwarz: |sum| <= sqrt(numel * sumsq), |wsum| <= PERIOD * that.
        bound = math.sqrt(e["numel"] * sumsq) if math.isfinite(sumsq) else math.inf
        tols = {
            "sum": _FINGERPRINT_RTOL * bound,
            "sumsq": _FINGERPRINT_RTOL * sumsq,
            "wsum": _FINGERPRINT_RTOL * _FINGERPRINT_PERIOD * bound,
        }
        if not all(_stat_close(e[s], a[s], tol) for s, tol in tols.items()):
            bad.append(key)
    return bad


def partition_state_keys(
    model: torch.nn.Module, *, extra_keep: Iterable[torch.Tensor] = ()
) -> tuple[list[str], list[str], str | None]:
    """Split ``model.state_dict()`` keys into ``(kept, frozen, unsupported)``.

    ``kept``: the trainable parameters (``requires_grad``, plus any tensor in
    ``extra_keep``, e.g. everything the optimizer holds) and ALL buffers.
    ``frozen``: the remaining parameters, i.e. the pretrained trunk a recipe
    rebuilds. ``unsupported``: a reason the split cannot be used (a non-tensor
    state-dict entry), else ``None``. Matching is by tensor identity, so a tied
    parameter is kept under every name it appears as.

    Shared by lean ``last/`` checkpoints (:class:`Trainer`) and the release
    export (:mod:`finetune.release`), so both omit exactly the same tensors.
    """
    keep_ids = {id(p) for p in model.parameters() if p.requires_grad}
    keep_ids.update(id(t) for t in extra_keep)
    keep_ids.update(id(b) for _, b in model.named_buffers(remove_duplicate=False))
    kept: list[str] = []
    frozen: list[str] = []
    unsupported = None
    for key, value in model.state_dict(keep_vars=True).items():
        if not isinstance(value, torch.Tensor):
            unsupported = f"state-dict entry {key!r} is a {type(value).__name__}, not a tensor"
            continue
        (kept if id(value) in keep_ids else frozen).append(key)
    return kept, frozen, unsupported


def checkpoint_format(ckpt_dir: Path) -> str:
    """``"lean"`` or ``"full"``, decided from the directory contents alone.

    A lean checkpoint is recognised by its marker file. A directory with the
    lean weights file but no marker is an interrupted lean save and is refused;
    a marker next to ``model.safetensors`` is ambiguous and is refused too
    (the trainer removes the other format's files before every save).
    Everything else is treated as a full Accelerate checkpoint, so existing run
    directories and released checkpoints keep loading unchanged.
    """
    has_marker = (ckpt_dir / LEAN_MARKER_FILE).is_file()
    has_full = (ckpt_dir / FULL_WEIGHTS_FILE).is_file()
    if has_marker:
        if has_full:
            raise RuntimeError(
                f"{ckpt_dir} contains both {LEAN_MARKER_FILE} (lean checkpoint) and "
                f"{FULL_WEIGHTS_FILE} (full checkpoint); refusing to guess which is current."
            )
        return "lean"
    if (ckpt_dir / LEAN_WEIGHTS_FILE).is_file() and not has_full:
        raise RuntimeError(
            f"{ckpt_dir} has {LEAN_WEIGHTS_FILE} but no {LEAN_MARKER_FILE}: the lean "
            "checkpoint save was interrupted. Resume from an earlier checkpoint."
        )
    return "full"


def _drop_model_weights(models, weights, output_dir) -> None:
    """``save_state`` pre-hook: skip writing ``model.safetensors`` (lean save)."""
    weights.clear()


def _skip_model_load(models, input_dir) -> None:
    """``load_state`` pre-hook: skip loading model weights (lean resume)."""
    models.clear()


#: Bumped when the on-disk shape of ``TrainState`` changes in a way that
#: makes old checkpoints unloadable. Old checkpoints are refused with a
#: clear error rather than silently misinterpreted.
TRAIN_STATE_VERSION = 3


@dataclass
class TrainState:
    """Mutable counters tracked across the run; included in checkpoints.

    Implements Accelerate's ``Stateful`` protocol (``state_dict`` /
    ``load_state_dict``) so it round-trips through ``save_state`` /
    ``load_state`` when registered via
    ``accelerator.register_for_checkpointing(state)``.

    ``best_metric`` (driven by the primary ``monitor``) and ``best_loss``
    (driven by the optional ``loss_monitor``) are tracked independently so the
    trainer can write separate ``best/`` and ``best_loss/`` checkpoints.

    ``local_step_in_epoch`` (optimizer steps taken since the current epoch
    started) is what lets a ``full``/``extend`` resume skip already-consumed
    batches instead of re-iterating the train loader from batch 0 — without
    it, a run interrupted mid-epoch would replay the same data prefix every
    time it is resumed, while ``step``/the LR schedule keep advancing as if
    new data were being consumed.
    """

    step: int = 0
    epoch: int = 0
    local_step_in_epoch: int = 0
    best_metric: float = float("-inf")
    monitor_mode: str = "max"
    best_loss: float = float("inf")
    loss_monitor_mode: str = "min"
    version: int = TRAIN_STATE_VERSION

    def state_dict(self) -> dict[str, Any]:
        return asdict(self)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        version = state.get("version")
        if version != TRAIN_STATE_VERSION:
            raise RuntimeError(
                f"TrainState version mismatch: checkpoint has version={version!r}, "
                f"code expects {TRAIN_STATE_VERSION}. The on-disk checkpoint format "
                f"changed; resume is not supported across versions — train from scratch."
            )
        self.step = int(state["step"])
        self.epoch = int(state["epoch"])
        self.local_step_in_epoch = int(state["local_step_in_epoch"])
        self.best_metric = float(state["best_metric"])
        self.monitor_mode = str(state["monitor_mode"])
        self.best_loss = float(state["best_loss"])
        self.loss_monitor_mode = str(state["loss_monitor_mode"])
        self.version = int(state["version"])

    @classmethod
    def fresh(cls, monitor_mode: str, loss_monitor_mode: str = "min") -> "TrainState":
        """Initialise both bests to their worst sentinel.

        ``best_metric`` is ``-inf`` for ``max`` (``+inf`` for ``min``);
        ``best_loss`` is seeded the same way from ``loss_monitor_mode``.
        """
        sentinel = float("-inf") if monitor_mode == "max" else float("inf")
        loss_sentinel = float("-inf") if loss_monitor_mode == "max" else float("inf")
        return cls(
            best_metric=sentinel,
            monitor_mode=monitor_mode,
            best_loss=loss_sentinel,
            loss_monitor_mode=loss_monitor_mode,
        )


class _ReplicatedLoader:
    """Device-placing wrapper for an UNSHARDED val loader under DDP.

    Used when the task sets ``replicated_val_loader_under_ddp``: every rank
    iterates the same, full val set (no ``accelerator.prepare`` sharding), and
    this wrapper supplies the device placement that ``prepare`` would have.
    Nested dict/list batch structures are handled by Accelerate's
    ``send_to_device``; non-tensor leaves (caption strings, diag dicts) pass
    through untouched.
    """

    def __init__(self, loader: DataLoader, device):
        self._loader = loader
        self._device = device

    def __iter__(self):
        from accelerate.utils import send_to_device

        for batch in self._loader:
            yield send_to_device(batch, self._device)

    def __len__(self) -> int:
        return len(self._loader)


class Trainer:
    """Paradigm-agnostic training loop driving a :class:`TrainingTask`.

    Responsibilities:

    - reproducibility seeding (Python / numpy / torch / cuda, optional
      deterministic mode);
    - Accelerator construction + tracker init;
    - optimizer + scheduler build over ``trainable_params(task)``;
    - the epoch loop: grad-accumulation, ``backward``, grad-clip,
      optim/sched step;
    - per-N-step logging at rank 0;
    - per-epoch validation through ``task.evaluate(...)``;
    - best- and last-checkpoint writes (Accelerate state + optional
      task-specific sidecar via ``task.on_save``); intermediate ``last/``
      saves are lean (frozen parameters omitted) unless
      ``last_checkpoint_format: full``;
    - resume via ``cfg.resume_from`` (full or lean checkpoint, detected from
      the directory).

    Things deliberately *not* in here (extension points instead):

    - the forward + loss + eval triple (lives on the task);
    - what's frozen / LoRA'd (lives in :mod:`finetune.adapters`).
    """

    def __init__(
        self,
        cfg: DictConfig,
        *,
        task: TrainingTask,
        train_loader: DataLoader,
        val_loader: DataLoader,
        ckpt_dir: Path,
    ):
        self.cfg = cfg

        # Seed first: covers anything random the Accelerator setup might do
        # (rare in practice, but cheap insurance). The Hydra script is
        # expected to have called seed_everything before constructing the
        # task — this is idempotent.
        repro_cfg = cfg.get("repro", {}) or {}
        seed_everything(
            int(cfg.get("seed", 0)),
            workers=True,
            deterministic=bool(repro_cfg.get("deterministic", False)),
            device_specific=bool(repro_cfg.get("device_specific_seed", True)),
        )

        self.ckpt_dir = ckpt_dir
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        acc_kwargs = dict(
            mixed_precision=cfg.get("mixed_precision", "no"),
            gradient_accumulation_steps=int(cfg.get("grad_accum_steps", 1)),
            log_with=cfg.logging.get("tracker") if cfg.logging.get("enabled", False) else None,
            project_dir=str(ckpt_dir),
        )
        # An IterableDataset train loader (the shuffle_crops crop stream, or the
        # grounded CC3M region/crop streams) yields grouped batches whose text
        # fields are lists of strings. Accelerate's default batch dispatch
        # (dispatch_batches=True for IterableDatasets) concatenates batch values
        # across the dispatch and raises "Can only concatenate tensors but got
        # str" — turn it off so each process iterates its own loader. Under DDP,
        # prepare() then wraps the stream in an IterableDatasetShard that slices
        # each batch-size×world window across ranks; these streams are
        # rank-invariant by contract (see ShuffledCropStream's / the grounded
        # loaders' module docstrings), so coverage stays complete with no double
        # sharding. Detect it off the actual train loader's dataset, not a config
        # flag: keying on data.shuffle_crops missed the grounded streams (their
        # cc3m_grounded config never sets it) and any future streaming train
        # loader is now covered automatically.
        if isinstance(getattr(train_loader, "dataset", None), IterableDataset):
            acc_kwargs["dataloader_config"] = DataLoaderConfiguration(dispatch_batches=False)
        # find_unused_parameters: only for tasks whose forward has branches that
        # leave trainable params without gradients on some steps (declared via
        # TrainingTask.needs_find_unused_parameters — e.g. the region task's
        # global-caption skip on <2 captioned images). Forcing it globally would
        # silence genuinely-unused-parameter bugs (a detached head just never
        # gets gradients — no crash) and add a per-backward graph traversal.
        # No-op on single process.
        acc_kwargs["kwargs_handlers"] = [
            DistributedDataParallelKwargs(
                find_unused_parameters=bool(
                    getattr(task, "needs_find_unused_parameters", False)
                )
            )
        ]
        self.accelerator = Accelerator(**acc_kwargs)

        if cfg.logging.get("enabled", False):
            self._init_trackers()

        # Optional secondary checkpoint monitor (e.g. val/global_loss, min) that
        # writes best_loss/ independently of the primary monitor. null disables.
        self._loss_monitor = cfg.get("loss_monitor", None)
        self._loss_monitor_warned = False
        loss_monitor_mode = str(cfg.get("loss_monitor_mode", "min"))

        # Immutable per-eval snapshots, independent of best/last (see
        # save_snapshot_every_evals in conf/finetune/base.yaml). 0 disables.
        self._snapshot_every_evals = int(cfg.get("save_snapshot_every_evals", 0))
        self._eval_calls = 0

        # State is registered for checkpointing before the optimizer build
        # so resume can read step/epoch and the loop can pick up correctly.
        self.state = TrainState.fresh(task.monitor_mode, loss_monitor_mode)
        self.accelerator.register_for_checkpointing(self.state)

        # Optimizer + scheduler over the task's trainable params (works for
        # any task because TrainingTask is an nn.Module and trainable_params
        # walks all children).
        named = list(named_trainable_params(task))
        if not named:
            raise RuntimeError(
                "Task has no trainable parameters — check adapter strategy."
            )
        self.optimizer = build_optimizer(named, cfg)
        # ``len(train_loader)`` is measured on the *unprepared* loader, which
        # counts global batches; ``prepare()`` shards batches across ranks
        # (BatchSamplerShard for map-style, IterableDatasetShard for iterable
        # streams), so each rank runs ~len/world optimizer steps per epoch.
        # Divide by world size so the scheduler horizon and evals_per_epoch
        # boundaries describe what a rank actually executes.
        steps_per_epoch = max(
            1,
            len(train_loader)
            // (
                self.accelerator.gradient_accumulation_steps
                * self.accelerator.num_processes
            ),
        )
        self._steps_per_epoch = steps_per_epoch
        # Intra-epoch validation cadence. Two mutually-exclusive knobs, both
        # 0/absent ⇒ disabled (validation runs only at epoch boundaries):
        #   * ``evals_per_epoch`` (N>0) — validate N times per epoch at evenly
        #     spaced optimizer steps. The Nth eval coincides with the epoch
        #     boundary and is served by the per-epoch path, so only the first
        #     N-1 fire strictly mid-epoch (no double-eval at the boundary).
        #     Takes precedence over ``eval_every_steps`` when set.
        #   * ``eval_every_steps`` (legacy) — fixed optimizer-step interval.
        evals_per_epoch = int(cfg.get("evals_per_epoch", 0))
        eval_every_steps = int(cfg.get("eval_every_steps", 0))
        if evals_per_epoch > 0:
            if eval_every_steps > 0 and self.accelerator.is_main_process:
                logger.warning(
                    "Both evals_per_epoch=%d and eval_every_steps=%d are set; "
                    "evals_per_epoch takes precedence and eval_every_steps is "
                    "ignored.", evals_per_epoch, eval_every_steps,
                )
            if evals_per_epoch > steps_per_epoch and self.accelerator.is_main_process:
                logger.warning(
                    "evals_per_epoch=%d exceeds steps_per_epoch=%d; capping at "
                    "one validation per optimizer step.",
                    evals_per_epoch, steps_per_epoch,
                )
        elif eval_every_steps > steps_per_epoch and self.accelerator.is_main_process:
            logger.warning(
                "eval_every_steps=%d exceeds steps_per_epoch=%d; step-based "
                "validation will never fire mid-epoch (only the per-epoch eval "
                "will run).",
                eval_every_steps, steps_per_epoch,
            )
        # Local (within-epoch) optimizer-step indices at which to run intra-epoch
        # validation when ``evals_per_epoch`` is active. Empty for the legacy
        # fixed-interval path (which uses a global-step modulo) or when disabled.
        self._intra_epoch_eval_steps = (
            self._evenly_spaced_eval_steps(evals_per_epoch, steps_per_epoch)
            if evals_per_epoch > 0
            else set()
        )
        # Cosine horizon defaults to epochs × steps_per_epoch. steps_per_epoch
        # is an *estimate* for IterableDataset streams (items/image varies per
        # sample), so an explicit, opt-in `scheduler.total_steps` can pin the
        # horizon to a known real step count (e.g. measured from a prior run).
        # 0/unset -> auto (unchanged behaviour for every existing config).
        sched_total = int((cfg.get("scheduler", {}) or {}).get("total_steps", 0) or 0)
        total_steps = sched_total if sched_total > 0 else int(cfg.epochs) * steps_per_epoch
        if self.accelerator.is_main_process:
            logger.info(
                "scheduler horizon: total_steps=%d (steps_per_epoch=%d × epochs=%d; override=%s)",
                total_steps, steps_per_epoch, int(cfg.epochs),
                sched_total if sched_total > 0 else "none",
            )
        self.scheduler = build_scheduler(self.optimizer, cfg, num_training_steps=total_steps)

        # Prepare for distributed / AMP. The task owns every trainable
        # submodule. Tasks that flag ``replicated_val_loader_under_ddp`` run
        # their multi-process validation collective-free on the FULL val set
        # per rank (crop/global retrieval gathers variable-shape feature
        # tensors and skips group-less batches per rank — both desync NCCL if
        # the loader were sharded), so under DDP their val loader is kept out
        # of prepare() and only wrapped for device placement.
        replicate_val = (
            self.accelerator.num_processes > 1
            and getattr(task, "replicated_val_loader_under_ddp", False)
        )
        if replicate_val:
            (
                self.task,
                self.optimizer,
                self.scheduler,
                self.train_loader,
            ) = self.accelerator.prepare(
                task, self.optimizer, self.scheduler, train_loader
            )
            self.val_loader = _ReplicatedLoader(val_loader, self.accelerator.device)
        else:
            (
                self.task,
                self.optimizer,
                self.scheduler,
                self.train_loader,
                self.val_loader,
            ) = self.accelerator.prepare(
                task, self.optimizer, self.scheduler, train_loader, val_loader
            )
        # Under DDP, ``self.task`` is a ``DistributedDataParallel`` wrapper
        # that proxies ``forward`` (via ``__call__``) but **not** arbitrary
        # methods or class attributes. We keep ``self.task`` as the DDP
        # entry for the training step (so gradient sync fires) and route
        # every method/attribute access — ``evaluate``, ``step_logs``,
        # ``monitor``, ``on_save`` — through the unwrapped reference. On
        # single-GPU this is a no-op (Accelerate skips DDP wrapping).
        self._task = self.accelerator.unwrap_model(self.task)

        # Trainable params are fixed after prepare() (LoRA/freeze choices don't
        # change mid-run), so snapshot the grad-clip list once instead of
        # rebuilding it on every optimizer step.
        self._clip_params = list(trainable_params(self.task))

        # Checkpoint format of the intermediate last/ saves (see
        # last_checkpoint_format in conf/finetune/base.yaml). Required key.
        if "last_checkpoint_format" not in cfg:
            raise KeyError(
                "cfg.last_checkpoint_format is required (one of "
                f"{LAST_CHECKPOINT_FORMATS}); see conf/finetune/base.yaml."
            )
        self._last_format = str(cfg.last_checkpoint_format)
        if self._last_format not in LAST_CHECKPOINT_FORMATS:
            raise ValueError(
                f"last_checkpoint_format={self._last_format!r}; choose one of "
                f"{LAST_CHECKPOINT_FORMATS}."
            )
        # Split the task state dict into what a lean checkpoint keeps and the
        # parameters frozen for the whole run. Trainable params are fixed after
        # prepare(), so this is computed once.
        self._lean_keys, self._frozen_keys, self._lean_disabled_reason = (
            self._partition_state_keys()
        )
        # Fingerprint of the frozen tensors as freshly built, BEFORE any resume
        # loads into them: exactly what a later lean resume will rebuild. Every
        # lean save re-checks the live tensors against it, so a run whose frozen
        # tensors no longer equal the fresh build (in-place drift, or a
        # warm-start that loaded different frozen weights) falls back to full.
        self._frozen_ref = (
            self._frozen_fingerprints() if self._last_format == "lean" else None
        )
        self._lean_fallback_warned = False

        # Resume if requested. Must run after prepare() so model/optimizer
        # shapes are already DDP-wrapped and known.
        resume_from = cfg.get("resume_from", None)
        resume_mode = str(cfg.get("resume_mode", "full"))
        # Fail-fast: a weights/partial/extend resume has no meaning without a
        # source checkpoint. ``full`` + null resume_from is the legitimate
        # fresh-run default (must stay allowed). This guards the silent-skip
        # trap where a stage-2 warm-start config (resume_mode=weights) resolves
        # resume_from to null — because OmegaConf merge cannot let a ``???``
        # overwrite base.yaml's concrete ``resume_from: null`` — and would then
        # train a fresh head from the base backbone instead of the stage-1 best.
        if resume_mode in ("weights", "weights_partial", "extend") and not resume_from:
            raise ValueError(
                f"resume_mode={resume_mode!r} requires a non-null resume_from "
                f"(a checkpoint to load from); got resume_from={resume_from!r}. "
                "A weights/partial/extend resume has no source otherwise."
            )
        if resume_from:
            resume_path = Path(resume_from)
            if not resume_path.is_dir():
                raise FileNotFoundError(
                    f"resume_from points at non-existent dir: {resume_path}"
                )
            self._resume(resume_path, resume_mode, total_steps)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self) -> TrainState:
        self._log_model_summary()
        save_last = bool(self.cfg.get("save_last", True))
        # Baseline validation before any training, so the logged curves start
        # from the pre-finetune model and "did it improve?" is directly
        # answerable. Only on a fresh run (step 0), never on a resume. Opt-in via
        # cfg.eval_at_start. The baseline also seeds best_metric, so a run that
        # never beats it keeps the pre-finetune checkpoint as "best".
        if self.state.step == 0 and bool(self.cfg.get("eval_at_start", False)):
            self._evaluate_and_log()
        for epoch in range(self.state.epoch, int(self.cfg.epochs)):
            self.state.epoch = epoch
            self._set_loader_epoch(epoch)
            self._train_one_epoch()

            if self._should_eval(epoch):
                self._evaluate_and_log()

            if save_last:
                # Overwrite a single "last" directory at every epoch end so a
                # mid-run crash leaves at least one resumable checkpoint, even
                # if the monitored metric never improved on the very first epoch.
                # The final epoch's save is always full, so a finished run's
                # last/ stays loadable by evaluation.
                self._save_last(final=epoch == int(self.cfg.epochs) - 1)

        self.accelerator.wait_for_everyone()
        # ``accelerator.end_training()`` is intentionally NOT called here:
        # in current Accelerate it tears down the distributed process group
        # in addition to finalising trackers, so any post-``fit()`` collective
        # the caller issues would fail. The Hydra entrypoint exits right after
        # ``fit()`` returns and Python's atexit handlers clean up; callers
        # that want explicit tracker finalisation must call
        # ``accelerator.end_training()`` themselves once they are done with
        # the process group.
        return self.state

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _resume(self, resume_path: Path, mode: str, total_steps: int) -> None:
        """Resume from a checkpoint dir under one of three modes.

        - ``full``    — Accelerate ``load_state``: model + optimizer + scheduler
          + RNG + step/epoch counters. Straight continuation of an interrupted
          run (the loop picks up at the saved epoch).
        - ``extend``  — like ``full``, but re-stretch the (already-decayed)
          cosine to the new ``total_steps`` so the LR keeps decaying smoothly
          across the *added* epochs instead of sitting at ~0 the whole time.
        - ``weights`` — warm-start: load ONLY the model weights from
          ``model.safetensors`` and leave the freshly-built optimizer, a fresh
          schedule, and a zeroed ``TrainState`` in place (a new training phase
          from the learned weights).
        - ``weights_partial`` — like ``weights`` but a *shape-tolerant* load:
          every name/shape-compatible tensor is loaded and the rest is left at
          init. Use this to warm-start across a backbone change that alters some
          tensor shapes — e.g. a 384 → 512 resolution bump, where the learned
          position-embedding table differs in length and is kept native to the
          higher-res checkpoint while heads/LoRA/scaler/pool-head transfer.

        The checkpoint format (full Accelerate state vs lean resume-only state,
        see :func:`checkpoint_format`) is read from the directory itself. A lean
        directory is accepted only by ``full``/``extend``; it has no
        ``model.safetensors`` to warm-start from.
        """
        fmt = checkpoint_format(resume_path)
        if mode in ("weights", "weights_partial") and fmt == "lean":
            raise ValueError(
                f"resume_mode={mode} needs a full checkpoint with {FULL_WEIGHTS_FILE}, "
                f"but {resume_path} is a lean resume-only checkpoint (frozen weights "
                "omitted). Warm-start from best/ or a finished run's last/, or "
                "resume this run with resume_mode=full/extend."
            )
        if mode in ("weights", "weights_partial"):
            model_file = resume_path / "model.safetensors"
            if not model_file.is_file():
                raise FileNotFoundError(
                    f"resume_mode={mode} needs {model_file}, which is missing"
                )
            from safetensors.torch import load_file

            target = self.accelerator.unwrap_model(self.task)
            ckpt_state = load_file(str(model_file))
            if mode == "weights":
                target.load_state_dict(ckpt_state)
                if self.accelerator.is_main_process:
                    logger.info(
                        "Warm-started weights from %s (fresh optimizer/schedule/state)",
                        model_file,
                    )
                return
            # weights_partial. ``resume_skip_keys`` (config) names substrings of
            # tensors to keep native even when they would load — e.g. the SigLIP
            # pool head for a per_token (frozen-pool) cross-resolution warm-start.
            skip_keys = list(self.cfg.get("resume_skip_keys") or [])
            loadable, skipped, missing, unexpected, skipped_explicit = compatible_state_subset(
                ckpt_state, target.state_dict(), skip_keys
            )
            target.load_state_dict(loadable, strict=False)
            if self.accelerator.is_main_process:
                logger.info(
                    "Partial warm-start from %s: loaded %d/%d tensors "
                    "(fresh optimizer/schedule/state).",
                    model_file, len(loadable), len(target.state_dict()),
                )
                if skipped:
                    logger.info(
                        "  kept %d native (shape mismatch, e.g. resolution-dependent "
                        "pos-embeds): %s", len(skipped), skipped,
                    )
                if skipped_explicit:
                    logger.info(
                        "  kept %d native (resume_skip_keys=%s): %s",
                        len(skipped_explicit), skip_keys, skipped_explicit,
                    )
                if missing:
                    logger.info("  %d tensor(s) absent from ckpt, kept at init.", len(missing))
                if unexpected:
                    logger.info("  %d tensor(s) in ckpt with no target, ignored.", len(unexpected))
            return

        if mode not in ("full", "extend"):
            raise ValueError(
                f"Unknown resume_mode '{mode}'. Choose: full, extend, weights, weights_partial."
            )
        logger.info("Resuming run from %s (mode=%s, format=%s)", resume_path, mode, fmt)
        if fmt == "lean":
            self._load_lean_checkpoint(resume_path)
        else:
            self.accelerator.load_state(str(resume_path))
        if mode == "extend":
            self._rescale_schedule(total_steps)

    def _rescale_schedule(self, total_steps: int) -> None:
        """Re-point the cosine schedule's horizon at ``total_steps``.

        ``load_state`` restored the schedule's *old* (shorter) ``total_steps``
        and a ``last_epoch`` near that old end, so the cosine sits at ~0. Setting
        ``total_steps`` to the new (longer) horizon — while keeping the restored
        ``last_epoch`` — makes ``get_lr`` resume the cosine partway down its curve
        rather than at the floor.
        """
        sched = getattr(self.scheduler, "scheduler", self.scheduler)
        if not hasattr(sched, "total_steps"):
            raise RuntimeError(
                "resume_mode=extend needs a schedule with a 'total_steps' horizon "
                f"(e.g. cosine); got {type(sched).__name__}."
            )
        warmup = getattr(sched, "warmup_steps", 0)
        sched.total_steps = max(warmup + 1, total_steps)
        if self.accelerator.is_main_process:
            logger.info(
                "Re-stretched schedule horizon to %d steps (last_epoch=%d).",
                sched.total_steps, sched.last_epoch,
            )

    def _log_model_summary(self) -> None:
        """One-time trainable-vs-total parameter summary (rank 0 + tracker)."""
        trainable, total = count_parameters(self._task)
        pct = 100.0 * trainable / max(1, total)
        if self.accelerator.is_main_process:
            logger.info(
                "Trainable params: %d / %d (%.3f%%)", trainable, total, pct
            )
        self.accelerator.log(
            {
                "model/trainable_params": float(trainable),
                "model/total_params": float(total),
                "model/trainable_pct": pct,
            },
            step=0,
        )

    def _init_trackers(self) -> None:
        cfg = self.cfg
        init_kwargs: dict[str, dict] = {}
        if cfg.logging.get("tracker") == "wandb":
            # "project" is passed via project_name below; don't duplicate it in
            # init_kwargs or wandb.init() raises.
            init_kwargs["wandb"] = {
                k: v for k, v in {
                    "entity": cfg.logging.get("entity"),
                    "name": build_run_name(cfg),
                    "tags": build_tags(cfg),
                    "mode": cfg.logging.get("mode", "online"),
                }.items() if v is not None
            }
        config = OmegaConf.to_container(cfg, resolve=True)
        # Derived, dashboard-friendly columns (label_level_mode, label_type,
        # task_mode, etc.) so runs sort/group without parsing the run name.
        config.update(run_config_columns(cfg))
        self.accelerator.init_trackers(
            project_name=cfg.logging.get("project_name", "sear-vlm"),
            config=config,
            init_kwargs=init_kwargs,
        )

    @staticmethod
    def _evenly_spaced_eval_steps(
        evals_per_epoch: int, steps_per_epoch: int
    ) -> set[int]:
        """Local (within-epoch) optimizer-step indices for intra-epoch eval.

        Returns the first ``evals_per_epoch - 1`` evenly spaced boundaries that
        fall strictly inside the epoch. The Nth (final) eval lands on the epoch
        boundary and is handled by the per-epoch path, so it is counted once and
        omitted here. Returns an empty set when ``evals_per_epoch <= 1`` (only the
        per-epoch eval runs). ``evals_per_epoch`` is capped at ``steps_per_epoch``
        (at most one eval per optimizer step).
        """
        n = min(evals_per_epoch, steps_per_epoch)
        if n <= 1:
            return set()
        return {round(i * steps_per_epoch / n) for i in range(1, n)} - {
            0, steps_per_epoch,
        }

    def _train_one_epoch(self) -> None:
        self.task.train()
        log_every = int(self.cfg.get("log_every", 50))
        evals_per_epoch = int(self.cfg.get("evals_per_epoch", 0))
        eval_every_steps = int(self.cfg.get("eval_every_steps", 0))
        # Per-epoch optimizer-step counter. Restored (not zeroed) on a mid-epoch
        # resume so the evenly spaced `evals_per_epoch` boundaries — and the
        # actual data position — pick up where the interrupted run left off,
        # instead of silently replaying the epoch's start (see TrainState's
        # local_step_in_epoch docstring).
        local_step = self.state.local_step_in_epoch
        grad_accum = int(self.cfg.get("grad_accum_steps", 1))
        loader = self.train_loader
        skip_batches = local_step * grad_accum
        if skip_batches > 0:
            loader = skip_first_batches(loader, skip_batches)
            if self.accelerator.is_main_process:
                logger.info(
                    "Resuming mid-epoch: skipping %d already-consumed batch(es) "
                    "(local_step=%d, grad_accum_steps=%d).",
                    skip_batches, local_step, grad_accum,
                )

        for batch in loader:
            with self.accelerator.accumulate(self.task):
                # task.forward(batch) is the whole training step; calling it
                # via self.task (the DDP-prepared wrapper) goes through DDP's
                # forward hook, so gradient sync fires for every paradigm —
                # including the region path.
                loss = self.task(batch)
                self.accelerator.backward(loss)
                if self.accelerator.sync_gradients:
                    if (gc := self.cfg.get("grad_clip")) is not None:
                        self.accelerator.clip_grad_norm_(self._clip_params, float(gc))
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)

            if self.accelerator.sync_gradients:
                self.state.step += 1
                local_step += 1
                self.state.local_step_in_epoch = local_step
                if self.state.step % log_every == 0:
                    logs = {
                        "train/loss": loss.detach().float().item(),
                        "train/lr": self.scheduler.get_last_lr()[0],
                        "train/epoch": self.state.epoch,
                    }
                    # Task-specific diagnostics (regions_per_batch, etc.).
                    # ``step_logs`` is not proxied by DDP — go through the
                    # unwrapped task reference (single-GPU: same object).
                    logs.update(self._task.step_logs())
                    self.accelerator.log(logs, step=self.state.step)

                # Intra-epoch validation: run the full eval/best-ckpt path, then
                # restore train mode for the rest of the epoch (evaluate runs
                # under no_grad/autocast but leaves the module in whatever mode it
                # found; the per-epoch path relies on train() set above).
                # ``evals_per_epoch`` (evenly spaced, N times/epoch) takes
                # precedence over the legacy ``eval_every_steps`` fixed interval.
                if evals_per_epoch > 0:
                    fire = local_step in self._intra_epoch_eval_steps
                else:
                    fire = (
                        eval_every_steps > 0
                        and self.state.step % eval_every_steps == 0
                    )
                if fire:
                    self._evaluate_and_log()
                    if bool(self.cfg.get("save_last", True)):
                        # Keep last/ fresh at every eval so a resumed run
                        # continues from the newest state (epoch-end-only saves
                        # would lose up to a full epoch).
                        self._save_last(final=False)
                    self.task.train()

        # The loader ran out on its own (epoch genuinely finished, not cut off
        # by a resume) — clear the mid-epoch marker so the next epoch starts
        # skipping nothing.
        self.state.local_step_in_epoch = 0

    def _set_loader_epoch(self, epoch: int) -> None:
        """Tell the train loader / dataset which epoch is starting.

        Map-style loaders reshuffle for free (the sampler draws fresh on every
        ``__iter__``), but a custom ``IterableDataset`` like
        :class:`~datasets.hierarchy_crops.shuffle_stream.ShuffledCropStream`
        seeds its per-worker shuffle buffer by ``seed + epoch`` and only
        re-randomizes when its epoch advances. Accelerate auto-calls
        ``set_epoch`` for ``DistributedSampler``-backed loaders, not for a custom
        IterableDataset, so without this every epoch would replay the epoch-0
        order. Both calls are no-ops when the hook is absent.
        """
        loader_set_epoch = getattr(self.train_loader, "set_epoch", None)
        if callable(loader_set_epoch):
            loader_set_epoch(epoch)
        ds = getattr(self.train_loader, "dataset", None)
        if hasattr(ds, "set_epoch"):
            ds.set_epoch(epoch)

    def _should_eval(self, epoch: int) -> bool:
        every = int(self.cfg.get("eval_every", 1))
        return ((epoch + 1) % every) == 0

    def _evaluate_and_log(self) -> None:
        # Switch to eval mode so dropout (incl. LoRA dropout) and any other
        # train-only behaviour are OFF during validation — ``@torch.no_grad``
        # alone does not disable dropout. Without this, retrieval metrics are
        # computed with dropout active (noisy, biased low, non-deterministic).
        # Train mode is restored by ``_train_one_epoch`` (per-epoch and the
        # mid-epoch eval path both call ``self.task.train()`` afterwards).
        self._task.eval()
        # ``evaluate`` is not proxied by DDP — call it on the unwrapped task.
        # Submodules (``self.adapter``, ``self.scaler``) reached from inside
        # ``evaluate`` are still the same Python objects whose parameters DDP
        # is tracking; ``@torch.no_grad`` skips the gradient path entirely
        # and ``accelerator.gather`` in the helpers handles cross-rank
        # aggregation explicitly.
        metrics = self._task.evaluate(self.val_loader, self.accelerator)
        self.accelerator.log(metrics, step=self.state.step)
        if self.accelerator.is_main_process:
            summary = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            logger.info(
                "epoch %d step %d  %s", self.state.epoch, self.state.step, summary,
            )

        # Primary monitor -> best/ (e.g. val/in1k_top1, max).
        self._maybe_save_best(
            metrics, self._task.monitor, self.state.monitor_mode,
            "best_metric", "best",
        )
        # Optional secondary monitor -> best_loss/ (e.g. val/global_loss, min);
        # skipped entirely when cfg.loss_monitor is null.
        if self._loss_monitor is not None:
            self._maybe_save_best(
                metrics, self._loss_monitor, self.state.loss_monitor_mode,
                "best_loss", "best_loss", required=False,
            )

        # Immutable snapshot every Kth eval, regardless of best/last — the
        # escape hatch when the dev metric peaks then decays (see
        # save_snapshot_every_evals doc in conf/finetune/base.yaml): best/ only
        # tracks the single running max and last/ is overwritten every eval, so
        # an intermediate peak that never beats best/ is otherwise unrecoverable
        # once a later eval overwrites last/.
        self._eval_calls += 1
        if (
            self._snapshot_every_evals > 0
            and self._eval_calls % self._snapshot_every_evals == 0
        ):
            self._save_checkpoint(f"snapshot_step_{self.state.step}")

    def _maybe_save_best(
        self, metrics: dict, monitor: str, mode: str,
        state_attr: str, subdir: str, *, required: bool = True,
    ) -> None:
        """Save ``subdir/`` when ``metrics[monitor]`` beats the stored best.

        The primary monitor is ``required`` (a missing key raises, no silent
        skip). A best-effort secondary monitor (``required=False``) that the
        task doesn't emit is warned about once and skipped for the rest of the
        run, so a shared default key stays safe for tasks that don't produce it.

        The monitor is resolved via :meth:`_resolve_monitor_key` first, so a
        flat name (``val/global_loss``) still matches after the task namespaces
        its val metrics per dataset (``val/vg_100k_2/global_loss``).
        """
        resolved = self._resolve_monitor_key(monitor, metrics)
        if resolved is None:
            if required:
                raise KeyError(
                    f"monitor={monitor!r} (for {subdir}/) not returned by evaluate() "
                    f"(no unique leaf match either); got keys: {sorted(metrics)}."
                )
            if not self._loss_monitor_warned and self.accelerator.is_main_process:
                logger.warning(
                    "loss_monitor=%r not in evaluate() output %s; skipping the "
                    "best_loss/ checkpoint for this run.", monitor, sorted(metrics),
                )
            self._loss_monitor_warned = True
            return
        current = float(metrics[resolved])
        best = getattr(self.state, state_attr)
        if self._is_better(current, best, mode):
            setattr(self.state, state_attr, current)
            self._save_checkpoint(subdir)

    @staticmethod
    def _is_better(current: float, best: float, mode: str) -> bool:
        return current > best if mode == "max" else current < best

    @staticmethod
    def _resolve_monitor_key(monitor: str, metrics: dict) -> str | None:
        """Resolve a monitor name against the metrics dict.

        Exact match wins. Otherwise fall back to a *unique* key whose final
        path segment matches the monitor's final segment — so a monitor written
        flat (``val/global_loss``) still resolves after the producing task
        namespaces its val metrics under the dataset name
        (``val/vg_100k_2/global_loss``). An ambiguous (>1) or absent leaf returns
        ``None`` and the caller handles it as a missing monitor.
        """
        if monitor in metrics:
            return monitor
        leaf = monitor.rsplit("/", 1)[-1]
        matches = [k for k in metrics if k.rsplit("/", 1)[-1] == leaf]
        return matches[0] if len(matches) == 1 else None

    def _save_last(self, *, final: bool) -> None:
        """Refresh ``last/``: lean unless this is the run's final save or the
        config asks for ``last_checkpoint_format: full``."""
        self._save_checkpoint("last", lean=self._last_format == "lean" and not final)

    def _save_checkpoint(self, subdir_name: str, *, lean: bool = False) -> None:
        """Write a checkpoint directory and the task's optional sidecar.

        ``lean=False`` (best/, best_loss/, snapshots, the final last/): a full
        ``accelerator.save_state``. ``lean=True`` (intermediate last/): the same
        save minus ``model.safetensors``, plus ``trainable_state.safetensors``
        and the ``lean_checkpoint.json`` marker (see the format notes at the top
        of this module). A lean request falls back to full when the frozen
        tensors no longer match the fresh build (:meth:`_lean_save_allowed`).
        Files of the other format left by an earlier save into the same
        directory are removed first, so the directory is never ambiguous.

        Rank coordination: ``save_state`` is itself a collective and only
        writes on the main process; the lean files and ``task.on_save`` are
        rank-0-only.
        """
        self.accelerator.wait_for_everyone()
        target = self.ckpt_dir / subdir_name
        lean = lean and self._lean_save_allowed()
        if self.accelerator.is_main_process:
            target.mkdir(parents=True, exist_ok=True)
            stale = (FULL_WEIGHTS_FILE,) if lean else (LEAN_MARKER_FILE, LEAN_WEIGHTS_FILE)
            for name in stale:
                (target / name).unlink(missing_ok=True)
        if lean:
            handle = self.accelerator.register_save_state_pre_hook(_drop_model_weights)
            try:
                self.accelerator.save_state(str(target))
            finally:
                handle.remove()
            if self.accelerator.is_main_process:
                self._write_lean_files(target)
        else:
            self.accelerator.save_state(str(target))
        if self.accelerator.is_main_process:
            # ``on_save`` is not proxied by DDP — go through the unwrapped task.
            self._task.on_save(target, self.accelerator)

    # ------------------------------------------------------------------
    # Lean (resume-only) checkpoints
    # ------------------------------------------------------------------

    def _partition_state_keys(self) -> tuple[list[str], list[str], str | None]:
        """Split the task state dict into ``(lean_keys, frozen_keys, unsupported)``.

        ``lean_keys`` — every entry a resume cannot rebuild from the recipe: the
        trainable parameters (``requires_grad`` or held by the optimizer — LoRA
        deltas, heads, the logit scale/bias scaler) and ALL buffers. Buffers are
        kept unconditionally because they can change without ``requires_grad``
        (e.g. BatchNorm running statistics update in train mode even inside a
        frozen module) and are small in every supported backbone.
        ``frozen_keys`` — the remaining parameters, frozen for the whole run
        (the pretrained trunk); a lean checkpoint omits them.
        ``unsupported`` — a reason lean saving cannot be used (a non-tensor
        state-dict entry), else ``None``. Matching is by tensor identity, so a
        tied parameter is kept under every name it appears as.
        """
        return partition_state_keys(
            self._task,
            extra_keep=(p for group in self.optimizer.param_groups for p in group["params"]),
        )

    def _frozen_fingerprints(self) -> dict[str, dict[str, Any]]:
        """Fingerprints of the live frozen tensors (see :func:`tensor_fingerprints`)."""
        state = self._task.state_dict()
        return tensor_fingerprints({k: state[k] for k in self._frozen_keys})

    def _lean_save_allowed(self) -> bool:
        """True when a lean save would resume to the same state as a full one.

        That holds only if every omitted (frozen) tensor still equals what the
        recipe rebuilds — the fingerprint taken at construction. On a mismatch
        (or a non-tensor state entry) lean saving is disabled for the rest of
        the run and every later last/ is written full.
        """
        if self._lean_disabled_reason is None:
            bad = fingerprint_mismatches(self._frozen_ref, self._frozen_fingerprints())
            if bad:
                self._lean_disabled_reason = (
                    f"{len(bad)} frozen tensor(s) differ from the freshly built model "
                    f"(e.g. {bad[:3]}); a lean resume could not reproduce them"
                )
        if self._lean_disabled_reason is None:
            return True
        if not self._lean_fallback_warned and self.accelerator.is_main_process:
            logger.warning(
                "Writing full last/ checkpoints instead of lean ones: %s.",
                self._lean_disabled_reason,
            )
        self._lean_fallback_warned = True
        return False

    def _write_lean_files(self, target: Path) -> None:
        """Write ``trainable_state.safetensors``, then the marker (rank 0)."""
        from accelerate.utils import save as accelerate_save

        state = self._task.state_dict()
        accelerate_save(
            OrderedDict((k, state[k]) for k in self._lean_keys),
            str(target / LEAN_WEIGHTS_FILE),
            safe_serialization=True,
        )
        meta = {
            "format": "lean",
            "format_version": LEAN_FORMAT_VERSION,
            "weights_file": LEAN_WEIGHTS_FILE,
            "keys": self._lean_keys,
            "frozen": self._frozen_ref,
        }
        tmp = target / f"{LEAN_MARKER_FILE}.tmp"
        tmp.write_text(json.dumps(meta))
        tmp.replace(target / LEAN_MARKER_FILE)

    def _load_lean_checkpoint(self, ckpt_dir: Path) -> None:
        """Resume from a lean checkpoint, refusing anything it cannot restore exactly.

        Fails loudly when the checkpoint
        - has a key the model does not have, or a shape that differs;
        - lacks a parameter that is trainable in THIS run, or a buffer (e.g. the
          recipe changed between runs) — it would otherwise stay at its
          pretrained/initial value;
        - would leave a model tensor to the fresh build that the saving run
          did not record as frozen, or whose fresh value differs from the saving
          run's (other pretrained weights, preload dtype, or init).
        Then loads the stored tensors and the optimizer / scheduler / RNG /
        TrainState through ``accelerator.load_state`` with model loading skipped.
        """
        from safetensors.torch import load_file

        meta = json.loads((ckpt_dir / LEAN_MARKER_FILE).read_text())
        if meta.get("format") != "lean" or meta.get("format_version") != LEAN_FORMAT_VERSION:
            raise RuntimeError(
                f"{ckpt_dir / LEAN_MARKER_FILE}: unsupported lean checkpoint "
                f"(format={meta.get('format')!r}, version={meta.get('format_version')!r}; "
                f"this code reads version {LEAN_FORMAT_VERSION})."
            )
        ckpt = load_file(str(ckpt_dir / meta["weights_file"]))
        model = self._task
        own = model.state_dict(keep_vars=True)

        unexpected = sorted(k for k in ckpt if k not in own)
        if unexpected:
            raise RuntimeError(
                f"Lean checkpoint {ckpt_dir} has {len(unexpected)} tensor(s) this model "
                f"does not have: {unexpected[:10]}. The recipe changed between runs."
            )
        shape_bad = sorted(k for k, v in ckpt.items() if tuple(v.shape) != tuple(own[k].shape))
        if shape_bad:
            raise RuntimeError(
                f"Lean checkpoint {ckpt_dir}: shape mismatch for {shape_bad[:10]}."
            )
        covered = {id(own[k]) for k in ckpt}
        missing = [k for k in self._lean_keys if id(own[k]) not in covered]
        if missing:
            raise RuntimeError(
                f"Lean checkpoint {ckpt_dir} lacks {len(missing)} tensor(s) that are "
                f"trainable parameters or buffers in this run: {missing[:10]}. They "
                "would stay at their pretrained/initial values. The recipe's trainable "
                "set changed between runs; resume from a full checkpoint instead."
            )
        from_fresh = [k for k in own if id(own[k]) not in covered]
        saved_frozen = meta["frozen"]
        unrecorded = [k for k in from_fresh if k not in saved_frozen]
        if unrecorded:
            raise RuntimeError(
                f"Lean checkpoint {ckpt_dir} neither stores nor records as frozen "
                f"{len(unrecorded)} tensor(s) of this model: {unrecorded[:10]}."
            )
        current = (
            self._frozen_ref if self._frozen_ref is not None else self._frozen_fingerprints()
        )
        bad = fingerprint_mismatches({k: saved_frozen[k] for k in from_fresh}, current)
        if bad:
            raise RuntimeError(
                f"Lean checkpoint {ckpt_dir}: {len(bad)} frozen tensor(s) rebuilt from "
                f"the recipe differ from the ones the saving run had (e.g. {bad[:5]}). "
                "Different pretrained weights, preload dtype (mixed_precision / GPU "
                "vs CPU) or initialisation; resume under the same setup or from a "
                "full checkpoint."
            )

        model.load_state_dict(ckpt, strict=False)
        handle = self.accelerator.register_load_state_pre_hook(_skip_model_load)
        try:
            self.accelerator.load_state(str(ckpt_dir))
        finally:
            handle.remove()
        if self.accelerator.is_main_process:
            logger.info(
                "Lean resume: loaded %d stored tensor(s); %d frozen tensor(s) "
                "verified against the fresh build.", len(ckpt), len(from_fresh),
            )
