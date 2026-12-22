"""Unit tests for the task-pluggable Trainer scaffolding.

CPU-only tests covering:
- TrainState round-trip via state_dict / load_state_dict
- Version-mismatch refuse on load (checkpoints written with an older
  TrainState version must not load silently)
- TrainState.fresh sentinel values for max / min modes
- build_task factory dispatch (incl. unknown-name fail-fast)
- Trainer.fit() end-to-end with a stub task + stub dataloaders on CPU
- Resume across an interrupted run (step / epoch / best_metric carry over)
- best_loss/ checkpoint via a configurable secondary (min-mode) loss monitor

These tests verify the wiring without needing CUDA (no real SigLIP2,
bf16 or autocast).
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# compatible_state_subset (weights_partial warm-start filter)
# ---------------------------------------------------------------------------

class TestCompatibleStateSubset:
    def _fn(self):
        from finetune.trainer import compatible_state_subset
        return compatible_state_subset

    def test_loads_matching_skips_shape_mismatch(self):
        """The motivating case: a resolution bump leaves heads/LoRA loadable but
        the longer position-embedding table is shape-incompatible and kept native."""
        fn = self._fn()
        ckpt = {
            "head.box.weight": torch.zeros(4, 8),       # matches → load
            "pos_embed.weight": torch.zeros(576, 16),   # 384-grid → mismatch
            "scaler.logit_scale": torch.ones(()),       # matches → load
            "stale.buffer": torch.zeros(3),             # not in model → ignore
        }
        own = {
            "head.box.weight": torch.ones(4, 8),
            "pos_embed.weight": torch.ones(1024, 16),   # 512-grid native
            "scaler.logit_scale": torch.zeros(()),
            "fresh.head.weight": torch.ones(2, 2),      # absent from ckpt → keep init
        }
        loadable, skipped, missing, unexpected, skipped_explicit = fn(ckpt, own)

        assert set(loadable) == {"head.box.weight", "scaler.logit_scale"}
        assert skipped == ["pos_embed.weight"]
        assert missing == ["fresh.head.weight"]
        assert unexpected == ["stale.buffer"]
        assert skipped_explicit == []

    def test_loadable_subset_round_trips_through_load_state_dict(self):
        fn = self._fn()
        model = nn.Linear(8, 4)
        ckpt = {"weight": torch.randn(4, 8), "bias": torch.randn(4),
                "extra": torch.randn(9)}        # shape-incompatible w/ nothing in model
        loadable, skipped, missing, unexpected, skipped_explicit = fn(ckpt, model.state_dict())
        res = model.load_state_dict(loadable, strict=False)
        assert not res.unexpected_keys                 # only compatible keys passed
        assert torch.equal(model.weight.detach(), ckpt["weight"])
        assert unexpected == ["extra"]

    def test_skip_keys_keeps_matching_tensors_native(self):
        """A key matching a skip substring is left native even when compatible —
        e.g. keeping the 512 tower's own SigLIP pool head in a per_token graft."""
        fn = self._fn()
        ckpt = {
            "vision_model.base_model.model.head.probe": torch.zeros(1, 4),
            "head.box.weight": torch.zeros(4, 8),      # detection head: must load
            "scaler.logit_scale": torch.ones(()),
        }
        own = {
            "vision_model.base_model.model.head.probe": torch.ones(1, 4),
            "head.box.weight": torch.ones(4, 8),
            "scaler.logit_scale": torch.zeros(()),
        }
        loadable, skipped, missing, unexpected, skipped_explicit = fn(
            ckpt, own, ["vision_model.base_model.model.head."]
        )
        assert "vision_model.base_model.model.head.probe" not in loadable   # kept native
        assert set(loadable) == {"head.box.weight", "scaler.logit_scale"}    # detection head loads
        assert skipped_explicit == ["vision_model.base_model.model.head.probe"]


# ---------------------------------------------------------------------------
# TrainState
# ---------------------------------------------------------------------------

class TestTrainState:
    def _import(self):
        from finetune.trainer import TRAIN_STATE_VERSION, TrainState
        return TrainState, TRAIN_STATE_VERSION

    def test_fresh_max_sentinel(self):
        TrainState, _ = self._import()
        s = TrainState.fresh("max")
        assert s.best_metric == float("-inf")
        assert s.monitor_mode == "max"
        assert s.step == 0
        assert s.epoch == 0

    def test_fresh_min_sentinel(self):
        TrainState, _ = self._import()
        s = TrainState.fresh("min")
        assert s.best_metric == float("inf")
        assert s.monitor_mode == "min"

    def test_round_trip_state_dict(self):
        TrainState, _ = self._import()
        a = TrainState.fresh("max")
        a.step = 17
        a.epoch = 3
        a.local_step_in_epoch = 5
        a.best_metric = 0.83
        b = TrainState.fresh("max")
        b.load_state_dict(a.state_dict())
        assert b.step == 17
        assert b.epoch == 3
        assert b.local_step_in_epoch == 5
        assert b.best_metric == 0.83
        assert b.monitor_mode == "max"

    def test_fresh_local_step_in_epoch_is_zero(self):
        TrainState, _ = self._import()
        assert TrainState.fresh("max").local_step_in_epoch == 0

    def test_load_state_dict_with_wrong_version_raises(self):
        TrainState, version = self._import()
        s = TrainState.fresh("max")
        bad = s.state_dict()
        bad["version"] = version + 99
        with pytest.raises(RuntimeError, match="version mismatch"):
            TrainState.fresh("max").load_state_dict(bad)

    def test_load_state_dict_with_missing_version_raises(self):
        TrainState, _ = self._import()
        bad = {"step": 1, "epoch": 0, "best_metric": 0.0, "monitor_mode": "max"}
        # missing 'version' → version is None → mismatch fires
        with pytest.raises(RuntimeError, match="version mismatch"):
            TrainState.fresh("max").load_state_dict(bad)

    def test_state_dict_has_version(self):
        TrainState, version = self._import()
        d = TrainState.fresh("max").state_dict()
        assert d["version"] == version

    def test_version_bumped_to_three(self):
        _, version = self._import()
        assert version == 3

    def test_fresh_seeds_best_loss_min(self):
        TrainState, _ = self._import()
        s = TrainState.fresh("max", "min")
        assert s.best_loss == float("inf")
        assert s.loss_monitor_mode == "min"

    def test_fresh_seeds_best_loss_max(self):
        TrainState, _ = self._import()
        s = TrainState.fresh("max", "max")
        assert s.best_loss == float("-inf")
        assert s.loss_monitor_mode == "max"

    def test_fresh_best_loss_defaults_to_min(self):
        TrainState, _ = self._import()
        s = TrainState.fresh("max")
        assert s.best_loss == float("inf")
        assert s.loss_monitor_mode == "min"

    def test_round_trip_includes_best_loss(self):
        TrainState, _ = self._import()
        a = TrainState.fresh("max", "min")
        a.best_loss = 0.013
        b = TrainState.fresh("max", "min")
        b.load_state_dict(a.state_dict())
        assert b.best_loss == 0.013
        assert b.loss_monitor_mode == "min"


# ---------------------------------------------------------------------------
# build_task factory
# ---------------------------------------------------------------------------

class TestBuildTaskFactory:
    def test_unknown_task_name_raises(self):
        from finetune.tasks import build_task
        cfg = OmegaConf.create({"task": {"name": "not_a_real_task"}})
        with pytest.raises(ValueError, match="Unknown task"):
            build_task(cfg, adapter=None)

    def test_known_task_names_dispatch(self):
        """The three known names import the right concrete class.

        We patch each task's ``from_config`` so we don't actually need an
        adapter — the test only verifies the dispatch mapping.
        """
        from finetune.tasks import build_task
        from finetune.tasks.base import TrainingTask

        class _Marker(TrainingTask):
            monitor = "test"
            monitor_mode = "max"
            @classmethod
            def from_config(cls, cfg, adapter):
                return cls()
            def forward(self, batch):
                return torch.zeros(())
            def evaluate(self, loader, accelerator):
                return {"test": 0.0}

        import finetune.tasks.classification as classification_mod
        import finetune.tasks.inbatch_contrastive as inbatch_mod
        import finetune.tasks.region_contrastive as region_mod

        for name, mod in (
            ("classification", classification_mod),
            ("in_batch_contrastive", inbatch_mod),
            ("region_contrastive", region_mod),
        ):
            cfg = OmegaConf.create({"task": {"name": name}})
            from_config = mod.ClassificationTask.from_config if name == "classification" else (
                mod.InBatchContrastiveTask.from_config if name == "in_batch_contrastive"
                else mod.RegionContrastiveTask.from_config
            )
            # Monkey-patch from_config to return _Marker without touching adapter.
            cls_obj = (
                mod.ClassificationTask if name == "classification" else
                mod.InBatchContrastiveTask if name == "in_batch_contrastive" else
                mod.RegionContrastiveTask
            )
            original = cls_obj.from_config
            cls_obj.from_config = classmethod(lambda c, cfg, adapter: _Marker())
            try:
                task = build_task(cfg, adapter=None)
            finally:
                cls_obj.from_config = original
            assert isinstance(task, _Marker), name


# ---------------------------------------------------------------------------
# Trainer end-to-end (CPU, stubbed task + data)
# ---------------------------------------------------------------------------

class _TinyTask:
    """Tiny task module avoiding the full TrainingTask import-chain so this
    test stays CPU-friendly and module-import-light."""


def _make_tiny_task_cls():
    from finetune.tasks.base import TrainingTask

    class TinyTask(TrainingTask):
        monitor = "val/top1"
        monitor_mode = "max"

        def __init__(self, fixed_val: float = 0.5):
            super().__init__()
            self.head = nn.Linear(4, 2)
            self.loss_fn = nn.CrossEntropyLoss()
            self._fixed_val = fixed_val

        @classmethod
        def from_config(cls, cfg, adapter):
            return cls()

        def forward(self, batch):
            logits = self.head(batch["pixel_values"])
            return self.loss_fn(logits, batch["label"])

        @torch.no_grad()
        def evaluate(self, loader, accelerator):
            # Compute real top-1 so we can verify monitor + best-ckpt logic.
            correct = total = 0
            for batch in loader:
                preds = self.head(batch["pixel_values"]).argmax(-1)
                correct += (preds == batch["label"]).sum().item()
                total += batch["label"].numel()
            return {"val/top1": correct / max(1, total)}

    return TinyTask


def _make_scripted_eval_task_cls(metrics_seq):
    """Tiny task whose evaluate() returns successive dicts from ``metrics_seq``
    (the last entry repeats if evaluate() is called more times). Lets a test
    drive the monitor/best-ckpt logic with exact metric values."""
    from finetune.tasks.base import TrainingTask

    class ScriptedTask(TrainingTask):
        monitor = "val/top1"
        monitor_mode = "max"

        def __init__(self):
            super().__init__()
            self.head = nn.Linear(4, 2)
            self.loss_fn = nn.CrossEntropyLoss()
            self._seq = [dict(m) for m in metrics_seq]
            self._i = 0

        @classmethod
        def from_config(cls, cfg, adapter):
            return cls()

        def forward(self, batch):
            return self.loss_fn(self.head(batch["pixel_values"]), batch["label"])

        @torch.no_grad()
        def evaluate(self, loader, accelerator):
            m = self._seq[min(self._i, len(self._seq) - 1)]
            self._i += 1
            return dict(m)

    return ScriptedTask


def _make_loaders(shuffle: bool = True):
    torch.manual_seed(0)
    xs = torch.randn(32, 4)
    ys = (xs.sum(-1) > 0).long()
    ds = TensorDataset(xs, ys)

    def collate(batch):
        return {
            "pixel_values": torch.stack([b[0] for b in batch]),
            "label": torch.stack([b[1] for b in batch]),
        }

    train_loader = DataLoader(ds, batch_size=8, shuffle=shuffle, collate_fn=collate)
    val_loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate)
    return train_loader, val_loader


def _make_cfg(
    *, epochs: int, resume_from=None, ckpt_dir=None, eval_every_steps=0,
    resume_mode="full", evals_per_epoch=0, loss_monitor=None,
    loss_monitor_mode="min", last_checkpoint_format="lean",
):
    return OmegaConf.create({
        "seed": 0,
        "epochs": epochs,
        "log_every": 1,
        "eval_every": 1,
        "eval_every_steps": eval_every_steps,
        "evals_per_epoch": evals_per_epoch,
        "mixed_precision": "no",
        "grad_accum_steps": 1,
        "grad_clip": 1.0,
        "save_last": True,
        "last_checkpoint_format": last_checkpoint_format,
        "resume_from": str(resume_from) if resume_from else None,
        "resume_mode": resume_mode,
        "loss_monitor": loss_monitor,
        "loss_monitor_mode": loss_monitor_mode,
        "repro": {"deterministic": False, "device_specific_seed": True},
        "logging": {"enabled": False, "tracker": "wandb"},
        "optim": {"name": "adamw", "lr": 1e-2, "weight_decay": 0.0, "betas": [0.9, 0.999]},
        "scheduler": {"name": "cosine", "warmup_steps": 1},
    })


class TestStepBasedValidation:
    def test_eval_every_steps_fires_mid_epoch(self, tmp_path: Path):
        """With eval_every_steps=N, evaluate() runs every N optimizer steps
        (mid-epoch), in addition to the per-epoch eval."""
        from finetune.trainer import Trainer
        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()  # 32 samples / bs 8 = 4 steps/epoch

        task = Task()
        eval_steps: list[int] = []
        orig_eval = task.evaluate

        def _spy(loader, accelerator):
            eval_steps.append(trainer.state.step)
            return orig_eval(loader, accelerator)

        task.evaluate = _spy

        trainer = Trainer(
            _make_cfg(epochs=1, eval_every_steps=2),
            task=task,
            train_loader=train_loader,
            val_loader=val_loader,
            ckpt_dir=tmp_path / "run",
        )
        trainer.fit()
        # 4 steps/epoch, eval_every_steps=2 -> mid-epoch evals at steps 2 and 4;
        # the per-epoch eval also runs at the end of epoch (step 4).
        assert 2 in eval_steps
        assert 4 in eval_steps
        # (train/eval mode handling is covered by TestEvalMode.)

    def test_eval_every_steps_zero_disables(self, tmp_path: Path):
        """eval_every_steps=0 -> only the per-epoch eval runs (current behavior)."""
        from finetune.trainer import Trainer
        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()

        task = Task()
        n_evals = {"count": 0}
        orig_eval = task.evaluate

        def _spy(loader, accelerator):
            n_evals["count"] += 1
            return orig_eval(loader, accelerator)

        task.evaluate = _spy

        trainer = Trainer(
            _make_cfg(epochs=1, eval_every_steps=0),
            task=task,
            train_loader=train_loader,
            val_loader=val_loader,
            ckpt_dir=tmp_path / "run",
        )
        trainer.fit()
        # exactly one eval (end of the single epoch)
        assert n_evals["count"] == 1


class TestSetEpoch:
    def test_trainer_sets_loader_epoch_each_epoch(self, tmp_path: Path):
        """A dataset exposing ``set_epoch`` (e.g. ShuffledCropStream) is told the
        epoch once per epoch. Without this, a per-epoch-seeded IterableDataset
        replays the epoch-0 crop order on every epoch (no cross-epoch reshuffle).
        """
        from torch.utils.data import Dataset

        from finetune.trainer import Trainer

        seen_epochs: list[int] = []

        class _EpochRecordingDS(Dataset):
            def __init__(self, xs, ys):
                self.xs, self.ys = xs, ys

            def __len__(self):
                return len(self.xs)

            def __getitem__(self, i):
                return self.xs[i], self.ys[i]

            def set_epoch(self, epoch):
                seen_epochs.append(int(epoch))

        torch.manual_seed(0)
        xs = torch.randn(32, 4)
        ys = (xs.sum(-1) > 0).long()
        ds = _EpochRecordingDS(xs, ys)

        def collate(batch):
            return {
                "pixel_values": torch.stack([b[0] for b in batch]),
                "label": torch.stack([b[1] for b in batch]),
            }

        train_loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate)
        _, val_loader = _make_loaders()

        Task = _make_tiny_task_cls()
        Trainer(
            _make_cfg(epochs=3),
            task=Task(),
            train_loader=train_loader,
            val_loader=val_loader,
            ckpt_dir=tmp_path / "run",
        ).fit()

        # Each epoch index is propagated, in non-decreasing order. (Accelerate's
        # prepared loader may also forward set_epoch, so allow duplicates.)
        assert sorted(set(seen_epochs)) == [0, 1, 2]
        assert seen_epochs == sorted(seen_epochs)


class TestIterableDispatchBatches:
    """An IterableDataset train loader emits grouped batches whose text fields
    are Python string lists. Accelerate's default IterableDataset dispatch
    concatenates batch values across ranks and raises "Can only concatenate
    tensors but got str", so the Trainer must build the Accelerator with
    ``dispatch_batches=False``. Keying that decision on ``data.shuffle_crops``
    missed the grounded CC3M region/crop streams (their configs never set that
    flag); the Trainer now detects it off the actual train loader's dataset.
    """

    def _iterable_loader(self):
        from torch.utils.data import IterableDataset

        class _TinyStream(IterableDataset):
            def __init__(self, xs, ys):
                self.xs, self.ys = xs, ys

            def __len__(self):
                return len(self.xs)

            def __iter__(self):
                for x, y in zip(self.xs, self.ys):
                    yield x, y

        torch.manual_seed(0)
        xs = torch.randn(32, 4)
        ys = (xs.sum(-1) > 0).long()

        def collate(batch):
            return {
                "pixel_values": torch.stack([b[0] for b in batch]),
                "label": torch.stack([b[1] for b in batch]),
            }

        return DataLoader(_TinyStream(xs, ys), batch_size=8, collate_fn=collate)

    def test_iterable_train_loader_disables_dispatch(self, tmp_path: Path):
        from finetune.trainer import Trainer

        Task = _make_tiny_task_cls()
        # data.shuffle_crops is NOT set — this mirrors the grounded region/crop
        # configs (cc3m_grounded), which stream but never set that flag.
        trainer = Trainer(
            _make_cfg(epochs=1),
            task=Task(),
            train_loader=self._iterable_loader(),
            val_loader=self._make_map_val(),
            ckpt_dir=tmp_path / "run",
        )
        assert trainer.accelerator.dataloader_config.dispatch_batches is False

    def test_mapstyle_train_loader_leaves_dispatch_default(self, tmp_path: Path):
        from finetune.trainer import Trainer

        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()
        trainer = Trainer(
            _make_cfg(epochs=1),
            task=Task(),
            train_loader=train_loader,
            val_loader=val_loader,
            ckpt_dir=tmp_path / "run",
        )
        # Map-style loaders must not be forced off dispatch (default is None).
        assert trainer.accelerator.dataloader_config.dispatch_batches is None

    def _make_map_val(self):
        _, val_loader = _make_loaders()
        return val_loader


class TestEvalMode:
    def test_eval_in_eval_mode_and_train_restored(self, tmp_path: Path):
        """Validation must run with the task in eval() mode (dropout incl. LoRA
        dropout OFF — @torch.no_grad alone doesn't disable dropout), and train
        mode must be restored for the training steps that follow a mid-epoch
        eval."""
        from finetune.trainer import Trainer

        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()
        task = Task()

        modes_at_eval: list[bool] = []
        modes_at_forward: list[bool] = []
        orig_eval, orig_forward = task.evaluate, task.forward

        def _spy_eval(loader, accelerator):
            modes_at_eval.append(task.training)
            return orig_eval(loader, accelerator)

        def _spy_forward(batch):
            modes_at_forward.append(task.training)
            return orig_forward(batch)

        task.evaluate = _spy_eval
        task.forward = _spy_forward
        Trainer(
            _make_cfg(epochs=2, eval_every_steps=2),
            task=task,
            train_loader=train_loader,
            val_loader=val_loader,
            ckpt_dir=tmp_path / "run",
        ).fit()
        # Every eval (mid-epoch + per-epoch) ran in eval mode...
        assert modes_at_eval and all(m is False for m in modes_at_eval)
        # ...and every training step ran in train mode (restored after each
        # mid-epoch eval), so dropout is active for training, off for eval.
        assert modes_at_forward and all(m is True for m in modes_at_forward)


class TestPerEpochValidation:
    @pytest.mark.parametrize(
        "evals_per_epoch, steps_per_epoch, expected",
        [
            (4, 200, {50, 100, 150}),   # first N-1 boundaries; epoch end omitted
            (2, 200, {100}),
            (1, 200, set()),            # only the per-epoch eval runs
            (0, 200, set()),
            (500, 4, {1, 2, 3}),        # capped at one eval per optimizer step
            (3, 10, {3, 7}),            # rounding: 3.33->3, 6.67->7, 10 omitted
        ],
    )
    def test_evenly_spaced_eval_steps(self, evals_per_epoch, steps_per_epoch, expected):
        from finetune.trainer import Trainer
        assert (
            Trainer._evenly_spaced_eval_steps(evals_per_epoch, steps_per_epoch)
            == expected
        )

    def test_evals_per_epoch_fires_evenly_spaced(self, tmp_path: Path):
        """evals_per_epoch=N -> N-1 evenly spaced mid-epoch evals + the per-epoch
        eval at the boundary (counted once)."""
        from finetune.trainer import Trainer
        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()  # 32 / bs 8 = 4 steps/epoch

        task = Task()
        eval_steps: list[int] = []
        orig_eval = task.evaluate

        def _spy(loader, accelerator):
            eval_steps.append(trainer.state.step)
            return orig_eval(loader, accelerator)

        task.evaluate = _spy

        trainer = Trainer(
            _make_cfg(epochs=1, evals_per_epoch=2),
            task=task,
            train_loader=train_loader,
            val_loader=val_loader,
            ckpt_dir=tmp_path / "run",
        )
        trainer.fit()
        # 4 steps/epoch, evals_per_epoch=2 -> one mid-epoch eval at local step 2,
        # plus the per-epoch eval at the epoch boundary (step 4). No double-eval.
        # (Train/eval-mode restoration is covered by TestEvalMode; after fit()
        # the final boundary eval legitimately leaves the task in eval mode.)
        assert eval_steps == [2, 4]

    def test_evals_per_epoch_takes_precedence_over_eval_every_steps(self, tmp_path: Path):
        """When both are set, evals_per_epoch wins and eval_every_steps is ignored."""
        from finetune.trainer import Trainer
        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()  # 4 steps/epoch

        task = Task()
        eval_steps: list[int] = []
        orig_eval = task.evaluate

        def _spy(loader, accelerator):
            eval_steps.append(trainer.state.step)
            return orig_eval(loader, accelerator)

        task.evaluate = _spy

        trainer = Trainer(
            # eval_every_steps=1 would fire every step if it were honoured.
            _make_cfg(epochs=1, evals_per_epoch=2, eval_every_steps=1),
            task=task,
            train_loader=train_loader,
            val_loader=val_loader,
            ckpt_dir=tmp_path / "run",
        )
        trainer.fit()
        # evals_per_epoch=2 path used (steps 2, 4), NOT the every-step legacy path.
        assert eval_steps == [2, 4]


class TestIntraEpochLastRefresh:
    """Resume safety: an interrupted run resumes via ``resume_mode=full``
    from ``last/``. Refreshing ``last/`` only at epoch end can lose up to a
    full epoch of progress if the run is killed mid-epoch, so ``last/`` must
    also be refreshed after every intra-epoch ``evals_per_epoch`` eval."""

    def test_last_refreshed_with_mid_epoch_step_not_epoch_end(self, tmp_path: Path):
        from finetune.trainer import Trainer
        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()  # 32 / bs 8 = 4 steps/epoch

        ckpt_dir = tmp_path / "run"
        trainer = Trainer(
            _make_cfg(epochs=1, evals_per_epoch=2),
            task=Task(),
            train_loader=train_loader,
            val_loader=val_loader,
            ckpt_dir=ckpt_dir,
        )

        # Spy on _save_checkpoint to record every "last" save's step, and
        # snapshot last/ to a side directory right after the FIRST one (the
        # intra-epoch save) before the epoch-end save overwrites it in place.
        last_save_steps: list[int] = []
        snapshot_dir = tmp_path / "last_at_first_intra_eval"
        orig_save = trainer._save_checkpoint

        def _spy_save(subdir_name: str, **kw) -> None:
            orig_save(subdir_name, **kw)
            if subdir_name == "last":
                last_save_steps.append(trainer.state.step)
                if len(last_save_steps) == 1:
                    shutil.copytree(ckpt_dir / "last", snapshot_dir)

        trainer._save_checkpoint = _spy_save
        trainer.fit()

        # 4 steps/epoch, evals_per_epoch=2 -> intra-epoch eval fires at local
        # step 2 (refreshing last/ there), then the epoch-end save refreshes
        # it again at step 4. Two distinct saves, in that order.
        assert last_save_steps == [2, 4]

        # Round-trip through disk: a fresh Trainer resumed from the snapshot
        # taken right after the intra-epoch eval restores the mid-epoch step
        # (2) — not 0 (fresh) and not 4 (the epoch-end value).
        resumed = Trainer(
            _make_cfg(epochs=2, resume_from=snapshot_dir),
            task=Task(),
            train_loader=train_loader,
            val_loader=val_loader,
            ckpt_dir=tmp_path / "resume_check",
        )
        assert resumed.state.step == 2

    def test_save_last_false_skips_intra_epoch_refresh(self, tmp_path: Path):
        from finetune.trainer import Trainer
        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()

        ckpt_dir = tmp_path / "run"
        cfg = _make_cfg(epochs=1, evals_per_epoch=2)
        cfg.save_last = False
        trainer = Trainer(
            cfg,
            task=Task(),
            train_loader=train_loader,
            val_loader=val_loader,
            ckpt_dir=ckpt_dir,
        )

        save_calls: list[str] = []
        orig_save = trainer._save_checkpoint

        def _spy_save(subdir_name: str, **kw) -> None:
            save_calls.append(subdir_name)
            orig_save(subdir_name, **kw)

        trainer._save_checkpoint = _spy_save
        trainer.fit()

        assert "last" not in save_calls
        assert not (ckpt_dir / "last").exists()


class TestTrainerEndToEnd:
    def test_fit_runs_writes_best_and_last(self, tmp_path: Path):
        from finetune.trainer import Trainer
        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()

        ckpt_dir = tmp_path / "run"
        trainer = Trainer(
            _make_cfg(epochs=2),
            task=Task(),
            train_loader=train_loader,
            val_loader=val_loader,
            ckpt_dir=ckpt_dir,
        )
        state = trainer.fit()
        assert state.epoch == 1   # 2 epochs ran, last value is index 1
        assert state.step > 0
        assert state.best_metric > 0.0
        # best/ and last/ both written
        assert (ckpt_dir / "best").is_dir()
        assert (ckpt_dir / "last").is_dir()

    def test_resume_restores_state_and_continues(self, tmp_path: Path):
        from finetune.trainer import Trainer
        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()
        ckpt_dir = tmp_path / "run"

        # First leg: 2 epochs.
        t1 = Trainer(
            _make_cfg(epochs=2),
            task=Task(),
            train_loader=train_loader,
            val_loader=val_loader,
            ckpt_dir=ckpt_dir,
        )
        s1 = t1.fit()
        step_after_first_leg = s1.step
        best_after_first_leg = s1.best_metric

        # Second leg: resume from last/, train to epoch 3.
        t2 = Trainer(
            _make_cfg(epochs=4, resume_from=ckpt_dir / "last"),
            task=Task(),
            train_loader=train_loader,
            val_loader=val_loader,
            ckpt_dir=ckpt_dir,
        )
        s2 = t2.fit()
        # Step counter advanced strictly past the saved value.
        assert s2.step > step_after_first_leg
        # Best metric is at least as good as before (monitor=max).
        assert s2.best_metric >= best_after_first_leg

    def test_mid_epoch_resume_skips_already_consumed_batches(self, tmp_path: Path):
        """A mid-epoch crash must not replay the epoch's already-seen batches.

        4 steps/epoch (32 samples / batch_size 8). Simulate a leg that died
        after 2 of those 4 steps by hand-setting local_step_in_epoch=2 before
        calling _train_one_epoch() directly, then check the loader only
        yields the 2 REMAINING batches (state.step ends at 2, not 4) and the
        marker resets to 0 once the epoch genuinely finishes.
        """
        from finetune.trainer import Trainer
        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()
        trainer = Trainer(
            _make_cfg(epochs=1),
            task=Task(), train_loader=train_loader, val_loader=val_loader,
            ckpt_dir=tmp_path / "run",
        )
        trainer.state.local_step_in_epoch = 2
        trainer._train_one_epoch()
        # Only the 2 remaining batches were processed, not a fresh 4.
        assert trainer.state.step == 2
        # Epoch genuinely finished (loader exhausted) -> marker cleared.
        assert trainer.state.local_step_in_epoch == 0

    def test_resume_extend_rescales_schedule(self, tmp_path: Path):
        """resume_mode=extend keeps the optimizer trajectory but re-stretches
        the cosine horizon to the new `epochs`, so the resumed leg trains at a
        non-trivial LR instead of the ~0 the saved (shorter) schedule decayed
        to."""
        from finetune.trainer import Trainer
        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()  # 4 steps/epoch
        ckpt_dir = tmp_path / "run"

        # First leg: 2 epochs -> 8 total steps; cosine decays to ~0 at the end.
        t1 = Trainer(
            _make_cfg(epochs=2),
            task=Task(), train_loader=train_loader, val_loader=val_loader,
            ckpt_dir=ckpt_dir,
        )
        s1 = t1.fit()

        # Second leg: extend to 4 epochs total (2 more), resume_mode=extend.
        t2 = Trainer(
            _make_cfg(epochs=4, resume_from=ckpt_dir / "last", resume_mode="extend"),
            task=Task(), train_loader=train_loader, val_loader=val_loader,
            ckpt_dir=ckpt_dir,
        )
        # Horizon re-stretched to the new total (4 epochs * 4 steps = 16),
        # not the saved 8; last_epoch carried over from the first leg.
        sched = getattr(t2.scheduler, "scheduler", t2.scheduler)
        assert sched.total_steps == 16
        assert sched.last_epoch >= s1.step  # restored, not reset

        # The resumed leg trains at a positive LR (cosine is partway down,
        # not floored). Spy the LR seen during training.
        lrs: list[float] = []
        orig_step = t2.scheduler.step

        def _spy_step(*a, **k):
            orig_step(*a, **k)
            lrs.append(t2.scheduler.get_last_lr()[0])

        t2.scheduler.step = _spy_step
        s2 = t2.fit()
        assert s2.step > s1.step
        assert max(lrs) > 1e-4  # not collapsed to ~0

    def test_resume_weights_warmstarts_with_fresh_schedule(self, tmp_path: Path):
        """resume_mode=weights loads only the model weights and starts a fresh
        run: counters zeroed, optimizer/schedule rebuilt."""
        from finetune.trainer import Trainer
        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()
        ckpt_dir = tmp_path / "run"

        t1 = Trainer(
            _make_cfg(epochs=2),
            task=Task(), train_loader=train_loader, val_loader=val_loader,
            ckpt_dir=ckpt_dir,
        )
        t1.fit()
        trained_w = t1.task.head.weight.detach().clone()

        # Warm-start from last/ weights with a fresh 2-epoch schedule.
        t2 = Trainer(
            _make_cfg(epochs=2, resume_from=ckpt_dir / "last", resume_mode="weights"),
            task=Task(), train_loader=train_loader, val_loader=val_loader,
            ckpt_dir=ckpt_dir,
        )
        # Weights loaded from the checkpoint...
        assert torch.allclose(t2.task.head.weight, trained_w)
        # ...but counters are fresh (no carry-over from the first leg).
        assert t2.state.step == 0
        assert t2.state.epoch == 0
        assert t2.state.best_metric == float("-inf")
        # Fresh schedule horizon = this run's epochs only (2 * 4 steps).
        sched = getattr(t2.scheduler, "scheduler", t2.scheduler)
        assert sched.total_steps == 8
        assert sched.last_epoch == 0  # not advanced by a load_state

        s2 = t2.fit()
        assert s2.step == 8  # a clean 2-epoch run, not a continuation

    def test_resume_unknown_mode_raises(self, tmp_path: Path):
        from finetune.trainer import Trainer
        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()
        ckpt_dir = tmp_path / "run"
        Trainer(
            _make_cfg(epochs=1),
            task=Task(), train_loader=train_loader, val_loader=val_loader,
            ckpt_dir=ckpt_dir,
        ).fit()
        with pytest.raises(ValueError, match="Unknown resume_mode"):
            Trainer(
                _make_cfg(epochs=2, resume_from=ckpt_dir / "last", resume_mode="bogus"),
                task=Task(), train_loader=train_loader, val_loader=val_loader,
                ckpt_dir=ckpt_dir,
            )

    def test_resume_refuses_version_mismatch(self, tmp_path: Path):
        """Sanity: pickling a TrainState with wrong version into a custom
        checkpoint file makes Accelerate's load fail through our refuse
        path. Cheaper than mocking the full checkpoint format: we just
        exercise TrainState.load_state_dict directly."""
        from finetune.trainer import TRAIN_STATE_VERSION, TrainState
        bad = TrainState.fresh("max").state_dict()
        bad["version"] = TRAIN_STATE_VERSION + 1
        with pytest.raises(RuntimeError, match="version mismatch"):
            TrainState.fresh("max").load_state_dict(bad)

    def test_no_trainable_params_raises(self, tmp_path: Path):
        """``trainable_params(task)`` empty must fail fast at construction."""
        from finetune.tasks.base import TrainingTask
        from finetune.trainer import Trainer

        class FrozenTask(TrainingTask):
            monitor = "val/x"
            monitor_mode = "max"
            def __init__(self):
                super().__init__()
                self.head = nn.Linear(4, 2)
                for p in self.head.parameters():
                    p.requires_grad = False
            @classmethod
            def from_config(cls, cfg, adapter): return cls()
            def forward(self, batch):  # pragma: no cover
                return torch.zeros((), requires_grad=False)
            def evaluate(self, loader, accelerator):  # pragma: no cover
                return {"val/x": 0.0}

        train_loader, val_loader = _make_loaders()
        with pytest.raises(RuntimeError, match="no trainable parameters"):
            Trainer(
                _make_cfg(epochs=1),
                task=FrozenTask(),
                train_loader=train_loader,
                val_loader=val_loader,
                ckpt_dir=tmp_path / "run",
            )

    def test_missing_monitor_key_raises(self, tmp_path: Path):
        """If evaluate() doesn't return the declared monitor key, the
        trainer raises a clear KeyError instead of silently saving the wrong
        ckpt as 'best'."""
        from finetune.tasks.base import TrainingTask
        from finetune.trainer import Trainer

        class WrongMonitor(TrainingTask):
            monitor = "val/declared"
            monitor_mode = "max"
            def __init__(self):
                super().__init__()
                self.head = nn.Linear(4, 2)
                self.loss_fn = nn.CrossEntropyLoss()
            @classmethod
            def from_config(cls, cfg, adapter): return cls()
            def forward(self, batch):
                return self.loss_fn(self.head(batch["pixel_values"]), batch["label"])
            @torch.no_grad()
            def evaluate(self, loader, accelerator):
                return {"val/something_else": 0.42}

        train_loader, val_loader = _make_loaders()
        trainer = Trainer(
            _make_cfg(epochs=1),
            task=WrongMonitor(),
            train_loader=train_loader,
            val_loader=val_loader,
            ckpt_dir=tmp_path / "run",
        )
        with pytest.raises(KeyError, match="monitor"):
            trainer.fit()


class TestBestLossCheckpoint:
    _SEQ = [
        {"val/top1": 0.5, "val/global_loss": 1.0},   # epoch 1: best top1 + best loss
        {"val/top1": 0.4, "val/global_loss": 0.5},   # epoch 2: loss improves, top1 worse
        {"val/top1": 0.6, "val/global_loss": 0.7},   # epoch 3: top1 improves, loss worse
    ]

    def test_best_loss_checkpoint_written_and_tracks_min(self, tmp_path: Path):
        from finetune.trainer import Trainer
        Task = _make_scripted_eval_task_cls(self._SEQ)
        train_loader, val_loader = _make_loaders()
        ckpt_dir = tmp_path / "run"
        state = Trainer(
            _make_cfg(epochs=3, loss_monitor="val/global_loss", loss_monitor_mode="min"),
            task=Task(), train_loader=train_loader, val_loader=val_loader,
            ckpt_dir=ckpt_dir,
        ).fit()
        assert (ckpt_dir / "best_loss").is_dir()
        assert state.best_loss == 0.5   # min over [1.0, 0.5, 0.7]

    def test_best_and_best_loss_are_independent(self, tmp_path: Path):
        from finetune.trainer import Trainer
        Task = _make_scripted_eval_task_cls(self._SEQ)
        train_loader, val_loader = _make_loaders()
        ckpt_dir = tmp_path / "run"
        state = Trainer(
            _make_cfg(epochs=3, loss_monitor="val/global_loss"),
            task=Task(), train_loader=train_loader, val_loader=val_loader,
            ckpt_dir=ckpt_dir,
        ).fit()
        # top1 peaks at epoch 3 (0.6); loss bottoms at epoch 2 (0.5) — different epochs.
        assert state.best_metric == 0.6
        assert state.best_loss == 0.5
        assert (ckpt_dir / "best").is_dir()
        assert (ckpt_dir / "best_loss").is_dir()

    def test_loss_monitor_null_disables_best_loss(self, tmp_path: Path):
        from finetune.trainer import Trainer
        Task = _make_scripted_eval_task_cls([{"val/top1": 0.5, "val/global_loss": 1.0}])
        train_loader, val_loader = _make_loaders()
        ckpt_dir = tmp_path / "run"
        Trainer(
            _make_cfg(epochs=1, loss_monitor=None),
            task=Task(), train_loader=train_loader, val_loader=val_loader,
            ckpt_dir=ckpt_dir,
        ).fit()
        assert (ckpt_dir / "best").is_dir()
        assert not (ckpt_dir / "best_loss").exists()

    def test_loss_monitor_resolves_namespaced_leaf(self, tmp_path: Path):
        """A flat loss_monitor (val/global_loss) must resolve against metrics
        the task namespaces per dataset (val/vg_100k_2/global_loss) instead of
        silently skipping the best_loss/ checkpoint (a former bug: the resolver
        existed but _maybe_save_best never called it)."""
        from finetune.trainer import Trainer
        Task = _make_scripted_eval_task_cls([
            {"val/top1": 0.5, "val/vg_100k_2/global_loss": 1.0},
            {"val/top1": 0.6, "val/vg_100k_2/global_loss": 0.4},
        ])
        train_loader, val_loader = _make_loaders()
        ckpt_dir = tmp_path / "run"
        state = Trainer(
            _make_cfg(epochs=2, loss_monitor="val/global_loss", loss_monitor_mode="min"),
            task=Task(), train_loader=train_loader, val_loader=val_loader,
            ckpt_dir=ckpt_dir,
        ).fit()
        assert (ckpt_dir / "best_loss").is_dir()
        assert state.best_loss == 0.4

    def test_primary_monitor_resolves_namespaced_leaf(self, tmp_path: Path):
        """The required primary monitor also goes through leaf resolution, so a
        flat task.monitor keeps working when evaluate() namespaces its keys."""
        from finetune.trainer import Trainer
        # ScriptedTask declares monitor="val/top1"; evaluate emits it namespaced.
        Task = _make_scripted_eval_task_cls([{"val/coco/top1": 0.7}])
        train_loader, val_loader = _make_loaders()
        ckpt_dir = tmp_path / "run"
        state = Trainer(
            _make_cfg(epochs=1),
            task=Task(), train_loader=train_loader, val_loader=val_loader,
            ckpt_dir=ckpt_dir,
        ).fit()
        assert (ckpt_dir / "best").is_dir()
        assert state.best_metric == 0.7

    def test_loss_monitor_missing_key_skips_best_loss(self, tmp_path: Path, caplog):
        """If the configured loss_monitor key isn't emitted by evaluate(), the
        secondary checkpoint is best-effort: warn once and skip (no crash, no
        best_loss/ dir). The primary best/ is still written."""
        import logging
        from finetune.trainer import Trainer
        Task = _make_scripted_eval_task_cls([{"val/top1": 0.5}])  # no val/global_loss
        train_loader, val_loader = _make_loaders()
        ckpt_dir = tmp_path / "run"
        with caplog.at_level(logging.WARNING, logger="finetune.trainer"):
            Trainer(
                _make_cfg(epochs=1, loss_monitor="val/global_loss"),
                task=Task(), train_loader=train_loader, val_loader=val_loader,
                ckpt_dir=ckpt_dir,
            ).fit()
        assert (ckpt_dir / "best").is_dir()
        assert not (ckpt_dir / "best_loss").exists()
        assert any("val/global_loss" in r.message for r in caplog.records)


class TestResolveMonitorKey:
    """Tolerant monitor resolution: a flat monitor name still resolves after the
    producing task namespaces its val metrics under the dataset name."""

    def _fn(self):
        from finetune.trainer import Trainer
        return Trainer._resolve_monitor_key

    def test_exact_match_wins(self):
        resolve = self._fn()
        metrics = {"val/in1k_top1": 0.9, "val/vg_100k_2/global_loss": 1.0}
        assert resolve("val/in1k_top1", metrics) == "val/in1k_top1"

    def test_unique_leaf_fallback(self):
        # loss_monitor=val/global_loss written flat resolves to the namespaced key.
        resolve = self._fn()
        metrics = {"val/in1k_top1": 0.9, "val/vg_100k_2/global_loss": 1.0}
        assert resolve("val/global_loss", metrics) == "val/vg_100k_2/global_loss"

    def test_absent_leaf_returns_none(self):
        resolve = self._fn()
        assert resolve("val/global_loss", {"val/in1k_top1": 0.9}) is None

    def test_ambiguous_leaf_returns_none(self):
        # Two datasets both emit a crop_loss leaf -> ambiguous -> caller handles.
        resolve = self._fn()
        metrics = {"val/a/crop_loss": 1.0, "val/b/crop_loss": 2.0}
        assert resolve("val/crop_loss", metrics) is None


class TestResumeModeGuard:
    """A weights/partial/extend resume must fail fast when resume_from is null.

    Guards the silent-skip trap: a stage-2 warm-start config sets
    resume_mode=weights but resume_from can resolve to null (OmegaConf merge
    cannot let a ``???`` overwrite base.yaml's concrete ``resume_from: null``),
    which would otherwise train a fresh head from the base backbone instead of
    the stage-1 best checkpoint. ``full`` + null is the legitimate fresh run.
    """

    def test_weights_resume_without_source_raises(self, tmp_path: Path):
        from finetune.trainer import Trainer
        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()
        with pytest.raises(ValueError, match="resume_from"):
            Trainer(
                _make_cfg(epochs=1, resume_mode="weights", resume_from=None),
                task=Task(),
                train_loader=train_loader,
                val_loader=val_loader,
                ckpt_dir=tmp_path / "run",
            )

    def test_extend_resume_without_source_raises(self, tmp_path: Path):
        from finetune.trainer import Trainer
        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()
        with pytest.raises(ValueError, match="resume_from"):
            Trainer(
                _make_cfg(epochs=1, resume_mode="extend", resume_from=None),
                task=Task(),
                train_loader=train_loader,
                val_loader=val_loader,
                ckpt_dir=tmp_path / "run",
            )

    def test_full_resume_without_source_is_fresh_run_ok(self, tmp_path: Path):
        # full + null resume_from is the normal fresh-run default; must NOT raise.
        from finetune.trainer import Trainer
        Task = _make_tiny_task_cls()
        train_loader, val_loader = _make_loaders()
        trainer = Trainer(
            _make_cfg(epochs=1, resume_mode="full", resume_from=None),
            task=Task(),
            train_loader=train_loader,
            val_loader=val_loader,
            ckpt_dir=tmp_path / "run",
        )
        assert trainer.state.step == 0


# ---------------------------------------------------------------------------
# Lean (resume-only) last/ checkpoints
# ---------------------------------------------------------------------------

#: Files plain ``accelerator.save_state`` writes for one model + one registered
#: TrainState on a single process — the format every existing run dir has.
_FULL_LAYOUT = {
    "model.safetensors", "optimizer.bin", "scheduler.bin",
    "random_states_0.pkl", "custom_checkpoint_0.pkl",
}
_LEAN_LAYOUT = (_FULL_LAYOUT - {"model.safetensors"}) | {
    "trainable_state.safetensors", "lean_checkpoint.json",
}
#: State-dict entries a lean save of the trunk task must keep: the trainable
#: head, scaler and in-trunk LoRA-style delta, plus every buffer (the frozen
#: trunk's BatchNorm statistics change in train mode without requires_grad).
_TRUNK_LEAN_KEYS = {
    "head.weight", "head.bias", "logit_scale", "trunk.lora_delta",
    "trunk.bn.running_mean", "trunk.bn.running_var", "trunk.bn.num_batches_tracked",
}
_TRUNK_FROZEN_KEYS = {
    "trunk.inp.weight", "trunk.inp.bias", "trunk.bn.weight", "trunk.bn.bias",
    "trunk.out.weight", "trunk.out.bias",
}


def _make_trunk_task_cls(*, trunk_seed: int = 1234, unfreeze_out: bool = False,
                         extra_head: bool = False):
    """A task shaped like the real recipes: a frozen "pretrained" trunk (rebuilt
    deterministically from ``trunk_seed``, standing in for a from_pretrained
    load), a trainable delta living inside the frozen trunk module (LoRA-like),
    a trainable head and a trainable logit scale."""
    from finetune.tasks.base import TrainingTask

    class Trunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(4, 64)
            self.bn = nn.BatchNorm1d(64)
            self.out = nn.Linear(64, 64)
            self.lora_delta = nn.Parameter(torch.zeros(64))

        def forward(self, x):
            return self.out(torch.relu(self.bn(self.inp(x)))) + self.lora_delta

    class TrunkTask(TrainingTask):
        monitor = "val/top1"
        monitor_mode = "max"

        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.trunk = Trunk()
            gen = torch.Generator().manual_seed(trunk_seed)
            with torch.no_grad():
                for name, p in self.trunk.named_parameters():
                    if name != "lora_delta":
                        p.copy_(torch.randn(p.shape, generator=gen) * 0.3)
                        p.requires_grad = unfreeze_out and name.startswith("out.")
            self.head = nn.Linear(64, 2)
            self.logit_scale = nn.Parameter(torch.zeros(()))
            if extra_head:
                self.extra = nn.Linear(2, 2)
            self.loss_fn = nn.CrossEntropyLoss()
            self.losses: list[float] = []

        @classmethod
        def from_config(cls, cfg, adapter):
            return cls()

        def forward(self, batch):
            logits = self.head(self.trunk(batch["pixel_values"])) * self.logit_scale.exp()
            if extra_head:
                logits = logits + 0.0 * self.extra(logits)
            loss = self.loss_fn(logits, batch["label"])
            self.losses.append(loss.item())
            return loss

        @torch.no_grad()
        def evaluate(self, loader, accelerator):
            correct = total = 0
            for batch in loader:
                preds = self.head(self.trunk(batch["pixel_values"])).argmax(-1)
                correct += (preds == batch["label"]).sum().item()
                total += batch["label"].numel()
            return {"val/top1": correct / max(1, total)}

    return TrunkTask


def _state_copy(trainer) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in trainer._task.state_dict().items()}


def _assert_same_state(actual: dict, expected: dict) -> None:
    assert set(actual) == set(expected)
    for k in expected:
        assert torch.equal(actual[k], expected[k]), k


def _files(d: Path) -> set[str]:
    return {p.name for p in d.iterdir()}


def _run_with_last_snapshots(tmp_path: Path, Task, *, epochs=2, last_format="lean",
                             extra_full_at_step=None):
    """Train ``epochs`` x 4 steps with evals_per_epoch=2 (last/ refreshed at
    steps 2, 4, 6, 8) and copy last/ aside after every refresh. Returns the
    trainer, the snapshot dirs and the full state dict at each save step.
    ``extra_full_at_step`` additionally writes a FULL checkpoint
    ``full_at_<step>/`` at that same instant (identical training state)."""
    from finetune.trainer import Trainer

    train_loader, val_loader = _make_loaders(shuffle=False)
    ckpt_dir = tmp_path / "run"
    trainer = Trainer(
        _make_cfg(epochs=epochs, evals_per_epoch=2, last_checkpoint_format=last_format),
        task=Task(), train_loader=train_loader, val_loader=val_loader,
        ckpt_dir=ckpt_dir,
    )
    snaps: dict[int, Path] = {}
    states: dict[int, dict] = {}
    orig_save = trainer._save_checkpoint

    def _spy_save(subdir_name: str, **kw) -> None:
        orig_save(subdir_name, **kw)
        if subdir_name == "last":
            step = trainer.state.step
            snaps[step] = tmp_path / f"last_at_{step}"
            shutil.copytree(ckpt_dir / "last", snaps[step])
            states[step] = _state_copy(trainer)
            if step == extra_full_at_step:
                orig_save(f"full_at_{step}", lean=False)

    trainer._save_checkpoint = _spy_save
    trainer.fit()
    return trainer, ckpt_dir, snaps, states


class TestLeanLastCheckpoint:
    def test_intermediate_last_is_lean_final_and_best_are_full(self, tmp_path: Path):
        from safetensors.torch import load_file

        Task = _make_trunk_task_cls()
        trainer, ckpt_dir, snaps, _ = _run_with_last_snapshots(tmp_path, Task)
        assert sorted(snaps) == [2, 4, 6, 8]

        for step in (2, 4, 6):  # intra-epoch and non-final epoch-end saves
            d = snaps[step]
            assert _files(d) == _LEAN_LAYOUT, step
            kept = set(load_file(str(d / "trainable_state.safetensors")))
            assert kept == _TRUNK_LEAN_KEYS
            assert not kept & _TRUNK_FROZEN_KEYS
            full_size = (snaps[8] / "model.safetensors").stat().st_size
            assert (d / "trainable_state.safetensors").stat().st_size < full_size / 5

        # The final save and best/ keep the full Accelerate layout.
        assert _files(snaps[8]) == _FULL_LAYOUT
        assert _files(ckpt_dir / "last") == _FULL_LAYOUT
        assert _files(ckpt_dir / "best") == _FULL_LAYOUT
        assert set(load_file(str(ckpt_dir / "best" / "model.safetensors"))) == (
            _TRUNK_LEAN_KEYS | _TRUNK_FROZEN_KEYS
        )

    def test_full_format_writes_every_last_full(self, tmp_path: Path):
        Task = _make_trunk_task_cls()
        _, _, snaps, _ = _run_with_last_snapshots(tmp_path, Task, last_format="full")
        for step, d in snaps.items():
            assert _files(d) == _FULL_LAYOUT, step

    def test_lean_resume_equals_full_resume_and_uninterrupted_run(self, tmp_path: Path):
        """Resume at step 2 from the lean last/ and from a full save taken at the
        same instant: both restore every parameter and buffer exactly and then
        train to the same losses and final weights as the uninterrupted run."""
        from finetune.trainer import Trainer

        Task = _make_trunk_task_cls()
        ref, _, snaps, states = _run_with_last_snapshots(
            tmp_path, Task, extra_full_at_step=2
        )
        ref_final = _state_copy(ref)
        ref_losses_after_2 = ref._task.losses[2:]
        lean_dir, full_dir = snaps[2], tmp_path / "run" / "full_at_2"
        assert _files(lean_dir) == _LEAN_LAYOUT
        assert _files(full_dir) == _FULL_LAYOUT

        train_loader, val_loader = _make_loaders(shuffle=False)
        for name, src in (("lean", lean_dir), ("full", full_dir)):
            resumed = Trainer(
                _make_cfg(epochs=2, evals_per_epoch=2, resume_from=src),
                task=Task(), train_loader=train_loader, val_loader=val_loader,
                ckpt_dir=tmp_path / f"resumed_{name}",
            )
            assert resumed.state.step == 2, name
            _assert_same_state(_state_copy(resumed), states[2])
            resumed.fit()
            assert resumed._task.losses == ref_losses_after_2, name
            _assert_same_state(_state_copy(resumed), ref_final)

    def test_legacy_full_directory_still_resumes(self, tmp_path: Path):
        """A directory written by plain ``accelerator.save_state`` (the format of
        every existing run dir and released checkpoint) resumes under the
        default lean config."""
        from finetune.trainer import Trainer

        Task = _make_trunk_task_cls()
        train_loader, val_loader = _make_loaders(shuffle=False)
        t1 = Trainer(
            _make_cfg(epochs=1), task=Task(), train_loader=train_loader,
            val_loader=val_loader, ckpt_dir=tmp_path / "run",
        )
        t1._train_one_epoch()
        t1.state.local_step_in_epoch = 3  # pretend the save happened mid-epoch
        legacy = tmp_path / "legacy"
        t1.accelerator.save_state(str(legacy))
        assert _files(legacy) == _FULL_LAYOUT
        expected = _state_copy(t1)

        t2 = Trainer(
            _make_cfg(epochs=1, resume_from=legacy), task=Task(),
            train_loader=train_loader, val_loader=val_loader, ckpt_dir=tmp_path / "r",
        )
        assert t2.state.step == t1.state.step
        assert t2.state.local_step_in_epoch == 3
        _assert_same_state(_state_copy(t2), expected)

    @pytest.mark.parametrize(
        "resume_task_kwargs, match",
        [
            # the recipe unfroze trunk.out between runs: trainable now, not stored
            ({"unfreeze_out": True}, "lacks 2 tensor"),
            # a module the saving run trained no longer exists
            ({}, "does not have"),
            # different "pretrained" trunk weights rebuilt by the recipe
            ({"trunk_seed": 99}, "frozen tensor"),
        ],
    )
    def test_lean_resume_fails_loudly_on_mismatch(
        self, tmp_path: Path, resume_task_kwargs, match
    ):
        from finetune.trainer import Trainer

        save_kwargs = {"extra_head": True} if match == "does not have" else {}
        _, _, snaps, _ = _run_with_last_snapshots(
            tmp_path, _make_trunk_task_cls(**save_kwargs), epochs=1
        )
        train_loader, val_loader = _make_loaders(shuffle=False)
        with pytest.raises(RuntimeError, match=match):
            Trainer(
                _make_cfg(epochs=1, resume_from=snaps[2]),
                task=_make_trunk_task_cls(**resume_task_kwargs)(),
                train_loader=train_loader, val_loader=val_loader,
                ckpt_dir=tmp_path / "resumed",
            )

    def test_weights_warm_start_refuses_lean_dir(self, tmp_path: Path):
        from finetune.trainer import Trainer

        Task = _make_trunk_task_cls()
        _, _, snaps, _ = _run_with_last_snapshots(tmp_path, Task, epochs=1)
        train_loader, val_loader = _make_loaders(shuffle=False)
        for mode in ("weights", "weights_partial"):
            with pytest.raises(ValueError, match="lean"):
                Trainer(
                    _make_cfg(epochs=1, resume_from=snaps[2], resume_mode=mode),
                    task=Task(), train_loader=train_loader, val_loader=val_loader,
                    ckpt_dir=tmp_path / "resumed",
                )

    def test_frozen_drift_falls_back_to_full(self, tmp_path: Path, caplog):
        """If a frozen tensor no longer equals the fresh build, a lean resume could
        not reproduce it, so last/ is written full (and stays full)."""
        import logging
        from finetune.trainer import Trainer

        Task = _make_trunk_task_cls()
        train_loader, val_loader = _make_loaders(shuffle=False)
        trainer = Trainer(
            _make_cfg(epochs=1, evals_per_epoch=2), task=Task(),
            train_loader=train_loader, val_loader=val_loader, ckpt_dir=tmp_path / "run",
        )
        with torch.no_grad():
            trainer._task.trunk.inp.weight.add_(1e-3)
        with caplog.at_level(logging.WARNING, logger="finetune.trainer"):
            trainer._save_checkpoint("last", lean=True)
        assert _files(tmp_path / "run" / "last") == _FULL_LAYOUT
        assert any("full last/" in r.message for r in caplog.records)

    def test_switching_format_in_place_removes_stale_files(self, tmp_path: Path):
        from finetune.trainer import Trainer, checkpoint_format

        Task = _make_trunk_task_cls()
        train_loader, val_loader = _make_loaders(shuffle=False)
        trainer = Trainer(
            _make_cfg(epochs=1), task=Task(), train_loader=train_loader,
            val_loader=val_loader, ckpt_dir=tmp_path / "run",
        )
        last = tmp_path / "run" / "last"
        trainer._save_checkpoint("last", lean=False)
        assert _files(last) == _FULL_LAYOUT and checkpoint_format(last) == "full"
        trainer._save_checkpoint("last", lean=True)
        assert _files(last) == _LEAN_LAYOUT and checkpoint_format(last) == "lean"
        trainer._save_checkpoint("last", lean=False)
        assert _files(last) == _FULL_LAYOUT and checkpoint_format(last) == "full"

    def test_interrupted_or_ambiguous_dirs_are_refused(self, tmp_path: Path):
        from finetune.trainer import checkpoint_format

        interrupted = tmp_path / "interrupted"
        interrupted.mkdir()
        (interrupted / "trainable_state.safetensors").write_bytes(b"")
        with pytest.raises(RuntimeError, match="interrupted"):
            checkpoint_format(interrupted)
        ambiguous = tmp_path / "ambiguous"
        ambiguous.mkdir()
        (ambiguous / "lean_checkpoint.json").write_text("{}")
        (ambiguous / "model.safetensors").write_bytes(b"")
        with pytest.raises(RuntimeError, match="both"):
            checkpoint_format(ambiguous)

    def test_best_loads_like_the_evaluation_side(self, tmp_path: Path):
        """best/ loads both ways evaluation reads a checkpoint: a strict
        ``load_state_dict(load_file(model.safetensors))`` (evaluation/model_loading)
        and ``accelerator.load_state`` with a discard sink for the TrainState
        (evaluation/dense/encoders). A lean last/ is refused by the latter."""
        from accelerate import Accelerator
        from safetensors.torch import load_file

        Task = _make_trunk_task_cls()
        trainer, ckpt_dir, snaps, _ = _run_with_last_snapshots(tmp_path, Task, epochs=1)
        best = ckpt_dir / "best"
        best_state = load_file(str(best / "model.safetensors"))

        strict = Task()
        strict.load_state_dict(best_state)  # strict=True
        _assert_same_state(
            {k: v.detach() for k, v in strict.state_dict().items()}, best_state
        )

        class _Discard:
            def state_dict(self):
                return {}

            def load_state_dict(self, state):
                return None

        accelerator = Accelerator()
        task = accelerator.prepare(Task())
        accelerator.register_for_checkpointing(_Discard())
        accelerator.load_state(str(best))
        _assert_same_state(
            {k: v.detach() for k, v in accelerator.unwrap_model(task).state_dict().items()},
            best_state,
        )
        with pytest.raises(FileNotFoundError):
            accelerator.load_state(str(snaps[2]))

    def test_missing_config_key_raises(self, tmp_path: Path):
        from finetune.trainer import Trainer

        cfg = _make_cfg(epochs=1)
        del cfg["last_checkpoint_format"]
        train_loader, val_loader = _make_loaders()
        with pytest.raises(KeyError, match="last_checkpoint_format"):
            Trainer(
                cfg, task=_make_tiny_task_cls()(), train_loader=train_loader,
                val_loader=val_loader, ckpt_dir=tmp_path / "run",
            )


class TestTensorFingerprints:
    def test_match_and_mismatch(self, monkeypatch):
        import finetune.trainer as tr

        t = torch.randn(1000)
        ref = tr.tensor_fingerprints({"a": t})
        assert tr.fingerprint_mismatches(ref, tr.tensor_fingerprints({"a": t.clone()})) == []
        # A different reduction order (smaller chunks) stays within tolerance.
        monkeypatch.setattr(tr, "_FINGERPRINT_CHUNK", 7)
        assert tr.fingerprint_mismatches(ref, tr.tensor_fingerprints({"a": t})) == []
        changed = t.clone()
        changed[500] += 1e-3
        for other in (changed, t.flip(0), t.to(torch.bfloat16), t.reshape(10, 100)):
            assert tr.fingerprint_mismatches(ref, tr.tensor_fingerprints({"a": other})) == ["a"]
        assert tr.fingerprint_mismatches(ref, {}) == ["a"]
