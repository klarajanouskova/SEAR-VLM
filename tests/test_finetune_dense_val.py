"""Tests for the in-training-loop dev validation hook (``finetune.dense_val``).

CPU-only, model-free and data-free: the probe is driven with a duck-typed fake
encoder over a hand-written VG shard
and a synthetic SACo-Gold annotation JSON in ``tmp_path``. No SigLIP2 weights are
loaded and no pixels are decoded — the ``FeatureCache`` is stubbed out, so what is
exercised is the *plumbing*: the gate, the fail-fast, the metric-key shape, the
memoised loader, and ``run_benchmarks``' ``load`` injection.

The invariants under test are the ones that decide whether a run can be selected
on this metric at all:

- the block is **off by default**: no ``eval.dense_val`` (or ``enabled: false``,
  the off.yaml case) → ``{}`` and not a single dataset touched, so every config
  that predates the probe trains exactly as before;
- ``enabled: true`` with no benchmarks **raises** rather than quietly probing
  nothing (repo rule: no hidden defaults);
- metric names are ``val/dev/<prefix>/<metric>`` with the short, stable prefix —
  these strings are what ``monitor:`` points at, so a rename silently disables
  best-checkpoint selection;
- the annotation JSONs are parsed **once per run** (the memoised loader) while the
  metrics are recomputed at every eval — the whole cost argument for running the
  real benchmark in the loop;
- ``TaskResult.dataset_key`` carries the registry key, not the prose display label
  (``"Visual Genome (vg_val_VG_100K_2)"`` cannot be turned into a metric name).
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import evaluation.dense.runner as runner_mod  # noqa: E402
import finetune.dense_val as dense_val_mod  # noqa: E402
from evaluation.dense.config import validate_eval_config  # noqa: E402
from evaluation.dense.results import TaskResult  # noqa: E402
from evaluation.dense.runner import run_benchmarks  # noqa: E402
from evaluation.dense.samples import EvalSample, GTInstance  # noqa: E402
from evaluation.dense.visual_genome.schema import SHARD_VERSION  # noqa: E402
from finetune.dense_val import _DATASET_PREFIX, evaluate_dense_val  # noqa: E402
from finetune.tasks.base import TrainingTask  # noqa: E402

# Every region_recognition knob is explicit in the dense-bench validator.
_RR_TASK = {
    "source": "box", "mask_threshold": 0.25, "region_source": "gt", "match_iou": 0.5,
    "sam_mask_threshold": 0.5, "sam_score_threshold": 0.5, "sam_chunk_size": 32,
}


# --------------------------------------------------------------------------- #
# Fakes: an encoder with no model behind it, a cache with no pixels behind it.
# --------------------------------------------------------------------------- #

class _FakeEncoder:
    """Duck-typed dense encoder.

    Deterministic per-string embeddings, so scores are stable and reproducible;
    the *values* of the metrics are irrelevant here (they are covered by the
    per-task metric tests) — what matters is that the probe produces them, and how
    many times it recomputes them.
    """

    def __init__(self, name: str = "live", dim: int = 8):
        self.name = name
        self.dim = dim
        self.device = torch.device("cpu")
        self.image_size = 64
        self.patch_size = 16
        self.grid_size = 4
        self.n_region_pool = 0        # how often the forward path actually ran
        self.n_text = 0

    def _vec(self, key: str) -> torch.Tensor:
        g = torch.Generator().manual_seed(zlib.crc32(key.encode()) % (2**31))
        return torch.randn(self.dim, generator=g)

    def text_features(self, labels: list[str]) -> torch.Tensor:
        self.n_text += 1
        return torch.stack([self._vec(f"txt:{lab}") for lab in labels])

    def region_pool(self, tokens, pad, mask, image_idx) -> torch.Tensor:
        self.n_region_pool += 1
        return torch.stack([self._vec(f"reg:{i}") for i in range(int(pad.shape[0]))])

    def score(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        return img @ txt.T


class _StubCache:
    """FeatureCache stand-in: fixed tokens, no disk, no ViT (viz is off, so
    ``image()`` is never reached — make it loud if that ever changes)."""

    def __init__(self, *, pixel_cache=None):
        # Mirror FeatureCache's signature: run_benchmarks now threads a persistent
        # pixel_cache through so the dev probe skips the JPEG decode across evals.
        # The stub has no pixels, so it just accepts and ignores it.
        self._pixel_cache = pixel_cache

    def tokens(self, encoder, sample) -> torch.Tensor:
        return torch.zeros(1, encoder.grid_size ** 2, encoder.dim)

    def image(self, sample):
        raise AssertionError("dev-val must not decode images (viz_examples=0)")

    def token_blocks(self, encoder, samples, batch_size: int = 32):
        # Everything fits: one block, like an in-budget FeatureCache split.
        yield list(samples)

    def release_tokens(self, encoder, samples) -> None:
        pass


class _Accelerator:
    """Only ``.device`` and ``.autocast()`` are read (the probe is collective-free
    by design). ``autocast`` is a tracking context manager so a test can assert the
    probe's forwards run inside it — under ``mixed_precision: bf16`` the live backbone
    is bf16 and the eval pixels fp32, so an un-autocast'd forward dies with a dtype
    mismatch."""

    device = torch.device("cpu")

    def __init__(self):
        self.autocast_depth = 0     # >0 whenever we are inside the context
        self.autocast_entered = False

    def autocast(self):
        acc = self

        class _Ctx:
            def __enter__(self):
                acc.autocast_depth += 1
                acc.autocast_entered = True
                return self

            def __exit__(self, *exc):
                acc.autocast_depth -= 1
                return False

        return _Ctx()


def _no_pixels(monkeypatch) -> None:
    """Make the runner build the stub cache instead of the real FeatureCache."""
    monkeypatch.setattr(runner_mod, "FeatureCache", _StubCache)


def _stub_live_encoder(monkeypatch, encoder: _FakeEncoder) -> None:
    """``_live_encoder`` is the only place the probe touches the model."""
    monkeypatch.setattr(
        dense_val_mod, "_live_encoder",
        lambda adapter, scaler, device, *, label="live": encoder,
    )


# --------------------------------------------------------------------------- #
# Synthetic data: a VG shard (hand-written at the current SHARD_VERSION) and a
# SACo-Gold annotation JSON. Both are read straight off disk by the real loaders.
# --------------------------------------------------------------------------- #

def _write_vg_shard(data_root: Path) -> Path:
    shard = {
        "schema_version": SHARD_VERSION,
        "vocab": [
            {"synset": "man.n.01", "name": "man"},
            {"synset": "person.n.01", "name": "person"},
            {"synset": "tree.n.01", "name": "tree"},
        ],
        "images": [
            {
                "image_id": 1, "file": "VG_100K/1.jpg", "width": 100, "height": 100,
                "objects": [
                    {"synset": "man.n.01", "box": [0.0, 0.0, 0.5, 0.5],
                     "excluded": ["person.n.01"], "attributes": {"color": "red"}},
                    {"synset": "person.n.01", "box": [0.5, 0.5, 0.4, 0.4],
                     "excluded": ["man.n.01"], "attributes": {}},
                ],
                "negatives": ["tree.n.01"],
                "captions": [{"text": "a man", "box": [0.0, 0.0, 0.5, 0.5]},
                             {"text": "a person standing", "box": [0.5, 0.5, 0.4, 0.4]}],
            },
            {
                "image_id": 2, "file": "VG_100K/2.jpg", "width": 100, "height": 100,
                "objects": [
                    {"synset": "tree.n.01", "box": [0.1, 0.1, 0.6, 0.6],
                     "excluded": [], "attributes": {}},
                ],
                "negatives": ["man.n.01"],
                "captions": [],
            },
        ],
        "meta": {"folder": "VG_100K", "num_images": 2, "n_negatives": 20, "seed": 0},
    }
    out = data_root / "vg_val" / "vg_val_VG_100K_2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(shard))
    return out


def _write_saco(data_root: Path) -> None:
    """A two-image SACo-Gold ``metaclip_a`` drop: one positive + one hard negative
    prompt per image, boxes already normalised, no segmentation (source=box)."""
    coco = {
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 100, "height": 100, "text_input": "a cat"},
            {"id": 2, "file_name": "a.jpg", "width": 100, "height": 100, "text_input": "a unicorn"},
            {"id": 3, "file_name": "b.jpg", "width": 100, "height": 100, "text_input": "a dog"},
            {"id": 4, "file_name": "b.jpg", "width": 100, "height": 100, "text_input": "a spaceship"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "bbox": [0.0, 0.0, 0.5, 0.5], "iscrowd": 0},
            {"id": 2, "image_id": 3, "bbox": [0.2, 0.2, 0.6, 0.6], "iscrowd": 0},
        ],
    }
    ann_dir = data_root / "SACoGold" / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    (ann_dir / "gold_metaclip_merged_a_release_test.json").write_text(json.dumps(coco))


def _vg_entry(shard: Path, data_root: Path) -> dict:
    return {
        "dataset": "visual_genome",
        "shard": str(shard),
        "images_root": str(data_root / "visual_genome" / "images"),
        "limit": -1,
        "tasks": {"region_recognition": _RR_TASK},
    }


def _saco_entry() -> dict:
    return {
        "dataset": "saco_gold",
        "split": "metaclip_a",
        "max_negatives": 20,
        "limit": -1,
        "tasks": {"region_recognition": _RR_TASK},
    }


def _train_cfg(data_root: Path, dense_val: dict | None) -> OmegaConf:
    """A training config carved down to what the probe reads (``path``, ``seed``,
    ``eval.dense_val``)."""
    cfg: dict = {
        "path": {"data": str(data_root), "out": str(data_root / "out"),
                 "ckpt": str(data_root / "ckpt")},
        "seed": 0,
    }
    if dense_val is not None:
        cfg["eval"] = {"dense_val": dense_val}
    return OmegaConf.create(cfg)


@pytest.fixture()
def data_root(tmp_path) -> Path:
    _write_saco(tmp_path)
    _write_vg_shard(tmp_path)
    return tmp_path


# --------------------------------------------------------------------------- #
# 1. The gate: absent or disabled → a no-op, and nothing is loaded
# --------------------------------------------------------------------------- #

@pytest.fixture()
def loud_loader(monkeypatch):
    """Any dataset load / model touch in a disabled run is a bug — make it raise."""
    def boom(*a, **kw):
        raise AssertionError("dev-val is disabled: nothing may be loaded")

    monkeypatch.setattr(runner_mod, "_load_benchmark", boom)
    monkeypatch.setattr(dense_val_mod, "_live_encoder", boom)


def test_absent_block_is_a_noop(data_root, loud_loader):
    cfg = _train_cfg(data_root, None)
    assert evaluate_dense_val(None, None, cfg, _Accelerator(), cache={}) == {}


def test_empty_eval_block_is_a_noop(data_root, loud_loader):
    cfg = OmegaConf.create({"path": {"data": str(data_root)}, "seed": 0, "eval": {}})
    assert evaluate_dense_val(None, None, cfg, _Accelerator(), cache={}) == {}


def test_disabled_block_is_a_noop(data_root, loud_loader):
    """The off.yaml case — ``enabled: false``, benchmarks declared or not."""
    off = OmegaConf.load(_ROOT / "conf" / "eval" / "dense_val" / "off.yaml")
    cfg = _train_cfg(data_root, OmegaConf.to_container(off))
    assert evaluate_dense_val(None, None, cfg, _Accelerator(), cache={}) == {}
    # ...and a disabled block with a full benchmark list is still a no-op.
    cfg = _train_cfg(data_root, {"enabled": False, "benchmarks": [_saco_entry()]})
    assert evaluate_dense_val(None, None, cfg, _Accelerator(), cache={}) == {}


def test_a_noop_leaves_the_cache_untouched(data_root, loud_loader):
    cache: dict = {}
    evaluate_dense_val(None, None, _train_cfg(data_root, None), _Accelerator(), cache=cache)
    assert cache == {}


# --------------------------------------------------------------------------- #
# 2. enabled with no benchmarks → fail-fast (no hidden default)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("block", [
    {"enabled": True, "benchmarks": []},
    {"enabled": True},                       # key missing entirely
])
def test_enabled_without_benchmarks_raises(data_root, block):
    cfg = _train_cfg(data_root, block)
    with pytest.raises(ValueError, match="at least one dev benchmark"):
        evaluate_dense_val(None, None, cfg, _Accelerator(), cache={})


def test_enabled_with_an_invalid_benchmark_raises_before_any_forward(data_root, monkeypatch):
    """The shared dense-bench validator runs on the probe config, so a bad entry
    fails at the first eval instead of after an epoch of training."""
    enc = _FakeEncoder()
    _stub_live_encoder(monkeypatch, enc)
    _no_pixels(monkeypatch)
    bad = _saco_entry() | {"tasks": {"region_recognition": {k: v for k, v in _RR_TASK.items() if k != "mask_threshold"}}}  # no mask_threshold
    cfg = _train_cfg(data_root, {"enabled": True, "benchmarks": [bad]})
    with pytest.raises(ValueError, match="missing option"):
        evaluate_dense_val(None, None, cfg, _Accelerator(), cache={})
    assert enc.n_region_pool == 0


# --------------------------------------------------------------------------- #
# 3. Metric key shape: val/dev/<prefix>/<metric>, every value a float
# --------------------------------------------------------------------------- #

def test_metric_keys_are_prefixed_and_float(data_root, monkeypatch):
    enc = _FakeEncoder()
    _stub_live_encoder(monkeypatch, enc)
    _no_pixels(monkeypatch)
    shard = data_root / "vg_val" / "vg_val_VG_100K_2.json"
    cfg = _train_cfg(data_root, {
        "enabled": True,
        "benchmarks": [_saco_entry(), _vg_entry(shard, data_root)],
    })

    out = evaluate_dense_val(object(), object(), cfg, _Accelerator(), cache={})

    assert "val/dev/vg/box/region_top1" in out          # visual_genome -> vg
    assert "val/dev/saco/box/region_top1" in out        # saco_gold     -> saco
    assert out                                       # ...and nothing else got dropped
    for key, value in out.items():
        if key == "val/dev/mean":                    # the composite (see mean_of tests)
            continue
        parts = key.split("/")
        # val/dev/<dataset>[/<variant>]/<metric>; region tasks add the pooled geometry.
        assert parts[:2] == ["val", "dev"] and len(parts) in (4, 5), key
        assert parts[2] in set(_DATASET_PREFIX.values()), key
        assert isinstance(value, float), (key, type(value))
    # The dataset-key -> prefix map is what makes these names short and stable.
    assert _DATASET_PREFIX["visual_genome"] == "vg"
    assert _DATASET_PREFIX["saco_gold"] == "saco"
    # Both entries really ran through the encoder (2 VG images + 2 SACo images).
    assert enc.n_region_pool == 4


def test_probe_forwards_run_inside_autocast(data_root, monkeypatch):
    """Every encoder forward must happen inside ``accelerator.autocast()``.

    Regression: under ``mixed_precision: bf16`` the live backbone
    is bf16 while the eval pixels are fp32, so a forward outside autocast dies with
    "mat1 and mat2 must have the same dtype, but got BFloat16 and Float". The fake
    encoder asserts the context is active at the moment it is called.
    """
    acc = _Accelerator()

    class _AutocastAssertingEncoder(_FakeEncoder):
        def region_pool(self, tokens, pad, mask, image_idx):
            assert acc.autocast_depth > 0, "region_pool ran OUTSIDE accelerator.autocast()"
            return super().region_pool(tokens, pad, mask, image_idx)

    enc = _AutocastAssertingEncoder()
    _stub_live_encoder(monkeypatch, enc)
    _no_pixels(monkeypatch)
    cfg = _train_cfg(data_root, {"enabled": True, "benchmarks": [_saco_entry()]})

    out = evaluate_dense_val(object(), object(), cfg, acc, cache={})

    assert acc.autocast_entered          # the context was actually used
    assert acc.autocast_depth == 0       # ...and exited cleanly
    assert enc.n_region_pool > 0         # the asserting forward really ran
    assert out


def test_the_probe_never_renders_viz(data_root, monkeypatch):
    """viz_examples=0 — the probe runs inside a training loop; PIL overlays there
    are pure waste (and _StubCache.image() would raise if one were rendered)."""
    enc = _FakeEncoder()
    _stub_live_encoder(monkeypatch, enc)
    _no_pixels(monkeypatch)
    shard = data_root / "vg_val" / "vg_val_VG_100K_2.json"
    cfg = _train_cfg(data_root, {"enabled": True,
                                 "benchmarks": [_vg_entry(shard, data_root)]})
    assert evaluate_dense_val(object(), object(), cfg, _Accelerator(), cache={})


def _stub_results(monkeypatch, results: list[TaskResult]) -> None:
    """Drive only the result→metric-name flattening (``run_benchmarks`` is exercised
    for real above; here we need rows it cannot produce without a segmentation-
    capable encoder and GT masks)."""
    monkeypatch.setattr(runner_mod, "run_benchmarks", lambda *a, **kw: results)


def test_fanout_variants_do_not_overwrite_each_other(data_root, monkeypatch):
    """A task that fans out (for example seg ``modes``) returns one row per
    variant with the SAME metric names — the variant must be in the key, or the
    monitored value would be whichever row the YAML happened to list last."""
    _stub_live_encoder(monkeypatch, _FakeEncoder())
    _stub_results(monkeypatch, [
        TaskResult("zeroshot_segmentation", "SACo-Gold (metaclip_a)",
                   {"live": {"mIoU_heldout": 0.4}}, variant="perpatch",
                   dataset_key="saco_gold"),
        TaskResult("zeroshot_segmentation", "SACo-Gold (metaclip_a)",
                   {"live": {"mIoU_heldout": 0.6}}, variant="window3",
                   dataset_key="saco_gold"),
    ])
    cfg = _train_cfg(data_root, {"enabled": True, "benchmarks": [_saco_entry()]})
    out = evaluate_dense_val(object(), object(), cfg, _Accelerator(), cache={})
    assert out == {"val/dev/saco/perpatch/mIoU_heldout": 0.4,
                   "val/dev/saco/window3/mIoU_heldout": 0.6}


def test_a_colliding_metric_key_raises(data_root, monkeypatch):
    """Two entries of the same dataset (two SACo splits) share the `saco` prefix:
    one's numbers would land under the other's name. Fail rather than select a
    checkpoint on a silently blended metric."""
    _stub_live_encoder(monkeypatch, _FakeEncoder())
    _stub_results(monkeypatch, [
        TaskResult("region_recognition", "SACo-Gold (metaclip_a)",
                   {"live": {"region_top1": 0.4}}, dataset_key="saco_gold"),
        TaskResult("region_recognition", "SACo-Gold (wiki_common_a)",
                   {"live": {"region_top1": 0.6}}, dataset_key="saco_gold"),
    ])
    cfg = _train_cfg(data_root, {"enabled": True, "benchmarks": [_saco_entry()]})
    with pytest.raises(ValueError, match="duplicate metric key"):
        evaluate_dense_val(object(), object(), cfg, _Accelerator(), cache={})


def test_only_the_live_encoders_column_is_read(data_root, monkeypatch):
    """The probe scores exactly one column — a stray column (a reference encoder
    merged in by a task) must not leak into the training metrics."""
    _stub_live_encoder(monkeypatch, _FakeEncoder(name="live"))
    _stub_results(monkeypatch, [
        TaskResult("region_recognition", "Visual Genome (dev)",
                   {"live": {"region_top1": 0.5}, "owlv2_ref": {"region_top1": 0.9}},
                   dataset_key="visual_genome"),
    ])
    cfg = _train_cfg(data_root, {"enabled": True, "benchmarks": [_saco_entry()]})
    assert evaluate_dense_val(object(), object(), cfg, _Accelerator(), cache={}) == {
        "val/dev/vg/region_top1": 0.5,
    }


# --------------------------------------------------------------------------- #
# 4. The loader is memoised across evals (the perf contract)
# --------------------------------------------------------------------------- #

def test_dataset_is_loaded_once_per_run_but_metrics_are_recomputed(data_root, monkeypatch):
    enc = _FakeEncoder()
    _stub_live_encoder(monkeypatch, enc)
    _no_pixels(monkeypatch)

    loads: list[str] = []
    real_load = runner_mod._load_benchmark

    def counting_load(bench, root, *, default_limit, seed):
        loads.append(str(bench["dataset"]))
        return real_load(bench, root, default_limit=default_limit, seed=seed)

    monkeypatch.setattr(runner_mod, "_load_benchmark", counting_load)

    shard = data_root / "vg_val" / "vg_val_VG_100K_2.json"
    cfg = _train_cfg(data_root, {
        "enabled": True,
        "benchmarks": [_saco_entry(), _vg_entry(shard, data_root)],
    })
    cache: dict = {}

    first = evaluate_dense_val(object(), object(), cfg, _Accelerator(), cache=cache)
    after_first = enc.n_region_pool
    second = evaluate_dense_val(object(), object(), cfg, _Accelerator(), cache=cache)

    # The annotation JSONs are parsed ONCE per run (they cannot change mid-run)...
    assert loads == ["saco_gold", "visual_genome"]
    assert set(cache["samples"]) == {"saco_gold_metaclip_a",
                                     "visual_genome_vg_val_VG_100K_2"}
    # ...but every metric is recomputed against the *current* weights, which is the
    # entire point of the probe (a cached metric would be a constant).
    assert enc.n_region_pool == 2 * after_first > 0
    assert set(first) == set(second)


def test_a_fresh_cache_reloads(data_root, monkeypatch):
    """The memoisation is per-cache-dict (i.e. per task), not global state."""
    enc = _FakeEncoder()
    _stub_live_encoder(monkeypatch, enc)
    _no_pixels(monkeypatch)

    loads: list[str] = []
    real_load = runner_mod._load_benchmark
    monkeypatch.setattr(
        runner_mod, "_load_benchmark",
        lambda bench, root, *, default_limit, seed: (
            loads.append(str(bench["dataset"]))
            or real_load(bench, root, default_limit=default_limit, seed=seed)
        ),
    )
    cfg = _train_cfg(data_root, {"enabled": True, "benchmarks": [_saco_entry()]})
    evaluate_dense_val(object(), object(), cfg, _Accelerator(), cache={})
    evaluate_dense_val(object(), object(), cfg, _Accelerator(), cache={})
    assert loads == ["saco_gold", "saco_gold"]


# --------------------------------------------------------------------------- #
# 5. run_benchmarks(load=...) injection + dataset_key stamping
# --------------------------------------------------------------------------- #

def _one_box_sample(tmp_path: Path) -> EvalSample:
    return EvalSample(
        image_id=1, image_path=str(tmp_path / "nonexistent.jpg"), width=100, height=100,
        instances=[GTInstance(label="man", box_xywh_norm=(0.0, 0.0, 0.5, 0.5))],
        negative_labels=["tree"],
    )


def test_run_benchmarks_uses_the_injected_loader(tmp_path, monkeypatch):
    _no_pixels(monkeypatch)

    def never(*a, **kw):
        raise AssertionError("the default loader must not run when `load` is given")

    monkeypatch.setattr(runner_mod, "_load_benchmark", never)

    seen: list[tuple] = []
    samples = [_one_box_sample(tmp_path)]

    def load(bench, data_root, *, default_limit, seed):
        seen.append((str(bench["dataset"]), Path(data_root), default_limit, seed))
        return "Visual Genome (injected)", samples, ["man", "tree"]

    cfg = OmegaConf.create({
        "path": {"data": str(tmp_path)},
        "benchmarks": [{
            "dataset": "visual_genome", "shard": "/nonexistent/s.json",
            "images_root": "/nonexistent/images", "limit": 7,
            "tasks": {"region_recognition": _RR_TASK},
        }],
        "limit": -1, "seed": 3, "viz_examples": 0,
    })
    results = run_benchmarks(cfg, [_FakeEncoder()], load=load)

    assert seen == [("visual_genome", tmp_path, -1, 3)]   # signature of _load_benchmark
    assert len(results) == 1
    res = results[0]
    assert res.task == "region_recognition"
    # dataset_key is the REGISTRY key (metric names are built from it) — not the
    # prose display label the loader returned.
    assert res.dataset_key == "visual_genome"
    assert res.dataset == "Visual Genome (injected)"
    assert res.seconds >= 0.0
    assert set(res.metrics) == {"live"}


def test_run_benchmarks_default_loader_is_used_when_load_is_none(data_root, monkeypatch):
    _no_pixels(monkeypatch)
    calls: list[str] = []
    real_load = runner_mod._load_benchmark
    monkeypatch.setattr(
        runner_mod, "_load_benchmark",
        lambda bench, root, *, default_limit, seed: (
            calls.append(str(bench["dataset"]))
            or real_load(bench, root, default_limit=default_limit, seed=seed)
        ),
    )
    cfg = OmegaConf.create({
        "path": {"data": str(data_root)},
        "benchmarks": [_saco_entry()],
        "limit": -1, "seed": 0, "viz_examples": 0,
    })
    results = run_benchmarks(cfg, [_FakeEncoder()])
    assert calls == ["saco_gold"]
    assert [r.dataset_key for r in results] == ["saco_gold"]


# --------------------------------------------------------------------------- #
# 6. TrainingTask.dense_val_metrics — the gated hook
# --------------------------------------------------------------------------- #

class _StubTask(TrainingTask):
    """The smallest task that can carry the hook: an adapter, a scaler, a config."""

    def __init__(self, cfg):
        super().__init__()
        self.adapter = object()
        self.scaler = object()
        self._cfg = cfg

    @classmethod
    def from_config(cls, cfg, adapter):
        return cls(cfg)

    def forward(self, batch):
        raise NotImplementedError

    def evaluate(self, loader, accelerator):
        return {}


def test_dense_val_metrics_is_a_noop_without_a_config(monkeypatch):
    monkeypatch.setattr(dense_val_mod, "evaluate_dense_val",
                        lambda *a, **kw: pytest.fail("must not be called"))
    task = _StubTask(None)
    task._cfg = None
    assert task.dense_val_metrics(_Accelerator()) == {}


@pytest.mark.parametrize("block", [
    None,                                          # no eval.dense_val at all
    {"enabled": False, "benchmarks": []},          # off.yaml
])
def test_dense_val_metrics_is_gated_off(block, monkeypatch, tmp_path):
    monkeypatch.setattr(dense_val_mod, "evaluate_dense_val",
                        lambda *a, **kw: pytest.fail("must not be called"))
    task = _StubTask(_train_cfg(tmp_path, block))
    assert task.dense_val_metrics(_Accelerator()) == {}


def test_dense_val_metrics_delegates_with_the_live_adapter_and_a_persisted_cache(
    monkeypatch, tmp_path,
):
    calls: list[dict] = []

    def spy(adapter, scaler, cfg, accelerator, *, cache):
        calls.append({"adapter": adapter, "scaler": scaler, "cfg": cfg,
                      "accelerator": accelerator, "cache": cache})
        cache["samples"] = {"saco_gold_metaclip_a": "loaded"}   # what the real one caches
        return {"val/dev/saco/box/region_top1": 0.5}

    monkeypatch.setattr(dense_val_mod, "evaluate_dense_val", spy)

    cfg = _train_cfg(tmp_path, {"enabled": True, "benchmarks": [_saco_entry()]})
    task = _StubTask(cfg)
    accel = _Accelerator()

    assert task.dense_val_metrics(accel) == {"val/dev/saco/box/region_top1": 0.5}
    assert task.dense_val_metrics(accel) == {"val/dev/saco/box/region_top1": 0.5}

    assert len(calls) == 2
    for call in calls:
        assert call["adapter"] is task.adapter        # the LIVE weights, no ckpt round-trip
        assert call["scaler"] is task.scaler          # ...and the run's own calibration
        assert call["cfg"] is cfg
        assert call["accelerator"] is accel
    # The cache dict is created once and handed back on every eval, so the samples
    # loaded at eval #1 are still there at eval #2 (this is the memoisation contract
    # the loader above relies on).
    assert calls[0]["cache"] is calls[1]["cache"] is task._dense_val_cache
    assert calls[1]["cache"] == {"samples": {"saco_gold_metaclip_a": "loaded"}}


# --------------------------------------------------------------------------- #
# 7. The shipped configs
# --------------------------------------------------------------------------- #

def _compose_dense_val(name: str):
    """Compose ``conf/eval/dense_val/<name>.yaml`` exactly where a finetune config
    mounts it (``/eval/dense_val@eval.dense_val``) → the ``eval.dense_val`` block
    ``evaluate_dense_val`` reads. ``path`` is supplied for the ``${path.data}``
    interpolations in the VG entry."""
    with initialize_config_dir(version_base=None, config_dir=str(_ROOT / "conf")):
        cfg = compose(config_name=f"eval/dense_val/{name}",
                      overrides=["+path.data=/data", "+path.out=/out", "+path.ckpt=/ckpt"])
    return cfg.eval.dense_val


def test_default_yaml_composes_and_validates():
    cfg = _compose_dense_val("default")
    assert cfg.enabled is True
    assert len(cfg.benchmarks) >= 1

    # Same validation finetune/dense_val.py runs on the probe config: `encoders` is
    # a dense-bench-only requirement (the probe supplies the live model), so stub it.
    probe = OmegaConf.create({
        "benchmarks": OmegaConf.to_container(cfg.benchmarks, resolve=True),
        "encoders": {"base": ["live"], "finetuned": []},
    })
    validate_eval_config(probe)

    datasets = {str(b["dataset"]) for b in probe.benchmarks}
    assert datasets <= set(_DATASET_PREFIX), (
        f"{datasets - set(_DATASET_PREFIX)} has no metric prefix — its metrics would "
        "be named val/dev/<raw_registry_key>/*"
    )
    # VG has no masks: a mask source here would be silently box-conditioned.
    for bench in probe.benchmarks:
        if str(bench["dataset"]) == "visual_genome":
            for opts in bench["tasks"].values():
                assert str((opts or {}).get("source", "box")) == "box"


def test_off_yaml_is_disabled():
    cfg = _compose_dense_val("off")
    assert cfg.enabled is False
    assert list(cfg.benchmarks) == []


# --------------------------------------------------------------------------- #
# Composite selection metric (mean_of -> val/dev/mean)
# --------------------------------------------------------------------------- #

def test_mean_of_emits_the_composite(data_root, monkeypatch):
    """val/dev/mean = unweighted mean of the listed keys — the single monitor key
    that selects on BOTH dev sets (SACo metaclip_a and the VG shard) at once."""
    enc = _FakeEncoder()
    _stub_live_encoder(monkeypatch, enc)
    _no_pixels(monkeypatch)
    shard = data_root / "vg_val" / "vg_val_VG_100K_2.json"
    cfg = _train_cfg(data_root, {
        "enabled": True,
        "benchmarks": [_saco_entry(), _vg_entry(shard, data_root)],
        "mean_of": ["val/dev/saco/box/region_top1", "val/dev/vg/box/region_top1"],
    })

    out = evaluate_dense_val(object(), object(), cfg, _Accelerator(), cache={})

    assert "val/dev/mean" in out
    expected = (out["val/dev/saco/box/region_top1"] + out["val/dev/vg/box/region_top1"]) / 2
    assert abs(out["val/dev/mean"] - expected) < 1e-9


def test_mean_of_fails_fast_on_a_missing_key(data_root, monkeypatch):
    """A typo'd mean_of entry must raise, not silently shrink the mean — otherwise
    checkpoints get selected on a different metric than the config claims."""
    import pytest

    enc = _FakeEncoder()
    _stub_live_encoder(monkeypatch, enc)
    _no_pixels(monkeypatch)
    cfg = _train_cfg(data_root, {
        "enabled": True,
        "benchmarks": [_saco_entry()],
        "mean_of": ["val/dev/saco/box/region_top1", "val/dev/vg/box/region_top1"],  # no VG entry!
    })

    with pytest.raises(KeyError, match="mean_of"):
        evaluate_dense_val(object(), object(), cfg, _Accelerator(), cache={})


def test_mean_of_nested_groups_are_dataset_balanced(data_root, monkeypatch):
    """A list entry is averaged FIRST and contributes one value to the outer mean —
    mean(saco, mean(vg_reg, vg_attr, vg_cap)) weights the two datasets equally
    instead of letting VG's three probes outvote SACo 3:1."""
    enc = _FakeEncoder()
    _stub_live_encoder(monkeypatch, enc)
    _no_pixels(monkeypatch)
    shard = data_root / "vg_val" / "vg_val_VG_100K_2.json"
    vg = _vg_entry(shard, data_root)
    # the balanced mean needs all three VG probes to produce their keys
    vg["tasks"] = {
        "region_recognition": _RR_TASK,
        "attribute_recognition": {"families": ["color", "material"],
                                  "template": "a {attr} {noun}"},
        "region_caption": {},
    }
    cfg = _train_cfg(data_root, {
        "enabled": True,
        "benchmarks": [_saco_entry(), vg],
        "mean_of": [
            "val/dev/saco/box/region_top1",
            ["val/dev/vg/box/region_top1", "val/dev/vg/attr_top1",
             "val/dev/vg/caption_i2t_top1"],
        ],
    })

    out = evaluate_dense_val(object(), object(), cfg, _Accelerator(), cache={})

    vg = (out["val/dev/vg/box/region_top1"] + out["val/dev/vg/attr_top1"]
          + out["val/dev/vg/caption_i2t_top1"]) / 3
    expected = (out["val/dev/saco/box/region_top1"] + vg) / 2
    assert abs(out["val/dev/mean"] - expected) < 1e-9


def test_mean_of_rejects_an_empty_group(data_root, monkeypatch):
    import pytest

    enc = _FakeEncoder()
    _stub_live_encoder(monkeypatch, enc)
    _no_pixels(monkeypatch)
    cfg = _train_cfg(data_root, {
        "enabled": True,
        "benchmarks": [_saco_entry()],
        "mean_of": ["val/dev/saco/box/region_top1", []],   # empty group = config bug
    })

    with pytest.raises(ValueError, match="empty group"):
        evaluate_dense_val(object(), object(), cfg, _Accelerator(), cache={})
