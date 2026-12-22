"""Per-image prediction store — top-k scores + target per image, with full model
provenance, so a completed eval can be re-scored on any subset, have its metrics
recomputed, or be visualized WITHOUT re-running the model.

Written alongside the aggregated result of every eval system::

    <out_dir>/predictions.jsonl       one JSON record per image (see PredictionRecord)
    <out_dir>/predictions_meta.json   provenance: model fingerprint, config fp, git, vocab

WHY top-k (not full scores): configurable ``topk`` bounds the store size while
still supporting subset eval, top-k / accuracy-style metric recompute, and viz.
Metrics that need every class score (full threshold sweeps) are NOT reconstructible
from a top-k store — raise ``topk`` toward the vocab size for those, or keep
scoring from the model.

REUSE / FRESH: a store is reused (the model forward skipped, metrics recomputed
from disk) only when its ``predictions_meta.json`` fingerprint matches the current
run — SAME model (down to a checkpoint content hash), config, dataset, split,
limit, and topk — AND ``fresh`` is false. ``fresh=true`` always re-runs and
overwrites. A mismatch is a recompute, never a wrong reuse.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from util.git_provenance import git_provenance

logger = logging.getLogger(__name__)

#: Bump when the record / meta layout changes incompatibly.
PREDICTIONS_SCHEMA_VERSION = 1

PREDICTIONS_JSONL = "predictions.jsonl"
PREDICTIONS_META = "predictions_meta.json"

# Weight-file suffixes hashed for a checkpoint's content identity.
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")


# --------------------------------------------------------------------------- #
# Per-image record
# --------------------------------------------------------------------------- #

@dataclass
class PredictionRecord:
    """One image's prediction. ``topk_idx`` indexes the vocab (global class names
    in the meta) or ``candidates`` when this image has its own candidate set.

    ``target`` is the gold label index (single-label) or the list of positive
    indices (multilabel); ``n_candidates`` is the size of the full score space so
    a reader knows how truncated the top-k is.
    """

    id: str
    topk_idx: list[int]
    topk_score: list[float]
    target: int | list[int]
    n_candidates: int
    candidates: list[str] | None = None   # per-image vocab; None -> use meta.vocab
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict:
        d = {
            "id": self.id,
            "topk_idx": self.topk_idx,
            "topk_score": [round(float(s), 6) for s in self.topk_score],
            "target": self.target,
            "n_candidates": int(self.n_candidates),
        }
        if self.candidates is not None:
            d["candidates"] = self.candidates
        if self.extra:
            d["extra"] = self.extra
        return d

    @classmethod
    def from_json(cls, d: dict) -> "PredictionRecord":
        return cls(
            id=str(d["id"]),
            topk_idx=[int(i) for i in d["topk_idx"]],
            topk_score=[float(s) for s in d["topk_score"]],
            target=d["target"],
            n_candidates=int(d["n_candidates"]),
            candidates=d.get("candidates"),
            extra=d.get("extra", {}),
        )


def topk_record(
    image_id: str,
    scores: torch.Tensor,
    target: int | list[int],
    *,
    topk: int,
    candidates: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> PredictionRecord:
    """Build a :class:`PredictionRecord` from one image's ``(C,)`` score vector,
    keeping the ``topk`` highest (fewer if ``C < topk``)."""
    scores = scores.detach().flatten().float().cpu()
    n = int(scores.numel())
    k = min(int(topk), n)
    vals, idx = torch.topk(scores, k, largest=True, sorted=True)
    return PredictionRecord(
        id=str(image_id),
        topk_idx=[int(i) for i in idx.tolist()],
        topk_score=[float(v) for v in vals.tolist()],
        target=target,
        n_candidates=n,
        candidates=candidates,
        extra=extra or {},
    )


# --------------------------------------------------------------------------- #
# Model provenance / fingerprint
# --------------------------------------------------------------------------- #

def _sha256_file(path: Path, *, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _checkpoint_manifest(ckpt_dir: Path, *, content_hash: bool) -> list[dict]:
    """One entry per weight file: name, size, mtime, and (optionally) sha256.

    ``content_hash`` gates the sha256 (a full read — seconds for a ViT-L). Size +
    mtime alone already identify a checkpoint in practice; the sha256 makes it
    tamper-evident and is what the reuse check compares on.
    """
    files = sorted(
        p for p in ckpt_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in _WEIGHT_SUFFIXES
    )
    manifest = []
    for p in files:
        st = p.stat()
        entry = {"name": str(p.relative_to(ckpt_dir)), "size": st.st_size,
                 "mtime_ns": st.st_mtime_ns}
        if content_hash:
            entry["sha256"] = _sha256_file(p)
        manifest.append(entry)
    return manifest


def model_fingerprint(
    *,
    label: str,
    kind: str,
    backbone: str | None = None,
    recipe: str | None = None,
    ckpt_dir: str | Path | None = None,
    content_hash: bool = True,
    extra: dict[str, Any] | None = None,
) -> dict:
    """Fully-identifying model descriptor + a stable ``hash`` digest.

    The digest folds in backbone / recipe and, for a checkpoint, the weight-file
    manifest (sha256 when ``content_hash``). It is what :func:`PredictionsStore`'s
    reuse check compares — two runs reuse a store only when their digests match.
    """
    ckpt_files = None
    if ckpt_dir is not None:
        cd = Path(ckpt_dir)
        if cd.is_dir():
            ckpt_files = _checkpoint_manifest(cd, content_hash=content_hash)
        else:
            logger.warning("model_fingerprint: ckpt_dir %s is not a directory", cd)
    desc = {
        "label": label,
        "kind": kind,
        "backbone": backbone,
        "recipe": recipe,
        "ckpt_dir": None if ckpt_dir is None else str(Path(ckpt_dir).resolve()),
        "ckpt_files": ckpt_files,
        "extra": extra or {},
    }
    # The digest deliberately EXCLUDES the absolute ckpt_dir path (a run moved to
    # a new dir with identical weights is the same model) and includes the content
    # manifest (name/size/mtime/sha256) instead.
    digest_src = {
        "kind": kind, "backbone": backbone, "recipe": recipe,
        "ckpt_files": ckpt_files, "extra": desc["extra"],
    }
    desc["hash"] = stable_hash(digest_src)
    return desc


def stable_hash(obj: Any) -> str:
    """A deterministic sha256 over a JSON-canonicalised object (sorted keys)."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Store meta + IO
# --------------------------------------------------------------------------- #

@dataclass
class PredictionsMeta:
    """Everything needed to (a) know what produced a store and (b) decide whether
    it may be reused for the current run. Serialised to ``predictions_meta.json``."""

    kind: str                  # "task_based" | "dense_bench"
    task: str
    dataset: str
    split: str
    model: dict                # model_fingerprint(...)
    topk: int
    n_candidates: int          # global vocab size (0 when per-image candidates)
    target_kind: str = "single"  # "single" (one gold class) | "multi" (a positive set)
    limit: int = 0
    seed: int = 0
    n_records: int = 0
    vocab: list[str] | None = None
    config_fingerprint: str = ""
    git: dict = field(default_factory=dict)
    created_utc: str = ""
    schema_version: int = PREDICTIONS_SCHEMA_VERSION

    def reuse_key(self) -> dict:
        """The subset of fields that must match for a store to be reusable — the
        model digest + what was scored (task/dataset/split/limit/seed/topk/config).
        Excludes volatile bookkeeping (timestamp, n_records, git)."""
        return {
            "schema_version": self.schema_version,
            "kind": self.kind, "task": self.task, "dataset": self.dataset,
            "split": self.split, "limit": self.limit, "seed": self.seed,
            "topk": self.topk, "model_hash": self.model.get("hash"),
            "config_fingerprint": self.config_fingerprint,
        }

    def to_json(self) -> dict:
        return {
            "schema_version": self.schema_version, "kind": self.kind,
            "task": self.task, "dataset": self.dataset, "split": self.split,
            "limit": self.limit, "seed": self.seed, "topk": self.topk,
            "n_candidates": self.n_candidates, "target_kind": self.target_kind,
            "n_records": self.n_records, "vocab": self.vocab, "model": self.model,
            "config_fingerprint": self.config_fingerprint, "git": self.git,
            "created_utc": self.created_utc,
        }

    @classmethod
    def from_json(cls, d: dict) -> "PredictionsMeta":
        return cls(
            kind=d["kind"], task=d["task"], dataset=d["dataset"], split=d["split"],
            model=d["model"], topk=int(d["topk"]), n_candidates=int(d["n_candidates"]),
            target_kind=d.get("target_kind", "single"),
            limit=int(d.get("limit", 0)), seed=int(d.get("seed", 0)),
            n_records=int(d.get("n_records", 0)), vocab=d.get("vocab"),
            config_fingerprint=d.get("config_fingerprint", ""), git=d.get("git", {}),
            created_utc=d.get("created_utc", ""),
            schema_version=int(d.get("schema_version", PREDICTIONS_SCHEMA_VERSION)),
        )


class PredictionsStore:
    """Read/write the ``predictions.jsonl`` + ``predictions_meta.json`` pair under
    one output directory."""

    def __init__(self, out_dir: str | Path):
        self.out_dir = Path(out_dir)
        self.jsonl_path = self.out_dir / PREDICTIONS_JSONL
        self.meta_path = self.out_dir / PREDICTIONS_META

    def exists(self) -> bool:
        return self.jsonl_path.exists() and self.meta_path.exists()

    def write(self, records: list[PredictionRecord], meta: PredictionsMeta,
              *, created_utc: str = "") -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        meta.n_records = len(records)
        meta.created_utc = created_utc or meta.created_utc or _utc_now()
        if not meta.git:
            meta.git = git_provenance()
        body = "\n".join(json.dumps(r.to_json()) for r in records)
        self.jsonl_path.write_text(f"{body}\n" if records else "", encoding="utf-8")
        self.meta_path.write_text(json.dumps(meta.to_json(), indent=2), encoding="utf-8")
        logger.info("wrote %d predictions to %s", len(records), self.jsonl_path)
        return self.jsonl_path

    def load_meta(self) -> PredictionsMeta:
        return PredictionsMeta.from_json(json.loads(self.meta_path.read_text()))

    def load(self) -> tuple[list[PredictionRecord], PredictionsMeta]:
        meta = self.load_meta()
        records = [
            PredictionRecord.from_json(json.loads(line))
            for line in self.jsonl_path.read_text().splitlines() if line.strip()
        ]
        return records, meta

    def reusable_for(self, meta: PredictionsMeta, *, fresh: bool) -> bool:
        """True when an existing store may stand in for a fresh model run: it
        exists, ``fresh`` is off, and its reuse key matches ``meta``'s."""
        if fresh or not self.exists():
            return False
        try:
            stored = self.load_meta()
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("predictions: ignoring unreadable meta %s (%s)", self.meta_path, exc)
            return False
        match = stored.reuse_key() == meta.reuse_key()
        if not match:
            logger.info("predictions: store at %s does not match this run — recomputing",
                        self.out_dir)
        return match


# --------------------------------------------------------------------------- #
# Recompute helpers — turn a stored top-k back into score/target tensors so the
# ordinary metric objects can be re-run without the model.
# --------------------------------------------------------------------------- #

def is_lossless(meta: PredictionsMeta) -> bool:
    """A top-k store is lossless (reconstruction reproduces every class score)
    exactly when ``topk`` covered the whole candidate space."""
    return meta.n_candidates > 0 and meta.topk >= meta.n_candidates


def reconstruct_scores(
    records: list[PredictionRecord], n_candidates: int, *, fill: float = -1e30,
) -> torch.Tensor:
    """``(N, n_candidates)`` score matrix from a global-vocab top-k store: each
    row's stored ``topk_idx`` positions carry their score, the rest ``fill``.

    Exact only when the store is lossless (``topk >= n_candidates``); otherwise
    the un-stored positions read ``fill``, so only rank / top-k metrics stay
    correct. Raises on a per-image-candidates store (``n_candidates`` varies) —
    those are recomputed through their own path.
    """
    scores = torch.full((len(records), n_candidates), fill, dtype=torch.float32)
    for r, rec in enumerate(records):
        if rec.candidates is not None:
            raise ValueError(
                "reconstruct_scores: record has per-image candidates; use the "
                "per-image recompute path instead of the global-vocab one."
            )
        idx = torch.tensor(rec.topk_idx, dtype=torch.long)
        scores[r, idx] = torch.tensor(rec.topk_score, dtype=torch.float32)
    return scores


def targets_multihot(records: list[PredictionRecord], n_candidates: int) -> torch.Tensor:
    """``(N, n_candidates)`` bool multi-hot from records whose ``target`` is a list
    of positive indices (multilabel)."""
    t = torch.zeros((len(records), n_candidates), dtype=torch.bool)
    for r, rec in enumerate(records):
        pos = rec.target if isinstance(rec.target, list) else [rec.target]
        if pos:
            t[r, torch.tensor(pos, dtype=torch.long)] = True
    return t


def targets_int(records: list[PredictionRecord]) -> torch.Tensor:
    """``(N,)`` long from records whose ``target`` is a single class index."""
    return torch.tensor(
        [int(rec.target if not isinstance(rec.target, list) else rec.target[0])
         for rec in records],
        dtype=torch.long,
    )


def select_by_ids(
    records: list[PredictionRecord], ids: list[str] | set[str],
) -> list[PredictionRecord]:
    """The subset of ``records`` whose ``id`` is in ``ids`` — the fast-subset-eval
    primitive. Preserves store order; unknown ids are ignored."""
    want = set(ids)
    return [r for r in records if r.id in want]
