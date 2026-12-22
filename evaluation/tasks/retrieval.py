"""Image-text retrieval (the ``retrieval`` task kind the runner had reserved).

Both directions over one similarity matrix:

- **i2t** — given an image, rank every caption; a hit if ANY of that image's own
  captions lands in the top-k (the standard COCO protocol, ~5 captions/image).
- **t2i** — given a caption, rank every image; a hit if its own image is top-k.

This is an IMAGE-LEVEL task and deliberately so: it is the control for the region
finetunes. Region pooling trains the MAP head to isolate a sub-region, and the
question this answers is whether that costs the model its global image-text
alignment — the retrieval analogue of the ImageNet-A robustness column.

Ranking is cosine (both sides L2-normalised); the learned scale/bias are a
monotone transform and cannot change an ordering, so recall is unaffected by
calibration.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from PIL import Image
from torch.utils.data import Dataset

from datasets.utils import make_dataloader
from evaluation.tasks.base import EvalTask, make_result


class _ImageOnly(Dataset):
    """Paths -> transformed pixels (retrieval has no labels to collate)."""

    def __init__(self, paths: list[str], transform):
        self.paths, self.transform = paths, transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB"))


def _collate_images(batch):
    """Stack image-only samples. Module-level (not a lambda) so DataLoader workers
    can pickle it; make_dataloader otherwise DEFAULTS to collate_image_label, which
    expects (image, label) tuples and fails on a bare tensor."""
    return torch.stack(batch)


def _recall_at_k(ranks: torch.Tensor, ks=(1, 5, 10)) -> dict[str, float]:
    """``ranks`` = 0-based rank of the correct item per query."""
    n = max(1, ranks.numel())
    return {f"r@{k}": float((ranks < k).sum()) / n * 100.0 for k in ks}


class RetrievalEval(EvalTask):
    """COCO-style image-text retrieval; metrics ``i2t/r@k`` and ``t2i/r@k``."""

    name = "retrieval"
    OPTION_KEYS = frozenset({"ks", "text_batch_size"})
    SUPPORTS_PREDICTIONS = False        # queries are captions, not images

    def supports(self, model) -> bool:
        return hasattr(model, "encode_images") and hasattr(model, "encode_texts")

    def run(self, model, ds_name: str, spec: DictConfig, cfg: DictConfig,
            *, records: list | None = None) -> dict:
        from evaluation.retrieval.coco import load_coco_retrieval
        from pathlib import Path

        opts = {k: v for k, v in dict(spec.tasks[self.name] or {}).items()
                if k not in ("metrics", "metrics_extra")}
        ks = tuple(int(k) for k in opts.get("ks", (1, 5, 10)))
        txt_bs = int(opts.get("text_batch_size", 256))

        paths, captions, cap2img = load_coco_retrieval(
            Path(cfg.path.data) / "COCO", split=str(spec.split),
            year=int(spec.year), limit=int(cfg.limit) if int(cfg.limit) > 0 else -1,
            seed=int(cfg.seed),
        )

        loader = make_dataloader(
            _ImageOnly(paths, model.transform), batch_size=int(cfg.eval_batch_size),
            shuffle=False, num_workers=int(cfg.num_workers), drop_last=False,
            collate_fn=_collate_images,
        )
        img = torch.cat([F.normalize(model.encode_images(b).float(), dim=-1).cpu()
                         for b in loader])                       # (N, D)
        txt = torch.cat([F.normalize(
            model.encode_texts(captions[i:i + txt_bs]).float(), dim=-1).cpu()
            for i in range(0, len(captions), txt_bs)])            # (M, D)

        sim = img @ txt.T                                         # (N, M)
        owner = torch.tensor(cap2img)

        # i2t: rank of the BEST-ranked caption belonging to this image.
        order = sim.argsort(dim=1, descending=True)               # (N, M)
        is_own = owner[order] == torch.arange(sim.shape[0]).unsqueeze(1)
        i2t_ranks = is_own.float().argmax(dim=1)                  # first own caption
        # t2i: rank of the caption's own image among all images.
        t_order = sim.T.argsort(dim=1, descending=True)            # (M, N)
        t2i_ranks = (t_order == owner.unsqueeze(1)).float().argmax(dim=1)

        metrics = {f"i2t/{k}": v for k, v in _recall_at_k(i2t_ranks, ks).items()}
        metrics |= {f"t2i/{k}": v for k, v in _recall_at_k(t2i_ranks, ks).items()}
        metrics["n_images"] = float(len(paths))
        metrics["n_captions"] = float(len(captions))

        return make_result(self, ds_name, model, spec, cfg, n_images=len(paths),
                           score_space="cosine", metrics=metrics)
