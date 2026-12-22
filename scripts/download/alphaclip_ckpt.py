"""Download a released Alpha-CLIP full-finetune checkpoint.

Fetches the ``.pth`` for the selected variant (see
``models.alphaclip.AlphaCLIP._VARIANTS``) from Google Drive into
``<path.ckpt>/alphaclip/`` — the location the :class:`~models.alphaclip.AlphaCLIP`
wrapper resolves. The base OpenAI-CLIP weights (text tower) are fetched lazily by
the wrapper on first load, so this only handles the alpha checkpoint.

    python scripts/download/alphaclip_ckpt.py variant=l14_336
    python scripts/download/alphaclip_ckpt.py variant=l14 force=true

OpenXLab mirrors exist too; this script uses Google Drive (via gdown).
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig

from util.path_config import setup


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="download/alphaclip")
def main(cfg: DictConfig) -> None:
    setup(cfg, _PROJECT_ROOT)

    import gdown

    from models.alphaclip import AlphaCLIP

    variant = str(cfg.variant)
    if variant not in AlphaCLIP._VARIANTS:
        raise ValueError(
            f"Unknown variant {variant!r}; choose from {sorted(AlphaCLIP._VARIANTS)}."
        )
    spec = AlphaCLIP._VARIANTS[variant]

    dest_dir = Path(cfg.path.ckpt) / "alphaclip"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / spec["ckpt_filename"]

    if dest.is_file() and not bool(cfg.get("force", False)):
        print(f"[alphaclip] already present: {dest} ({dest.stat().st_size / 1e9:.2f} GB)")
        return

    print(f"[alphaclip] downloading {variant} -> {dest} (gdrive id={spec['gdrive_id']})")
    gdown.download(id=spec["gdrive_id"], output=str(dest), quiet=False)
    print(f"[alphaclip] done: {dest} ({dest.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
