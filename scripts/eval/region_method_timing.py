"""Wall-clock + peak-memory scaling of region-embedding methods vs R regions/image.

Times the four region-embedding families of the paper's comparison in their
BATCHED / efficient form (all R regions of an image processed together, input
preprocessing excluded), so the numbers reflect the methods' intrinsic cost
structure rather than per-region Python loops:

- ``ours_maskpool``   — one SigLIP2-L/16@384 trunk forward per image + MAP-head
                        attention pooling over R patch bags (also reports the
                        forward-only and pool-only splits).
- ``crop_siglip2``    — R box crops re-encoded as ONE batched SigLIP2-L forward.
- ``crop_clip336``    — R box crops re-encoded as ONE batched CLIP-L/14@336
                        forward. Also serves as the "efficient Alpha-CLIP"
                        proxy: an alpha-conditioned forward costs the same as a
                        plain forward + one extra patch-embed conv.
- ``alphaclip``       — R (image, alpha-mask) pairs as ONE batched forward
                        through vendored Alpha-CLIP L/14@336 (NB its vendored
                        attention is manual bmm, not fused SDPA — slower than
                        an optimal implementation; hence the proxy row above).
- ``mask_inversion_fast``    — MaskInversion on CLIP-L@336, K=10, with the
                        paper's exact §3.3 gradient decomposition (their fast
                        mode): capture + per-capture linearisation + K
                        first-order contraction steps over R masks jointly.
- ``mask_inversion_vanilla`` — same, vanilla mode: K double-backward steps
                        through the captured graph (the released default).

Everything runs fp32 (uniform across methods; Alpha-CLIP ships fp32 weights and
MaskInversion needs autograd). Regions are R random boxes on one synthetic
640x480 image — timing does not depend on pixel content.

    python scripts/eval/region_method_timing.py
    python scripts/eval/region_method_timing.py 'r_sweep=[1,4]' repeats=1

Config: ``conf/eval/region_method_timing.yaml``. Writes
``<report root>/<user>/<out_subdir>/timing_<gpu>.json`` and prints a table.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig, OmegaConf

from util.path_config import setup


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _timed(fn, repeats: int) -> dict:
    """Warm-up once, then median wall time over ``repeats`` runs + CUDA peak MB."""
    import torch

    fn()  # warm-up (also triggers lazy kernels / autotune)
    _sync()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        _sync()
        t0 = time.perf_counter()
        fn()
        _sync()
        times.append(time.perf_counter() - t0)
    peak = (torch.cuda.max_memory_allocated() / 2**20
            if torch.cuda.is_available() else None)
    return {
        "s_med": round(statistics.median(times), 4),
        "s_all": [round(t, 4) for t in times],
        "peak_mb": round(peak) if peak is not None else None,
    }


def _random_boxes(rng, width: int, height: int, n: int) -> list[tuple[int, int, int, int]]:
    """n random boxes, 10-60% of each image side, fully inside the frame."""
    boxes = []
    for _ in range(n):
        w = int(rng.uniform(0.1, 0.6) * width)
        h = int(rng.uniform(0.1, 0.6) * height)
        x1 = int(rng.uniform(0, width - w))
        y1 = int(rng.uniform(0, height - h))
        boxes.append((x1, y1, x1 + w, y1 + h))
    return boxes


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="eval/region_method_timing")
def main(cfg: DictConfig) -> None:
    setup(cfg, _PROJECT_ROOT)

    import numpy as np
    import torch
    from PIL import Image

    from datasets.transforms import build_eval_transform_for_vlm
    from evaluation.dense.geometry import indices_to_bags
    from maskinversion.inversion import MaskInversionConfig, run_mask_inversion
    from maskinversion.legrad import ClipLeGrad
    from models import load_model
    from models.finetune_adapter import build_finetune_adapter
    from regions.patch_mapping import mask_to_patch_indices
    from util.path_config import report_out_dir

    device = torch.device(str(cfg.models.device) if torch.cuda.is_available() else "cpu")
    r_sweep = [int(r) for r in cfg.r_sweep]
    repeats = int(cfg.repeats)
    methods = list(cfg.methods)
    r_max = max(r_sweep)
    rng = np.random.default_rng(int(cfg.seed))

    # One synthetic image + R_max shared boxes/masks (pixel content is irrelevant
    # to timing; identical regions across methods keep the comparison aligned).
    width, height = 640, 480
    image = Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8))
    boxes = _random_boxes(rng, width, height, r_max)
    pixel_masks = np.zeros((r_max, height, width), dtype=np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        pixel_masks[i, y1:y2, x1:x2] = 1.0

    results: dict[str, dict] = {}
    env_info = {
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
        "torch": torch.__version__,
        "dtype": "fp32",
        "r_sweep": r_sweep,
        "repeats": repeats,
        "image_size_raw": [width, height],
    }
    print(json.dumps(env_info))

    def record(method: str, r: int, blk: dict) -> None:
        results.setdefault(method, {})[str(r)] = blk
        print(f"{method:<24} R={r:<4} {blk.get('s_med', 'OOM')}s  "
              f"peak={blk.get('peak_mb')}MB")

    def sweep(method: str, make_run) -> None:
        """make_run(r) -> closure; OOM at some R is recorded and ends the sweep."""
        for r in r_sweep:
            try:
                record(method, r, _timed(make_run(r), repeats))
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                record(method, r, {"s_med": None, "peak_mb": "OOM"})
                break

    # ------------------------------------------------- SigLIP2-L @384 group
    if {"ours_maskpool", "crop_siglip2"} & set(methods):
        vlm = load_model("siglip2_large_384", cfg=cfg, device=str(device))
        adapter = build_finetune_adapter(vlm).to(device).eval()
        tf = build_eval_transform_for_vlm(vlm, image_size=adapter.image_size)
        px_full = tf(image).unsqueeze(0).to(device)
        bags = [
            mask_to_patch_indices(pixel_masks[i], adapter.image_size,
                                  adapter.patch_size)
            for i in range(r_max)
        ]

        if "ours_maskpool" in methods:
            with torch.no_grad():
                tokens_cached = adapter.patch_tokens(px_full)

            def make_ours(r: int):
                pad, mask_t, image_idx = indices_to_bags(bags[:r], [0] * r, device)

                def run():
                    with torch.no_grad():
                        tokens = adapter.patch_tokens(px_full)
                        adapter.pool_regions_from_tokens(tokens, pad, mask_t, image_idx)
                return run

            sweep("ours_maskpool", make_ours)

            # Splits: the shared trunk forward vs the per-region pooling readout.
            def run_fwd():
                with torch.no_grad():
                    adapter.patch_tokens(px_full)
            record("ours_trunk_forward_only", 0, _timed(run_fwd, repeats))

            def make_pool(r: int):
                pad, mask_t, image_idx = indices_to_bags(bags[:r], [0] * r, device)

                def run():
                    with torch.no_grad():
                        adapter.pool_regions_from_tokens(
                            tokens_cached, pad, mask_t, image_idx)
                return run

            sweep("ours_pool_only", make_pool)

        if "crop_siglip2" in methods:
            crops_all = torch.stack(
                [tf(image.crop(b)) for b in boxes]).to(device)

            def make_crop(r: int):
                px = crops_all[:r]

                def run():
                    with torch.no_grad():
                        adapter.image_features(px)
                return run

            sweep("crop_siglip2", make_crop)

        del vlm, adapter
        torch.cuda.empty_cache()

    # ------------------------------------------------- CLIP-L/14 @336 group
    if {"crop_clip336", "mask_inversion_fast", "mask_inversion_vanilla"} & set(methods):
        clip_vlm = load_model("clip_large_336", cfg=cfg, device=str(device))

        if "crop_clip336" in methods:
            clip_tf = build_eval_transform_for_vlm(
                clip_vlm, image_size=clip_vlm.image_size)
            crops336 = torch.stack(
                [clip_tf(image.crop(b)) for b in boxes]).to(device)

            def make_crop336(r: int):
                px = crops336[:r]

                def run():
                    with torch.no_grad():
                        feats = clip_vlm.model.get_image_features(pixel_values=px)
                        if not torch.is_tensor(feats):
                            feats.pooler_output  # TF5 returns a ModelOutput
                return run

            sweep("crop_clip336", make_crop336)

        mi_modes = [m for m in ("mask_inversion_fast", "mask_inversion_vanilla")
                    if m in methods]
        if mi_modes:
            engine = ClipLeGrad.from_wrapper(
                clip_vlm, layer_index=int(cfg.mask_inversion.layer_index),
                image_size=int(cfg.mask_inversion.image_size))
            mi_px = engine.preprocess(image).to(device)
            masks_all = torch.from_numpy(pixel_masks)
            for mode in mi_modes:
                mi_cfg = MaskInversionConfig(
                    iterations=int(cfg.mask_inversion.iterations),
                    fast_decomposition=(mode == "mask_inversion_fast"))

                def make_mi(r: int, mi_cfg=mi_cfg):
                    masks_r = masks_all[:r]

                    def run():
                        cap = engine.capture(mi_px, r)
                        run_mask_inversion(engine, image, masks_r, mi_cfg,
                                           capture=cap)
                    return run

                sweep(mode, make_mi)

        del clip_vlm
        torch.cuda.empty_cache()

    # ------------------------------------------------- Alpha-CLIP @336 group
    if "alphaclip" in methods:
        ac = load_model("alphaclip_l14_336", cfg=cfg, device=str(device))
        px336 = ac.preprocess(image)["pixel_values"]  # (1, 3, 336, 336)
        masks_t = torch.from_numpy(pixel_masks).unsqueeze(1)  # (R_max, 1, H, W)
        alpha_all = ac.alpha_from_mask(
            torch.nn.functional.interpolate(
                masks_t, size=px336.shape[-2:], mode="bilinear",
                align_corners=False)).to(device)
        px_rep_all = px336.repeat(r_max, 1, 1, 1)

        def make_alpha(r: int):
            px = px_rep_all[:r]
            alpha = alpha_all[:r]

            def run():
                with torch.no_grad():
                    ac.model.encode_image(px, alpha)
            return run

        sweep("alphaclip", make_alpha)
        del ac
        torch.cuda.empty_cache()

    # ------------------------------------------------- persist + summary
    out_dir = report_out_dir(cfg, str(cfg.out_subdir))
    gpu_slug = env_info["gpu"].lower().replace(" ", "_").replace("-", "_")
    out_path = out_dir / f"timing_{gpu_slug}.json"
    out_path.write_text(json.dumps({"env": env_info, "results": results}, indent=2))
    print(f"\nresults -> {out_path}")

    header = "method".ljust(26) + "".join(f"R={r}".rjust(12) for r in r_sweep)
    print("\nseconds per image (median of {} runs)".format(repeats))
    print(header)
    for method, per_r in results.items():
        cells = []
        for r in r_sweep:
            blk = per_r.get(str(r))
            cells.append(
                f"{blk['s_med']:.3f}" if blk and blk.get("s_med") is not None
                else ("OOM" if blk else "-"))
        print(method.ljust(26) + "".join(c.rjust(12) for c in cells))


if __name__ == "__main__":
    main()
