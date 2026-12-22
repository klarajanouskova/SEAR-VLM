"""Visualization helpers — render overlays to base64 PNGs for the HTML report.

All functions take a PIL image plus geometry in *original-image* coordinates and
return a base64-encoded PNG string (no data-URI prefix; the report adds it).
Boxes are normalised ``xywh`` in ``[0, 1]``; masks / heatmaps are ``(H, W)``.
"""

from __future__ import annotations

import base64
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

_MAX_SIDE = 420  # cap rendered size to keep the self-contained report small


def _thumb(img: Image.Image) -> Image.Image:
    img = img.copy()
    img.thumbnail((_MAX_SIDE, _MAX_SIDE))
    return img


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.02, dpi=110)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _new_axes(img: Image.Image):
    w, h = img.size
    fig, ax = plt.subplots(figsize=(w / 100, h / 100))
    ax.imshow(img)
    ax.set_axis_off()
    ax.margins(0)
    return fig, ax, (w, h)


def boxes_overlay(
    image: Image.Image,
    box_groups: list[tuple[list[tuple[float, float, float, float]], str, str]],
    title: str | None = None,
) -> str:
    """Draw one or more groups of normalised-xywh boxes.

    ``box_groups`` is a list of ``(boxes, colour, legend_label)``.
    """
    img = _thumb(image)
    fig, ax, (w, h) = _new_axes(img)
    seen: set[str] = set()
    for boxes, colour, legend in box_groups:
        for (x, y, bw, bh) in boxes:
            label = legend if legend not in seen else None
            seen.add(legend)
            rect = plt.Rectangle(
                (x * w, y * h), bw * w, bh * h,
                fill=False, edgecolor=colour, linewidth=2.0, label=label,
            )
            ax.add_patch(rect)
    if title:
        ax.set_title(title, fontsize=9)
    if seen:
        ax.legend(loc="upper right", fontsize=7, framealpha=0.8)
    return _fig_to_b64(fig)


def mask_overlay(
    image: Image.Image,
    mask: np.ndarray,
    colour: tuple[float, float, float] = (1.0, 0.2, 0.2),
    alpha: float = 0.5,
    title: str | None = None,
) -> str:
    """Tint a boolean mask over the image."""
    img = _thumb(image)
    w, h = img.size
    m = np.asarray(
        Image.fromarray((mask.astype(np.uint8) * 255)).resize((w, h), Image.NEAREST)
    ) > 127
    fig, ax, _ = _new_axes(img)
    overlay = np.zeros((h, w, 4), dtype=float)
    overlay[m] = (*colour, alpha)
    ax.imshow(overlay)
    if title:
        ax.set_title(title, fontsize=9)
    return _fig_to_b64(fig)


def heatmap_overlay(
    image: Image.Image,
    heat: np.ndarray,
    alpha: float = 0.55,
    title: str | None = None,
    contour_mask: np.ndarray | None = None,
) -> str:
    """Overlay a continuous similarity heatmap (auto min-max normalised).

    Optionally draws the GT mask boundary as a green contour for comparison.
    """
    img = _thumb(image)
    w, h = img.size
    heat_r = np.asarray(
        Image.fromarray(heat.astype(np.float32)).resize((w, h), Image.BILINEAR)
    )
    lo, hi = float(heat_r.min()), float(heat_r.max())
    norm = (heat_r - lo) / (hi - lo) if hi > lo else np.zeros_like(heat_r)
    fig, ax, _ = _new_axes(img)
    ax.imshow(norm, cmap="jet", alpha=alpha)
    if contour_mask is not None and contour_mask.any():
        cm = np.asarray(
            Image.fromarray((contour_mask.astype(np.uint8) * 255)).resize((w, h), Image.NEAREST)
        ) > 127
        ax.contour(cm.astype(float), levels=[0.5], colors="lime", linewidths=1.5)
    if title:
        ax.set_title(title, fontsize=9)
    return _fig_to_b64(fig)


def pred_overlay(
    image: Image.Image,
    gt_xywh: list[tuple[float, float, float, float]],
    preds: list[dict],
    title: str | None = None,
) -> str:
    """Draw GT (green dashed) + predicted boxes coloured by objectness.

    Each pred dict: ``{box: (x,y,w,h) norm, objectness: float in [0,1],
    label: str, classprob: float}``. Box edge colour encodes objectness via a
    colormap (a colourbar is drawn); the predicted class + its calibrated
    probability annotate each box.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    img = _thumb(image)
    fig, ax, (w, h) = _new_axes(img)
    for (x, y, bw, bh) in gt_xywh:
        ax.add_patch(plt.Rectangle((x * w, y * h), bw * w, bh * h, fill=False,
                                   edgecolor="#2ca02c", linewidth=2.0, linestyle="--"))
    cmap = matplotlib.colormaps["autumn_r"]  # cm.get_cmap removed in mpl >= 3.9
    norm = Normalize(vmin=0.0, vmax=1.0)
    for p in preds:
        x, y, bw, bh = p["box"]
        obj = float(p["objectness"])
        colour = cmap(norm(obj))
        ax.add_patch(plt.Rectangle((x * w, y * h), bw * w, bh * h, fill=False,
                                   edgecolor=colour, linewidth=2.0))
        txt = f"{p['label']} {p.get('classprob', 0.0):.2f}"
        ax.text(x * w, max(0, y * h - 2), txt, fontsize=6, color="white",
                bbox=dict(facecolor=colour, edgecolor="none", pad=0.6, alpha=0.85))
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("objectness", fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    if title:
        ax.set_title(title, fontsize=9)
    return _fig_to_b64(fig)


_SEG_PALETTE = [
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
    (140, 86, 75), (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207),
    (174, 199, 232), (255, 187, 120), (152, 223, 138), (255, 152, 150), (197, 176, 213),
]


def argmax_seg_overlay(
    image: Image.Image,
    seg: np.ndarray,
    class_names: list[str],
    title: str | None = None,
    alpha: float = 0.55,
) -> str:
    """Overlay a per-patch argmax segmentation (``-1`` = background) with a legend.

    ``seg`` is an integer label map (class index per pixel/patch, ``-1`` where the
    best class is below threshold). Each present class gets a palette colour; a
    legend maps colour → class name.
    """
    import matplotlib.patches as mpatches

    img = _thumb(image)
    w, h = img.size
    seg_r = np.asarray(Image.fromarray(seg.astype(np.int32)).resize((w, h), Image.NEAREST))
    fig, ax, _ = _new_axes(img)
    rgba = np.zeros((h, w, 4), dtype=float)
    present = []
    for i in range(len(class_names)):
        m = seg_r == i
        if m.any():
            col = np.array(_SEG_PALETTE[i % len(_SEG_PALETTE)]) / 255.0
            rgba[m] = (*col, alpha)
            present.append(i)
    ax.imshow(rgba)
    handles = [
        mpatches.Patch(color=np.array(_SEG_PALETTE[i % len(_SEG_PALETTE)]) / 255.0,
                       label=class_names[i])
        for i in present
    ]
    if handles:
        ax.legend(handles=handles, loc="upper right", fontsize=6, framealpha=0.8)
    if title:
        ax.set_title(title, fontsize=9)
    return _fig_to_b64(fig)


def plain(image: Image.Image, title: str | None = None) -> str:
    """Just the (thumbnailed) image."""
    fig, ax, _ = _new_axes(_thumb(image))
    if title:
        ax.set_title(title, fontsize=9)
    return _fig_to_b64(fig)
