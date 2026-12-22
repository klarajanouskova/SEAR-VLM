"""Resolve dataset, checkpoint, and output roots for a SEAR-VLM checkout."""

from __future__ import annotations

import getpass
import logging
import os
from pathlib import Path

from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

# Repository root, resolved once from this file's location (util/path_config.py).
# Centralised here so scripts don't need their own ``parents[N]`` counting.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def current_user() -> str:
    """The user segment of the per-user report tree (``<report root>/<user>/…``)."""
    return getpass.getuser()


# ``${sear_user:}`` in a config resolves to the same name the report writers use
# (:func:`get_report_path`). Reading ``${oc.env:USER}`` instead diverges from
# ``getpass.getuser()`` whenever ``USER`` is unset but ``LOGNAME`` or the passwd
# entry is not, and the reader then looks in an empty directory.
OmegaConf.register_new_resolver("sear_user", current_user, replace=True)


def anchor_tag(alpha, paper_alpha=None) -> str:
    """Output-name suffix for a MaskInversion anchor weight ``alpha``.

    ``""`` when ``alpha`` equals the benchmark's paper value ``paper_alpha``, so
    the paper run keeps its plain names; otherwise ``"_a<alpha>"`` with an
    integral value written without a decimal point (``1.0 -> "_a1"``,
    ``2.5 -> "_a2.5"``, ``10 -> "_a10"``). ``paper_alpha=None`` always suffixes,
    for configs that never run the paper value under the plain names. The
    report reader parses the value back out of these names, so the spelling is
    part of the results layout.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError(f"MaskInversion anchor weight must be a number, got {alpha!r}")
    if paper_alpha is not None and float(alpha) == float(paper_alpha):
        return ""
    value = float(alpha)
    return f"_a{int(value)}" if value.is_integer() else f"_a{value:g}"


# ``${sear_anchor_tag:<alpha>,<paper alpha>}`` derives the output-name suffix of
# a MaskInversion anchor-weight run (see :func:`anchor_tag`).
OmegaConf.register_new_resolver("sear_anchor_tag", anchor_tag, replace=True)



def update_path_config(cfg, project_root: Path = PROJECT_ROOT) -> None:
    """Load path config from disk and set cfg.path to
    { data, out, ckpt, report, predictions }.

    Args:
        cfg: OmegaConf configuration object
        project_root: Repository root (directory containing ``conf/path/``).
            Defaults to the centrally resolved :data:`PROJECT_ROOT`.
    """
    profile = Path(os.environ.get("SEAR_PATH_CONFIG", project_root / "conf/path/local.yaml"))
    if not profile.is_file():
        raise FileNotFoundError(f"Path config not found: {profile}")
    loaded = OmegaConf.merge(OmegaConf.load(profile), OmegaConf.select(cfg, "path") or {})
    for key in ("data", "out", "ckpt", "report", "predictions"):
        value = Path(loaded[key]).expanduser()
        loaded[key] = str((project_root / value).resolve())
    OmegaConf.set_struct(cfg, False)
    cfg.path = loaded


def get_base_path(cfg, project_root: Path = PROJECT_ROOT) -> Path:
    """Return the effective base path for outputs (cfg.path.out).

    Use after update_path_config(). When cfg.path is unset, returns
    project_root / "outputs"; otherwise returns Path(cfg.path.out).
    """
    path_val = OmegaConf.select(cfg, "path", default=None)
    if path_val is None:
        return Path(project_root) / "outputs"
    out_val = OmegaConf.select(path_val, "out", default=None)
    if out_val is None:
        return Path(project_root) / "outputs"
    return Path(out_val)


def get_report_root(cfg, project_root: Path = PROJECT_ROOT) -> Path:
    """Return the root of the report tree.

    ``cfg.path.report`` when the path config defines it — typically a shared
    team location so every user's reports land in one tree — else ``get_base_path()/"reports"``. This root holds one
    subdir per user plus ``common/`` and the shared ``index.html``; it is what
    the repo-root ``reports/`` symlink points at. Generators write under
    :func:`get_report_path` (the per-user subdir), not directly here. Use after
    update_path_config().
    """
    report_val = OmegaConf.select(cfg, "path.report", default=None)
    if report_val is not None:
        return Path(report_val)
    return get_base_path(cfg, project_root) / "reports"


def get_report_path(cfg, project_root: Path = PROJECT_ROOT) -> Path:
    """Return the per-user report dir: ``<report root>/<username>``.

    This is the single source of truth for where report generators write, so
    each user's reports live under their own subdir of the shared tree
    (``reports/<user_a>/…``, ``reports/<user_b>/…``) and never collide. Configs
    that READ a report tree use the ``${sear_user:}`` resolver registered below,
    so the reader and the writer agree on the user segment.
    Use after update_path_config().
    """
    return get_report_root(cfg, project_root) / current_user()


def report_out_dir(cfg, subdir: str, project_root: Path = PROJECT_ROOT) -> Path:
    """Create and return the output dir for one report: ``<report root>/<user>/<subdir>``.

    The one call generators should make — writing ``<report root>/<subdir>``
    directly skips the per-user segment, so two users clobber each other's
    output.
    """
    out = get_report_path(cfg, project_root) / subdir
    out.mkdir(parents=True, exist_ok=True)
    return out


def route_hf_cache(cfg) -> None:
    """Point HuggingFace Hub downloads (model weights + hub metadata) at
    ``cfg.path.ckpt``.

    Sets ``HF_HUB_CACHE`` only — deliberately **not** ``HF_HOME``. ``HF_HOME``
    would also relocate the auth token (``hf auth login`` writes it under
    ``~/.cache/huggingface``) and the ``datasets`` cache, which we want left in
    place: the token must keep resolving and the (large) datasets cache should
    not bloat the shared checkpoint dir. ``HF_HUB_CACHE`` redirects exactly the
    model-snapshot cache, mirroring the ``cache_dir`` fallback in
    ``models.load_model`` for code paths that don't thread ``cache_dir``.

    A pre-existing ``HF_HUB_CACHE`` in the environment is respected (not
    overwritten). Call before any ``transformers`` / ``huggingface_hub`` import
    so the value is picked up by the hub's import-time constants.
    """
    ckpt = OmegaConf.select(cfg, "path.ckpt", default=None)
    if ckpt and "HF_HUB_CACHE" not in os.environ:
        os.environ["HF_HUB_CACHE"] = str(ckpt)


def setup(cfg, project_root: Path = PROJECT_ROOT) -> None:
    """One-call entry-point setup: load the path config and configure PyTorch.

    Call once at the start of every script's main function.

    Args:
        cfg: OmegaConf configuration object
        project_root: Repository root (directory containing ``conf/path/``).
            Defaults to the centrally resolved :data:`PROJECT_ROOT`.
    """
    update_path_config(cfg, project_root)
    route_hf_cache(cfg)
    ensure_reports_symlink(cfg, project_root)
    # Every entry point funnels through here, which is the only reliable place to
    # neutralise the broken Blackwell SDPA kernels before a model is built. Lazy
    # import: this module is also used by torch-free tooling.
    from util.torch_compat import configure_cudnn, configure_sdpa_backends

    configure_sdpa_backends()
    # Same rationale, different broken kernel: `cudnn_enabled: false` turns cuDNN
    # off for this process (the V100 patch-embed conv workaround). Absent/true is
    # a no-op, so every other config and card is unaffected.
    from omegaconf import OmegaConf

    configure_cudnn(bool(OmegaConf.select(cfg, "cudnn_enabled", default=True)))


def _ensure_symlink(link_path: Path, target: Path) -> None:
    """Point ``link_path`` at ``target``, creating or retargeting a symlink.

    No-op when ``link_path`` already resolves to ``target`` or when a *real*
    (non-symlink) file/directory occupies it — we never clobber real data. A
    wrong/broken symlink is replaced. The target dir is created if missing.
    """
    # Already resolves to the target (correct existing symlink, or same path)
    if link_path.resolve() == target.resolve():
        return

    if link_path.is_symlink():
        # Wrong or broken target — drop it and recreate below
        link_path.unlink()
    elif link_path.exists():
        # A real directory/file lives here — don't clobber it
        return

    target.mkdir(parents=True, exist_ok=True)
    try:
        link_path.symlink_to(target)
    except FileExistsError:
        # RACE: the checks above are check-then-create, so N processes starting
        # at once in a fresh checkout (e.g. a job array's tasks all calling setup())
        # can all miss the link and then all try to create it — the losers raised
        # FileExistsError and the job died before doing any work. Another process
        # winning is a SUCCESS for us, as long as it produced the link we wanted;
        # anything else is a real conflict and still raises.
        if link_path.resolve() != target.resolve():
            raise


def ensure_output_symlink(cfg, project_root: Path = PROJECT_ROOT) -> None:
    """Create/refresh a symlink at ``<project_root>/outputs`` -> ``cfg.path.out``.

    Skipped when the output directory already lives under the project root
    (e.g. local development) or when a real ``outputs`` directory exists there.
    """
    _ensure_symlink(Path(project_root) / "outputs", get_base_path(cfg, project_root))


def ensure_reports_symlink(cfg, project_root: Path = PROJECT_ROOT) -> None:
    """Create/refresh a symlink at ``<project_root>/reports`` -> the report
    *root* (:func:`get_report_root`).

    Points at the root (not the per-user subdir) so the tree exposes every
    user's reports plus ``common/`` and ``index.html``. Called automatically
    from :func:`setup`, so every script keeps the symlink current. This is what
    lets the VS Code "Start HTTP Server" task — which serves the repo root —
    expose reports at ``localhost:<port>/reports/...``; because the symlink
    resolves to the shared location, any teammate's checkout serves everyone's
    reports. Never clobbers a real ``reports`` directory.
    """
    _ensure_symlink(Path(project_root) / "reports", get_report_root(cfg, project_root))
