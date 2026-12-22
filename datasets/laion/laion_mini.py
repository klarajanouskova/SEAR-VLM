"""LAION-mini shard-based dataset loader.

Wraps DataComp with the shard-naming convention used by the
relaion2B-en-research-safe shards, where:

* Shard names are 6 digits  (e.g. ``000006``)
* Member stems are 10 digits (e.g. ``0000060118``)

This differs from DataComp whose shards are 8 digits / stems 12 digits, but
the difference is cosmetic: the annotation key is derived from the **tar shard
stem** (see :meth:`DataComp._annotation_key`), so the digit width is irrelevant
and this class needs no key override. Everything else — index format, tar
layout, sidecar JSON fields — is identical to DataComp, so the only behaviour
this subclass adds is optional ``skip_failed`` handling.

Index format
------------
One absolute ``tar#member`` ref per line::

    <data_root>/relaion2B-en-research-safe/000006.tar#0000060118.jpg

Annotation key
--------------
``<tar_shard>/<stem>``  e.g. ``000006/0000060118`` (the directory mirrors the
tar shard, exactly as for DataComp), matching the layout under the LAION
API-annotation root::

    <api_annotations_root>/000006/0000060118.json

Unlike DataComp, LAION member ids are *global* (the shard is ``member // 10000``),
so keying by ``member[:6]`` would also work here — but keying by the tar shard
stem is strictly more robust and keeps the two loaders consistent.

Skipping failed images
-----------------------
Some shard entries correspond to images that failed to download; their
tar member may be absent or corrupt.  By default these raise an exception
(same behaviour as DataComp).  Pass ``skip_failed=True`` to return
``None`` for those samples instead and log a warning.  Only known
load-failure exceptions are caught (file/tar/PIL errors); programmer
errors still propagate.  When using a DataLoader, pair this with a
``collate_fn`` that filters out ``None`` values.
"""
from __future__ import annotations

import logging
import tarfile

from PIL import UnidentifiedImageError

from datasets.datacomp.datacomp import DataComp

_log = logging.getLogger(__name__)
_LOAD_FAILURES = (FileNotFoundError, KeyError, OSError, tarfile.TarError, UnidentifiedImageError)


class LaionMini(DataComp):
    """LAION-mini subset loader.

    Args:
        skip_failed: When ``True``, samples that raise a known load-failure
                     exception (``FileNotFoundError``, ``KeyError``, ``OSError``,
                     ``tarfile.TarError``, ``UnidentifiedImageError``) return
                     ``None`` instead of propagating, and a warning is logged
                     via the standard ``logging`` module.  Other exceptions
                     (e.g. programmer errors) still propagate.  Callers must
                     handle ``None`` in their collation logic.

    All other arguments are forwarded to :class:`~datasets.datacomp.DataComp`.
    """

    def __init__(self, *args, skip_failed: bool = False, **kwargs):
        self._skip_failed = skip_failed
        super().__init__(*args, **kwargs)

    def __getitem__(self, idx):
        if not self._skip_failed:
            return super().__getitem__(idx)
        try:
            return super().__getitem__(idx)
        except _LOAD_FAILURES as exc:
            ref = self.paths[idx]
            _log.warning("LaionMini: skipping idx=%d ref=%s (%s: %s)", idx, ref, type(exc).__name__, exc)
            return None
