"""Generic tar-shard I/O utilities.

Shared by all shard-based dataset subclasses (DataComp, LAION, …). Knows
nothing about any specific dataset — only the 'tar#member' reference format
and how to extract named members from a seekable tar file.

Reference format
----------------
    /absolute/path/to/shard.tar#member_name.ext

Manifest files (.txt) have one such reference per line. An optional sidecar
lives next to the manifest as '<stem>.meta.json' (preferred) or the legacy
'<stem>.json'.
"""
from __future__ import annotations

import io
import json
import os
import tarfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class ShardRef:
    tar_path: str   # absolute path to the .tar file
    member: str     # member filename inside the tar, e.g. "000000000014.jpg"

    @property
    def stem(self) -> str:
        return self.member.rsplit(".", 1)[0]


def parse_ref(ref: str) -> ShardRef:
    """Parse '/abs/NNN.tar#MMM.jpg' into a ShardRef."""
    if "#" not in ref:
        raise ValueError(f"Shard reference missing '#': {ref!r}")
    tar_path, member = ref.split("#", 1)
    if not tar_path or not member:
        raise ValueError(f"Malformed shard reference: {ref!r}")
    return ShardRef(tar_path=tar_path, member=member)


def format_ref(tar_path: str, stem: str, ext: str) -> str:
    return f"{tar_path}#{stem}.{ext.lstrip('.')}"


def load_index(index_path: str | Path) -> list[str]:
    """Read a .txt manifest and return a list of 'tar#member' strings."""
    p = Path(index_path)
    if not p.is_file():
        raise FileNotFoundError(f"Shard index not found: {p}")
    with p.open("r") as f:
        refs = [line.strip() for line in f if line.strip()]
    if not refs:
        raise ValueError(f"Shard index is empty: {p}")
    return refs


def load_index_meta(index_path: str | Path) -> dict | None:
    """Load sidecar metadata from '<stem>.meta.json' or '<stem>.json'.

    Returns the parsed dict, or None if no sidecar exists.
    Prefers the newer '.meta.json' form when both are present.
    """
    base = str(index_path).rsplit(".", 1)[0]  # strip .txt
    for suffix in (".meta.json", ".json"):
        candidate = Path(base + suffix)
        if candidate.is_file():
            with candidate.open("r") as f:
                return json.load(f)
    return None


class ShardReader:
    """Per-process LRU cache of open tarfile.TarFile handles.

    Worker-safe: the cache is keyed by process id and reset on first access
    after a fork, so each DataLoader worker gets its own file descriptors
    without sharing them with siblings or the parent.

    cache_size controls how many tar files to hold open simultaneously.
    Size 2 handles the common case of a sorted index (current shard +
    neighbour as we cross a boundary) without accumulating open descriptors.
    """

    def __init__(self, cache_size: int = 2):
        if cache_size < 1:
            raise ValueError(f"cache_size must be >= 1, got {cache_size}")
        self._cache_size = cache_size
        self._cache: dict[str, tarfile.TarFile] = {}
        self._order: list[str] = []
        self._pid = os.getpid()

    def _get_tar(self, tar_path: str) -> tarfile.TarFile:
        if os.getpid() != self._pid:
            # We were forked into a new worker — close parent's FDs and start fresh.
            self.close()
            self._pid = os.getpid()

        if tar_path in self._cache:
            # Move to most-recently-used position.
            self._order.remove(tar_path)
            self._order.append(tar_path)
            return self._cache[tar_path]

        if not Path(tar_path).is_file():
            raise FileNotFoundError(f"Tar shard not found: {tar_path}")

        tf = tarfile.open(tar_path, mode="r")
        self._cache[tar_path] = tf
        self._order.append(tar_path)

        while len(self._order) > self._cache_size:
            old = self._order.pop(0)
            self._cache.pop(old).close()

        return tf

    def extract_bytes(self, ref: ShardRef, member_name: str | None = None) -> bytes:
        """Extract raw bytes of a named member from the shard."""
        tf = self._get_tar(ref.tar_path)
        name = member_name if member_name is not None else ref.member
        try:
            ti = tf.getmember(name)
        except KeyError as exc:
            raise KeyError(
                f"Member {name!r} not found in {ref.tar_path}"
            ) from exc
        fobj = tf.extractfile(ti)
        if fobj is None:
            raise OSError(f"Cannot open {name!r} in {ref.tar_path} (not a regular file)")
        try:
            return fobj.read()
        finally:
            fobj.close()

    def extract_image(self, ref: ShardRef) -> Image.Image:
        data = self.extract_bytes(ref)
        img = Image.open(io.BytesIO(data))
        img.load()  # fully decode before BytesIO goes out of scope
        return img.convert("RGB")

    def extract_json(self, ref: ShardRef) -> dict:
        raw = self.extract_bytes(ref, member_name=f"{ref.stem}.json")
        return json.loads(raw.decode("utf-8"))

    def extract_text(self, ref: ShardRef) -> str:
        raw = self.extract_bytes(ref, member_name=f"{ref.stem}.txt")
        return raw.decode("utf-8").strip()

    def close(self) -> None:
        for tf in self._cache.values():
            tf.close()
        self._cache.clear()
        self._order.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
