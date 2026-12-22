"""Named-split loader.

A "named split" is one re-labelling of the ImageNet leaves into a
coarse label space. The on-disk YAML shape:

    name: level_3
    description: ...
    hierarchy: wordnet
    coarse_classes:
      - wnid: <coarse_wnid>
        name: <human-readable>
        leaves: [<leaf_wnid>, ...]
      - ...

The ordering of ``coarse_classes`` defines the integer label space
(index 0 = first entry).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class NamedSplit:
    name: str
    classnames: list[str]                 # ordered by coarse index
    coarse_wnids: list[str]               # parallel to classnames
    leaf_to_coarse_idx: dict[str, int]    # leaf wnid → coarse label

    @property
    def n_classes(self) -> int:
        return len(self.classnames)


def load_named_split(path: str | Path) -> NamedSplit:
    """Load a NamedSplit YAML from ``path``."""
    p = Path(path)
    with p.open() as f:
        data = yaml.safe_load(f)
    coarse = data["coarse_classes"]
    classnames: list[str] = [c["name"] for c in coarse]
    coarse_wnids: list[str] = [c["wnid"] for c in coarse]
    leaf_to_idx: dict[str, int] = {}
    for idx, entry in enumerate(coarse):
        for leaf in entry["leaves"]:
            if leaf in leaf_to_idx:
                raise ValueError(
                    f"Leaf {leaf!r} appears in multiple superclasses "
                    f"in {p}: index {leaf_to_idx[leaf]} and {idx}."
                )
            leaf_to_idx[leaf] = idx
    return NamedSplit(
        name=data["name"],
        classnames=classnames,
        coarse_wnids=coarse_wnids,
        leaf_to_coarse_idx=leaf_to_idx,
    )
