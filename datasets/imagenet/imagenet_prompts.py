"""Verbose ImageNet class names and zero-shot prompt templates.

Source: https://huggingface.co/jimmycarter/imagenet1k-clip-big-g-embeds/blob/main/imagenet_zeroshot_data.py

The ``typeof_classnames`` list uses descriptive names (e.g. "canoe, a type
of boat") rather than bare labels.  These are loaded from
``datasets/prompts/imagenet/typeof_classnames.yaml``, which is the authoritative
source.

Note: these verbose names are particularly useful for localisation — i.e.
zero-shot classification with CLIP-style models, where a richer text
description improves alignment with the visual features.  For display
purposes (dataset demos, reports) prefer ``openai.yaml`` instead, which
contains the standard, original OpenAI CLIP class names and is the DEFAULT
vocabulary. ``categories.yaml`` is a separate, concise wording that
doubles as ReImageNet's own clean class names (e.g. "kayak" at index 472,
vs. openai.yaml's "canoe") — it's opt-in only, for ReImageNet evals (see
``conf/eval/dataset/reimagenet.yaml``).

``too_long_prompt_indices`` lists class indices whose verbose name caused
tokenisation errors in OwlV2 (too long); for those, omit the template
prefix and use the bare class name.
"""

from __future__ import annotations

import yaml
from pathlib import Path

_CLASSNAMES_PATH = Path(__file__).parent.parent / "prompts" / "imagenet" / "typeof_classnames.yaml"
_CATEGORIES_PATH = Path(__file__).parent.parent / "prompts" / "imagenet" / "categories.yaml"
_OPENAI_PATH = Path(__file__).parent.parent / "prompts" / "imagenet" / "openai.yaml"

with open(_CLASSNAMES_PATH) as _f:
    _data: dict[int, str] = yaml.safe_load(_f)

# List form (index == ImageNet label id) for backward compatibility.
imagenet_classnames: list[str] = [_data[i] for i in range(len(_data))]

with open(_CATEGORIES_PATH) as _f:
    _categories: dict[int, str] = yaml.safe_load(_f)

# ReImageNet's own clean class names (e.g. "kayak" at index 472, vs.
# openai.yaml's "canoe"), opt-in only — selecting this changes the eval's
# text prompts, so it must never become the default (would move every
# already-published ReImageNet number). See conf/eval/dataset/reimagenet.yaml.
categories_classnames: list[str] = [_categories[i] for i in range(len(_categories))]

with open(_OPENAI_PATH) as _f:
    _openai: dict[int, str] = yaml.safe_load(_f)

# Standard, original OpenAI CLIP class names (e.g. "canoe" at index 472,
# vs. categories.yaml's "kayak"), index-aligned to the label id. This is
# the DEFAULT vocabulary for zero-shot prompts, for everything except
# ReImageNet.
openai_classnames: list[str] = [_openai[i] for i in range(len(_openai))]

DEFAULT_CLASSNAMES_SOURCE = "openai"


def get_imagenet_classnames(source: str = DEFAULT_CLASSNAMES_SOURCE) -> list[str]:
    """Index-aligned ImageNet class names for zero-shot prompts.

    ``source='openai'`` (default) -> standard, original OpenAI CLIP names
    ("canoe" at index 472);
    ``source='categories'`` -> ReImageNet's own clean names ("kayak" at
    index 472), opt-in only — see ``conf/eval/dataset/reimagenet.yaml``;
    ``source='typeof'`` -> verbose descriptive names ("canoe, a type of boat").
    """
    if source == "openai":
        return openai_classnames
    if source == "categories":
        return categories_classnames
    if source == "typeof":
        return imagenet_classnames
    raise ValueError(
        f"unknown imagenet classnames source {source!r}; use 'openai', 'categories', or 'typeof'"
    )


openai_imagenet_template = [lambda c: f'a photo of a {c}']

too_long_prompt_indices = [
    29, 33, 41, 43, 53, 54, 67, 72, 74, 75, 89, 98, 102, 103, 104, 106,
    107, 108, 110, 116, 117, 124, 126, 165, 166, 194, 202, 204, 224, 233,
    240, 241, 268, 271, 276, 298, 299, 326, 327, 328, 334, 338, 341, 351,
    354, 358, 359, 360, 364, 370, 375, 376, 377, 378, 379, 381, 382, 383,
    384, 389, 390, 392, 412, 421, 439, 440, 441, 470, 531, 559, 597, 621,
    638, 639, 806, 824, 873, 884, 956,
]
