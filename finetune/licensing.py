"""Licenses of the released SEAR weights.

A release holds finetuned copies of the backbone's pooling layers and, for the
LoRA models, deltas to its other layers. It is a derivative of the pretrained
backbone, so each release carries the backbone's license. See
``docs/licenses.md`` for the sources.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

LICENSE_DIR = Path(__file__).resolve().parents[1] / "licenses"

_COPYRIGHT = (
    "Modifications copyright (c) 2026 Klara Janouskova, Zuzana Moravcikova, Nikita Kisel, "
    "Jiri Matas, Visual Recognition Group, Czech Technical University in Prague."
)


@dataclass(frozen=True)
class WeightsLicense:
    """One backbone family's license, as a Hub model card names it."""

    license_id: str      # Hugging Face `license:` value
    file: str            # verbatim text under licenses/
    base: str            # the pretrained model and its authors
    notice: str = ""     # extra line the license asks for


#: backbone wrapper class (see ``models._BACKBONES``) -> license.
WEIGHTS_LICENSES: dict[str, WeightsLicense] = {
    "SigLIP2": WeightsLicense("apache-2.0", "Apache-2.0.txt", "SigLIP 2 by Google"),
    "CLIP": WeightsLicense("mit", "CLIP-MIT.txt", "CLIP by OpenAI"),
    "EvaClip": WeightsLicense("mit", "EVA-MIT.txt", "EVA-CLIP by BAAI-Vision"),
    "DINOv3Txt": WeightsLicense(
        "other", "DINOv3-LICENSE.md", "DINOv3 and dino.txt by Meta",
        "Built with DINOv3. Use and redistribution of these weights are subject to the "
        "DINOv3 License in the LICENSE file.",
    ),
}


def license_for(wrapper: str) -> WeightsLicense:
    """The license of weights finetuned from backbone ``wrapper``."""
    if wrapper not in WEIGHTS_LICENSES:
        raise ValueError(
            f"No release license is recorded for backbone wrapper {wrapper!r}. Check the "
            "license of its pretrained weights and add it to finetune/licensing.py."
        )
    return WEIGHTS_LICENSES[wrapper]


def write_license_files(out_dir: Path, wrapper: str) -> str:
    """Write ``LICENSE`` and ``NOTICE`` into a release folder; return the license id."""
    lic = license_for(wrapper)
    shutil.copyfile(LICENSE_DIR / lic.file, out_dir / "LICENSE")
    lines = [
        "SEAR-VLM model weights",
        "",
        f"These weights are a modified version of {lic.base}. The pooling layers, and in the "
        "LoRA models other layers too, were finetuned on the STRAP dataset. The unmodified "
        "pretrained weights are not included.",
        "",
        _COPYRIGHT,
    ]
    if lic.notice:
        lines += ["", lic.notice]
    (out_dir / "NOTICE").write_text("\n".join(lines) + "\n")
    return lic.license_id
