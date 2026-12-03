"""A published model's licence and model card.

Vimaan's models are fine-tuned from ``distilbert-base-uncased`` (Hugging Face,
Apache 2.0), so they are released under Apache 2.0 too (``LICENSE-MODELS``);
Vimaan's code is MIT. Each model release carries the licence and a model card
naming the base model, what was changed and what it was trained on.

    python scripts/model_docs.py card v28            # the card, to stdout
    python scripts/model_docs.py card v28 -o out.md
    python scripts/model_docs.py upload v28          # add both to release model-v28

``upload`` adds ``MODEL_CARD.md`` and ``LICENSE-Apache-2.0.txt`` as assets of
an existing release (replacing earlier copies of them) and appends a licence
paragraph to its notes once; the model archive itself is left alone, so
``scripts/fetch_model.sh`` (which takes only the ``.tar.gz``) is unchanged.
``scripts/publish_model.sh`` packs both into new archives and calls ``upload``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS = REPO_ROOT / "ML" / "models" / "vimaan_nlu_model_best"
LICENSE_FILE = REPO_ROOT / "LICENSE-MODELS"
LICENSE_ASSET = "LICENSE-Apache-2.0.txt"
CARD_ASSET = "MODEL_CARD.md"
REPO_URL = "https://github.com/hasnainrazaa03/Project-Vimaan"
BASE_MODEL = "distilbert-base-uncased"
# The last model trained on the old pipeline (templates paraphrased with
# Pegasus and FLAN-T5); from v12 on the data comes from generate_v2.py.
LAST_OLD_PIPELINE = 11
LICENCE_HEADING = "**Licence:**"


def kind(version: str) -> str:
    return "question model" if version.startswith("q") else "command model"


def old_pipeline(version: str) -> bool:
    return (
        version.startswith("v") and version[1:].isdigit() and int(version[1:]) <= LAST_OLD_PIPELINE
    )


def licence_paragraph(version: str) -> str:
    """What the release notes say about the licence."""
    return (
        f"{LICENCE_HEADING} Apache 2.0 ({LICENSE_ASSET}). A modified version of "
        f"[{BASE_MODEL}](https://huggingface.co/{BASE_MODEL}) by Hugging Face (Apache 2.0): "
        "fine-tuned, with an intent head and a slot-tagging head added, on Vimaan's "
        f"generated training data. Details in {CARD_ASSET}. Vimaan's code is under the MIT "
        "License. For flight simulation only."
    )


def with_licence(notes: str, version: str) -> str:
    """The release notes with the licence paragraph, added once."""
    if LICENCE_HEADING in notes:
        return notes
    return notes.rstrip() + "\n\n" + licence_paragraph(version) + "\n"


def _manifest(version: str, models: Path = MODELS) -> dict[str, Any]:
    path = models / version / "train_manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def card(version: str, models: Path = MODELS) -> str:
    """The model card for ``version``, from its folder's train_manifest.json."""
    m = _manifest(version, models)
    hp = m.get("hyperparams") or {}
    what = (
        "read-only questions about the aircraft (Tier 4): it only ever answers, never acts"
        if version.startswith("q")
        else "spoken cockpit commands: the intent and its slots (heading, frequency, switch, ...)"
    )
    if old_pipeline(version):
        data = (
            "Generated text: command templates, paraphrased with Pegasus and FLAN-T5 (both "
            "Apache 2.0), then cleaned and merged (the old pipeline, `ML/data/`). No recorded "
            "speech and no third-party text."
        )
    else:
        data = (
            "Generated text only: `ML/data/generate_v2.py` fills the templates of Vimaan's "
            "command table (`ML/vimaan_nlu/commands.py`) with values said the way pilots say "
            "them, adds recognition noise (rules from what the recogniser got wrong in Vimaan's "
            "own flights) and negatives labelled `None`. No recorded speech and no third-party text "
            "([docs/DATA_SOURCES.md](" + REPO_URL + "/blob/main/docs/DATA_SOURCES.md))."
        )
    lines = [
        f"# Vimaan {kind(version)} {version}",
        "",
        f"Part of [Project Vimaan]({REPO_URL}), a voice copilot for the X-Plane 12 flight "
        "simulator. **For flight simulation only**: not certified avionics, never for "
        "real-world flight.",
        "",
        "## What it is",
        "",
        f"A joint intent-classification and slot-tagging model for {what}. It reads the text "
        "Vimaan's offline speech recogniser heard; Vimaan's safety rules and read-backs act "
        "on its output.",
        "",
        "## Licence and attribution",
        "",
        f"Apache License 2.0 ({LICENSE_ASSET}). This model is a modified version of "
        f"**{BASE_MODEL}** by Hugging Face (Apache 2.0, "
        f"https://huggingface.co/{BASE_MODEL}): its weights were fine-tuned, and an intent "
        "head and a slot-tagging head were added. Vimaan's code is under the MIT License.",
        "",
        "## Training data",
        "",
        data,
        "",
    ]
    facts = []
    if m.get("row_count"):
        facts.append(f"- Rows: {m['row_count']:,}")
    if m.get("intent_counts"):
        none = " (including `None`, not a command)" if "None" in m["intent_counts"] else ""
        facts.append(f"- Intents{none}: {len(m['intent_counts'])}")
    if m.get("dataset_sha256"):
        facts.append(f"- Data set SHA-256: `{m['dataset_sha256']}`")
    if m.get("soup_of"):
        facts.append(f"- An equal average of {len(m['soup_of'])} training runs")
    if hp:
        keep = ("epochs", "lr", "lr_schedule", "batch_size", "max_length", "select")
        facts.append(
            "- Training: " + ", ".join(f"{k} {hp[k]}" for k in keep if hp.get(k) is not None)
        )
    if m.get("git_sha"):
        facts.append(f"- Code: commit `{m['git_sha'][:12]}`")
    if facts:
        lines += ["## Facts", "", *facts, ""]
    lines += [
        "## Use",
        "",
        "```bash",
        f"scripts/fetch_model.sh {version}",
        'python scripts/install_plugin.py --xplane "/path/to/X-Plane 12" '
        + ("--question-model " if version.startswith("q") else "--model ")
        + version,
        "```",
        "",
        "How it was measured before release (the model gate): the release notes, and "
        f"[docs/PHASE_PLAN.md]({REPO_URL}/blob/main/docs/PHASE_PLAN.md).",
        "",
    ]
    return "\n".join(lines)


def _gh(*args: str, capture: bool = False) -> str:
    out = subprocess.run(["gh", *args], check=True, capture_output=capture, text=True)
    return out.stdout if capture else ""


def upload(version: str, models: Path = MODELS) -> None:
    """Add the card and the licence to release ``model-<version>``."""
    tag = f"model-{version}"
    with tempfile.TemporaryDirectory() as tmp:
        card_path = Path(tmp) / CARD_ASSET
        card_path.write_text(card(version, models), encoding="utf-8")
        licence_path = Path(tmp) / LICENSE_ASSET
        licence_path.write_text(LICENSE_FILE.read_text(encoding="utf-8"), encoding="utf-8")
        _gh("release", "upload", tag, str(card_path), str(licence_path), "--clobber")
        notes = _gh("release", "view", tag, "--json", "body", "--jq", ".body", capture=True)
        updated = with_licence(notes, version)
        if updated != notes:
            notes_path = Path(tmp) / "notes.md"
            notes_path.write_text(updated, encoding="utf-8")
            _gh("release", "edit", tag, "--notes-file", str(notes_path))
    print(f"{tag}: {CARD_ASSET} and {LICENSE_ASSET} added; licence in the notes")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("card", help="write the model card")
    c.add_argument("version")
    c.add_argument("-o", "--out", type=Path)
    u = sub.add_parser("upload", help="add the card and licence to the model's release")
    u.add_argument("version")
    args = ap.parse_args(argv)
    if args.cmd == "card":
        text = card(args.version)
        if args.out:
            args.out.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    else:
        upload(args.version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
