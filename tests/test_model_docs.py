"""scripts/model_docs.py: a published model's licence and model card."""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import model_docs  # noqa: E402


def _model(tmp_path, version, **manifest):
    folder = tmp_path / version
    folder.mkdir()
    (folder / "train_manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def test_the_card_names_the_base_model_and_the_licence(tmp_path):
    models = _model(
        tmp_path,
        "v28",
        row_count=159720,
        intent_counts={"None": 1, "set_heading": 2},
        soup_of=["a", "b"],
        hyperparams={"epochs": 10, "lr": 5e-05},
        git_sha="e6f9130",
    )
    card = model_docs.card("v28", models)
    assert card.startswith("# Vimaan command model v28")
    assert "Apache License 2.0" in card and "distilbert-base-uncased" in card
    assert "fine-tuned" in card and "MIT License" in card
    assert "generate_v2.py" in card and "No recorded speech" in card
    assert "Rows: 159,720" in card and "including `None`" in card
    assert "average of 2 training runs" in card and "--model v28" in card
    assert "flight simulation only" in card


def test_question_and_old_pipeline_cards(tmp_path):
    q = model_docs.card("q2", _model(tmp_path, "q2", intent_counts={"ask_fuel": 1}))
    assert q.startswith("# Vimaan question model q2")
    assert "never acts" in q and "--question-model q2" in q and "including `None`" not in q
    old = model_docs.card("v10", _model(tmp_path, "v10"))
    assert "Pegasus and FLAN-T5" in old and "generate_v2.py" not in old
    assert model_docs.old_pipeline("v11") and not model_docs.old_pipeline("v12")
    assert not model_docs.old_pipeline("q1")


def test_the_licence_goes_into_the_notes_once():
    notes = "Vimaan's command model, **v28**."
    once = model_docs.with_licence(notes, "v28")
    assert once.startswith(notes) and model_docs.LICENCE_HEADING in once
    assert model_docs.LICENSE_ASSET in once and model_docs.CARD_ASSET in once
    assert model_docs.with_licence(once, "v28") == once


def test_the_model_licence_is_apache_2():
    text = model_docs.LICENSE_FILE.read_text(encoding="utf-8")
    assert "Apache License" in text and "Version 2.0, January 2004" in text
    assert "END OF TERMS AND CONDITIONS" in text
