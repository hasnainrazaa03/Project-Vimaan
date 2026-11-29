"""Install the Vimaan plugin into an X-Plane installation (R-11).

Copies the plugin entry point, the runtime ML package, and the latest trained
model into ``<X-Plane>/Resources/plugins/PythonPlugins/`` — where XPPython3
loads plugins and where the plugin resolves its ML package (``PythonPlugins/ML``).
Only the runtime pieces are copied (``vimaan_nlu`` + ``utils`` + one model
version) — not datasets, all model versions, or dev tooling.

Usage::

    python scripts/install_plugin.py --xplane "/path/to/X-Plane 12"
    python scripts/install_plugin.py --xplane "..." --dry-run
    python scripts/install_plugin.py --xplane "..." --model v10
    python scripts/install_plugin.py --xplane "..." --model v28 --question-model q2

A question model (Tier 4, ``qN``) is installed only when named: it changes
what Vimaan answers, so it goes in by choice, never as "the latest".
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MODELS_SUBDIR = os.path.join("ML", "models", "vimaan_nlu_model_best")
# Offline speech model (fetched by scripts/fetch_vosk_model.py). Optional: if
# it's missing the plugin falls back to Google speech recognition.
VOSK_MODEL_SUBDIR = os.path.join("ML", "models", "vosk", "vosk-model-small-en-us-0.15")
# The wake word's speech detector (Silero VAD, MIT; fetched by
# scripts/fetch_vad_model.py), with its licence. Optional: without it the wake
# word ends a command by loudness.
VAD_MODEL_SUBDIR = os.path.join("ML", "models", "vad")


def find_latest_model(models_root: str):
    """Return ``(name, path)`` of the highest ``vN`` under ``models_root``, else None."""
    if not os.path.isdir(models_root):
        return None
    best = None
    for name in os.listdir(models_root):
        if name.startswith("v") and name[1:].isdigit():
            num = int(name[1:])
            if best is None or num > best[0]:
                best = (num, name)
    if best is None:
        return None
    return best[1], os.path.join(models_root, best[1])


def python_plugins_dir(xplane_root: str) -> str:
    """Validate an X-Plane root and return its ``PythonPlugins`` directory."""
    plugins = os.path.join(xplane_root, "Resources", "plugins")
    if not os.path.isdir(plugins):
        raise FileNotFoundError(
            f"not an X-Plane installation (no Resources/plugins): {xplane_root}"
        )
    return os.path.join(plugins, "PythonPlugins")


def build_plan(
    repo_root: str,
    xplane_root: str,
    model_version: str | None = None,
    question_model: str | None = None,
):
    """Return a list of ``(src, dst, kind)`` copy ops (``kind`` in {"file","tree"}).

    Raises ``FileNotFoundError`` if the X-Plane root or a trained model is missing.
    """
    dest_root = python_plugins_dir(xplane_root)
    ml_dest = os.path.join(dest_root, "ML")
    models_root = os.path.join(repo_root, MODELS_SUBDIR)

    if model_version:
        model_name = model_version
        model_src = os.path.join(models_root, model_version)
        if not os.path.isdir(model_src):
            raise FileNotFoundError(f"model not found: {model_src}")
    else:
        latest = find_latest_model(models_root)
        if latest is None:
            raise FileNotFoundError(
                f"no trained model under {models_root} — train one or run scripts/fetch_model.sh"
            )
        model_name, model_src = latest

    plan = [
        (
            os.path.join(repo_root, "plugin", "PI_VimaanCoPilot.py"),
            os.path.join(dest_root, "PI_VimaanCoPilot.py"),
            "file",
        ),
        (os.path.join(repo_root, "ML", "vimaan_nlu"), os.path.join(ml_dest, "vimaan_nlu"), "tree"),
        (os.path.join(repo_root, "ML", "utils"), os.path.join(ml_dest, "utils"), "tree"),
        (
            model_src,
            os.path.join(ml_dest, "models", "vimaan_nlu_model_best", model_name),
            "tree",
        ),
    ]
    if question_model:
        if not (question_model.startswith("q") and question_model[1:].isdigit()):
            raise FileNotFoundError(f"not a question model (qN): {question_model}")
        question_src = os.path.join(models_root, question_model)
        if not os.path.isdir(question_src):
            raise FileNotFoundError(f"question model not found: {question_src}")
        plan.append(
            (
                question_src,
                os.path.join(ml_dest, "models", "vimaan_nlu_model_best", question_model),
                "tree",
            )
        )
    vosk_src = os.path.join(repo_root, VOSK_MODEL_SUBDIR)
    if os.path.isdir(vosk_src):
        plan.append((vosk_src, os.path.join(dest_root, VOSK_MODEL_SUBDIR), "tree"))
    vad_src = os.path.join(repo_root, VAD_MODEL_SUBDIR)
    if os.path.isfile(os.path.join(vad_src, "silero_vad.jit")):
        plan.append((vad_src, os.path.join(dest_root, VAD_MODEL_SUBDIR), "tree"))
    return plan


def _copy(src: str, dst: str, kind: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if kind == "tree":
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    else:
        shutil.copy2(src, dst)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Install the Vimaan plugin into X-Plane.")
    parser.add_argument("--xplane", required=True, help="X-Plane root (contains Resources/)")
    parser.add_argument("--model", default=None, help="model version, e.g. v10 (default: latest)")
    parser.add_argument(
        "--question-model", default=None, help="question model, e.g. q1 (default: none)"
    )
    parser.add_argument("--dry-run", action="store_true", help="print the plan without copying")
    args = parser.parse_args(argv)

    try:
        plan = build_plan(REPO_ROOT, args.xplane, args.model, args.question_model)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    dest = python_plugins_dir(args.xplane)
    print(f"{'DRY RUN — ' if args.dry_run else ''}installing into {dest}\n")
    for src, dst, kind in plan:
        print(f"  {kind:4s}  {os.path.relpath(src, REPO_ROOT)}  ->  {dst}")
        if not args.dry_run:
            if not os.path.exists(src):
                print(f"ERROR: missing source: {src}", file=sys.stderr)
                return 2
            _copy(src, dst, kind)

    if not os.path.isdir(os.path.join(REPO_ROOT, VOSK_MODEL_SUBDIR)):
        print(
            "\nNOTE: no offline speech model — Vimaan will use Google (online). "
            "Fetch it with: python scripts/fetch_vosk_model.py"
        )
    if not os.path.isfile(os.path.join(REPO_ROOT, VAD_MODEL_SUBDIR, "silero_vad.jit")):
        print(
            "\nNOTE: no speech detector — the wake word will end commands by loudness, "
            "which a built-in mic near loud speakers can defeat. "
            "Fetch it with: python scripts/fetch_vad_model.py"
        )
    if not args.dry_run:
        print(
            "\nDone. Start X-Plane; Vimaan says 'ready' when loaded. Session logs land in "
            "~/Vimaan_Logs/ — summarise with: python scripts/vimaan_log_report.py"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
