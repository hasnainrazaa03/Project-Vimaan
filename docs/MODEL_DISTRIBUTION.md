# Model Distribution

Trained model checkpoints are **not** stored in the git repository. They are
distributed as **GitHub Release assets**.

- `ML/models/**` is gitignored.
- Git LFS (which previously held `*.safetensors` / `*.bin`) was **retired on
  2026-06-30**, along with a history rewrite that purged the weight blobs.

Vimaan runs two models side by side: a **command model** (`vN`) and a
read-only **question model** (`qN`). Install both: answering questions is the
question model's job, and the command model itself knows only two (the time
and a status report).

## Current releases

| Release tag | Model | Notes |
| --- | --- | --- |
| `model-v28` | command model v28: 40 intents, including `None` | the shipped one |
| `model-q2` | question model q2: 13 intents, including `None`; answers, never acts | the shipped one; runs beside v28 |
| `model-v11` | command model v11 | older |
| `model-v10` | command model v10 | older |

Each release has the model, `vimaan-nlu-<version>.tar.gz` (about 245 MB, and
about 260 MB once unpacked), its licence (`LICENSE-Apache-2.0.txt`) and its
model card (`MODEL_CARD.md`). (`v0.1.0` and `v0.2.0` are code releases, not
models.) The gate
results of v28 and q2 are in the [README](../README.md#current-results).

## Install a published model

```bash
scripts/fetch_model.sh v28        # the command model
scripts/fetch_model.sh q2         # the question model
scripts/fetch_model.sh            # the newest command model (model-v*), never a question model
```

- It extracts the model into `ML/models/vimaan_nlu_model_best/<version>/`.
- It uses the GitHub CLI (`gh`) when it is installed and logged in. Otherwise
  it downloads with `curl` from the public release URL,
  `https://github.com/<owner>/<repo>/releases/download/model-<version>/vimaan-nlu-<version>.tar.gz`;
  then a version must be given.
- With no version, it picks the highest `model-vN` by number (so `model-v28`
  beats `model-v9`). A question model is only fetched by name.
- The repository is read from the `origin` remote, and is
  `hasnainrazaa03/Project-Vimaan` if that can't be read.

## Put it in X-Plane

Fetching changes nothing in X-Plane. The plugin uses the copies that
`install_plugin.py` puts into X-Plane, not the repo's folder:

```bash
python scripts/install_plugin.py --xplane "/path/to/X-Plane 12" --model v28 --question-model q2
# --dry-run to preview
```

- It copies the plugin, the runtime `vimaan_nlu` package, the named models and
  the Vosk model (if fetched) into `<X-Plane 12>/Resources/plugins/PythonPlugins/`.
- Without `--model` it takes the highest `vN` in the repo. A question model is
  installed only when named.
- The plugin's voice worker loads the **newest** `vN` and the newest `qN` under
  `PythonPlugins/ML/models/vimaan_nlu_model_best/`. Installing an older version
  does not remove a newer one already there: to roll back, delete the newer
  folder there as well.

The full setup, including XPPython3 and its Python packages, is in the
[README quick start](../README.md#quick-start-from-a-fresh-clone).

## Licence

The models are released under the **Apache License 2.0**
([LICENSE-MODELS](../LICENSE-MODELS)); Vimaan's code is MIT. Each is a modified
version of `distilbert-base-uncased` by Hugging Face (Apache 2.0): fine-tuned,
with an intent head and a slot-tagging head added, on Vimaan's generated
training data ([DATA_SOURCES.md](DATA_SOURCES.md)). Each release's
`MODEL_CARD.md` (`scripts/model_docs.py card <version>`) names the base model,
what was changed, the training data and how to install it. The licence and
card were added to the four model releases already out on 2026-12-03, as extra
files beside the unchanged archives.

## Publish a model (maintainers)

Publish only a model that passed its gate (`scripts/model_gate.py`, or
`scripts/question_gate.py` for a question model). GitHub's "Latest" label
stays on the newest code release (`v0.2.0` on): model releases are created
with `--latest=false`, and `fetch_model.sh` finds the newest command model by
its number.

```bash
scripts/publish_model.sh q2 notes-q2.md     # model-q2
scripts/publish_model.sh v28 notes-v28.md   # model-v28
```

It needs `gh` (logged in, with rights to create releases), `tar` and
`python3`. What it does:

1. **Copies** `ML/models/vimaan_nlu_model_best/<version>/` to a temporary
   folder. In the copy, `train_manifest.json`'s paths inside the repo are made
   repo-relative: the trainer records absolute paths, with the machine's user
   name in them, and the release is public. The model files are packed
   unchanged.
2. **Refuses to publish** if any `.json` file in the copy still contains your
   home folder's path (for example a data file outside the repo).
3. **Packs** `vimaan-nlu-<version>.tar.gz`, with the version folder at its
   top, the Apache 2.0 licence as `LICENSE` and the model card as
   `MODEL_CARD.md` inside it.
4. **Creates the release** `model-<version>`, titled "Vimaan command model vN"
   or "Vimaan question model qN" (a version starting with `q` is a question
   model). The notes come from the notes file; without one, a one-line note
   with the install command. If the release already exists, the archive
   replaces its asset (`--clobber`) and the title and notes stay as they were.
5. **Adds the licence and model card** as assets of the release, and the
   licence paragraph to its notes (once): `scripts/model_docs.py upload`.

A new tag is created on the tip of `main` on GitHub. The commit the model was
trained at is the `git_sha` in its `train_manifest.json`, which ships inside
the archive together with `gate.json`.

**The notes file.** v28's release notes are a model: what the model does,
which model it pairs with, the install commands from a clone (fetch both, then
`install_plugin.py`), and its gate results.

## Why Releases instead of LFS

Git LFS counts model weights against the repository's LFS **storage and
bandwidth quota** and bloats every clone. Release assets don't count against
LFS quota, aren't pulled on `git clone`, and are versioned independently of the
code. Each shipped model is published under a `model-vN` (command) or
`model-qN` (question) tag.

## Note on reclaiming the old LFS storage

The history rewrite removes the weight pointers from git history, but GitHub
does **not** garbage-collect the underlying LFS objects automatically. The
~2.2 GB already uploaded to the repo's LFS store remains until either the
repository is deleted/recreated or GitHub Support is asked to purge it. New
weights published via Releases do not add to LFS usage.
