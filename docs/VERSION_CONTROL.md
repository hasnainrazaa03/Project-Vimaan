# Version Control Guide

## Remote Topology

Use this setup:

- `origin`: your repository (single source of truth)

Current intended values:

- `origin`: `https://github.com/hasnainrazaa03/Project-Vimaan.git`

## One-Time Setup

If `origin` is missing or incorrect:

```bash
git remote add origin https://github.com/hasnainrazaa03/Project-Vimaan.git
```

If old `origin` must be removed first:

```bash
git remote remove origin
git remote add origin https://github.com/hasnainrazaa03/Project-Vimaan.git
```

## Verify Remotes

```bash
git remote -v
```

Expected pattern:

- origin fetch/push -> source-of-truth repository

## Sync Main

```bash
git checkout main
git pull --ff-only origin main
```

Nothing is pushed to `main` directly; see below.

## How `main` is protected

- Changes reach `main` only through a pull request.
- The CI checks `lint-and-test (3.11)` and `lint-and-test (3.12)` must pass,
  and the branch must be up to date with `main` before it merges.
- History stays linear: no merge commits on `main`. PRs are squash-merged, so
  the PR title becomes the commit on `main` and follows
  [Conventional Commits](https://www.conventionalcommits.org/) like every
  commit (a CI check lints them).

Work is planned in [PHASE_PLAN.md](PHASE_PLAN.md) and done in pull requests,
one branch per change.

## Safe Reset Procedure (When Replacing Local State)

Use only when intentionally discarding local working tree history/state.

```bash
git fetch origin
git checkout main
git reset --hard origin/main
```

Before this operation, always create backup snapshot of local files and ensure no uncommitted work is needed.

---

## Quick command reference

> The everyday workflow distilled into copy-pasteable blocks. For the
> rationale and branch strategy, see [CONTRIBUTING.md](../CONTRIBUTING.md).

### Refresh main

```bash
git checkout main
git pull --ff-only origin main
```

### Start a branch

Name it after the kind of change, as the commits are (`feat/…`, `fix/…`,
`docs/…`, `chore/…`):

```bash
git checkout -b feat/short-description
```

### Commit and push the branch

```bash
git add <files>
git commit -m "feat(scope): describe your change"
git push -u origin feat/short-description
```

### Open the pull request and merge it

```bash
gh pr create --fill             # or open it on GitHub
gh pr checks --watch            # wait for the required checks
gh pr merge --squash            # once they pass (or "Squash and merge" on GitHub)
```

If `main` moved on while the PR was open, bring the branch up to date:

```bash
git fetch origin
git rebase origin/main
git push --force-with-lease
```

### Clean up the branch

```bash
git checkout main && git pull --ff-only origin main
git branch -D feat/short-description              # local (-D: git doesn't count a squash merge as merged)
git push origin --delete feat/short-description   # remote
git fetch -p                                      # prune stale refs
```

### Inspect history

```bash
git log --oneline --graph --decorate -n 20
git var GIT_AUTHOR_IDENT     # confirm commit identity
```

---

## Release tagging & model artifacts

Trained model folders live under `ML/models/vimaan_nlu_model_best/` and are
**gitignored** (about 260 MB each on disk). They ship as **GitHub Release
assets** instead; the full how-to, with the current releases, is
[MODEL_DISTRIBUTION.md](MODEL_DISTRIBUTION.md).

### Naming convention

- Code releases: `v<MAJOR>.<MINOR>.<PATCH>` (so far `v0.1.0`).
- Command models: `model-vN` (e.g. `model-v28`). Question models: `model-qN`
  (e.g. `model-q2`). `N` is the model folder's version, independent of the
  code version.
- Each model release has one asset, `vimaan-nlu-<version>.tar.gz` (about
  245 MB). It holds the whole model folder, including its `train_manifest.json`
  (data file, SHA-256, rows, the git commit it was trained at) and `gate.json`.

### Cutting a model release

Only a model that passed its gate (`scripts/model_gate.py`, or
`scripts/question_gate.py` for a question model) is published.

```bash
scripts/publish_model.sh q2 notes-q2.md     # the question model
scripts/publish_model.sh v28 notes-v28.md   # the command model ("Latest" stays on the code release)
```

`publish_model.sh` makes local paths in `train_manifest.json` repo-relative,
refuses to publish if one remains, and creates the release `model-<version>`
(or replaces its asset if the release exists). When the tag is new, GitHub
creates it on the tip of `main`; the commit the model was actually trained at
is the `git_sha` in its manifest. Details in
[MODEL_DISTRIBUTION.md](MODEL_DISTRIBUTION.md#publish-a-model-maintainers).

### Consuming a model release

```bash
scripts/fetch_model.sh v28    # into ML/models/vimaan_nlu_model_best/v28/
scripts/fetch_model.sh q2
python scripts/install_plugin.py --xplane "/path/to/X-Plane 12" --model v28 --question-model q2
```

Fetching puts the model in the repo only. In the repo, `ML/predict.py` loads
the newest `vN` there. The plugin uses what `install_plugin.py` copied into
X-Plane's `PythonPlugins/ML/models/vimaan_nlu_model_best/`: its voice worker
loads the newest `vN` and the newest `qN` found there.

---

## Backup & disaster recovery

The repo's source of truth is **GitHub** (`origin/main`). Everything
else is reconstructible.

### What is backed up where

| Asset | Backup location | Recreate by |
| --- | --- | --- |
| Source code | `origin/main` on GitHub | `git clone` |
| Trained models (`ML/models/`) | GitHub Releases (one per `model-vN` or `model-qN` tag) | `scripts/fetch_model.sh <version>` |
| Datasets (`ML/datasets/`) | Not backed up; regenerated | `ML/data/generate_v2.py`; the arguments each data version used are in [PHASE_PLAN.md](PHASE_PLAN.md), and `dataset_sha256` in the model's `train_manifest.json` tells you whether the regenerated file is the same |
| Secrets (HF token, etc.) | Local `.env`, never in git | re-issue via HuggingFace settings |
| `.secrets.baseline` | git-tracked | regenerated with `detect-secrets scan` |

### Recovery scenarios

1. **Laptop wiped, only GitHub left.**
   ```bash
   git clone https://github.com/hasnainrazaa03/Project-Vimaan.git
   cd Project-Vimaan
   python3 -m pip install -r requirements-dev.txt
   scripts/fetch_model.sh v28
   scripts/fetch_model.sh q2
   python scripts/fetch_vosk_model.py
   ```
   Datasets are not on GitHub by design (too large); regenerate them
   with `ML/data/generate_v2.py` if you need to retrain.

2. **GitHub repo deleted or compromised.**
   - Local clones (your laptop, any collaborator's) still contain full
     history — `git push` to a new remote restores `origin`.
   - Republish the model releases with `scripts/publish_model.sh` from any
     machine that still has the model folders.

3. **Local working tree corrupted (mid-merge, bad rebase, etc.).**
   - `git reflog` recovers any commit that was HEAD in the last 90 days
     (default reflog expiry).
   - For shared branches, the remote copy is authoritative — re-fetch
     and reset.

### Hygiene checklist (run quarterly)

```bash
# 1. Verify GitHub still has every model release you expect.
gh release list

# 2. Re-run secrets scan with the latest detect-secrets ruleset.
python3 -m detect_secrets scan --baseline .secrets.baseline

# 3. Confirm no large files snuck in.
git ls-files | xargs -I{} stat -f "%z %N" "{}" 2>/dev/null \
  | sort -n -r | head -20
```
