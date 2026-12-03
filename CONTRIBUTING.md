# Contributing

## Branch Strategy

The default and only long-lived branch is `main`.

Use this branch model:

1. Sync base branch (`main`) from `origin`.
2. Create feature branch from updated `main`.
3. Commit logically grouped changes.
4. Push to `origin` and open PR.
5. Merge after review and validation.

`main` is protected: changes land only through a PR, the CI checks
`lint-and-test (3.11)` and `lint-and-test (3.12)` must pass, and history stays
linear (PRs are squash-merged; rebase a PR that falls behind `main`).

## Development Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt     # requirements.txt plus pytest, ruff, mypy, pre-commit
pre-commit install                      # the same checks CI runs, on every commit
pytest                                  # no X-Plane needed
```

The dashboard needs `pip install -r requirements-dashboard.txt`. Models and the
speech model are fetched as in the README's quick start. A fresh clone set up
this way, with v28 and q2 fetched, passed 3,949 tests (3 skipped) on
2026-12-03.

## Remote Roles

- `origin`: source-of-truth repository (`hasnainrazaa03/Project-Vimaan`).

## Local Sync Workflow

```bash
git checkout main
git pull --ff-only origin main
```

## Feature Workflow

```bash
git checkout main
git pull --ff-only origin main
git checkout -b feature/short-description

# work
git add .
git commit -m "feat: short description"
git push -u origin feature/short-description
```

## Commit Style

Commit messages and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/),
checked in CI: `type(scope): summary`, header at most 100 characters
(e.g. `fix(plugin): ...`, `feat(simtest): ...`, `docs(plan): ...`). Types:

- `feat:` new functionality
- `fix:` bug fix
- `docs:` documentation updates
- `refactor:` internal improvements without behavior changes
- `chore:` maintenance changes
- `test:` test additions/updates

## Pull Requests

PRs should include:

- summary of changes
- reason/problem statement
- test/validation notes
- rollback considerations (if impactful)

## Data and Model Artifacts

- Datasets and model weights are never committed. Models ship as GitHub
  Releases: `scripts/publish_model.sh vN` (see [docs/MODEL_DISTRIBUTION.md](docs/MODEL_DISTRIBUTION.md));
  a model replaces the shipped one only after `scripts/model_gate.py` (or
  `scripts/question_gate.py`) passes.
- Keep generated dataset versioning consistent (`_vN` pattern).
- Document dataset generation parameters in PR description.
- Grammar and safety-rule changes are measured first, and the measurement goes
  in the PR.

## Documentation Requirements

For any user-visible or workflow-impacting change, update what it touches
(and when a new model is installed for use, publish it):

- `README.md`
- `CHANGELOG.md`
- `FEATURES.md`
- relevant file in `docs/`
