# Production Readiness Checklist

Use this checklist before a release or handoff. Commands assume a clone of the
repository with the models fetched (see the
[README quick start](../README.md#quick-start-from-a-fresh-clone)).

## Version control and release hygiene

- [ ] `origin` is the source of truth, and local `main` matches `origin/main`.
- [ ] Everything in the release reached `main` through a pull request. `main`
  is protected: the `lint-and-test (3.11)` and `lint-and-test (3.12)` checks
  must pass, the branch must be up to date, and history stays linear (PRs are
  squash-merged). See [VERSION_CONTROL.md](VERSION_CONTROL.md).
- [ ] `CHANGELOG.md` updated with the release notes.
- [ ] A code release tag planned if one is wanted (`vMAJOR.MINOR.PATCH`; so far
  there is `v0.1.0`). Model releases are tagged separately (`model-vN`,
  `model-qN`).

## Documentation

- [ ] `README.md` matches what ships: the overview, fresh-clone setup, model
  versions and gate results.
- [ ] `FEATURES.md` reflects shipped capabilities.
- [ ] `CONTRIBUTING.md` reflects the workflow in use.
- [ ] `docs/PROJECT_STRUCTURE.md` reflects the actual tree.
- [ ] `docs/PHASE_PLAN.md` status board is current.
- [ ] The generated files are in sync with the commands table (both exit 0; the
  unit tests check them too):
  - `python scripts/build_command_docs.py --check` (`docs/COMMANDS.md`)
  - `python scripts/build_stt_vocabulary.py --check` (the recognition grammars)
- [ ] Limits are stated: developed and tested only on **macOS (Apple
  Silicon)**, untested on Windows and Linux (README,
  [Platform notes](../README.md#platform-notes)); for simulation only, not
  certified avionics.

## Models

- [ ] A new command model passes the model gate against the shipped one, all
  six gates: `python scripts/model_gate.py vN --baseline v28`. The result is
  written to `gate.json` in the model folder.
- [ ] A new question model passes the question gate:
  `python scripts/question_gate.py qN --baseline q2`.
- [ ] The model folder has its `train_manifest.json` (data file, SHA-256, rows,
  git commit).
- [ ] The training data is licence-clean ([DATA_SOURCES.md](DATA_SOURCES.md)):
  no non-commercial or EULA-gated data, and none of the owner's recordings.
- [ ] Published as GitHub Releases with `scripts/publish_model.sh`, the question
  model first and then the command model, so the command model is marked
  "Latest" ([MODEL_DISTRIBUTION.md](MODEL_DISTRIBUTION.md)).
- [ ] From a fresh clone, `scripts/fetch_model.sh vN` and
  `scripts/fetch_model.sh qN` work, both with `gh` logged in and without it
  (plain `curl`).

## Plugin and the sim

- [ ] `python scripts/check_xplane_refs.py --xplane "/path/to/X-Plane 12"`:
  every dataref and command the plugin uses exists in X-Plane.
- [ ] Installed with
  `python scripts/install_plugin.py --xplane "/path/to/X-Plane 12" --model vN --question-model qN`,
  and Vimaan says "ready" after an aircraft loads.
- [ ] The `simtest` scenarios pass on all nine aircraft:
  `python -m simtest run <scenario> all` for `tier1`, `tier2`, `tier3`,
  `tier4`, `relative`, `checklists-ground`, `checklists-air`, `takeoff`,
  `landing`, `go-around`, `restart` and `wake`. Reports land in
  `~/Vimaan_Logs/test/reports/` ([IN_SIM_TESTING.md](IN_SIM_TESTING.md)).
- [ ] A manual flight with a real voice and microphone (IN_SIM_TESTING.md,
  section 4), read afterwards with `python scripts/vimaan_log_report.py`.
- [ ] Failures are spoken and logged, never silent.

## Security and operations

- [ ] No credentials or secrets are committed (`detect-secrets` baseline,
  pre-commit hooks).
- [ ] Published model metadata holds no local paths (`publish_model.sh`
  refuses to publish otherwise).
- [ ] Dependency versions reviewed (`requirements.txt`).
- [ ] Weights and data sets are not committed; models ship only as release
  assets.
- [ ] Rollback is possible: the previous model release stays published. The
  plugin's voice worker loads the newest `vN` and `qN` installed under
  `PythonPlugins/ML/models/vimaan_nlu_model_best/`, so rolling back means
  installing the older version and removing the newer folder there.

## CI

- [ ] CI is green on the release commit. GitHub Actions runs `ruff check`,
  `ruff format --check`, `mypy`, `compileall` and `pytest` on Python 3.11 and
  3.12, plus a Conventional Commits check on the commits. CI installs no torch,
  so the tests that run a trained model are skipped there.
- Not automated, so run by hand as above: the model and question gates,
  `simtest`, the X-Plane reference check, publishing, and checking links in
  the docs.
