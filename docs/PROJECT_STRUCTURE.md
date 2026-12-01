# Project structure

What lives where in the repo. How the pieces work together at runtime is in [ARCHITECTURE.md](ARCHITECTURE.md). Setup is in the [README](../README.md).

## Top level

```text
Project-Vimaan/
├── plugin/                      the X-Plane plugin (XPPython3)
├── ML/                          runtime package, data generation, training
├── scripts/                     install, models, gates, generated files, log report
├── simtest/                     automated scenarios flown in the sim (development only)
├── dashboard/                   web dashboard: training, inference, evals, flights
├── tests/                       pytest suite; runs without X-Plane
├── docs/                        documentation (14 files, listed below)
├── planning/                    local working notes (gitignored: not in a clone)
├── scratch/                     personal scratch space (gitignored)
├── .github/workflows/           CI: ruff, mypy, pytest; commit-message lint
├── README.md                    overview, setup, use
├── CHANGELOG.md                 changes by release
├── CONTRIBUTING.md              branches, commit style, pull requests
├── FEATURES.md                  what Vimaan does today
├── LICENSE                      MIT
├── pyproject.toml               ruff and mypy settings
├── pytest.ini                   pytest settings and markers
├── requirements.txt             runtime: torch, transformers, vosk, sounddevice, ...
├── requirements-dev.txt         runtime plus pytest, ruff, mypy, pre-commit, detect-secrets
├── requirements-dashboard.txt   the dashboard's extras (FastAPI, uvicorn)
└── requirements-legacy.txt      only for plugin/legacy/
```

Also at the top: `.pre-commit-config.yaml` (whitespace, ruff, detect-secrets and other hooks), `.secrets.baseline` (detect-secrets), `.commitlintrc.json` (Conventional Commits), `.gitattributes` and `.gitignore`.

## `plugin/`

```text
plugin/
├── PI_VimaanCoPilot.py          the plugin: keys, dispatch, handlers, safety, read-backs, flight context
├── stubs/XPPython3/             type stubs for xp, used by mypy only
└── legacy/                      old prototypes, not used (need requirements-legacy.txt)
    ├── AI_CoPilot.py            v1: joblib + MiniLM embeddings; can't run as is
    ├── PI_Vimaan_Whisper.py     Whisper prototype
    └── Plugin_Ref.py            reference snippets
```

Don't copy files into X-Plane by hand. `scripts/install_plugin.py` installs the runtime pieces:

```text
<X-Plane 12>/Resources/plugins/PythonPlugins/
├── PI_VimaanCoPilot.py
└── ML/
    ├── vimaan_nlu/
    ├── utils/
    └── models/
        ├── vimaan_nlu_model_best/v28/, q2/      the models named with --model, --question-model
        └── vosk/vosk-model-small-en-us-0.15/
```

The plugin finds its ML package at `../ML` (run from a clone) or `ML/` beside it (installed).

## `ML/`

```text
ML/
├── vimaan_nlu/                  the runtime package (shipped to X-Plane)
├── data/                        training data generation
├── utils/                       shared helpers (shipped to X-Plane with vimaan_nlu)
├── config/schema_config.py      a derived view of the command table, for the old data scripts
├── evaluation/                  older per-version evaluation scripts and plots
├── experiments/                 the learning-curve experiment and its result
├── train_nlu_model.py           the trainer: writes models/vimaan_nlu_model_best/vN/
├── average_models.py            averages several runs into one model ("model soup")
├── training_monitor.py          live training charts (http://localhost:8788)
├── export_onnx.py               ONNX export and check
├── quantize_model.py            int8 size, latency and accuracy benchmark
├── predict.py                   type a command, see what the newest model makes of it
├── command_tester.py            canned regression check on the newest model
├── merge_datasets.py            old pipeline
├── augment_with_word_forms.py   old pipeline
├── datasets/                    (gitignored) generated data
├── models/                      (gitignored) model versions, the Vosk model
├── training_runs/               (gitignored) each run's live metrics
└── training_plans/              (gitignored) queues of runs the dashboard shows
```

`ML/` is a package root, not an installed package. The plugin, the voice worker, the tests and the scripts put it on `sys.path`.

### `ML/vimaan_nlu/`

The runtime package. The plugin imports only its pure-Python modules; torch, transformers, Vosk and sounddevice load only in the voice worker.

**The command table**

- `commands.py`: every command and question: templates, slots, valid values (`SLOT_VALIDATORS`), command words, handler, safety rules, self-test phrase, X-Plane bindings. The single source of truth.
- `slot_types.py`: the value types the table uses (ranges, word sets, digit patterns).

**Speech and the voice worker**

- `voice_worker.py`: the worker process: microphone, recognition, both models, wake word.
- `worker_client.py`: the plugin's side of the worker: start, restart, non-blocking pipe.
- `audio_capture.py`: hold-to-talk recording with `sounddevice`, mic open between presses for the pre-roll.
- `audio_health.py`: spots a silent microphone.
- `stt.py`: recogniser backends (Vosk streaming; Google and Whisper for comparison).
- `stt_vocabulary.py`: builds and loads the Vosk grammars.
- `command_words.txt`, `question_words.txt`: the two grammars. Generated by `scripts/build_stt_vocabulary.py`; don't edit.
- `wake_word.py`: "hey copilot" between presses, and the command after it.
- `usage.py`: the Mac's CPU, memory and GPU use, sampled by the worker for the logs.

**The models**

- `model.py`: `JointIntentAndSlotModel` (DistilBERT body, intent head, slot head).
- `model_loader.py`: loads a model folder, quantizes it to int8, or loads the ONNX backend.
- `inference.py`: `predict()`: normalize, run the model, extract and tidy slots.
- `normalization.py`: spoken numbers to digits ("two seven zero" to 270), decimals, recogniser quirks.
- `postprocessor.py`: picks slot values from the words, maps verbs to values ("raise" to up), finds ports and squawks.
- `onnx_backend.py`: ONNX Runtime backend, used with `VIMAAN_BACKEND=onnx`.
- `manifest.py`: the `train_manifest.json` written next to each trained model.

**Deciding what to do**

- `validators.py`: checks slot values against the table; the fragment and misheard-number guards.
- `safety.py`: the rules that hold dangerous commands for confirmation, and the confirmation window.
- `pilot_replies.py`: "override", "confirm" and "cancel", matched on the words.
- `questions.py`: spots a question, so it is never acted on.
- `multi.py`: finds two commands said in one breath, so they can be refused.
- `ambiguity.py`: "to" or "two": asks when both readings are valid.
- `relative.py`: relative commands ("turn left twenty", "climb another thousand") and compass headings.

**Acting and answering**

- `aircraft.py`: the loaded aircraft's profile, resolved in layers, and per-aircraft overrides.
- `switches.py`: how each cockpit switch is reached, as steps (knob clicks, buttons, writes).
- `probe.py`: the aircraft probe that measures which controls work.
- `answers.py`: spoken answers to questions, from readings.
- `readback.py`: numbers read digit by digit.
- `checklists.py`: the six checklists, their checks, and when one is suggested.

**Flight context**

- `flight_phase.py`: the phase of flight, from a sample once a second; replayable.
- `envelope.py`: speed margins to the aircraft's limits.
- `callouts.py`: "Speed", "Flap speed", "Gear not down" and the others (opt-in).
- `disconnect.py`: why the autopilot dropped out, and the trim-only altitude hold warning.

**Display, logs and testing**

- `overlay.py`, `overlay_state.py`: the in-sim overlay (ImGui drawing, and a pure state machine).
- `telemetry.py`: the session logs in `~/Vimaan_Logs/`, every stage of every command timed.
- `sim_bridge.py`: the file-based test bridge that `simtest/` drives.
- `__init__.py`: imports torch lazily, so the pure-Python modules load without it.

### `ML/data/`

Current:

- `generate_v2.py`: generates the training data from the command table: `ML/datasets/07_v2/aviation_v2_vN.jsonl`, and with `--questions`, `questions_vN.jsonl`.
- `spoken.py`: how values are said ("two seven zero", "two seventy"); used by `generate_v2.py`.
- `generate_manifest.py`: writes a `train_manifest.json` for a model trained before manifests existed.
- `question_probe_v1.jsonl`: hand-written question phrasings that `generate_v2.py` checks its extra question rows against.

The old pipeline, kept but unused: `generate_slot_dataset.py`, `generate_data_pegasus.py`, `generate_data_flan_t5.py`, `clean_pegasus_dataset.py`, `clean_flan_t5_dataset.py`, `verify_dataset.py`, `dataset_summary.py` (with `ML/merge_datasets.py` and `ML/augment_with_word_forms.py`). They read and write `ML/datasets/01_base/` to `06_clean_flan_t5/`.

### `ML/utils/`

- `file_utils.py`: versioned paths; the newest command model (`vN`) and question model (`qN`).
- `soup.py`: averaging model weights.
- `splits.py`: how a v2 dataset is split into train, dev and test.
- `slot_alignment.py`: slot labels from character spans, for training.
- `dev_score.py`: dev scored the way the gate scores (by the action taken).
- `convergence.py`, `lr_schedule.py`: learning-rate schedules, including "wsd".
- `robust_ft.py`: LP-FT and R-Drop, off unless asked for.
- `eval_metrics.py`, `run_logger.py`: per-class metrics and the live metrics stream.
- `device.py`: picks CUDA, then Apple's MPS, then CPU.
- `dataset_filters.py`: filters used by the old pipeline's cleaning scripts.

### `ML/datasets/` and `ML/models/` (gitignored)

```text
ML/datasets/
├── 07_v2/                       generate_v2.py output
├── 01_base/ ... 06_clean_flan_t5/   the old pipeline's stages
├── external/                    ATC transcripts from scripts/fetch_atc_corpora.py
└── dashboard_uploads/           datasets uploaded in the dashboard

ML/models/
├── vimaan_nlu_model_best/       every model version: vN, qN, named runs (v28-a), <name>-last
├── vosk/                        the Vosk model, from scripts/fetch_vosk_model.py
└── vad/                         the wake word's speech detector (Silero VAD) and its LICENSE, from scripts/fetch_vad_model.py
```

What a model folder holds is in [ARCHITECTURE.md](ARCHITECTURE.md#104-what-a-model-folder-holds). Models are downloaded from GitHub Releases with `scripts/fetch_model.sh` ([MODEL_DISTRIBUTION.md](MODEL_DISTRIBUTION.md)).

## `scripts/`

| Script | What it does |
| --- | --- |
| `install_plugin.py` | Installs the plugin, `vimaan_nlu`, `utils`, the named models and the Vosk model into X-Plane. `--dry-run` previews. |
| `fetch_model.sh` | Downloads a model (`v28`, `q2`) from GitHub Releases. |
| `fetch_vosk_model.py` | Downloads the Vosk small English model (about 40 MB) and checks its SHA-256. |
| `fetch_vad_model.py` | Downloads the wake word's speech detector (Silero VAD 6.3, MIT, 2.2 MB) from its PyPI wheel, takes only the model file and its LICENSE, and checks both SHA-256s. |
| `publish_model.sh` | Publishes a model as the GitHub Release `model-vN` (maintainers). |
| `model_gate.py` | May a command model replace the shipped one? Six gates; writes `gate.json`. |
| `question_gate.py` | The same for a question model. |
| `backend_parity.py` | Do fp32, int8 and ONNX make the same decisions? |
| `build_stt_vocabulary.py` | Regenerates the two Vosk grammars from the command table. `--check` fails if stale. |
| `build_command_docs.py` | Regenerates [COMMANDS.md](COMMANDS.md). `--check` fails if stale. |
| `check_xplane_refs.py` | Checks every dataref and command Vimaan uses exists in an X-Plane install. |
| `build_real_voice_set.py` | Freezes the real-voice test set (`tests/fixtures/real_voice.jsonl`) from labelled recordings. |
| `stt_benchmark.py` | Compares recognisers on recorded commands, end to end. |
| `voice_sets.py` | Phase G.2a, measuring only: a model on voices other than the owner's. Builds three sets (ATCOSIM controllers' commands cut from their callsigns, Speech Commands single words, Kokoro voices in a clean and a noisy room), hears them as the voice worker does and judges them as the gate does. Data and results in `~/Vimaan_Logs/measuring/voices`. |
| `voice_tts.py` | Speaks `voice_sets.py`'s phrases with Kokoro's 28 English voices (Apache 2.0), in its own Python 3.12 environment; never falls back to espeak-ng. |
| `fetch_atc_corpora.py` | Fetches transcripts from open ATC speech corpora into a phrasing bank. |
| `vimaan_log_report.py` | Summarises a session's logs from `~/Vimaan_Logs/`. |
| `bootstrap_github_issues.sh` | One-time set-up of the GitHub issue labels, and issues for the first audit's open items. |

## `simtest/`

Drives Vimaan in a running X-Plane through the test bridge, with voices generated by macOS `say`, and checks the sim after each step. Development only; never shipped to X-Plane. Usage: `python -m simtest ...` ([IN_SIM_TESTING.md](IN_SIM_TESTING.md)).

- `__main__.py`: the command line (`launch`, `fly`, `bridge`, `say`, `read`, `run`, `record`, ...).
- `scenario.py`: steps, checks and the report.
- `bridge.py`: the runner's side of the bridge.
- `xplane.py`: starts X-Plane through Steam, starts a flight through its web API, quits.
- `voice.py`: generated speech, and what Vosk hears in it.
- `understand.py`: what the model makes of a phrase, offline.
- `aircraft_file.py`: numbers from an aircraft's `.acf` file that X-Plane doesn't publish.
- `record.py`: records your own voice for a scenario's phrases.
- Scenarios: `tier1.py` to `tier4.py`, `relative.py`, `checklists.py`, `flights.py` (takeoff, landing, go-around, restart), `wake.py`.

## `dashboard/`

A FastAPI app with a plain JavaScript front end (`static/`). Run with `python -m dashboard` (http://127.0.0.1:8765). Four tabs: Training (live runs and plans), Inference, Evals (each model's gate results), Flights (each session's log and audio). See [dashboard/README.md](../dashboard/README.md).

## `tests/`

The pytest suite. Runs without X-Plane; tests that need torch are skipped where it isn't installed (as in CI).

- `test_*.py`: one file per module or feature.
- `conftest.py`: puts `ML/` on `sys.path`, as the plugin does.
- `fake_xplane.py`: a fake `xp` that knows only datarefs and commands verified against X-Plane 12.4, so the real plugin runs in CI.
- `fixtures/`: recorded flights for phase-tracker replays (`flights/`), the real-voice sets (`real_voice*.jsonl`), the two-commands gold set, and the v11 intent list.
- `audio_fixtures/`: the README and an example manifest. The recordings are gitignored.

## `docs/`

| File | What it covers |
| --- | --- |
| [AIRCRAFT_PROFILES.md](AIRCRAFT_PROFILES.md) | How the loaded aircraft's profile is resolved, the per-aircraft research, and how to run the probe. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | How the pieces work together. |
| [BUGS.md](BUGS.md) | The historical record of the first (Phase 0) audit. Current work is tracked in PHASE_PLAN.md. |
| [COMMANDS.md](COMMANDS.md) | Every command and question. Generated from the command table; don't edit. |
| [DATA_SOURCES.md](DATA_SOURCES.md) | Where the training and test data come from, and which outside speech and ATC data may be used for what. |
| [HARDENING.md](HARDENING.md) | The log of security and robustness passes up to October 2026. Later fixes are in PHASE_PLAN.md and CHANGELOG.md. |
| [IN_SIM_TESTING.md](IN_SIM_TESTING.md) | Setting up XPPython3 and Vimaan's packages in it, the first flight, probing an aircraft, the test bridge and `simtest`, reading the logs. |
| [MODEL_DISTRIBUTION.md](MODEL_DISTRIBUTION.md) | Models as GitHub Releases: fetching and publishing. |
| [OFFLINE_STT.md](OFFLINE_STT.md) | Speech recognition: Vosk, the grammars, saved audio and the benchmark, other backends. |
| [PHASE_PLAN.md](PHASE_PLAN.md) | The build plan: phases, status, measurements and the owner's decisions. The detailed history. |
| [PRODUCTION_CHECKLIST.md](PRODUCTION_CHECKLIST.md) | Checks before a release or handoff. |
| [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) | This file. |
| [ROADMAP.md](ROADMAP.md) | The short version of the plan: what is not built yet, and what became of the old R-01 to R-20 list. |
| [VERSION_CONTROL.md](VERSION_CONTROL.md) | Remotes, branches and a git command reference. |

## Conventions

- **One command table.** Commands are declared only in `ML/vimaan_nlu/commands.py`. The grammars and [COMMANDS.md](COMMANDS.md) are regenerated from it, and tests fail when they drift.
- **Never overwrite a version.** The trainer writes the next `vN` (or a `--name` you give), and the generator the next `aviation_v2_vN.jsonl`.
- **Large files stay out of git.** Datasets, model weights, the Vosk model, training runs and `~/Vimaan_Logs/` are gitignored. Models ship as GitHub Releases.
- **Paths:** scripts under `ML/` find their files relative to their own location, so they run from any working directory. Moving a script means updating those paths.
- **Secrets:** never committed. `detect-secrets` runs in pre-commit.
