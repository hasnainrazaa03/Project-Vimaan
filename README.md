# Project Vimaan ✈️

> AI Co-Pilot for X-Plane: a voice-controlled first officer that understands spoken commands and questions, works offline, and checks what it did in the sim.

[![CI](https://github.com/hasnainrazaa03/Project-Vimaan/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hasnainrazaa03/Project-Vimaan/actions/workflows/ci.yml)
[![Status](https://img.shields.io/badge/status-active%20development-blue)]()
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)]()
[![X-Plane](https://img.shields.io/badge/X--Plane-12%20%2B%20XPPython3-orange)]()
[![Model](https://img.shields.io/badge/model-DistilBERT-yellow)]()

---

## Table of Contents

- [Overview](#overview)
- [Quick start (from a fresh clone)](#quick-start-from-a-fresh-clone)
- [Using it in the sim](#using-it-in-the-sim)
- [How it works](#how-it-works)
- [What you can say](#what-you-can-say)
- [Repository layout](#repository-layout)
- [Tech stack](#tech-stack)
- [Training a model](#training-a-model)
- [Testing](#testing)
- [Current results](#current-results)
- [Project conventions](#project-conventions)
- [Roadmap and known issues](#roadmap-and-known-issues)
- [Contributing](#contributing)
- [License and third-party models](#license-and-third-party-models)
- [Credits](#credits)

---

## Overview

**Project Vimaan** is an experimental AI first officer for the [X-Plane 12](https://www.x-plane.com/) flight simulator. You talk to it the way you would talk to a co-pilot:

- *"heading two seven zero"*, *"descend two thousand feet"*, *"tune com one to one two one decimal five"*, *"gear down"*: Vimaan sets it, reads it back, and checks the sim actually did it.
- *"what's our altitude"*, *"is the parking brake set"*: on the question key, Vimaan answers and never touches anything.
- *"before landing checklist"*: Vimaan reads each item, checks it in the sim, and offers to fix what isn't right.

You can hold a key to talk, or say **"hey copilot"** first. Speech recognition runs **offline** (Vosk, limited to cockpit words), and two small models do the understanding: a **command model (v28)** and a separate **question model (q2)**, both DistilBERT-based. Commands that would be dangerous right now (gear up on the runway, flaps beyond their speed) are held until you confirm them.

The repo holds everything:

- an **X-Plane plugin** (XPPython3) with a separate voice worker process;
- the **NLU models'** data generation, training, averaging and gates;
- an **automated test runner** (`simtest`) that flies scenarios in the sim on nine aircraft;
- a **dashboard** for flights, logs and training runs.

> **Platform:** Vimaan has been developed and tested only on **macOS (Apple Silicon)**. Nothing in its design is Mac-only, but on Windows or Linux it is untested; see [Platform notes](#platform-notes).

---

## Quick start (from a fresh clone)

You need **X-Plane 12**, a microphone and **Python 3.11 or newer** for the tools (CI runs 3.11 and 3.12; a fresh clone also passed on 3.14). The plugin itself runs on XPPython3's own Python. The model download uses the [GitHub CLI](https://cli.github.com/) (`gh`) if it's installed and logged in, and plain `curl` otherwise.

```bash
git clone https://github.com/hasnainrazaa03/Project-Vimaan.git
cd Project-Vimaan
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt

# The models (GitHub Releases, ~250 MB each; weights are not in git)
scripts/fetch_model.sh v28        # command model
scripts/fetch_model.sh q2         # question model

# The offline speech model (Vosk small English, ~40 MB)
python scripts/fetch_vosk_model.py
# The wake word's speech detector (Silero VAD, 2.2 MB)
python scripts/fetch_vad_model.py
```

Then set up X-Plane's Python and install the plugin:

1. **Install XPPython3 4.7.x** into X-Plane and **install Vimaan's Python packages into XPPython3's own Python** (torch, transformers, vosk, sounddevice and the rest). The exact steps, including a macOS code-signing workaround, are in **[docs/IN_SIM_TESTING.md](docs/IN_SIM_TESTING.md)**, sections 1–2.
2. **Install Vimaan into X-Plane** (X-Plane closed):

   ```bash
   python scripts/install_plugin.py --xplane "/path/to/X-Plane 12" --model v28 --question-model q2
   # --dry-run to preview
   ```

   This copies the plugin, the runtime `vimaan_nlu` package, both models, the Vosk model and the speech detector into `Resources/plugins/PythonPlugins/`.
3. **Start X-Plane.** Load an aircraft; Vimaan says **"ready"** when its voice worker has loaded (about 20–30 s).

If something doesn't work, the session logs are in `~/Vimaan_Logs/` (summarise one with `python scripts/vimaan_log_report.py`).

---

## Using it in the sim

| How | What it does |
| --- | --- |
| **Hold `Z`**, speak, release | A command (or a question that can't be mistaken for one). |
| **Hold `Shift`+`Z`**, speak, release | A question. Only ever answered, never acted on. |
| **"hey copilot"** then the command | The wake word, in one breath or after a pause. On by default; a chime says it heard you. |
| **`Ctrl`+`Z`** | Self-test (runs a few typed commands through the model, no speech). |

Bind them to yoke buttons through X-Plane's keyboard/joystick settings: **Vimaan: push to talk** (`vimaan/push_to_talk`) and **Vimaan: ask a question (hold)** (`vimaan/ask`). Other commands to bind:

- **Vimaan: overlay auto / pinned / off** (`vimaan/toggle_overlay`)
- **Vimaan: callouts on/off** (`vimaan/toggle_callouts`)
- **Vimaan: checklists suggested at phase changes on/off** (`vimaan/toggle_checklist_suggestions`)
- **Vimaan: the wake word on/off** (`vimaan/toggle_wake_word`)

The **overlay** (top left) shows what was heard, what Vimaan understood with a confidence bar, the outcome, and a short fading history.

**Settings at launch** (environment variables): `VIMAAN_WAKE_WORD=0` (wake word off), `VIMAAN_CALLOUTS=1` (callouts on), `VIMAAN_CHECKLISTS=1` (checklist suggestions on), `VIMAAN_OVERLAY=auto|pinned|off`, `VIMAAN_SAVE_AUDIO=0`.

> **Privacy:** by default each command's audio is saved under `~/Vimaan_Logs/audio/` so real flights can become a recognition test set. It never leaves your machine. `VIMAAN_SAVE_AUDIO=0` turns it off. The microphone stays open while X-Plane runs (for the wake word and so the first word isn't cut); what it hears between presses is kept in memory only. If the microphone goes away (a headset unplugged), Vimaan says "Microphone lost." and switches to the Mac's default input as soon as it can, saying which ("Microphone: MacBook Pro Microphone.").

---

## How it works

```mermaid
flowchart LR
    A[Talk key / wake word /<br/>question key] --> B[Vosk, offline<br/>command or question grammar]
    B --> C[Normalize<br/>spoken numbers]
    C --> D{Command or<br/>question?}
    D -->|command| E[Command model v28<br/>intent + slots]
    D -->|question| F[Question model q2]
    E --> G[Validators +<br/>safety rules]
    G --> H[Handlers via XPPython3<br/>commands / datarefs]
    H --> I[Read-back check<br/>in the sim]
    F --> J[Answer from<br/>datarefs]
    I --> K[Spoken reply<br/>+ overlay]
    J --> K
```

- **Speech** runs in a separate **voice worker** process, so recognition and the models never stall X-Plane's frame. Vosk decodes while you speak against a **grammar** of cockpit words, so "flaps" can't come out as "slaps". Questions get their own grammar. See [docs/OFFLINE_STT.md](docs/OFFLINE_STT.md).
- **Understanding:** the command model tags the intent and its values ("heading", 270). The question model only answers. A transcript that looks like a question is decoded again with the question grammar.
- **Acting:** values are checked against declarative bounds ([`ML/vimaan_nlu/validators.py`](ML/vimaan_nlu/validators.py)); the safety rules may hold the command; the handler drives the aircraft through X-Plane commands and datarefs, with per-aircraft profiles for add-ons that need their own controls ([docs/AIRCRAFT_PROFILES.md](docs/AIRCRAFT_PROFILES.md)); then Vimaan reads the result back from the sim and says what happened.
- **Flight context:** a phase-of-flight tracker (taxi, takeoff, climb, cruise, approach, landing…) and the aircraft's envelope margins, sampled every second, feed the safety rules, callouts and checklist suggestions.

The full design is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## What you can say

The complete, generated list of commands and questions, with example phrasings, value ranges and the X-Plane controls they drive, is **[docs/COMMANDS.md](docs/COMMANDS.md)**. In short:

- **Autopilot:** on/off, heading, altitude, flight level, speed or Mach, vertical speed, modes (heading, nav, approach, altitude hold, V/S, level change, VNAV, LNAV), autothrottle, flight director, yaw damper.
- **Relative:** *"descend two thousand feet"*, *"climb one thousand"*, *"turn left twenty degrees"*, *"speed up ten knots"*.
- **Radios and navigation:** COM and NAV active and standby, swaps, course, transponder code and mode, altimeter (inHg or hPa, or standard).
- **Aircraft:** gear, flaps (up, down, full, a notch or degrees), speed brakes, autobrake, lights, signs, anti-ice, electrical, fuel pumps, engines and parking brake.
- **Questions** (question key): altitude, speed, heading, vertical speed, fuel and fuel time, radios, transponder, autopilot modes, switches, engine readings, next waypoint, phase of flight, time.
- **Checklists:** before takeoff, after takeoff, approach, before landing, after landing, shutdown.

Two commands in one breath ("gear down and flaps full") are refused: *"One command at a time."* Values outside their range (heading 400, a COM frequency of 140) are refused, never clamped, and a value that seems to have lost a digit is asked for again (a heading said as two digits, a flight level below FL50 or not a multiple of five, "turn left heading" with no number). "To" and "two" sound the same, so when they would give two different values Vimaan asks which, and sets nothing until you say: *"Heading zero seven zero or two seven zero? Say all three digits."*

### Safety interlocks

Commands that are irreversible or dangerous **in the current flight context** must be repeated to confirm before they execute:

| Command | Gated when | Spoken warning |
| --- | --- | --- |
| Gear up | on the ground, below 50 ft AGL, below 1,000 ft AGL when not climbing at 300 fpm or more, or on an approach or landing at any height | "Confirm gear up, low altitude" ("…, on approach") |
| Flaps to a setting, or full | above the flap limit for that setting | "Confirm flaps, above flap speed" |
| Flaps up | airborne, less than 10 kt above the clean stall speed | "Confirm flaps up, slow" |
| Speed brake extend | airborne below 1,000 ft AGL, or on the takeoff roll | "Confirm speed brake, low altitude" ("…, takeoff roll") |
| Engine shutdown | airborne | "Confirm engine shutdown in flight" |
| Battery, generator or avionics off | airborne | "Confirm power off in flight" |
| Fuel pump off | airborne | "Confirm fuel pump off in flight" |
| Pitot heat off | airborne | "Confirm pitot heat off in flight" |
| Parking brake on | ground speed above 5 kt | "Confirm parking brake at speed" |
| Squawk 7500, 7600 or 7700 | always | "Confirm emergency squawk" |

These **fail safe**: if a relevant dataref is unavailable, the situation is treated as risky and gated rather than silently skipped. The phase of flight (approach, landing, takeoff roll) comes from Vimaan's phase tracker; before it has a phase, those rules stand as they were. An aircraft whose file gives no clean stall speed isn't judged by the flaps-up rule. Predictions below a **0.55 confidence floor** are never dispatched at all.

### Autopilot warnings

- **Disconnects:** when the autopilot drops out on its own, Vimaan says so and names the likely cause if it can tell ("Autopilot disconnected. Stick moved."; "…by a switch or button").
- **X-Plane's trim-only altitude hold:** after the SF50 has flown on its autopilot, X-Plane can leave the airliner autopilot (737, MD-82) and the A330's holding altitude on trim alone until X-Plane restarts, and the jet zooms, porpoises or sinks. When altitude hold engages in that state Vimaan says *"Caution: autopilot pitch isn't working. Watch your altitude, and restart X-Plane."*

### Callouts (opt-in)

With callouts on, Vimaan says, at most once every 30 s each, never on the ground or in the last 100 ft: **"Speed"** within 5 kt of the stall speed; **"Overspeed"**, **"Mach"** and **"Gear speed"** beyond Vne/Vmo, Mmo and Vle; **"Flap speed"** within 5 kt of the flap limit; **"Gear not down"** on an approach below 500 ft. They're off by default: bind **Vimaan: callouts on/off** (`vimaan/toggle_callouts`) to a key, or set `VIMAAN_CALLOUTS=1` before launch. The stall speeds are the aircraft file's, for one weight, so "Speed" is a guide.

### Checklists

Say **"before takeoff checklist"** (or after takeoff, approach, before landing, after landing, shutdown). Vimaan reads each item, checks it in the sim and says what it found ("Gear down, checked"), then sums up what is left open. A wrong item is offered: "Landing lights off. Set landing lights on? Say confirm, or cancel." **Confirm** sets it through the same command and safety rules as saying it yourself; **cancel** leaves it open and the checklist goes on; cancel between items stops the checklist. An item the aircraft lacks (fixed gear, no auto brake) is skipped. The lists are in [docs/PHASE_PLAN.md](docs/PHASE_PLAN.md) ("L.4 Checklists"). Suggestions at phase changes ("Before takeoff checklist? Say confirm, or cancel." when taxiing after an engine start) are off by default: bind **Vimaan: checklists suggested at phase changes on/off** (`vimaan/toggle_checklist_suggestions`) to a key, or set `VIMAAN_CHECKLISTS=1`.

### Wake word

Say **"hey copilot"** and then the command, in one breath ("hey copilot, gear down") or after a pause: a short chime says Vimaan heard it. The command goes through the same rules as one on the talk key: one command at a time, the safety holds, the refusals. The wake word is on by default and listens only between presses, never while Vimaan itself is speaking. Nothing said within 4 s of the wake is no command at all. Switch it off and on with **Vimaan: the wake word on/off** (`vimaan/toggle_wake_word`), or start with `VIMAAN_WAKE_WORD=0`. The talk keys work as before. It uses the offline recogniser (Vosk) and the microphone already open between presses; every wake is logged, taken or not ([docs/PHASE_PLAN.md](docs/PHASE_PLAN.md), "L.5 Wake word").

Where the command after "hey copilot" starts and ends is found by a **speech detector** (Silero VAD), which tells a voice from engine noise. It matters with a laptop's **built-in microphone** and the sim through its **speakers**: there the background can be louder than your voice, and judging by loudness lost every command; the detector keeps them. Without its model file (`scripts/fetch_vad_model.py`) the wake word falls back to loudness, which works with a headset.

---

## Repository layout

```
Project-Vimaan/
├── plugin/
│   └── PI_VimaanCoPilot.py      ← the X-Plane plugin (XPPython3 entry point)
├── ML/
│   ├── vimaan_nlu/              ← runtime package: commands table, voice worker, Vosk,
│   │                              grammars, inference, validators, safety, flight phase,
│   │                              questions, checklists, wake word, overlay, test bridge
│   ├── data/generate_v2.py      ← training data generator (from the commands table)
│   ├── train_nlu_model.py       ← trainer (versioned output: models/.../vN/)
│   ├── average_models.py        ← averages several runs into one model
│   ├── config/, utils/, evaluation/
│   └── models/                  ← (gitignored) checkpoints, Vosk model
├── scripts/                     ← install_plugin.py, fetch/publish models, model and
│                                  question gates, grammar builder, log report, …
├── simtest/                     ← automated scenarios flown in the sim through the test bridge
├── dashboard/                   ← web dashboard: flights, logs, training (pip install -r requirements-dashboard.txt; python -m dashboard)
├── tests/                       ← pytest suite (≈3,850 tests; runs without X-Plane)
├── docs/                        ← design, commands, profiles, testing, plan (see below)
└── planning/, scratch/          ← working notes (both gitignored, not in a clone)
```

See [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) for the full map.

---

## Tech stack

- **Models:** PyTorch + Hugging Face Transformers; `distilbert-base-uncased` with a joint head (intent classifier over `[CLS]`, BIO slot tagger). Served **quantized (dynamic int8)** on CPU in the plugin; an ONNX Runtime backend exists (`VIMAAN_BACKEND=onnx`).
- **Speech:** **Vosk** (`vosk-model-small-en-us-0.15`) offline, streaming, with grammars generated from the commands table. Google and Whisper backends remain for comparison (`VIMAAN_STT_BACKEND`).
- **Audio:** `sounddevice` (PortAudio) capture; `numpy`.
- **Simulator:** X-Plane 12 + XPPython3 4.7; overlay drawn with XPPython3's ImGui.
- **Dashboard:** FastAPI + vanilla JS (no build step), Chart.js.
- **Tooling:** `pytest`, `ruff`, `mypy`, `pre-commit`, `detect-secrets`, GitHub Actions CI, Conventional Commits.

---

## Training a model

The training data is generated from the **commands table** ([`ML/vimaan_nlu/commands.py`](ML/vimaan_nlu/commands.py)): every command's templates filled with values said the ways pilots say them, wrapped in polite or terse variants, with some recognition noise seen in real flights, plus negatives (chatter, fragments) that teach the model what is *not* a command. About 15% of each command's templates are held out, so the test measures new phrasings, not memorised ones.

```bash
python ML/data/generate_v2.py                 # -> ML/datasets/07_v2/aviation_v2_vN.jsonl
python ML/data/generate_v2.py --questions     # -> ML/datasets/07_v2/questions_vN.jsonl
# Without --dataset the trainer takes the newest of these (questions_vN with --select questions).
python ML/train_nlu_model.py --dataset ML/datasets/07_v2/aviation_v2_vN.jsonl --select actions
python ML/train_nlu_model.py --dataset ML/datasets/07_v2/questions_vN.jsonl --select questions
python ML/average_models.py vA vB vC --within 0.02 --out vN   # average runs ("model soup")
python scripts/model_gate.py vN --baseline v28                # may it replace v28?
python scripts/question_gate.py qN --baseline q2              # the question model's gate
scripts/publish_model.sh vN                                   # GitHub Release model-vN
```

The **model gate** decides whether a new model may replace the shipped one: new phrasings, old data judged by the action the plugin would take, gold utterances, the owner's real voice, negatives and latency ([`scripts/model_gate.py`](scripts/model_gate.py)). How each model was built and why is recorded in [docs/PHASE_PLAN.md](docs/PHASE_PLAN.md). The original pipeline (Pegasus and FLAN-T5 paraphrasing, `ML/data/generate_slot_dataset.py` and friends) is kept but no longer used.

Watch a run live: `python ML/training_monitor.py` (http://localhost:8788), or the dashboard's Training tab.

---

## Testing

- **Unit tests** (no X-Plane needed): `pip install -r requirements-dev.txt`, then `pytest`. CI runs them with `ruff` and `mypy` on every PR.
- **In the sim:** `simtest` drives Vimaan and the sim through a test bridge, speaking with generated voices (macOS `say`) and checking the sim after each step:

  ```bash
  python -m simtest run tier1 baron --launch     # starts X-Plane through Steam if needed
  python -m simtest run landing all              # all nine aircraft
  ```

  Scenarios: `tier1`–`tier4`, `relative`, `checklists-air`, `checklists-ground`, `takeoff`, `landing`, `go-around`, `restart`, `wake`. Aircraft: `baron`, `kingair`, `737`, `a330`, `c172`, `sr22`, `citx`, `md82`, `sf50`, or `all` / `new`. Reports land in `~/Vimaan_Logs/test/reports/`. Details and the manual test flight: [docs/IN_SIM_TESTING.md](docs/IN_SIM_TESTING.md).

---

## Current results

**Command model v28** (model gate against v27, all six pass):

| Gate | Result |
| --- | --- |
| New phrasings (28,247 rows from held-out templates) | intent 0.9997, slot F1 0.9999 |
| Old data, judged by the action taken (25,214) | 24,340 right, 872 refused, **2 wrong** |
| Gold utterances | 127/127 right; 19/19 fragments not acted on |
| Real voice (118 of the owner's recordings, as Vosk heard them) | 89 right, 29 refused, **0 wrong** |
| Negatives (chatter, fragments) | 2,239 of 2,240 refused |
| Latency (quantized, CPU) | p95 21.8 ms |

**Question model q2** (question gate against q1): new phrasings intent 0.9990 (14,050 rows); gold 20/20 questions right and 96/96 commands and fragments not answered; 6,381 of 6,386 non-questions declined; p95 7.2 ms.

**In the sim** (`simtest`, full sweep 2026-12-01): every scenario on all nine aircraft, about 6 hours in one X-Plane session. 103 of 108 runs passed. The other five were the test's own flying (two landing rollouts and an A330 glideslope capture, all passing when re-run) or the generated test voice misheard (twice: "prop heat" heard "probe heat" turned the A330's pitot heat on; a heading missing a digit was asked again). The sweep also found X-Plane's trim-only altitude hold on the A330 (see [Autopilot warnings](#autopilot-warnings)), which Vimaan now warns about there too.

**Other people's voices** (2026-11-30): on 2,552 commands from 10 real air traffic controllers (ATCOSIM), voices Vimaan never learned from, it acts wrongly on 1.1% and asks again or refuses when the words don't add up; on 28 synthetic voices (Kokoro) in a noisy room, 4.8%. Nearly all the wrong ones are a number heard wrong but still plausible, which the read-back is there to catch ([docs/PHASE_PLAN.md](docs/PHASE_PLAN.md), "Phase G").

**The owner's voice in a loud cabin** (2026-11-30): the 737 through a laptop's speakers, with the laptop's built-in microphone. The wake word caught all 9 "hey copilot"s and 7 of the 9 commands were right first time. One was refused and right when said again; one wrong heading ("two" heard as "to") is now asked about instead.

> These are synthetic held-out sets plus one speaker's real voice. Other voices and accents are measured with generated speech only so far; see [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) and [docs/PHASE_PLAN.md](docs/PHASE_PLAN.md) ("Phase G").

---

## Platform notes

Vimaan's plugin, voice worker and models are plain Python on top of XPPython3, PyTorch, Vosk and PortAudio, all of which run on Windows and Linux, and the worker is started with XPPython3's own Python wherever it lives. But only macOS has ever been tried, and some pieces around it are Mac-specific:

- **Setup docs:** the XPPython3 paths in [docs/IN_SIM_TESTING.md](docs/IN_SIM_TESTING.md) (`mac_x64/…`), the macOS quarantine flag and the arm64 code-signing workaround.
- **`simtest`:** generated voices use macOS `say`; it finds X-Plane under `~/Library/Application Support/Steam/…` and launches it through Steam with `open`.
- **Audio devices** and microphone permissions behave differently per OS and haven't been checked elsewhere.

If you try it on Windows or Linux, an issue with what worked and what didn't is very welcome.

---

## Project conventions

- **Commands live in one table** ([`ML/vimaan_nlu/commands.py`](ML/vimaan_nlu/commands.py)): templates, slots, handlers, safety; the training data, grammars and [docs/COMMANDS.md](docs/COMMANDS.md) are generated from it (`scripts/build_stt_vocabulary.py`, `scripts/build_command_docs.py`; tests fail if they drift).
- **Never overwrite** a model or dataset version: the trainer and generator write the next `vN`.
- **Grammar and safety-rule changes are measured first** and approved by the owner; models replace the shipped one only through the gate.
- **Datasets and model weights are never committed**; models ship as GitHub Releases ([docs/MODEL_DISTRIBUTION.md](docs/MODEL_DISTRIBUTION.md)).

---

## Roadmap and known issues

- 🗺️ Plan, status and decisions, phase by phase: [docs/PHASE_PLAN.md](docs/PHASE_PLAN.md)
- 🐞 Known bugs: [docs/BUGS.md](docs/BUGS.md)
- 🚀 Roadmap: [docs/ROADMAP.md](docs/ROADMAP.md)
- ✈️ In-sim testing and reading the logs: [docs/IN_SIM_TESTING.md](docs/IN_SIM_TESTING.md)
- 🧭 Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- 📜 Change history: [CHANGELOG.md](CHANGELOG.md)

Not built yet: doing two commands from one breath (refused for now), a conversational co-pilot (planned last, with a local model only), and profiles for some add-on aircraft (the Zibo 737 is parked).

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for branch strategy, commit conventions (Conventional Commits) and PR expectations. `main` is protected: PRs need the CI checks and a linear history.

> ⚠️ **Never commit secrets.** If you discover a leaked secret in history, rotate it immediately and follow [GitHub's sensitive data removal guide](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository).

---

## License and third-party models

The code is released under the [MIT License](LICENSE) © 2026 Hasnain Raza, Aryan Shukla, Vyom Shukla.

**Vimaan's models** (the GitHub Releases `model-v28`, `model-q2` and earlier) are released under the [Apache License 2.0](LICENSE-MODELS). Each is a modified version of **DistilBERT** `distilbert-base-uncased` (Hugging Face, Apache 2.0): fine-tuned, with intent and slot-tagging heads added, on Vimaan's generated training data. Each release carries the licence and a model card ([docs/MODEL_DISTRIBUTION.md](docs/MODEL_DISTRIBUTION.md#licence)).

Downloaded separately and not part of this repository:

- **Vosk** `vosk-model-small-en-us-0.15` (offline speech recognition): Apache 2.0, Alpha Cephei.
- **Silero VAD** 6.3 (the wake word's speech detector; only its model file is used): MIT, Silero Team. Its licence is shipped beside the model.
- **DistilBERT** `distilbert-base-uncased` (the base of Vimaan's models, fetched by the trainer): Apache 2.0, Hugging Face.

> Project Vimaan is for **flight simulation only**. It is not certified avionics and must never be used for real-world flight operations.

---

## Credits

Project Vimaan is developed and maintained by **Hasnain Raza**, **Aryan Shukla**, and **Vyom Shukla**.
