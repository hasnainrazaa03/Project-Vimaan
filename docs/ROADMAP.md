# Roadmap

The plan, its order and every decision live in
[PHASE_PLAN.md](PHASE_PLAN.md), with the
[status board](PHASE_PLAN.md#status-board) at the top. This page is the short
version: what is left, and what became of the old R-01 to R-20 list.

## Not built yet

- **Doing two commands from one breath** (L.3.2). Today Vimaan finds them and
  refuses ("One command at a time"), doing neither. Doing both was deferred by
  the owner on 2026-11-27. See
  [L.3](PHASE_PLAN.md#l3-two-commands-in-one-breath).
- **A conversational copilot** (Phase C): free speech answered and acted on
  through the same handlers, safety rules and read-backs. The last phase, with
  a local model only (no cost per use); not designed yet. See
  [Phase C](PHASE_PLAN.md#phase-c-conversational-copilot--last).
- **Add-on aircraft.** The Zibo 737 profile was started and then parked by the
  owner (branch `feat/zibo`) until the existing aircraft are production ready.
  Paid add-ons such as the ToLiss A3xx are skipped. See
  [Later (L)](PHASE_PLAN.md#later-l).
- **Windows and Linux:** untested. Vimaan has only been run on macOS (Apple
  Silicon); see the README's [platform notes](../README.md#platform-notes).
- **Generalization, the open step** (Phase G): other people recording the
  checklist phrases, kept as a test set and never trained on (G.4). It needs
  volunteers. G.2 (measured on other voices, with refusals built from it)
  and G.3 (confidence can't separate right from wrong) are done. See
  [Phase G](PHASE_PLAN.md#phase-g-generalization-beyond-one-voice) and
  [DATA_SOURCES.md](DATA_SOURCES.md).

## Left to check

- **Unplugging a microphone** mid-flight (#133): built, installed and tested
  without hardware. The owner's check with a real plug-in microphone is
  still to do.

The full sweep ran on 2026-12-01: 103 of 108 runs passed, and none of the
five failures was a fault in Vimaan. It found the A330 going trim-only after
the SF50, as the 737 does, and #145 added the A330 to the warning. See
[Readiness sweep and open items](PHASE_PLAN.md#readiness-sweep-and-open-items).

## The old list

| ID | Item | Now |
| --- | --- | --- |
| R-01 | Speech recognition off X-Plane's main thread | Done, and further: recognition and the models run in a separate voice-worker process. |
| R-02 | Explicit on/off | Done (B-005 in [BUGS.md](BUGS.md)). |
| R-03 | No automatic `pip install` | Done (B-003, B-004). |
| R-04 | Rename `core` to `vimaan_nlu` | Done (B-007). |
| R-05 | Spoken read-back | Done: each command is read back, and the result is checked in the sim. |
| R-06 | Confidence floor | Done at **0.55** (not 0.7): below it nothing is done and Vimaan says "Please repeat that". |
| R-07 | More commands | Mostly done: NAV 1 and 2, transponder code and mode, lights, speed brake, auto brake, fuel pumps, anti-ice, electrical. Not built: ADF, VHF channel select and audio panel, pitch trim, and the APU as a command of its own (on the jets, "start engine" starts the APU first when there is no starting air). |
| R-08 | Per-aircraft profiles | Done as overrides in `ML/vimaan_nlu/aircraft.py` ([AIRCRAFT_PROFILES.md](AIRCRAFT_PROFILES.md)); nine aircraft tested. |
| R-09 | Offline speech recognition | Done with **Vosk**, not Whisper ([OFFLINE_STT.md](OFFLINE_STT.md)). Whisper and others were compared in G.5; Vosk stays, since every other recogniser adds delay after the key is released. |
| R-10 | Asking for a missing part of a value | Not as written. A number that looks clipped or that lost a digit is refused ("Say the whole number"), a value out of range is refused, and when "to" and "two" give two valid values Vimaan asks which. It doesn't ask for the missing part. |
| R-11 | Install script | Done as `scripts/install_plugin.py`. |
| R-12 | Smaller, faster model | Dynamic int8 quantization (the plugin's default) and an ONNX Runtime backend (`VIMAAN_BACKEND=onnx`) are built; v28's p95 is 21.8 ms on CPU. The size goal (under 50 MB) is not met: about 260 MB on disk. |
| R-13 | Multi-turn dialog | Not built. Vimaan keeps only short exchanges it started itself: safety confirmations, "did you mean", the "to"/"two" question and checklist offers. Free conversation is Phase C. |
| R-14 | Wake word | Done as **"hey copilot"** on Vosk (L.5), not "Hey Vimaan" with openWakeWord. |
| R-15 | ATC chatter | Not in the plan. |
| R-16 | Learning from pilot corrections | Not in the plan. The owner's recordings are test sets only and are never trained on. |
| R-17 | Tests and CI | Done: pytest, ruff, mypy and a Conventional Commits check in GitHub Actions; the test jobs are required on `main`. |
| R-18 | Dataset manifest | Done another way: each model's `train_manifest.json` records its data file, SHA-256, row count and git commit, and the generator writes a `.stats.json` next to each data set. |
| R-19 | Type hints, ruff, mypy | Done: ruff on all code; mypy on `ML/vimaan_nlu` and the plugin. |
| R-20 | Documentation site | Not built. |

Adding a command now starts in the commands table
(`ML/vimaan_nlu/commands.py`): its templates, slots, handler and safety rules.
The grammar, [COMMANDS.md](COMMANDS.md) and the training data are generated
from it; then a new model is trained and must pass the gate.

## Out of scope

- Real avionics certification (DO-178C). **Project Vimaan is for simulation
  only.**
- Speech synthesis of full ATC voices (needs licensed voice models).
