# Features

A snapshot of what Project Vimaan does today (November 2026). How to set it up and use it is in the [README](README.md); every command and question, with examples, is in [docs/COMMANDS.md](docs/COMMANDS.md); the plan and its history are in [docs/PHASE_PLAN.md](docs/PHASE_PLAN.md).

## Talking to it

- **Talk key** (hold `Z`, or a yoke button bound to `vimaan/push_to_talk`) for commands.
- **Question key** (hold `Shift`+`Z`, or `vimaan/ask`): only ever answered, never acted on.
- **Wake word** "hey copilot", in one breath or after a pause; on by default, with a chime. A speech detector (Silero VAD) finds where the command starts and ends, so a laptop's own microphone near loud speakers still works.
- **Offline speech recognition** (Vosk), decoded while you speak against a grammar of cockpit words (a command grammar and a question grammar), so the reply comes a few hundred milliseconds after you stop.
- Spoken numbers as pilots say them: "two seven zero", "one five thousand", "one two one decimal five", "flight level three five zero", "niner".
- One command at a time: two in one breath are refused.
- A microphone that goes away (unplugged) is noticed and said ("Microphone lost."), and Vimaan switches to the default input.

## What it does

- **Autopilot:** on/off, heading, altitude, flight level, speed and Mach, vertical speed, modes, autothrottle, flight director, yaw damper.
- **Relative commands:** "descend two thousand feet", "turn left twenty degrees", "speed up ten knots".
- **Radios and navigation:** COM and NAV active/standby and swaps, course, transponder code and mode, altimeter.
- **Aircraft:** gear, flaps, speed brakes, autobrake, lights, signs, anti-ice, electrical, fuel pumps, engines (including each jet's start procedure), parking brake.
- **Questions:** flight data, fuel and endurance, radios, transponder, autopilot modes, switches, engine readings, next waypoint, phase of flight, time.
- **Checklists:** before takeoff to shutdown, each item read, checked in the sim and offered to set if wrong; optional suggestions at phase changes.

## Keeping it safe

- **Read-back:** after acting, Vimaan reads the sim back and says what actually happened.
- **Validators** refuse values out of range (never clamped) and ask again for one that lost a digit (a heading said as two digits, a flight level below FL50 or not a multiple of five, "turn left heading" with no number); a **0.55 confidence floor** means an unsure reading is never acted on.
- **"To" or "two":** when they would give two different values, Vimaan asks which ("Heading zero seven zero or two seven zero? Say all three digits.") and sets nothing until you say.
- **Safety rules** hold commands that are dangerous right now (gear up on the ground, flaps above their speed, engine shutdown in flight, an emergency squawk) until you confirm.
- **Flight context:** a phase-of-flight tracker and envelope margins every second; opt-in **callouts** (speed, overspeed, flap speed, gear not down).
- **Autopilot warnings:** disconnects called out with their likely cause; a warning when X-Plane's airliner or A330 autopilot is holding altitude on trim alone.

## Aircraft

Profiled and flown in the sim with every test scenario: Beechcraft Baron 58, King Air C90B, Boeing 737-800, Airbus A330-300, Cessna 172, Cirrus SR22, Citation X, MD-82 and Vision SF50 (all X-Plane 12 defaults). Per-aircraft controls and overrides: [docs/AIRCRAFT_PROFILES.md](docs/AIRCRAFT_PROFILES.md).

## Models

- **Command model v28** and **question model q2**: DistilBERT joint intent and slot models, quantized to int8 on CPU (p95 about 22 ms and 7 ms). Each passed its gate against the previous model; results in the [README](README.md#current-results).
- Training data generated from the command table, with held-out phrasings, recognition noise and negatives; runs averaged into one model.
- Published as GitHub Releases (`scripts/fetch_model.sh v28`, `scripts/fetch_model.sh q2`).

## Tools

- **Overlay** in the sim: what was heard, understood (with a confidence bar) and done, with a fading history.
- **Automated sim testing** (`python -m simtest`): scenarios from tier 1 to landing, go-around, engine restart and the wake word, on nine aircraft, with reports.
- **Dashboard** (`python -m dashboard`): flights, session logs, training runs and evaluations.
- **Log report** (`python scripts/vimaan_log_report.py`).
- `pytest` suite (about 3,900 tests), `ruff`, `mypy`, CI on every PR.

## Not yet

- Doing two commands from one breath (refused for now).
- A conversational co-pilot (planned last, with a local model only).
- Add-on aircraft profiles (the Zibo 737 is parked).
- Windows and Linux: untested (developed and tested on macOS).
