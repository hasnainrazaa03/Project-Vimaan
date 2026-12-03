# Changelog

All notable changes to this project are documented in this file.

The format is inspired by Keep a Changelog and this project aims to follow Semantic Versioning for tagged releases.

## [Unreleased]

### Changed
- GitHub's "Latest" label stays on the newest code release (v0.2.0 on): `scripts/publish_model.sh` creates model releases with `--latest=false`. `fetch_model.sh` already finds the newest command model by its number, not by the label.

## [0.2.0] - 2026-12-03

The first code release since v0.1.0 (2026-08-11): everything under this heading
and under "2026-11-29" below. Shipped models: command model **v28** and question
model **q2** (GitHub Releases `model-v28`, `model-q2`), now under Apache 2.0.
Checked before release: a full sweep in the sim, every scenario on all nine
aircraft (103 of 108 runs, none of the failures Vimaan's), and the README's quick
start followed word for word in a fresh clone (3,949 tests passed).

### Fixed
- Test tool (`simtest`): the twins' landing rollout stays straight. Every Baron and King Air rollout drifted away from the side being braked, and measured on the runway their added brakes don't steer as toe brakes do, while that much braking makes both unstable (from 60 kt the King Air spun round, twice). They now roll out on the parking brake at 0.2 with the rudder alone: six landings, every rollout within 5.3°. Each roll's steering is kept tick by tick in the report. The jets' "no prop heat" step says "propeller heat on" (the test voice's "prop" was heard "probe" on every A330 run), and a wake command heard with a word swapped and refused ("heading one h zero") is said again once, by voice.
- An autopilot that drops out seconds after Vimaan turned it on is called out ("Autopilot disconnected."), not taken as Vimaan's doing. Vimaan's "autopilot on" fires the same toggle as "off", and any toggle Vimaan had fired in the last 4 s made a drop its own, so nothing was said. In the sim the A330 at 150 kt dropped its autopilot 1 s after "altitude hold", 3 s after "autopilot on", without a word. Each command Vimaan fires now carries what it meant, and only an "off" counts. Over the flight logs, 136 drops had been put down to Vimaan: the 133 right after "autopilot off" stay quiet, and the 3 real ones (two A330s at low speed, one after "autopilot on" on 2026-11-12) are now called out.
- The trim-only altitude-hold warning covers the A330. In the full sweep (2026-12-01), after the SF50's runs, the A330's autopilot (X-Plane type 12) held altitude on trim alone as the 737's does: its elevator servo at exactly 0, sinking at up to 2,500 ft/min, and one A330 flew into the ground after its run. Vimaan watched only the 737's and MD-82's autopilot type, so it said nothing. The test runner's check and its start-of-run notice cover the A330 too. Checked in the sim: a healthy A330 never read exactly 0 (128 readings on altitude hold, three full flights unflagged), and after an SF50 flight it read 0 in 58 of 58 and was flagged.
- A flight level that isn't a multiple of five ("two six zero" heard "two six seven": FL 267) gets "Say the whole number", and "turn left heading" or "fly heading" with the number lost gets "Say the heading" instead of turning on the heading mode. On the ATCOSIM controllers Vimaan never learned from, wrong actions 68 → 29 of 2,552; the gate's counts unchanged.
- The gate judges commands as the plugin's handlers do: "autopilot up" or "select flaps" is asked about ("On or off?", "Flaps up or down?"), and the gate had counted it as acted. `validators.handler_asks` mirrors the handlers, and a test drives each of them with a value it doesn't take. v28's gate counts are unchanged.
- A flight level or heading that lost a digit is asked for again, not set: "flight level three three zero" heard "flight level three three" set FL 33, and "heading one eight zero" heard "heading one zero" set 010. A flight level below FL50 (unless said as all three digits, "zero four zero") gets "Say the whole number", a heading or course said as two digits "Say the heading as three digits". On real controllers' speech Vimaan had never learned from (ATCOSIM), wrong actions 202 → 68 of 2,555, nothing right refused; the owner's recordings, gold and the gate's old data unchanged.
- A heading, course or flight level heard as "to" and two digits is asked, not set: in the loud-cabin test "heading two seven zero" was heard "heading to seven zero" and 070 was set. Vimaan now asks "Heading zero seven zero or two seven zero? Say all three digits.", the question it already asks for "heading two twenty". Over every transcript kept (748 heading, course and flight-level commands in the flight logs, 624 in test reports, the owner's recordings, 12,000 training texts, 2,810 controller transmissions), three ask that didn't before, and nothing else changes.
- The wake word is no longer deaf for minutes after a quick run of replies. Vimaan added each reply's speaking time to the last, as if X-Plane queued them, but X-Plane stops what it is saying when given something new (measured in the sim: a long reply cut off 1 s in by the next). Only the latest reply now counts. Numbers count as the words said ("8210" is five): a status reply took 7.5 s to say against an estimate of 6.4 s.
- A microphone unplugged mid-flight is noticed: on macOS the stream just goes quiet, and Vimaan heard nothing (talk key and wake word) without saying so. An open stream with no sound for 1 s is now taken as lost: Vimaan says "Microphone lost.", looks for devices again, opens the default input every 2 s until one opens, and names it ("Microphone: MacBook Pro Microphone.").
- An engine's N1 or N2 heard as "an one" / "an two" is read as "n one" / "n two": the question grammar has "an" (for "give me an update") and it sounds like the letter. Generated voices: N1/N2 questions right 23 → 88 of 210, nothing else changed.
- The landing test: the aircraft without an autothrottle leave the throttle where it is for the last 100 ft (the King Air's throttle hold climbed it back to 206 ft); the rollout steers with the brakes, left and right, as well as the rudder (the King Air swung 19° and the SR22 15° at full rudder; the parking brake still stops it); and "gear up on approach" is said once the approach is steady, 10 s descending in the approach phase (the SF50 porpoised after full flaps, its phase a climb at the peaks). Sim checks can now ask for a condition held without a break (`steady_sec`).
- The trainer without `--dataset` takes the newest generator-v2 set (`aviation_v2_vN.jsonl`, or `questions_vN.jsonl` with `--select questions`), not the old pipeline's merged set that no shipped model has used since v11.

### Added
- **The models' licence:** Vimaan's models are released under Apache 2.0 (`LICENSE-MODELS`), as their base, DistilBERT, is. Each model release carries the licence and a model card (`scripts/model_docs.py`: the base model, what was changed, the training data); `scripts/publish_model.sh` packs both into new archives. The four model releases already out (v10, v11, q2, v28) got them as extra files beside their unchanged archives.
- Phase G.2b tools, tried and not adopted: `scripts/voice_sets.py swaps` counts how the recogniser heard each word on the voices it may learn from (`ML/data/measured_swaps.json`), and `ML/data/add_measured_noise.py` adds those swaps to an existing data set's training rows without changing a label. v29-a trained on it (data v21) did slightly worse than its twin on voices it never learned from, so no model uses it.
- Measuring a model on voices other than the owner's (Phase G.2a): `scripts/voice_sets.py` builds three sets (10 real controllers from ATCOSIM, 7,000 single words from Speech Commands, and Vimaan commands spoken by Kokoro's 28 English voices clean and in a noisy room via `scripts/voice_tts.py`), hears them as the voice worker does and judges them as the gate does. v28: 7.9% wrong on the controllers, 0.7% on Kokoro clean, 5.2% in the room; nearly every wrong action at 0.99 confidence or more. Measuring only; no model change.
- The wake word finds where the command after "hey copilot" starts and ends with a **speech detector** (Silero VAD, MIT, `scripts/fetch_vad_model.py`) instead of loudness. With a laptop's built-in microphone and the sim through its speakers, loudness lost every command once the background was louder than the voice (0 of 126 on the bench at 737 level); the detector keeps 111 of 126, and is as good as loudness elsewhere. Without the model file the wake word falls back to loudness.

### Changed
- Setup docs: the README's testing steps install `requirements-dev.txt` (pytest was missing from a fresh setup), the dashboard's `requirements-dashboard.txt` is named, the Python versions tested are stated, and CONTRIBUTING has a development setup section.
- The speech detector runs on one thread (torch's count put back after): on every thread it took the voice worker from 1.5% to 4.5% of a core in the sim; on one, 0.24% offline.

## [2026-11-29] Models v28 + q2, published

Everything since May, by phase; the details, measurements and decisions are in
[docs/PHASE_PLAN.md](docs/PHASE_PLAN.md).

### Added
- **In-sim readiness and offline speech** (#24, #25): a separate voice worker process; Vosk speech recognition offline, decoded while you speak against a grammar of cockpit words; saved audio for testing; session telemetry.
- **Overlay** (#26, #27; redesign #119, #120): what was heard, understood (with a confidence bar) and done, top left, with a fading history.
- **Command table** (#28) as the one source of truth, and **training data v2** generated from it (#29).
- **Tier 1, autopilot core** (#30–#34, #38–#42, v19): speed and Mach, vertical speed, modes, autothrottle, altimeter, flap positions; aircraft profiles.
- **Autopilot-disconnect diagnostics** (#35): cause, log and callout.
- **Automated testing in the sim** (#36–#40, later scenarios through #127): a test bridge and `python -m simtest`, scenarios from tier 1 to takeoff, landing, go-around, engine restart and the wake word.
- **Tier 2, radios and navigation** (#43, #46, v25) and **Tier 3, switches** (#50–#60, v26).
- **Tier 4, questions** (#64–#70, #76): the question key (Shift+Z) and a separate read-only question model (q1, then q2).
- **Flight context** (#71–#76, #84): phase of flight and envelope margins every second; safety rules and opt-in callouts read them.
- **Relative commands** (#85–#91, v27): "descend two thousand feet", "turn left twenty degrees".
- **Five more aircraft** (L.2, #94–#103): Cessna 172, Cirrus SR22, Citation X, MD-82 and Vision SF50, with their engine starts.
- **Two commands in one breath are refused** (#104): "One command at a time".
- **Checklists** (#105–#108, v28): read, checked in the sim, wrong items offered to set.
- **Wake word** "hey copilot" (#112–#118), on by default.
- **Trim-only altitude-hold warning** (#123–#125): after the SF50 has flown on its autopilot, X-Plane can leave the 737's and MD-82's autopilot holding altitude on trim alone; Vimaan warns and the test runner flags it.

### Changed
- The grammar builder keeps contractions: "what's" is in both grammars, "how's" in the question grammar (#126).
- The test voice gets 300 ms of quiet before it (#122), and wake steps 3 s (#127).
- Models ship as GitHub Releases: **model-v28** (commands) and **model-q2** (questions) published; `scripts/fetch_model.sh` works without the GitHub CLI and picks the newest command model; `scripts/publish_model.sh` strips local paths from the model's metadata.
- README and docs brought up to date, including setup from a fresh clone.

## Earlier: folder reorganisation and the first docs

### Added
- Comprehensive `README.md` rewrite with architecture diagram, command table, install + usage instructions, and links to all docs.
- `requirements.txt` declaring every runtime / training dependency.
- `.gitignore` blocking models, datasets, eval outputs, secrets, OS noise, and bytecode.
- `docs/ARCHITECTURE.md` — full system design and dataflow walkthrough.
- `docs/BUGS.md` — audited list of known issues with severity and triage table.
- `docs/ROADMAP.md` — near-term, medium-term, long-term feature plans.
- Refreshed `docs/PROJECT_STRUCTURE.md` to match the new layout.
- Refreshed root `FEATURES.md`.

### Changed
- **Folder reorg for production readiness:**
  - `PLUGIN/` → `plugin/` (lowercase) with active plugin promoted to `plugin/PI_VimaanCoPilot.py` and old code under `plugin/legacy/`.
  - Root-level `xplane_vimaan_copilot.py` → `plugin/PI_VimaanCoPilot.py`; path resolution updated to `../ML`.
  - Root-level `AI_CoPilot.py` → `plugin/legacy/AI_CoPilot.py`.
  - `MISC/git_cmds.txt` → `docs/git_workflow.md`; `MISC/` removed.
  - Personal notes (`first run.txt`, `potential improvements.txt`, `token HF.txt`) moved to `scratch/` (gitignored).
- Repository history reconciled and standardized under a single source-of-truth remote (`origin`).

### Removed
- `ML/core/normalization_backup.py` (duplicate).
- `ML/utils/debug.py`, `ML/utils/debug_new.py` (dead code).
- Tracked `.pyc` files under `ML/utils/__pycache__/`.
- Tracked large dataset files under `ML/datasets/01_base/` (regenerable; now gitignored).

### Security
- A local token file was moved to `scratch/` and excluded from version control.

## [2026-05-25]

### Changed
- Safe migration completed:
  - Previous local folder snapshot backed up.
  - Repository initialized for continued independent development under a single remote.
