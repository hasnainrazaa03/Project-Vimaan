# Vimaan build plan

The single plan for finishing Vimaan. Every phase is broken into numbered
steps, each with a concrete "done when". Work happens strictly in the order of
the status board; a phase starts only when the previous one has passed its
gate. After each step: tick it here, commit, and keep the board current.

Last updated 2026-11-21.

---

## Status board

| # | Phase | State | PR |
| --- | --- | --- | --- |
| 0 | In-sim readiness: worker process, verified bindings, telemetry | ✅ merged | #24 |
| S | Offline speech recognition (Vosk), saved audio, benchmark | ✅ merged | #25 |
| O | In-sim overlay (live transcript, meaning, outcome) | ✅ merged and flown (ImGui, worst draw 1.1 ms). O.5 redesign: design D built and flown on the four aircraft (2026-11-27); the owner's check of PIN, OFF and dragging deferred (owner) | #26, #27, #119, #120 |
| E0 | Command table: one source of truth (no behaviour change) | ✅ merged; smoke-flown on v11 | #28 |
| E1 | Training data v2 + command families → **v17** | ✅ merged; flown twice | #29 |
| T1 | Tier 1: autopilot core (speed, V/S, modes, A/THR, altimeter, flap positions) + aircraft profiles → **v19** | ✅ closed 2026-11-12: Part C flown unattended (121/121 on four aircraft) and the owner's real-voice check passed | #30–#34, #38–#42 |
| D | Flight review: autopilot-disconnect diagnostics (cause, log, callout) + dashboard Flights tab | ✅ merged, installed; callout checked in the sim for a switch and (2026-11-16) a stick pull | #35 |
| A | Automated testing in the sim: a test bridge, recorded voice, scenarios, then takeoff and landing, so the tier checklists run without a pilot | ✅ Done: Tier 1 passes 121/121 unattended on four aircraft (2026-11-12); takeoff, landing, go-around and an engines-off restart on all four (2026-11-19) | #36–#40 |
| T2 | Tier 2: radios & navigation → **v25** | ✅ closed 2026-11-16: runner in the sim 95/95 on four aircraft (v25) and the owner's real-voice check passed (v26: 16 of 17 radio lines right first time, the other refused) | #43, #46 |
| T3 | Tier 3: switches (lights, anti-ice, electrical, fuel pumps, yaw damper, signs, speed brakes, autobrake) → **v26** | ✅ closed 2026-11-16: v26 passed every gate and was installed (2026-11-14); runner in the sim 127/127 on four aircraft; the owner's real-voice check passed (51 right, 4 refused, 0 wrong of 55) | #50, #51, #52, #54, #56–#60 |
| G | Generalization: beyond the owner's voice (measured recognizer noise, other voices, calibration, other recognizers) | 🟡 G.1, G.2, G.3, G.5, G.6 done. Measured on voices Vimaan never learned from (2026-11-30): 10 real controllers and 28 synthetic voices. Training on the measured mishearings didn't help (G.2b). Refusals for numbers that lost a digit or can't be flown cut wrong actions on the controllers from 7.9% to 1.1% with nothing right lost (G.2c, G.2d; installed and checked in the sim). Confidence can't tell right from wrong on new voices, so the floor stays (G.3). Vosk stays (G.5). Left: G.4, other people recording, which needs volunteers | #55, #138, #140–#143 |
| T4 | Tier 4: questions (read-only) → **v26 + question model q2** | ✅ closed 2026-11-19: runner in the sim on four aircraft (q1 143/144, the miss a moving EGT; q2 148/148 with the phase question); the owner's real-voice check passed (46 of 50 right first time, none acted on) | #64–#70, #76 |
| F | Flight context: phase of flight and envelope margins, every second; safety rules and callouts read it | ✅ closed 2026-11-19: tracker and margins flown on four aircraft (takeoff, landing, go-around, restart); the three phase rules held in the sim, the callouts quiet but for one real flap-speed call; "what phase of flight" answered (q2) | #71–#76, #84 |
| C | Conversational copilot: free speech answered and acted on through the same handlers, safety rules and read-backs | ⬜ the last phase: a local model only, no cost per use (owner, 2026-11-21) | |
| L | Later: relative commands (L.1 → **v27**), more aircraft (L.2), two commands in one breath (L.3), checklists (L.4 → **v28**), wake word (L.5), add-on aircraft profiles | 🟡 L.1 ✅ closed 2026-11-21 (v27; the owner's recorded voice 77/77 in the sim). L.2 ✅ five more default aircraft (C172, SR22, Citation X, MD-82, SF50) flown with every scenario, engine starts profiled; the Zibo 737 parked by the owner. L.3.1 ✅ two commands refused ("One command at a time"); L.3.2 (doing both) deferred by the owner 2026-11-27. L.4 ✅ closed 2026-11-26 (v28; the owner's voice 90/90). L.5 ✅ closed 2026-11-26 ("hey copilot", the owner's voice 144/145). Readiness sweep 2026-11-27/29: every scenario on nine aircraft; X-Plane's trim-only altitude hold found and warned about; "what's" added to the grammars; v28 and q2 published as GitHub Releases. Its open items ✅ closed 2026-11-30: a speech detector for the wake word, mic loss, "an one", the landing test, X-Plane's speech measured, the owner's voice in a loud cabin, "to" and two digits asked (see "Readiness sweep and open items"); the full sweep 2026-12-01: 103 of 108 runs, none of the failures Vimaan's, the A330 added to the trim-only warning (#145); left: the owner's unplug test | #85–#91, #94–#136, #145 |

Measured so far (in-sim, Vosk): speech end → action **p50 330 ms**;
recognition 2–3 ms; model ~11 ms; 0 frame stalls. Real-voice benchmark
(33 labelled clips): Vosk 30/33, Google 32/33. Real-voice gate set: 118
hand-labelled clips from five flights, as the shipped grammar hears them:
v11, v17 and v19 88 right / 28 rejected / 2 wrong, v25 89 / 28 / 1
(re-heard 2026-11-13; with the E1 grammar it was 91 / 26 / 1).

Order from here (owner, 2026-11-11): D (#35) → A1 → A2, which runs the Tier 1
flight checklist and so closes T1 → T2.0 groundwork → A3 → A4 → T2 build,
train and gate, tested by the runner → T3 → T4 → F → C (F and C added
2026-11-12, at the owner's question about flight-envelope awareness and a
talking copilot).

Order from here (owner, 2026-11-21): L.2 aircraft profiles → L.3 two commands
in one breath → L.4 checklists → L.5 wake word, with the overlay redesign
(O.5) once the owner has chosen a design, and the copilot (C) last.

Model versions: E1 was planned as v12; v12–v16 were intermediate runs and
v17 is the result. Tier 1's first model, v18, failed the gate and v19 passed,
so the later tiers moved up one (T2 → v20). Tier 2 took v20–v25 (v25 is the
average of v22–v24; see Tier 2), so T3 → v26 and T4 → v27.

---

## Rules for every phase

**Definition of done for a PR** (no exceptions):

1. Unit tests for every new behaviour; whole suite green (`pytest`).
2. `ruff check`, `ruff format --check`, `mypy` clean.
3. `python scripts/check_xplane_refs.py --xplane "$X"`: every dataref and
   command the plugin uses exists in X-Plane 12.4.3.
4. `python scripts/build_stt_vocabulary.py --check`: grammar in sync.
5. CI green; squash-merge; feature branch per phase/tier.
6. Installed into X-Plane (`scripts/install_plugin.py`) and flown with the
   phase's checklist; the session read with `scripts/vimaan_log_report.py`
   and `scripts/stt_benchmark.py`.
7. This board updated; project memory updated.

**Never:** change behaviour and retrain in the same step without a gate in
between; ship a model that is worse than the previous one on any earlier gate;
act on a command without a read-back where one is possible.

**Retraining costs ~20–40 min** on this Mac (v11: 70k rows, 1,220 s, early
stop at epoch 6), so each tier gets its own model and its own flight.

---

## Phase S: offline speech recognition ✅

Built and flown (A330, twice). Remaining:

- [x] S4.1 Merge #25.
- [ ] S4.2 After each future flight: `stt_benchmark.py --seed-labels`, correct
  `~/Vimaan_Logs/audio/labels.jsonl` by hand, re-run the comparison. Keep Vosk
  the default while it is within 2 commands of Google per 30 clips and all its
  misses are safe (rejected / asked again, never a wrong action).
- [ ] S4.3 If accented speech underperforms: try `vosk-model-en-us-0.22-lgraph`
  (128 MB) through the same benchmark.

---

## Phase O: in-sim overlay 🟡

Built (#26): bottom bar with REC (live words) → HEARD → MEANT → outcome
(DONE / NO CHANGE / CONFIRM? / REPEAT / REJECTED + reason / NOT HEARD /
NO RESPONSE), fades 6 s after the result; `vimaan/toggle_overlay` cycles
auto / pinned / off.

- [x] O.1 Merge #26. (It merged into `feat/offline-stt` after #25 had landed,
  so it reaches `main` through #27.)
- [x] O.2 In-sim check (2026-10-30): ImGui backend, worst draw 0.55 ms, no stalls.
  Original check: the log report's `Overlay:` line says `imgui`; worst
  draw time < 1 ms; no `sim_stall` / `main_thread_overrun` while it's visible.
  If ImGui fails on Metal it falls back to `native` — acceptable, note it.
- [x] O.3 Usability pass: moved to the bottom left; badge pills, outcome
  stripe, pulsing record dot (#27). Original item: readable at 1080p and on a pop-out window;
  adjust `IMGUI_FONT_SCALE`, width, colours if needed.
- [x] O.4 E0 replaces the overlay's hard-coded intent/slot display names with
  the command table's (step E0.9).
- [ ] O.5 Redesign (owner, 2026-11-21): a better-looking, professional,
  production-ready overlay. Design mockups come first; the owner goes
  through them and chooses before any of it is built. Done when the chosen
  design is built, flown on the four aircraft, and the draw time stays under
  1 ms with no stalls (as O.2).
  - Designs (2026-11-26/27, Design canvas artifact): A refined panel, B
    avionics, C minimal chips; the owner liked B and asked for a confidence
    bar, a fading history and the top left. D = B with those: chosen
    (2026-11-27, "go ahead with D"; the rest left to judgement).
  - Built: top left (30 px in, 60 px down, below X-Plane's menu bar), 580 px
    wide, growing downward; header tags (status, KEY / WAKE), HEARD / ACTION
    (short avionics names, `overlay_state.ACTIONS`) / CONF (bar, mark at the
    plugin's CONFIDENCE_FLOOR); a hold or a "which?" counts down its 12 s
    window and never fades, then says it expired; WORKING until the plugin
    has no work due for the command (`_overlay_working`); the checklist's
    own view; amber callouts; history of 3 for 90 s, the last 20 s fading;
    idle line: wake word, callouts, suggestions, phase of flight; PIN / OFF
    buttons. Font: B612 Mono from X-Plane's Resources/fonts (nothing bundled),
    rasterised at 2x for Retina. Telemetry: `safety_hold.message`,
    `checklist_item.ask`, `overlay_start.font`, `overlay_mode.via`.
  - In sim 2026-11-27 (#119 installed, Baron, generated voice through the
    bridge): ImGui with B612 Mono; done, the parking-brake hold (12 s
    countdown), the before landing checklist (gear offered, cancelled, "3
    OPEN"), not heard, an answer, and the idle view with the history fading,
    all as designed. X-Plane's window adds its title bar (drag, pop out,
    close). Fixed in #120: the border's sides were clipped (ImGui clips to
    the window less half its padding: padding now 0); "6,500" read as
    "6, 500" (B612 Mono gives a comma a whole cell: no thousands commas); a
    full green CONF bar beside "NONE, NOTHING CHANGED" when the model was
    sure it was not a command (no bar then); a finished switch's history tag
    was cyan, not green. Worst draw 2.07 ms, set on the first draw and never
    raised by the hold or the checklist after; the heartbeat now also has
    the draws over 1 ms and the worst draw per minute, and the log report
    prints them. No stalls with the overlay up (82-88 fps, worst frame
    24-30 ms; the session's 2 stalls were the aircraft loading).
  - #120 installed 2026-11-27 (main b420d94). Tier 1 in one X-Plane
    session: Baron 28/28, King Air 28/28, 737 33/33, A330 34/34. In the
    screenshots the hold's border has all four sides and the altitude reads
    "ALT 6500 FT". Draws: 3 of 71,281 over 1 ms, the worst 3.29 ms. Two of
    the three fell in the minutes the 737 and the A330 loaded, when X-Plane
    itself froze for about 0.8 s; the third was 1.00 ms in flight. The Baron
    alone: worst 0.65 ms, none of 12,927 over 1 ms. No frame over 50 ms
    during a command; the session's four stalls were the aircraft loading.
  - Left: the owner's check of PIN, OFF (and the toggle command bringing it
    back) and dragging by the title bar; deferred by the owner (2026-11-27).

---

## Phase E0: command table (no behaviour change)

**Goal.** Today a command lives in ~8 places (schema, generator, plugin
handler table, required slots, validators, command words, safety, read-back,
self-test, overlay names, vocabulary, dataref checker). After E0 there is one
table, `ML/vimaan_nlu/commands.py`, and everything else is derived from it.
It lives in `vimaan_nlu` because that is what the installer ships to X-Plane.
**Intents, data and model are unchanged** (still v11), so this phase is a pure
refactor, proven by the existing tests.

### Steps

- [x] **E0.1 Types.** *Done as built:* `Command` + `Slot` dataclasses, with
  `Range`/`Enum` moved to `slot_types.py`. The richer value types (`Number`
  with speech rendering, `Choice`, `Instance`, `Digits`, `Frequency`) arrive
  in E1, where the data generator first needs them, and the binding types
  (`WriteValue`, `CommandPair`, `CheckedToggle`) in T1 with the first generic
  handlers. E0 moved the existing binding data (autopilot/FD/engine/COM) into
  `Command.params` + `Command.bindings`. Original plan: In `commands.py`, frozen dataclasses:
  - Slot types: `Number(lo, hi, step=1, unit=None, wrap=False, min_digits=1)`,
    `Choice(values, synonyms)` (on/off, up/down, modes, lights…),
    `Instance(count, words={"left": 1, "right": 2, "first": 1, …}, all_words=("both", "all"))`,
    `Digits(n, alphabet="01234567")` (squawk: kept as a string, leading zeros
    preserved), `Frequency(lo, hi, spacing)` (COM 8.33 kHz, NAV 50 kHz).
    Each type knows: validation (replaces `validators.SLOT_VALIDATORS`), how
    to render values as speech for training (`speak(value) -> [variants]`),
    and the words it contributes to the recogniser's vocabulary.
  - Bindings (what the sim does): `WriteValue(dataref, kind, scale, array_index)`,
    `CommandPair(on, off, state_dataref)` (state-checked: no-op if already in
    the asked state), `CheckedToggle(command, state_dataref)`,
    `Custom(handler_name)` (engine start, flaps, gear, autopilot).
  - `Intent(name, display, templates, slots, required, command_words,
    binding, readback, verify, safety_rule, self_test, profiles={})`.
- [x] **E0.2 Port the 17 intents** exactly as they are (names, templates,
  synonyms, value ranges, read-back wording). Test: a snapshot of today's
  `SCHEMA` equals the one derived from the table.
- [x] **E0.3 `config/schema_config.py` becomes a derived view**
  (`SCHEMA = training_schema(COMMANDS)`) so the current generator and
  training scripts run unchanged.
- [x] **E0.4 Validators** — `SLOT_VALIDATORS`, `COMMAND_WORDS`,
  `REQUIRED_SLOTS` derived from the table. Existing validator/postprocessor
  tests pass unmodified.
- [x] **E0.5 Safety** — each intent names its rule; `safety.py` keeps the rule
  logic, the intent → rule mapping moves to the table. `test_safety.py` passes.
- [ ] **E0.6 Read-backs** *Deferred to T1:* the existing read-backs carry
  logic ("already up", digit spelling) and stay in their custom handlers;
  read-back templates come with the generic handlers. Original plan: — wording from the table (`readback="Heading {degrees:digits}"`),
  formatting helpers in `readback.py`. Plugin tests' spoken strings unchanged.
- [x] **E0.7 Plugin dispatch** *Done as built:* handler map, required slots,
  non-actionable replies, autopilot/FD/engine/COM bindings all derived from
  the table; generic handlers wait for T1 (see E0.1). Original plan: — `_setup_intent_handlers` is built from the
  table. Generic handlers: `_write_value`, `_command_pair`, `_checked_toggle`;
  the existing custom ones (heading, altitude, flight level, COM, gear,
  flaps, parking brake, autopilot/FD, engine) stay as `Custom` until a tier
  replaces them. Read-back verification declared per intent (`verify=`).
- [x] **E0.8 Self-test probes** from the table (one per intent that declares
  `self_test=`); still 10/10.
- [x] **E0.9 Overlay names** — `overlay_state.INTENT_NAMES` / `SLOT_NAMES`
  replaced by `display` fields from the table.
- [x] **E0.10 Dataref checker** — `check_xplane_refs.py` enumerates every
  binding in the table (plus profile bindings); `fake_xplane.py` gets a test
  that it knows every binding too.
- [x] **E0.11 Vocabulary** — `build_stt_vocabulary.py` reads the table
  (templates, choice words, synonyms, number words) instead of `SCHEMA`.
- [x] **E0.12 Generated reference** — `scripts/build_command_docs.py` writes
  `docs/COMMANDS.md` (every command, example phrases, values, sim binding,
  safety rule); a test fails if it's stale.

**Gate E0 result (2026-10-30):** ✅ derived schema identical to v11's
(fixture test); 4,000 held-out predictions byte-identical; 93/93 X-Plane
names; all tests, ruff, mypy green. Test changes: the self-test COM probe is
picked by intent instead of position. Remaining: in-sim smoke flight.

**Gate E0.** All existing tests pass with only import changes; v11 held-out
predictions identical to before (4,000-row comparison, as done for the number
fix); in-sim smoke flight: self-test 10/10 plus heading, altitude, COM, gear,
autopilot.

---

## Phase E1: training data v2 + command families → v17

**Goal.** Replace the data pipeline before adding commands, and prove the new
model is at least as good as v11 on the *same* commands. Then every later
tier only adds data.

### Steps

- [x] **E1.1 Spoken-number renderer** (`ML/data/spoken.py`, unit-tested):
  every value type renders the ways pilots say it —
  digit-by-digit ("two seven zero"), pilot groups ("two seventy",
  "one eighty"), cardinals ("seven thousand five hundred",
  "twenty five hundred"), "niner", leading zeros ("zero niner zero"),
  decimals ("one two one decimal five", "one twenty one point five"),
  flight levels ("flight level two four zero", "FL two forty"). The
  normalizer must turn every rendering back into the right digits: a
  property test renders each value every way and round-trips it.
- [x] **E1.2 Templates**: ≥15 per intent from the table — imperative
  ("gear up"), ATC/pilot phrasing ("set heading two seven zero",
  "fly heading…"), polite, terse ("flaps fifteen"), with the value first or
  last. The Pegasus/Flan-T5 paraphrase stage is dropped.
- [x] **E1.3 Negatives** (the `None` class), ~10% of the data:
  out-of-scope chatter; command-word salad without a coherent command
  (seen in-sim: "you parking me the are"); fragments ("seventy", "on",
  "eighty two on"); questions about unsupported things.
- [ ] **E1.4 Recognition noise** *Partly done:* stray leading word, dropped filler word, "the" for "brake". Not done: to/two and for/four (they change the number, so the row is no longer labelled correctly and the round-trip check drops it); do/two (removed from the grammar instead); dropped trailing word. Original plan: on ~20% of rows, from real logs: to/two,
  for/four, do/two, a spurious leading word ("feet engine two off"), a
  dropped trailing word, "the" for "brake".
- [x] **E1.5 Splits**: hold out whole *templates* (≈15% per intent) for the
  held-out set, so the score measures generalisation to new phrasing, not
  memorised rows. Also keep v11's held-out file for comparison.
- [x] **E1.6 Command families** (labels change, so it belongs with this
  retrain):
  - `toggle_engine_1/2` → `toggle_engine {engine: 1|2|both, state}`
  - `toggle_autopilot_1/2` → `toggle_autopilot {unit: 1|2, state}`
  - `toggle_flight_director_1/2` → `toggle_flight_director {unit, state}`
  - `toggle_flaps` → `set_flaps {position}` (up/down only in E1; positions in T1)

  Update postprocessor (drop `NUMBERED_INTENT_RE` / family-confidence
  summing in `inference.py`), plugin handlers (engine "both" = sequence),
  safety tokens, overlay names, gold tests.
- [x] **E1.7 Real-voice set as a test**: `tests/test_real_voice.py`
  (`requires_torch`) runs `labels.jsonl` transcripts through NLU and the
  plugin's command-word guard; v12 must not lose a clip v11 got right.
- [x] **E1.8 Gate script** `scripts/model_gate.py vNEW --baseline vOLD`:
  per-intent accuracy and slot F1 on the template-held-out set; v11 held-out
  regression; gold NLU; real-voice clips; negatives (share that ends as
  `None`, low confidence or no command word); NLU p95 latency. Prints PASS/FAIL
  per gate and writes `gate.json` next to the model.
- [x] **E1.9 Train** *Done as v17* (`--max-length 40`, same DistilBERT, MPS; v12–v16 were intermediate runs).
- [x] **E1.10 Gate; ONNX export + int8 quantization still work.** *Done (2026-11-07):*
  - all six gates pass (`gate.json`);
  - ONNX export works (opset 17, 253 MB, 10/10 logit argmax parity);
  - `scripts/backend_parity.py` runs all 15,305 gate texts through torch int8, torch fp32 and ONNX. ONNX makes the same decision as fp32 on every text.
  - int8 quantization is really applied, not a silent fp32 fallback. It decides 56 texts differently: int8 6 right / 50 rejected, ONNX 8 / 48, 0 wrong for either.
  - Latency p50: ONNX 3.3–4.1 ms, fp32 6.2–7.2 ms, int8 8.7–9.1 ms. int8 is slower on qnnpack, as it was on v9.
  - The longest text is 21 tokens, so the runtime's 32-token limit (v17 trained at 40) truncates nothing.
- [ ] **E1.11 Install + fly** the E0 checklist again, plus "both engines". *Mostly done:* two controlled v17 flights (2026-10-30, 2026-11-07); installed for general use on 2026-11-07, by the owner's decision. Still to fly: the five "frequency … on com two" phrases (fixed offline) and "both engines". Both go into the T1 flight.

**E1 status (2026-10-30):** v17 passes all six gates after a one-line scorer fix (the COM 1 default for an unspoken port now applies to the prediction as well as the expected action); see `gate.json` beside the model. Not installed: X-Plane stays on v11 until #27 and #28 merge, and v17 also needs this branch's plugin code. Known misses: 5 of 490 explicit-port COM rows tune COM 1 ("frequency … on com two" with a one-digit decimal; v11 got all 490 right), "parking bring on engine" starts engine 1, "fly at one thousand" is rejected.

**v17 flight and follow-up (2026-10-30):** five commands set a wrong target because "to" and "two" tie in recognition ("altitude to 1,000" → 21,000), on v11 too. Added on this branch, not flown: ask when both readings are valid and differ; delayed read-back of written values; logging of modes, actual heading and altitude, COM values, autopilot changes and aircraft type. Re-scored with no retraining, thresholds unchanged: all six gates pass; real voice 91/26/1 for both models on 118 clips. X-Plane is back on v11. Open: COM 1 observation unexplained (inconclusive), autopilot off between 702 s and 854 s unexplained, "heading to seven zero" can set 270 because digit answers skip the check, "two five hundred" takes 2,500 because 500 is below the minimum.

**Second v17 flight and fixes (2026-11-07):** session `20261107_010639`, Baron, 39 commands, 0 main-thread overruns (six sim stalls during a flight reload). The to/two ask worked 3 of 3. COM 1 held 118.750 at +1, +10 and +30 s. Heading followed the bug with HDG on (88.6° → 179.9°). ALT hold held altitude, but on the Baron pressing ALT replaces the selected altitude with the current one, so a voice altitude target never drives the aircraft. "Frequency 133.1 on com two" tuned COM 1 in flight. Cause: that phrasing is a held-out template, v17 left the port untagged, and the postprocessor only corrected tagged ports. Fixed on this branch with no retraining and thresholds unchanged:
- a port named once in the text fills an untagged one;
- a bare-number reply to the to/two question is acted on only when it is one of the two values offered, within 12 s, and any other bare number is answered aloud;
- "two five hundred" now asks (500 or 2,500) instead of setting 2,500;
- autopilot-change logging names the last command that reached the sim;
- the flight level is read back as three digits.

Re-gated: all six pass. The only change is COM slot F1, 0.9967 → 1.0000, and all five "on com two" flight phrases now give COM 2. Old data, gold, real voice, negatives and the v11 baseline are unchanged.

**Unresolved: COM 2 regression on v17**, fixed offline and not yet flown. It stays open until the five "frequency … on com two" phrases tune COM 2 in flight. Still open: "heading to seven zero" sets 270 (an acoustic tie; say headings without "to"), "parking bring on engine" starts engine 1, and the autopilot went off at about 87 kt during stall practice with no Vimaan command (cause unconfirmed).

**Gate E1.** Template-held-out intent ≥ 98.5%, slot F1 ≥ 0.99 for every intent;
no regression on v11 held-out, gold, or real-voice clips; ≥ 95% of negatives
rejected; NLU p95 < 25 ms.

---

## The per-tier procedure (T1–T4)

Every tier runs these 12 steps in order. Tier sections below list what is
specific to each tier.

1. **Research bindings.** For each intent: find the dataref/command in
   `DataRefs.txt` / `Commands.txt`; read enum meanings from the dataref
   descriptions; check what the Laminar A330 (`plugins/xlua/scripts/A333.*`)
   replaces or adds, and the Laminar 737. Record each finding next to the
   intent in `commands.py` (comment with source).
2. **Table entries**: templates (≥15), slots, binding per profile, read-back,
   verify, safety rule, command words, display names, self-test probe.
3. **Normalizer**: spoken forms specific to the tier, with round-trip tests.
4. **Vocabulary**: regenerate; `build_stt_vocabulary.py --check-vosk` fails
   on words the Vosk model lacks; add split forms and rejoin rules
   (e.g. "auto throttle" → autothrottle).
5. **Data**: regenerate the full dataset (all tiers so far) + manifest.
6. **Train** the next version.
7. **Gate** with `model_gate.py` against the previous model. Fail → fix data
   or templates and retrain; never relax a gate.
8. **Plugin**: handlers (generic where possible), safety rules, read-backs,
   verification, aircraft-profile variants.
9. **Tests**: fake-sim test per intent (right binding, value, read-back,
   verify, no-op when already set); safety tests; overlay display;
   `check_xplane_refs.py` passes.
10. **PR**, CI, review.
11. **Install and fly** the tier checklist on the Baron 58, Boeing 737-800 and
    Airbus A330. Note anything the aircraft ignored.
12. **Read the logs** (report + benchmark + label new clips), fix, merge,
    update this board.

---

## Tier 1: autopilot core + aircraft profiles → v19

Used in every phase of every flight.

### Commands

| Intent | Slots (type, range) | Say | Default binding | Verify | Safety |
| --- | --- | --- | --- | --- | --- |
| `set_autopilot_speed` | `speed` Number 60–400 kt **or** `mach` Number 0.40–0.95 | "speed one eight zero", "one eighty knots", "mach point seven eight" | ensure `autopilot/airspeed_is_mach` matches (`sim/autopilot/knots_mach_toggle`), write `autopilot/airspeed_dial_kts_mach` | dial ±0.5 kt / ±0.005 M | — |
| `set_vertical_speed` | `vs` Number 0–6000 step 100; `direction` Choice climb/up, descend/down | "descend at one thousand five hundred", "vertical speed plus eight hundred" | write `autopilot/vvi_dial_fpm` (descend = negative) | dial ±50 | — |
| `set_autopilot_mode` | `mode` Choice heading / nav / approach / altitude hold / vertical speed / level change / vnav / lnav; `state` on/off (default on) | "heading mode", "arm approach", "level change", "v nav" | toggle commands `sim/autopilot/heading`, `NAV`, `approach`, `altitude_hold`, `vertical_speed`, `level_change`, `vnav`, `gpss`, state-checked via `autopilot/heading_status`, `nav_status`, `approach_status`, `altitude_hold_status`, `vvi_status`, `speed_status`, `vnav_status`, `gpss_status` (0 off, 1 armed, 2 active) | status ≥ 1 / = 0 | — |
| `toggle_autothrottle` | `state` | "autothrottle on", "A thr off" | `sim/autopilot/autothrottle_on` / `_off` | `autopilot/autothrottle_enabled` | — |
| `set_altimeter` | `pressure` Number: 28.00–31.50 inHg **or** 940–1060 hPa (unit from the range); or `standard` | "altimeter two niner niner two", "q n h one zero one three", "set standard" | write `gauges/actuators/barometer_setting_in_hg_pilot` + `_copilot` (hPa × 0.02953); standard → `sim/instruments/barometer_2992` | ±0.01 inHg | — |
| `set_flaps` (positions) | `position` Choice up/down(=one notch)/full, **or** `notch` Number 0–detents, **or** `degrees` matched to `aircraft/controls/acf_flap_dn` | "flaps fifteen", "flaps one", "flaps full", "flaps up" | write `controls/flap_handle_request_ratio` = notch / `acf_flap_detents` | `flap_handle_request_ratio` | beyond notch 1 above the flap speed → confirm (find the Vfe dataref in step 1) |

### Decisions (owner, 2026-11-07)

1. **Two PRs:** Part A (aircraft profiles and fixes, no retraining), then Part B (new commands, v18).
2. **Probe and research flight before any training data.** It must generalize to *every* aircraft, not just the three test aircraft.
3. **Altitude on aircraft that can't capture one:** (a) by default, set the target and say how to get there; (b) optionally, Vimaan captures it (it engages altitude hold at the target). Option (b) is off unless the pilot turns it on.
4. **Safety rules for the new commands as proposed**, plus an **override** command.

### How it generalizes

No behaviour is keyed to an aircraft's name. Every action resolves through five layers, from most general to most specific:

1. **X-Plane's standard controls** (`sim/...`). Most default and add-on aircraft honour them.
2. **Capabilities read when the aircraft loads**, from X-Plane's own datarefs:
   - engine count and type per engine (`acf_en_type`: piston / turboprop / jet / electric);
   - flap detents and angles;
   - retractable gear;
   - autopilot type (`preconfigured_ap_type`) and single-axis flag;
   - V-speeds (`acf_Vso`, `acf_Vfe`, `acf_Vno`, `acf_Vne`).
3. **Overrides that apply only when the loaded aircraft has the custom control.** The A330's `laminar/A333/autopilot/a_thr_toggle` is used only if that command exists. Matching on ICAO or author is unreliable: Laminar's 737 and A330 list individual authors, and add-ons reuse ICAO codes.
4. **Probe results** saved per aircraft file (`~/Vimaan_Logs/aircraft/<aircraft>.json`). If the probe measured that a mode command does nothing on this aircraft, Vimaan says so instead of trying.
5. **Verification after every action.** On an aircraft nobody has probed, a command the aircraft ignores is reported aloud, never assumed to have worked.

An aircraft never seen before gets layers 1, 2 and 5 automatically, and layer 4 after one probe flight.

### Part A — profiles and fixes (PR 1, no retraining)

- [x] **A1 Research record** (`docs/AIRCRAFT_PROFILES.md`). Every Tier 1 control, with its source: X-Plane 12.4.3 `DataRefs.txt` / `Commands.txt`, the aircraft's xlua scripts, and the POH. *Verified 2026-11-07:*
  - all Tier 1 names exist;
  - the Baron autopilot has no VS mode, no altitude capture and no A/T;
  - the 737 uses the standard autopilot commands;
  - the A330 wraps servos, altitude hold, NAV, approach, knots/Mach and baro STD, and adds knob push/pull and A/THR commands.
- [x] **A2 `vimaan_nlu/aircraft.py`** (pure Python, unit-tested):
  - `AircraftInfo` (identity plus layer-2 capabilities);
  - an override table (layer 3), each override declaring the command it requires;
  - `resolve(info, available_commands, probe)` returns a `Profile`.
  - The plugin logs the identity, the capabilities and the resolved profile on every aircraft load.
- [x] **A3 Autopilot engage on every aircraft:** read `servos_on`; if it needs changing, press `servos_toggle` and verify. The A330 ignored `servos_on` in flight but wraps the toggle. Use the explicit `servos_on` command only when the state can't be read.
- [x] **A4 Engine start by engine type:**
  - Piston: hold the starter until the engine runs (as now).
  - Jet: starter on, open the fuel (`mixture_ratio` → 1) once N2 passes 20%, hold until it runs, 60 s limit.
  - Turboprop: the same, with N1 / Ng.
  - Electric: no starter, so say so.
  - N1/N2 is logged at every step, and a failure says which step stalled.
- [x] **A5 Override and cancel** (matched on the transcript, never sent to the model):
  - "override" / "confirm" / "affirmative" executes the command a safety rule is holding, and the pilot hears which rule was overridden.
  - "cancel" / "negative" / "disregard" clears a held command or an open "to or two?" question.
  - Validators and "not on this aircraft" refusals can't be overridden; they are impossible values, not risks.
  - The words are added to the recognizer's grammar.
- [x] **A6 Probe** (`vimaan/probe_aircraft`, bound to a key, never voice; `vimaan/probe_stop`).
  - The first press records identity, capabilities and which candidate controls exist, with nothing actuated. Each later press runs **one** step.
  - A step snapshots the autopilot, presses one control or writes one dial, reads back after 2 s, classifies it (works / no change / missing), and restores the previous state.
  - Restoring means pressing the button for the previous mode (mode datarefs are read-only without an override) and writing old dial values back.
  - If restoring fails, the probe stops and says so.
  - Airborne steps need autopilot on and 1,500 ft AGL; ground steps (flaps) need the parking brake set.
  - The results file is layer 4.
- [x] **A7 Model input length from the model's manifest** (v17 trained at 40, runtime 32), with dynamic padding. Measure the gate before and after: decisions must not change. *Done:*
  - On all 15,305 gate texts, int8 decisions change on 28, and all 28 keep their outcome: 27 rejected either way (for a different reason), 1 right either way.
  - p50 8.7 → 4.4 ms.
  - Gate re-run: every v17 number unchanged except p95, 9.7 → 5.9 ms.
  - v11 as the fallback: unchanged on old data and real voice; on new phrasings, intent 91.64% → 91.56%.
- [x] **A8 `check_xplane_refs.py`** also checks aircraft-specific names (`laminar/...`) against that aircraft's scripts. *Done:* 223/223 X-Plane names, 8/8 aircraft-specific controls.
- [ ] **A9 Tests** (fake sim per profile), docs, PR. The owner merges. *Tests and docs done (1,124 tests); PR open.*

**Research flight (after A):** run the probe on the Baron, 737 and A330, plus one aircraft with no override (King Air C90B, a turboprop, or Citation X, a jet). Also check engine start by type on the ground. The results set Part B's per-aircraft data.

### Part B — new commands → v18 (PR 2)

- [x] **B1 Table entries** for the six commands above:
  - templates, slots, bindings per layer;
  - read-back templates and verification (E0.6);
  - safety rules, command words, display names, self-test probes.
- [x] **B2 Normalizer:** "point seven eight", "two niner niner two" → 29.92, "one thousand five hundred" (rate), plus/minus, and rejoining "q n h", "v nav", "l nav", "auto throttle", "level change", "feet per minute". All with round-trip tests.
- [x] **B3 Vocabulary:** split forms for words Vosk lacks; `build_stt_vocabulary.py --check-vosk` passes.
- [x] **B4 "To or two?"** extended to speed and vertical speed.
- [x] **B5 Safety:**
  - flaps beyond the first notch above that notch's speed limit → confirm;
  - a speed target outside the aircraft's range (`acf_Vso`…`acf_Vne` / `acf_Mmo`) → refuse;
  - mode changes → no confirmation;
  - everything holdable can be overridden (A5).
- [x] **B6 Altitude capture.** The probe showed altitude arm working on all four probed aircraft, so the aircraft's own capture comes first:
  - after V/S engages (or a new altitude is set while climbing or descending), altitude arm is pressed 1.2 s later, only if not armed already: the 737 arms it by itself, and the arm command is a toggle;
  - (b) where the probe says arm does nothing: Vimaan's own capture, if switched on (`VIMAAN_CAPTURE=1`, or the **Vimaan: altitude capture by Vimaan on/off** key). It presses altitude hold within a band scaled to vertical speed (6 s ahead, at least 60 ft), and stands down on "cancel", a pilot mode change, a moved target or the autopilot off;
  - (a) otherwise the read-back says "This aircraft can't capture altitude. Say altitude hold at <target>."
- [x] **B7 Data and training.** *v18 (data v7, 67,320 rows) failed the gate; **v19** (data v8) passes. Both trained at length 40, 10 epochs, patience 4, batch 16, lr 5e-5, watched live on the dashboard.*
  - v18's first gate: new phrasings (Mach and altimeter-inch slots F1 0.49 / 0.80; COM intent 0.95), old data (96.68% vs 97.21%), gold 39/41.
  - Two decoding bugs, fixed in code: `reconstruct_slot_value` turned "0", ".", "78" into "0. 78" (since v1; COM frequencies were repaired from the text, which hid it), and the choice canonicalizer matched "nav" inside "v nav". Re-gated, v18 still failed on COM.
  - The data cause: COM's only portless training rows were "tune ..." ("frequency {f}" is a held-out template), so "frequency one eighteen point four" was read as the new speed intent, whose Mach values also have decimals. Data v8 adds "new frequency", "change frequency to" and "go to frequency" (all outside the held-out set, which stays the same): 843 portless training rows instead of 248.
- [x] **B8 Gate v19 vs v17**, same bars, plus Tier 1 gold commands. **All six pass:**
  - new phrasings (11,376): intent 1.0000, slot F1 1.0000 (v17 0.6891 / 0.6667, which lacks the new commands);
  - old data (7,170): 97.25% right, 0 wrong (v17 97.21%, 0 wrong);
  - gold: 41/41 (17 Tier 1 phrases plus the E1 COM 2 phrase), 8/8 fragments not acted on;
  - real voice (118): 91 / 26 / 1, same as v17 (the one wrong is the same recording);
  - negatives: 873/873 rejected;
  - latency p95 6.2 ms.
  - Backend parity: fp32 = ONNX on all 8,874 texts; int8 differs on 2, right either way. ONNX p95 3.2 ms.
- [x] **B9 Handlers** through the resolved profile; fake-sim tests per command and per profile.
- [ ] **B10 PR.** The owner merges.

*Part B status (2026-11-07):*
- **B1:** 5 new commands plus flap settings. 19 intents, 15 actionable. Read-backs are in the handlers.
- **B2:** most forms already parsed. Mach needed one rule ("mach point 78" → 0.78). Split forms ("auto throttle", "v nav", "q n h") go to the model as Vosk says them, so nothing is rejoined.
- **B3:** 41 grammar words added; a test checks every grammar word against the Vosk model.
- **B4:** the "to or two?" check covers speed, V/S and flap settings. A speed reading below the aircraft's Vso isn't asked ("speed two eighty" on a jet).
- **B5:** flap setting or full above `acf_Vfe` → confirm; speed below Vso, or above Vne / Mmo → refuse.
- **B7:** dataset `aviation_v2_v7` generated: 67,320 rows, 11,485 held out, 12 dropped by the round-trip check. Training waits for the research flight.
- **B9:** handlers go through the profile: knots/Mach toggle, A330 knob pull, V/S engaged before the rate is written, mode state checked, A/T via the aircraft's own control, flap labels.
- **From the probes (2026-11-07/08):**
  - an aircraft's own control measured as "no change" is tried and verified, not refused (737 LNAV/VNAV need a flight plan; A330 A/THR held at FLX);
  - FMS modes on airliners explain a failure ("needs a flight plan in the F M C"); A330 managed modes push the FCU knobs;
  - autothrottle is refused where the aircraft's own files never use one (X-Plane's generic A/T "worked" on the Baron and King Air); the A330's armed A/THR counts as on;
  - the 737's altimeter is turned with its knob, since it puts written values back.
- **Done since:** B10 merged (#34); v19 installed (2026-11-08), v17 and v11 kept for rollback.
- **Still to do:** Part C flight.

### Part C — Tier 1 flight (Baron, 737, A330, plus one aircraft with no override)
On each aircraft:
- speed 160, and Mach .78 on jets;
- V/S descend 1500;
- heading mode, nav, approach, altitude hold, level change, and VNAV (737);
- autothrottle on/off (jets);
- altimeter 2992, QNH 1013, standard;
- flaps 1 / 15 / full / up;
- autopilot on and off;
- "both engines" start on the ground (jets);
- an override of one safety hold;
- the capture option, once, on the Baron;
- **from E1:** the five "frequency … on com two" phrases.

Then logs, fixes, merge.

---

## Phase D: flight review ✅

Flight 203741 (Baron) lost the autopilot 17 min 38 s in, with nothing in the
log to say why: Vimaan's last action was 31 s earlier, and the aircraft had
gone from level to +1,250 ft/min in altitude hold a second before. The 737
flights had the same. No stick position or button presses were logged.

- [x] D.1 Diagnostics (`vimaan_nlu/disconnect.py`): the plugin keeps 6 s of
  pilot stick input (`sim/joystick/yoke_*_ratio`, not the servo output) and
  watches every autopilot-off command (X-Plane's, and the 737's disengage bar
  and CMD A/B) whoever fires it. When the autopilot drops it logs
  `autopilot_disconnect` with a cause (reload, probe, Vimaan, no power,
  failure, switch or button, stick, unknown), the stick peak, the null zone,
  power and fail flags, and says "Autopilot disconnected" plus the cause,
  except when Vimaan or the probe did it or a flight was just loaded.
  The joystick setup (null zone) is logged per aircraft.
- [x] D.2 Dashboard Flights tab: every session in `~/Vimaan_Logs` (or
  `VIMAAN_LOG_DIR`) as a timeline: each command with what was heard and
  understood, Vimaan's reply, what was sent to X-Plane and checked, outcome,
  speech-to-action time and the recording; autopilot changes and whether
  Vimaan made them; startup, joystick, probe and problems. A flight in
  progress updates live.
- [x] D.3 Install the plugin update (owner's approval) and check, on the next
  flight, that a deliberate stick pull with the autopilot on is called out as
  "Stick moved". Seen on 2026-11-16 (737, session 205022), though not on
  purpose: with no joystick plugged in, X-Plane flies the yoke with the mouse
  while its button is held in the 3-D view. The pull (pitch +1.00) took the
  autopilot, and Vimaan logged cause `stick` and said "Autopilot
  disconnected. Stick moved."

## Phase A: automated testing in the sim 🟡

Goal: the tier checklists run with no one at the controls. The owner starts
or approves a run and reads the report; a short check with the real
microphone and voice stays manual.

What X-Plane 12.4 offers (checked 2026-11-11 in the installed build):
- starting a flight from a file (`--new_flight_json`): `ramp_start`,
  `runway_start` (with `final_distance` in nm, i.e. on final approach),
  `lle_ground_start`, `lle_air_start` (airborne at a position and altitude);
- plugin calls `setUsersAircraft`, `placeUserAtAirport`, `placeUserAtLocation`
  (airborne, engines running, at a speed);
- overrides for the stick, throttle and brakes, so a script can fly and a
  stray joystick can't interfere;
- the local web API (port 8086, on in this install).

Rules: a run happens only when the owner starts or approves it, never while
they fly. The bridge is off unless switched on, says so when it is, and
gives the controls back at the end of a run.

- [x] **A1 Test bridge and recorded voice.** *Done (#36), and run live 2026-11-12, session 005223, details below.*
  - Plugin bridge, off by default; on while `~/Vimaan_Logs/test/bridge.on`
    exists (announced). Requests are files in `test/inbox/`, results in
    `test/outbox/`: say (a WAV through the voice engine, or text through the
    model only), read, write, command, place in the air, airport, aircraft,
    state. A say result carries the outcome, replies and actions.
  - Voice worker: a `wav` request runs a recording through recognition and
    the model exactly as a push-to-talk recording would.
  - Runner `simtest` (terminal): status, say (speech generated with macOS
    `say`, or a recorded clip), read / write / command, place.
  - Launching X-Plane straight into a flight from a file: check whether the
    Steam build allows a direct launch.
  - Done when: with X-Plane running and no one at the controls, "autopilot on"
    in a generated voice engages the autopilot and the result comes back to
    the terminal.
  - **Live run (2026-11-12, session 005223), no one at the controls:**
    - X-Plane was started through Steam. The flight was started through the
      web API: the Baron in the air over Seattle, 6,000 ft, engines running.
    - In the generated voice "Daniel", every command was heard exactly and
      done, with its read-back checked: "autopilot on", "heading mode",
      "altitude hold", "altitude five thousand", and "descend at one thousand
      five hundred feet per minute" (read back "Descend 1500 feet per minute,
      to 5000"). Speech to action 21–111 ms.
    - The descent held about −1,450 ft/min with altitude capture armed,
      switched to altitude hold at about 5,200 ft, and settled at 4,996 ft.
    - A disconnect pressed through the bridge (`servos_fdir_off`) was
      diagnosed as "switch or button", and Vimaan said so. D.3 still needs a
      stick pull; no joystick was connected.
    - Clean shutdown, no errors.
  - **Learned about X-Plane, now in `simtest launch` / `fly` / `quit`:**
    - The Steam edition starts only through Steam (`steam://run/2014780`),
      and Steam asks for a launch option (X-Plane / Plane Maker / Airfoil
      Maker) unless a default is set.
    - The first start came up in Safe Mode (plugins off) for no clear
      reason; the second was normal.
    - `POST /api/v3/flight` starts the flight but leaves the Flight
      Configuration screen open over it, paused; `toggle_flight_config`
      closes it.
    - `sim/operation/quit` asks to confirm unless "Don't ask again" was
      ticked once.
- [x] **A2 In-air runner for Tier 1.** *Done 2026-11-12 (#37, fixes #38–#40): the final pass on `main` 9ffae19 passed every step on all four aircraft, 121/121.* One scenario per aircraft (Baron, 737,
  A330, King Air): placed in the air, set up, then each checklist command is
  said and the sim is checked: targets, modes, the level-off at the selected
  altitude, COM 2, altimeter, flaps. Pass or fail per step in a report the
  dashboard shows. Done when: all four run unattended and their failures are
  the ones a pilot would see. This closes T1 Part C, plus one short real-voice
  check by the owner.
  - **First runs (2026-11-12, session 013647):** Baron 24/27, King Air 27/27,
    737 27/30, A330 17/30. The Baron's and the 737's failures were the
    scenario's own (fixed). They found three Vimaan bugs (fix PR):
    1. **Aircraft overrides leaked across a switch.** They were detected by
       command existence, and the 737's commands stay registered after it
       unloads, so the A330 got the 737's autopilot buttons and never engaged.
    2. **The flap-speed hold used the first notch's limit.** X-Plane's
       `acf_Vfe` is `_Vfe1_kts`; the full-flap limit is `_Vfem_kts` in the
       .acf (Baron 152 / 122, King Air 190 / 150, 737 250 / 162,
       A330 215 / 180 kt). The 737 took full flaps at about 240 kt.
    3. **No callout for a pilot disconnect within 5 s of "autopilot on"**:
       Vimaan's own "autopilot …" counted as the cause, on or off.
  - **Re-run on #38 (2026-11-12, 02:37):** Baron 27/27, King Air 27/27, 737
    27/28, A330 27/30. All three fixes held. The failures were the runner's:
    the jets' thrust wasn't managed (A330 at 337 kt, Vmo 330; 737 A/T arm
    switch off). Fixed in #37/#38: thrust levers to CL on the A330, A/T engaged
    first, overspeed callout.
  - **Third run (2026-11-12, 21:00, main 0b0684d):** Baron 27/27, King Air
    27/27, A330 **31/32**, 737 23/29.
    - The 737's A/T arm override used names its script has commented out, so
      it never applied: no A/T, the speed decayed to 161 kt, and the descent
      failed. Fix: arm a hard-off autothrottle with X-Plane's own
      `sim/autopilot/autothrottle_arm` (the 737's switch), on any aircraft. The
      name checker now skips commented-out lines.
    - The A330's one failure: "level change" at the selected altitude (an
      Airbus doesn't change mode then). The runner now selects a new altitude
      first.
  - **Fourth run, jets only (2026-11-12, 21:25, main eb559a2):** 737 **31/32**,
    A330 **32/33**. The autothrottle armed and engaged on the 737. Both had
    the same one failure, a Vimaan bug: after level change, altitude hold is
    armed (status 1, capture at the selected altitude), and "altitude hold"
    said "already on" while they kept climbing. Fix: for altitude hold, on
    means holding (2).
  - **Final pass (2026-11-12, 21:38, main 9ffae19, session 213808): Baron
    28/28, King Air 28/28, 737 32/32, A330 33/33.** No errors; clean shutdown.
  - By voice (Daniel): 25–29 of 27–31 understood per aircraft. The same two
    phrases missed on every aircraft and every run: "q n h one zero one
    three" (heard "zero one three") and "tune com one to one two one decimal
    five" (heard "decimal five"). They're for the owner's real-voice check.
  - **Owner's real-voice check (2026-11-12, 22:03, A330, session 220331,
    EarPods):** all six checklist phrases were understood and done, 315–342 ms
    speech to action. Both phrases the generated voice missed worked:
    "q n h one zero one three" was heard "q in h one zero one three", and the
    COM 1 phrase "doing com one two one two one decimal five". One digit was
    misheard: "133.1" as "133.5", which was read back, so the pilot hears it.
    Frequencies are Tier 2's core: measure digit accuracy there. "alt mode" and
    "altitude mode" got "Which mode?"; they're now altitude hold (#42).
    **Tier 1 closed.** "q n h one
    zero one three" and "tune com one to one two one decimal five" were
    misheard every time; check them with a real voice.
- [x] **A3 Ground and takeoff.** *`simtest run takeoff`, 2026-11-19 (F.3):
  all four aircraft.* On the runway, engines running: "gear up" held on the
  ground, "parking brake on" held at speed (both cancelled), takeoff thrust,
  rotation at Vr by the runner (an open-loop pull: the bridge answers every
  0.25 s, too slow to hold a pitch), the autopilot climbing straight after,
  gear up from 200 ft with a positive rate, flaps up, level at 4,000 ft.
  Engines off (`simtest run restart`, 2026-11-19): "shut down both engines"
  then "start both engines" on the runway, then the takeoff. Flying it found:
  the shutdown left the 737 and King Air running (fixed: the 737's own
  cutoff commands, a turboprop's condition lever to cut-off); with no
  electrical power the Baron cranked 20 s for nothing (now: "No electrical
  power … Battery on first"); the jets don't turn without the APU's air
  (now: "did not turn. No starting air: start the A P U", and no fuel into a
  core still winding down). Then every aircraft's start (2026-11-19, owner
  "do all"): the King Air reached 27 % N1 with fuel and no light-off (my
  first probe watched N2, its propeller): its igniters on while it cranks,
  it ran in 6 s. The jets on the APU's air: "start engine" with no starting
  air now starts the APU first, from each aircraft's own autostart script
  (737: APU switch ON, held at START until it runs, bleed on; A330:
  batteries, APU BAT held, APU MASTER, APU START held until the starter
  shows START, bleed toggle), then the engines. The A330 doesn't turn on
  X-Plane's starter even with air: its engine mode selector to IGN/START
  and the master on, and its FADEC started it to idle in 35 s. Flown with
  #79 + #80 (`simtest run restart`): Baron 27/27, King Air 28/28, A330
  34/34; the 737's engine 2 didn't turn on the APU's air (left and center
  ducts only): with the packs off its right isolation valve opens, and it
  started in 15 s, so Vimaan turns them off for the start and back on after.
  Flown with #81: the 737 34/34 (the APU ran 43 s after "No starting air",
  both engines 20 s after "A P U running"). Every aircraft now restarts.
  A cold aircraft's start is its own procedure (battery, fuel selectors,
  pumps) beyond "start engine".
- [x] **A4 Approach and landing.** *`simtest run landing` and `go-around`,
  2026-11-19 (F.3): Baron, King Air, 737; the A330 after its radio fix.*
  From an 8 nm final (X-Plane starts it at about 1,500 ft, gear and flaps
  up): the 10R ILS on the
  autopilot (the course set: without it the Baron's HSI never captured the
  localizer), the throttle held on an airspeed by the runner on the pistons,
  the jets' thrust off at 50 ft (on its autothrottle the 737 held 145 kt
  along the runway at 2 ft), brakes. No autoland: the 737 flares a little
  by itself on one autopilot, and its second autopilot engaged at 950 ft
  dived it into the ground. The A330 didn't capture the ILS: its NAV 1 and
  2 (its ILS receivers) start switched off. Vimaan now switches a NAV radio
  on when it tunes it; so switched, the A330 captured, flared itself and
  landed (2026-11-19). Its final is flown at 150 kt, above its VLS (#77):
  landing 27/27 and go-around 27/27.

---

## Tier 2: radios and navigation → v25

Eight intents. The first design had six, with one standby and one swap intent
taking a `radio` com/nav slot; separate COM and NAV intents keep each one's
slots small and its frequency range single, as `set_com_frequency` already
is (2026-11-12).

| Intent | Slots | Say | Binding | Verify | Safety |
| --- | --- | --- | --- | --- | --- |
| `set_com_standby` | `com_port` 1–2 (default 1); `frequency` 118.000–136.975 | "com one standby one two one decimal five" | `radios/actuators/com{N}_standby_frequency_hz_833` (kHz) | still set 1 s later | — |
| `swap_com_frequency` | `com_port` | "flip com one" | `sim/radios/com{N}_standy_flip` (X-Plane's spelling) | active = the previous standby | — |
| `set_nav_frequency` | `nav_port` 1–2 (default 1); `nav_frequency` 108.00–117.95 | "tune nav one to one one zero decimal five" | `radios/actuators/nav{N}_frequency_hz` (10 kHz: 110.50 → 11050) | still set | — |
| `set_nav_standby` | `nav_port`; `nav_frequency` | "nav two standby one one three decimal niner" | `radios/actuators/nav{N}_standby_frequency_hz` | still set | — |
| `swap_nav_frequency` | `nav_port` | "swap nav two" | `sim/radios/nav{N}_standy_flip` | active = the previous standby | — |
| `set_course` | `degrees` 0–360, three digits; `nav_port` | "course zero niner zero" | `radios/actuators/nav{N}_obs_deg_mag_pilot` | ±0.5° | — |
| `set_transponder_code` | `squawk`: `Digits(4, 0–7)`, leading zeros kept | "squawk four two one seven", "squawk twelve hundred" | `radios/actuators/transponder_code` (0120 → 120) | still set | 7500 / 7600 / 7700 → confirm |
| `set_transponder_mode` | `xpdr_mode` off / standby / on / alt / ident | "transponder alt", "squawk standby", "ident" | `sim/transponder/transponder_{off,standby,on,alt,ident}`; the 737 and A330 turn their own selectors | `transponder_mode`; 737 and A330: the selector positions; ident: `indicators/transponder_id` | — |

Behaviour:
- **"On" means replying.** A transponder already on alt, TA or TA/RA says
  "Transponder already on": it is never turned down to mode A.
- **A number without its start is asked again** (all commands): "thousand"
  or "hundred" with no number before it ("altitude thousand", from "altitude
  eight thousand") answers "Say the whole number". **V/S goes in steps of 50**
  ("twenty minute", from "we should be there in twenty minutes", was a V/S of
  20). Measured with v25 on the same transcripts (2026-11-13): wrong actions
  13 → 8 on the checklist voices and 13 → 8 on six phrasings of every command
  in three voices, non-commands acted on 10 → 6 of 160, nothing right lost
  (real voice 90 / 28 / 0 either way); all six gates pass unchanged. The six
  left: "maintain five thousand" four times (a real altitude instruction),
  "the engine off" (confirmed in flight) and "turn left ident".
- **Read-backs name the radio**, said or not: "course zero niner zero" answers
  "NAV 1 course zero niner zero", so a lost "nav two" can't pass unnoticed.
- **Ident** only when the transponder is on ("Transponder is in standby. Say
  transponder on first.").
- The 737 and A330 have **no off** ("This transponder has no off. Say standby.").
- The slot is `xpdr_mode`, not `mode`, which is the autopilot's.
- Templates may name one value with `{slot=word}`: bare "ident" is
  `{xpdr_mode=ident}`. A template with no slot would repeat the same text.
- Vosk lacks "localizer", "preselect" and "VOR", so no template uses them
  (`tests/test_vosk_vocabulary.py`); "ILS" and "nav" are in it.

Per-aircraft findings: `AIRCRAFT_PROFILES.md`, "Tier 2 findings".

Checklist: tune COM1 standby + flip, NAV1 110.50 + course 090 (ILS), squawk
4217 then 1200, transponder alt / standby / ident, emergency code asks to
confirm.

### T2.0 Groundwork (no training)
- [x] **Research** on all four aircraft from their scripts: the 737 and A330
  own their transponder mode; everything else is X-Plane's standard controls.
- [x] **Slots and normalization:** `Digits(4, 0–7)` squawk codes keep leading
  zeros and reject 8 and 9; a NAV port absorbed into the frequency ("nav
  1110.5" → "nav 1 110.5") is split like COM; the NAV port and squawk code are
  taken from the text when the model leaves them untagged.
- [x] **Handlers and safety:** the eight handlers with read-back
  verification; overrides `b738_transponder` and `a333_transponder` turn the
  selectors one click a frame (`aircraft.Knob`); 7500 / 7600 / 7700 ask to
  confirm, and a repeat of a different code doesn't confirm it.
- [x] **Command table:** at least 15 templates each; data renderers for NAV
  frequencies and squawk codes, round-trip tested on every NAV channel and all
  4,096 codes; STT vocabulary and `COMMANDS.md` regenerated.
- [x] **Self-test** probes only the intents the loaded model knows (from the
  worker's ready message), so v19 still reports 15 of 15.
- [x] **Gold set** `GOLD_TIER2` (15 phrases): skipped for older models,
  required by the gate.
- [x] **Tier 2 scenarios** for the A2 runner (`simtest/tier2.py`, `simtest run
  tier2 <aircraft>`): the checklist above, 23 steps on the Baron and King Air,
  24 on the 737 and 25 on the A330 (their thrust steps), with the transponder
  checked the way each aircraft shows it. They run end to end on the fake sim in CI (Baron, 737 selector, A330
  selectors), so the expectations are right before X-Plane. The runner
  refuses to start on a model that predates Tier 2.
- [x] Then the per-tier procedure: data, train, gate (below).

### T2.1 Data, training and gate
Every run: DistilBERT, length 40, batch 16, lr 5e-5, 4,000 rows per command,
gated against v19 with the bars unchanged. Gate 1 ("new phrasings") asks every
intent to reach 98.5% on phrasings held out of training (2–3 per command).

| Model | Data | Result |
| --- | --- | --- |
| v20 | v9 | ✗ gates 1–2: bare "identify" was held out, so the word was never trained; "speed eighty" lost to the leading-noise word "eighty" |
| v21 | v10 | ✗ gate 1: transponder 0.875, altitude 0.979. Found a data bug: `{slot=word}` placeholders leaked into the negatives |
| v22 | v11 | ✗ gate 1: transponder 0.925 ("ident" inside word-salad negatives). From here 10 epochs with linear warmup and decay |
| v23 | v12 | ✗ gate 1: transponder 0.901, altitude 0.967 |
| v24 | v13 | ✗ gate 1: autopilot mode 0.967, swap NAV 0.856. First run with a development set |
| **v25** | — | ✅ **all six gates**: the uniform average of v22, v23 and v24 (`ML/average_models.py`) |

Fixes along the way, all in #43: placeholders out of the negatives, the same
data from the same seed in every process, no whole command ("ident") inside
word salad, the linear learning-rate schedule, and the development set (one
more held-out phrasing per command, which picks the checkpoint).

Why an average: after v21 every run missed 2–3 of the 87 held-out phrasings
and never the same ones (v22–v24: no phrasing failed twice), so which run
passed was luck. More data patches would have been aimed at the test
phrasings. The three models start from the same base and sit 5% apart, so
their average is one model of the same size and speed that evens out what
each got wrong by chance. The development set scored 100% on every run and
did not tell the runs apart; it still keeps the checkpoint choice off the
trained phrasings.

v25 against v19: new phrasings 0.9999 intent / 1.0000 slot F1 (every command
1.000); old data 10,063 right / 225 rejected / 0 wrong, the same as v19; gold
56/56 and 8/8 fragments; real voice 92 / 26 / 0 (v19 91 / 26 / 1: "parking
brake on", heard as "parking bring on engine", now sets the parking brake
instead of starting an engine); negatives 100%; p95 6.6 ms.

Real-voice set re-heard (2026-11-13). It had been transcribed with the E1
grammar and never rebuilt, while Tier 1 and 2 grew the grammar, so every gate
since graded old transcripts. With the shipped grammar 11 of 118 clips come
out differently, mostly worse ("autopilot two on" as "autopilot new on", which
acts on autopilot 1; "parking brake off" as "mach go"). Re-gated: all six
still pass, real voice 89 / 28 / 1 against v19's 88 / 28 / 2. The set now
records the grammar's fingerprint (`real_voice.meta.json`); a CI test and
the gate refuse a set heard with another grammar.

- [x] Installed v25 with #43's plugin at 9ab507c (2026-11-13), checked byte
  for byte; v19, v17 and v11 kept for rollback.

- [x] `simtest run tier2` on all four aircraft (2026-11-13, v25, main at
  26e7481): **95/95 steps** (Baron 23, King Air 23, 737 24, A330 25), every
  one checked in the sim. By voice 82 of 94 understood; the same three
  phrases were misheard on every aircraft and passed when redone as text:
  - "tune nav one to one one zero decimal five" heard "zero decimal five":
    rejected, "Please repeat that".
  - "transponder alt" heard "transponder hold": rejected with the question.
  - "nav two course one eight zero" heard "course one eight zero": NAV 1's
    course was set and the read-back said only "Course one eight zero". The
    course read-back now names the radio (#46).
  Cause: the Vosk grammar is the command words plus `[unk]`, which is dropped,
  so a stretch it can't place vanishes. "Tune" was lost in all six test
  voices; "transponder altitude" was heard right in all of them.
- [x] The owner's real-voice check of Tier 2 in flight (2026-11-16, with v26,
  in the same flight as Tier 3's check below). 16 of the 17 radio and
  transponder lines were right first time: COM and NAV standby, swaps,
  courses, squawks (7700 held, then cancelled), the transponder modes, and
  the refusals of ident in standby and "transponder off" on the 737. The
  17th, "tune nav one to one one zero decimal five", was heard all three
  times as "... nav one two one one zero ..." and refused. The "to" heard as
  "two" made the number impossible (#61 now asks "Did you mean NAV 1 one one
  zero decimal five?"). **Tier 2 closed.**
- [x] Why Vosk drops words like "tune" (2026-11-13). Measured on the 118
  real clips, the checklist phrases in six voices, six phrasings of every
  intent in three voices, and 160 non-command sentences, end to end with v25:
  - `[unk]` swallows stretches it can't place ("tune nav one to one one" as
    one `[unk]`), and the British test voice's "tune" and "alt" aren't heard
    even with Vosk's full vocabulary. Vosk's grammar is a bag of words:
    phrase entries don't constrain word order.
  - Dropping `[unk]`: real voice the same; 6 commands fixed and 6 new wrong
    actions elsewhere (forced words make plausible wrong commands), so it stays.
  - Dropping the 41 chit-chat-only words: chit-chat goes (0/54), commands
    don't gain.
  - Vosk's 10 best: falling back to an alternative when the best is rejected
    gives real voice +6 right but +8 wrong (it slips past the "to"/"two"
    check). Not used.
  - The larger `vosk-model-en-us-0.22-lgraph`: real voice 79 / 32 / 7, worse
    than the small model's 90 / 28 / 0 (same harness).
  - The one gap: "oh" for zero, in 753 clean training phrasings, wasn't in
    the grammar ("one oh nine" could only be heard as "one nine"). Added
    (#48), with a test that every word of a clean command phrasing is in the
    grammar. Real voice unchanged (v25 89 / 28 / 1).

---

## Tier 3: switches by phase of flight → v26

| Intent | Slots | Say | Binding | Verify | Safety |
| --- | --- | --- | --- | --- | --- |
| `toggle_lights` | `light` landing/taxi/beacon/strobe/nav/logo/wing/runway/all; `switch` on/off/auto | "landing lights on", "strobes auto", "all lights off" | per aircraft (`vimaan_nlu/switches.py`); X-Plane's `sim/lights/*_on/_off` elsewhere | the switch's own position or state | — |
| `toggle_anti_ice` | `ice` pitot (probe) / window (windshield) / wing (boots) / engine / prop; `switch` on/off/auto | "pitot heat on", "wing anti ice on", "boots on" | per aircraft; X-Plane's `sim/ice/*_on/_off` elsewhere (prop heat on propeller aircraft only) | the switch's position or state | pitot heat off while airborne → confirm (`pitot_heat_off_in_flight`) |
| `toggle_electrical` | `power` battery/avionics/generator (alternator); `instance` 1/2 for a generator; `switch` on/off | "avionics master on", "generator two off" | per aircraft; X-Plane's battery / avionics / generator commands elsewhere | the switch's state | off while airborne → confirm (`power_off_in_flight`) |
| `toggle_fuel_pump` | `instance` 1/2 (none: all, center included); `switch` on/off | "fuel pumps on", "fuel pump one off" | per aircraft; X-Plane's `sim/fuel/fuel_pump_{N}_on/off` elsewhere (never on the A330) | the pump's state | off while airborne → confirm (`fuel_pump_off_in_flight`) |
| `toggle_yaw_damper` | `state` | "yaw damper on" | `sim/systems/yaw_damper_on/_off` | `switches/yaw_damper_on` | — |
| `toggle_signs` | `sign` seat belt/no smoking; `switch` on/off/auto | "seat belt sign on", "seat belt sign auto" | per aircraft; `seatbelt_sign_toggle` / `no_smoking_toggle` pressed only when the state differs elsewhere | the switch's position or state | — |
| `set_speed_brake` | `speedbrake` retract/armed/half/extend (up = extend, down = retract) | "speed brake armed", "stow the speed brakes" | write `controls/speedbrake_ratio` (armed −0.5, retract 0, half 0.5, extend 1); the 737 its lever | read-back | extend or half below 1,000 ft AGL airborne → confirm |
| `set_autobrake` | `autobrake` off/r t o/max/low/medium, or `autobrake_level` 1-3 | "auto brake two", "auto brake max" | write `switches/auto_brake_level` (0 RTO, 1 off, 2-5); the A330 its LO / MED / MAX buttons | read-back | — |

Vocabulary: "speed brake(s)", "auto brake", "r t o" (Vosk lacks the joined
forms and "detent"). Per-aircraft findings: `AIRCRAFT_PROFILES.md`, "Tier 3
findings". Where an aircraft lacks a switch Vimaan says so ("This aircraft has
no auto brake", "There is no no smoking sign switch on this aircraft"). The
owner chose (2026-11-14): the core five lights plus logo, wing and runway
turnoff; AUTO as a spoken setting; the groundwork in two PRs, then one
training run (v26).

### T3.0a Lights, signs, yaw damper, speed brake, autobrake (no training)
- [x] **Research** on all four aircraft from their cockpit objects and scripts;
  every name checked against the X-Plane 12.4.3 install (416/416 X-Plane
  names, 70/70 aircraft controls).
- [x] **Switch steps** (`vimaan_nlu/switches.py`): Knob, Button, Write, Check,
  run one per frame by the plugin (the transponder selectors now use them).
  Plans for any aircraft, overridden by `b58_switches`, `c90_switches`,
  `b738_switches` and `a333_switches`.
- [x] **Five commands** with handlers, read-backs and the speed brake safety
  rule; `GOLD_TIER3` (17 phrases, skipped for older models), and "auto" and
  "armed" alone never acted on.
- [x] **Grammar:** 245 → 276 words. Re-heard, the real-voice set showed
  "light" taking "flight" ("light level two forty", "light director on", six
  clips) and "collision" and "lever" turning up unsaid, so the singular
  "light", "anti collision", "speed brake lever" and "yaw dampers" phrasings
  were dropped. After that 5 of 118 clips change, all already rejected; real
  voice is unchanged (v25 89 / 28 / 1, v19 and v11 88 / 28 / 2). No bare
  "{light} {switch}": "nav on" is the autopilot's NAV mode.
- [ ] Not installed: the larger grammar helps nothing until v26.

### T3.0b Anti-ice, electrical, fuel pumps (no training)
- [x] **Three commands** with handlers and per-aircraft plans from the part B
  findings: the 737's battery opens its guard first, its tank pumps are
  written; the A330's fuel pumps, batteries and generators are its own
  buttons (never `sim/fuel/fuel_pump_N_*`, its engine feed), its probe and
  window heat ON or AUTO; the King Air's windshield and generators are
  stepped, its boots run one cycle a press, its engine anti-ice is the ice
  vanes. Every name checked: 500/500 X-Plane names, 119/119 aircraft
  controls (its guard command is made in a loop: the checker now reads those).
- [x] **Safety:** power and fuel pumps off in flight ask to confirm.
- [x] **Safety:** pitot heat off in flight asks to confirm
  (`pitot_heat_off_in_flight`, approved 2026-11-14). Without it the pitot ices
  and the airspeed goes wrong, and "prop heat off" is also heard as "probe heat
  off".
- [x] **Grammar:** 276 → 297 words, real voice unchanged (v25 89 / 28 / 1);
  no "de ice" (the recogniser put "de" in unsaid).
- [x] `GOLD_TIER3` grows to 31 phrases.

### T3.1 Data, training, gate, runner
- [x] **Runner scenarios** (`simtest/tier3.py`, `simtest run tier3 <aircraft>`):
  28 / 31 / 33 / 35 steps on the Baron / King Air / 737 / A330, each switch
  checked the way its aircraft shows it; power, fuel pumps and probe heat off
  held and cancelled (the A330's probe heat has no off: confirmed, it asks "on
  or auto?"). End to end on the fake sim in CI: the whole Baron checklist, and
  the lights, signs, anti-ice, speed brake and autobrake parts on the 737 and
  A330.
- [x] **Data v14:** 137,720 rows, 35 intents (8 new, 4,000 each): train
  105,448, dev 7,845, test 24,427; no text with two labels.
- [x] **First v26 failed the gate** (2026-11-14). It was the average of three
  runs of the v24 recipe on data v14 (`--name v26-a/b/c --run-seed 1/2/3`),
  kept as `v26-soup1`. Gates 2, 5 and 6 passed (old data 15,938/308/0, the
  same as v25). The failures:
  - **Gate 1** (anti-ice 0.662, lights 0.737) and **gate 3** (gold "boots on"
    went to the flaps, "beacon off" to an autopilot mode) had one cause.
    `{ice=boots} {switch}` and `{light=beacon} {switch}` were the only
    templates pinning those words, and the hash held both out, so the model
    never saw them. Every other held-out template scored 100%.
  - **Gate 4** (real voice 87/30/1 vs 89/28/1): every right lost had a stray
    word beside a whole command, a word that since Tier 3 belongs to another
    command: "ice director on", "speed autopilot on", "fuel com two to …"
    (plus a soup-only low confidence on "v confirm engine one off").
  - The clean dev set was saturated (1.0, even on confidence), so it couldn't
    show any of this. Ideas were compared on a "heard" dev set instead:
    1,600 dev rows spoken by four generated voices and decoded with the
    grammar. It is not a gate.
- [x] **Data v15** (137,720 rows: train 105,723, dev 7,716, test 24,281):
  - pinned words get training templates of their own, and a test holds every
    command to it;
  - a "stray" noise (7,461 rows): a command word that can't make its own
    command with the rest of the sentence, before, in place of the first
    word of, or after a command;
  - "propeller" for prop heat: two of four generated voices hear "prop heat"
    as "probe heat" (the pitot); none mishear "propeller".
  - **Grammar:** "anti ice", "fuel pump(s)" and "fuel boost" are entered whole.
    Vosk makes a bigram model of the lines, so the pair is likely, though
    the words can still be heard alone. Real voice is rebuilt: **v25 91 / 27 /
    0** (the grammar fixed its one wrong, "autopilot new on" → "two"). The
    heard dev set is unchanged.
- [x] **Second v26 failed the gate** (2026-11-14): the average of `v26-d/e/f`
  on data v15, kept as `v26-soup2`. Gates 1, 2, 3, 5 and 6 passed (new
  phrasings 0.9998 / 0.9998, old data 15,934/312/0, gold 87/87). **Gate 4:
  90 / 27 / 1 vs 91 / 27 / 0.** The stray noise won back all three clips the
  first v26 lost ("ice director on", "fuel com two to …", "v confirm engine
  one off"), and one went wrong: "parking brake on", heard "parking bring on
  engine", started engine 1 (confidence 0.995).
  - Cause: 55% of v15's stray words stood in front of a whole command. The
    runs learned "parking start engine one" as the engine (v25 refused it) and
    so took a leading "parking" for noise. Where "on" makes either command,
    they split (d and f: parking brake, e: engine) and the average went
    with the engine. No v15 sentence has both commands whole.
  - On the generated voices through Vosk the first word was replaced 163–234
    times, the last 17–25, and no word was ever added at either end.
- [x] **Data v16** (137,720 rows: train 105,701, dev 7,708, test 24,311): a
  stray word takes the place of the first word (75%) or the last (15%), and
  is added at an end for the rest. One of the command's own words may go
  ("ice director on") only when another stays and nothing else could be made
  of what is left. 5,053 stray rows.
- [x] **Third v26 failed the gate** (2026-11-14): the average of `v26-g/h/i`
  on data v16, kept as `v26-soup3`. Gates 2–6 passed (real voice 91 / 27 / 0,
  as v25). **Gate 1: `set_autopilot_altitude` slot F1 0.983 < 0.99.**
  - Cause: one weak run, not the data. On the held-out "fly at … thousand"
    (no "feet"), h and i are right on every row (180 of v25's, 193 of v16's);
    g misses the altitude on 28 and 34, and the average loses 6–8. soup2's
    v26-d and v25's v23 were the same kind of run.
  - The dev curves flag it: g's best dev loss is the worst of the three
    (0.0127 against 0.0091 and 0.0096), and g, like d, jumps ~20× later.
    From epoch 3 the median gradient is ~0 while a few batches are 100–1,000×
    larger, so late training is driven by a handful of examples. The trainer
    had no gradient clipping.
  - h and i were not averaged on their own: that would be picking runs after
    seeing the gate.
- [x] **New training recipe** (#58, approved by the owner 2026-11-14):
  - `--schedule wsd`: warm up, hold the rate while dev improves, and after
    `--patience` checks without a gain decay to zero over `--decay-epochs`
    and stop; `--epochs` is a cap. Before, the best epoch was 1–5 of 10, so
    the weights kept were a snapshot taken at 60–90% of the peak rate.
  - Dev is checked every half epoch and scored the way the gate scores
    (`--select actions`: right − 5 × wrong, negatives included), not by dev
    loss, which a few confidently wrong rows decide.
  - `--clip-grad 1.0`. `--save-last` keeps the final weights beside the best,
    to show whether the run settled.
  - The runs to average are chosen on dev (`average_models.py --greedy`):
    best first, each kept only if the average does at least as well on dev.
  - Faster, same model: batches cut to their longest example (the longest
    averages 12 of 40 tokens) and fused AdamW. 15 → 26.6 steps/s on the GPU;
    outputs equal to ~1e-6, and fused differs from plain AdamW by ~0.01% of a
    step's change. Clipping uses a dot-product norm: torch's is ~75× slower on
    the Apple GPU. In real runs, with clipping: 12.6 → 21.2 steps/s.
- [x] **Recipe check on data v16:** `v26-j/k/l/m` (run seeds 1–4), 17–21 min
  each. The greedy average kept k + l (`v26-soup4`, not gated): as good as
  soup3 on dev, ATCOSIM and heard dev, with no weak run.
- [x] **v26 passed every gate** (2026-11-14): the greedy average of
  `v26-n/o/p/q` (run seeds 1–4) on data v17 (#59) with the new recipe.
  - Each run converged and stopped at epoch 3.5–5 of the 10-epoch cap
    (20–31 min). The greedy average kept all four: dev 6,967 right / 89
    refused / 0 wrong, no negatives acted on.
  - Gate against v25: 1 new phrasings intent 0.9998, slot F1 0.9999; 2 old
    data 15,938 / 308 / 0 (as v25); 3 gold 87/87 and 10/10 fragments; 4 real
    voice 91 / 27 / 0 (as v25); 5 negatives 1,925/1,925; 6 p95 6.2 ms.
  - Measuring sets (information only): ATCOSIM 655 / 1,220 / 199 (v25 650 /
    1,231 / 193); heard dev 1,086 / 98 / 28 (v25 786 / 83 / 23). What is
    left is mostly what Vosk hears, not the model.
- [x] Install v26 (owner's approval) and the Tier 3 checklist in the sim.
  - **Installed 2026-11-14** with the plugin from main 39ed242; the plugin
    before it is backed up, and v25, v19, v17 and v11 are kept for rollback.
  - **Runner:** `simtest run tier3 all` 127/127 (Baron 28, King Air 31, 737
    33, A330 35). By voice 124 of 126 understood. Only "prop heat on" was
    missed, heard as "probe heat on" on the 737 and A330; redone as text, it
    was refused correctly.
  - **Owner's real-voice check (2026-11-16, 737 at 10,000 ft, EarPods,
    session 205022).** The script had 56 lines: 18 switches, 7 holds and
    refusals, 17 radio lines (Tier 2's check), 10 in natural speech and 4
    spoken at the instant of the press. 55 were said (one was skipped), and
    **51 were right first time, 4 refused, 0 wrong**.
    - The holds (pitot heat off, fuel pumps off in flight, squawk 7700) all
      waited, and "cancel" dropped each one.
    - The refusals for the 737's missing switches (no smoking sign, prop
      heat, avionics) were all correct.
    - All 4 lines spoken at the press were right ("nav two transfer" swapped
      NAV 2), so the pre-roll (#57) works.
    - The natural phrasing worked: fillers, "can you …", "let me think,
      maybe squawk one two zero zero".
    - Speech to action: p50 322 ms, p95 334 ms. No errors or stalls.
    - The 4 refusals: "prop heat" heard as "drop heat" ("Which anti ice?",
      right on the third try), and three where "to" before a number was heard
      as "two" (NAV 121, auto brake 23, COM 212.28). Decoded without the
      command words, the same clips came out as "to". #61 asks "did you mean"
      for these.
    - **Tier 3 closed.**
- Found on the way, not part of v26:
  - **#54:** a held switch could be confirmed by another switch command
    (the token lacked the switch slots).
  - **Clipped first word:** the mic opens ~85 ms after the key press. With
    150 ms cut from the generated clips, wrong actions went 29 → 76: "vertical
    speed thirty two hundred" → "speed …" (320 kt), "nav two transfer" →
    COM swap, "deactivate autopilot" → "activate". No model fixes a heard
    text that is another valid command. Pre-roll audio would. Approved by the
    owner (2026-11-14) and built: the mic stays open and each recording
    starts with the last 300 ms (`VIMAAN_MIC_PREROLL_MS`).

Checklist: preflight battery/avionics/beacon/nav, taxi lights,
landing + strobes on takeoff, pitot heat, fuel pump, yaw damper, seatbelt
sign, speed brakes armed for landing, autobrake 3, all lights off after
shutdown.

**Data v17** (#59, 2026-11-14; 137,720 rows: train 105,705, dev 7,707, test
24,308; 5,012 stray rows). The v16 stray rule could replace the one word that
told two commands apart: "nav two transfer" became "boost two transfer",
which is the COM swap's as much (28 train and 12 dev rows nobody could answer).
They were 12 of the 16 dev rows any v26 run acted on wrongly; the test split
had none, so the gate never saw them. A word may now go only if what is left
still says this command: every phrasing of the command needs a word that tells
it from the other one and that word is gone, so the stray goes elsewhere. 277
placements moved (radio swaps, standby without "standby", "coming down" gear or
flaps, "brake off" parking brake or autobrake).

---

## Phase G: generalization beyond one voice

The owner's goal (2026-11-14): avoid overfitting and generalize. Every step is
approved by the owner before it is built. The six gates stay as they are.

**Why.**
- Training data is all generated. The recognition noise is rules written by
  hand, and the only real speech is the owner's: 118 clips that are the gate's
  real-voice set and have now steered two data rounds.
- Confidence is near 1.0 when wrong. On the heard dev set, 95–99% of wrong
  actions were at ≥ 0.9 and every right one at ≥ 0.99, so the 0.55 floor
  catches almost nothing.
- Dev loss climbs with epochs in some runs (v26-d: best at epoch 1, 0.0077 →
  0.33 at epoch 10).
- The model reads only text, so what matters is what Vosk *hears*. On the
  owner's 118 clips v25 is right on 111 of the texts as said (the other 7 are
  deliberate refusals) and on 91 of the texts as heard. Only 75 were heard
  exactly.

**Measured on real voices** (2026-11-14; data in `ML/datasets/external/`, not
committed; not a gate).
- **ATCOSIM** (10 real controllers, R&D use allowed): the instruction is cut
  out of each clip by a forced alignment and decoded with the shipped grammar,
  giving 2,074 commands (flight level, heading, squawk).
  - v25: 650 right / 1,231 refused / **193 wrong (9.3%)**; on the owner's voice
    it is 0–1%. v26-soup2 is the same.
  - Every clean text as said is right.
  - Speakers range from 2% to 28% wrong.
- **137 of the 193** were a number that lost a digit: "one seven zero" heard
  as "want seven zero" → heading 70, "two nine zero" as "tune nine zero" →
  FL 90.
- **Google Speech Commands** (CC BY 4.0, 200 speakers a word):
  - Our words are heard exactly 71–92% of the time. The risky mix-ups are off →
    half, up → ap, eight → "a", one → want, seven → set.
  - Words we don't use rarely come out as nothing: cat → cut 79/200, bed →
    belt 78, tree → three 176.

- [x] **G.1 Lost-digit refusal** (approved 2026-11-14). A heading or flight
  level of one or two digits is refused ("Say the whole number") when the word
  before its number is one that none of the command's phrasings puts there.
  - v25 on ATCOSIM: wrong 193 → **99**, right unchanged (650).
  - Heard dev: right unchanged, wrong −2.
  - Owner's real voice: 91 / 27 / 0 → **90 / 28 / 0**. "set heading go ninety
    degrees" (said "to ninety") is now refused.
  - Left open for the owner: a narrower version, digit-by-digit numbers only,
    lets that clip through and catches 123 instead of 127 on ATCOSIM. It was
    found through a gate clip.
- [x] **G.2c A digit lost from a level or heading** (approved 2026-11-30,
  from the G.2a and G.2b measurements). Most of v28's wrong actions on
  other voices were a three-digit value with a digit lost, heard as a
  command that reads right: "flight level three three zero" heard "flight
  level three three" (FL 33), "heading one eight zero" heard "heading one
  zero". G.1 let these through, since the word before the number is one
  the phrasings use. Two refusals now ask again:
  - A flight level below FL50, unless said as all three digits ("flight
    level zero four zero", said once in a test flight): "Say the whole
    number". None lower is flown or cleared; FL 80 as "flight level eight
    zero" still acts.
  - A heading or course said as just two digits ("heading one zero"),
    except right after "to", which is asked about as "to" or "two" (#136):
    "Say the heading as three digits" ("Say the course …").
  - Measured on the set-aside ATCOSIM controllers before building (G.2b's
    split): 91 of v28's 140 wrong actions stopped, none right lost.

  | | before | after |
  | --- | --- | --- |
  | ATCOSIM, all 10 controllers (right / refused / wrong) | 789 / 1,564 / 202 (7.9%) | 789 / 1,698 / 68 (2.7%) |
  | ATCOSIM, the 5 set aside | 451 / 633 / 140 | 451 / 724 / 49 |
  | Kokoro voices | 2,104 / 237 / 71 | 2,104 / 242 / 66 |
  | Lone words acted on | 11 | 11 |
  | Gate: old data, owner's 118, held-out 57, gold | 24,340 / 872 / 2; 89 / 29 / 0; 48 / 9 / 0; 127 of 127 | the same |

  - Caveat: the ATCOSIM set holds only three-digit values (that is what was
    cut from it), and neither the training data nor the gate's sets hold a
    flight level below 100 or a two-digit heading. So no measured set could
    show a meant short value being refused; that rests on how levels and
    headings are said.
  - Installed (#141) and checked in the sim on the 737, by text and by
    generated voice:
    - Asked again, nothing set: "heading one zero", "flight level three
      three", "course one eight".
    - Still asked as "to" or "two": "heading to seven zero".
    - Set: "heading zero one zero", "flight level three three zero",
      "flight level zero four zero" and "flight level eight zero".
    - Tier 1 passed 33/33.
- [ ] **G.2 Measured recognizer noise:** confusions from (said, heard) pairs
  replace the hand-written noise rules in the generator. Sources: public real
  speech, many-speaker TTS, room echo and noise (RIRS_NOISES), X-Plane's own
  sound, clipped starts.
  - [x] **G.2a Measured on voices other than the owner's** (approved
    2026-11-30; measuring only, no model change): `scripts/voice_sets.py`
    and `scripts/voice_tts.py`. Each clip is heard as the voice worker hears a
    command (Vosk, the shipped grammar, with the worker's 300 ms before the key
    and 300 ms after it) and judged by what the plugin would do. Three sets,
    none of them the owner's voice:
    - **ATCOSIM:** 2,556 commands (flight level, heading, squawk) from 10
      real controllers. Each was cut from its transmission with Vosk's word
      times matched to the transcript; 214 couldn't be aligned.
    - **Speech Commands:** 7,000 single words, 200 speakers each.
    - **Kokoro voices:** 432 commands from the training templates (not the
      held-out or dev ones), spoken by Kokoro-82M's 28 English voices
      (Apache 2.0) and heard clean and in a simulated room with noise at
      5–15 dB (RIRS_NOISES). Eight voices are set aside: later steps may
      learn from the other twenty, never from them. 57 clips were left out
      because a word was outside Kokoro's dictionary ("niner", "ILS",
      "pitot", "baro", "FD"). Kokoro's espeak-ng fallback (GPL) is never
      used.

    | Set | v28 right / refused / wrong | v25 |
    | --- | --- | --- |
    | ATCOSIM | 789 / 1,564 / **202 (7.9%)** | 779 / 1,585 / 191 (7.5%) |
    | Kokoro, clean | 1,168 / 30 / **8 (0.7%)** | v25 predates many of the commands |
    | Kokoro, room with noise | 936 / 207 / **63 (5.2%)** | |
    | Lone words acted on, of 7,000 | **11** | 37 |

    - The voices set aside score like the rest: 0.9% wrong clean, 6.0% in
      the room.
    - ATCOSIM by speaker: 1% to 32% wrong.
    - **Confidence doesn't separate the wrong ones:** 199 of ATCOSIM's 202
      and 67 of Kokoro's 71 wrong actions were at ≥ 0.99, so the 0.55 floor
      stopped none. A floor of 0.999 would stop 5 and 4 and lose 4 and 2
      right ones.
    - **What goes wrong:**
      - Mostly the value: 170 of ATCOSIM's 202 and 62 of Kokoro's 71 are the
        right command with a wrong number. A number word was lost ("three
        three zero" heard "three three": flight level 33), changed, or heard
        as another word ("two seven zero knots" as "tune seven zero": 70 kt).
        The text is fluent, so no model can tell from it alone.
      - The rest is the wrong command, from carrier words: "flight level" as
        "flight lower" (a descent), "right engine" as "rate engine" (engine
        one), "autopilot off" as "autopilot on".
    - Measured swaps, with the set-aside voices excluded:
      - ATCOSIM: flight → fly 226, level → lower 168, two → tune 93,
        to → two 91, one → want 40, descend → disarm 38.
      - Kokoro: confirm → confirmed 57, and → in 29, com → come 13,
        two → tune 11, nav → now 8, right → rate 7.
      - The generator's noise rules have none of these.
    - The first run cut ATCOSIM's commands with 0.15 s and 0.25 s around
      them and gave Kokoro's clips 0.2 s of quiet after. The worker's 0.3 s
      (above) gave ATCOSIM 641 → 789 right and 182 → 202 wrong; Kokoro barely
      moved (room 6.1% → 5.6% wrong). These figures are from the second run.
    - **Found:** the plugin's handlers ask instead of acting when a toggle's
      state isn't one they take ("autopilot up": "On or off?"; "select
      flaps": "Flaps up or down?"). `model_gate.decide` doesn't model that,
      so the gate counts those as acted. The measuring here counts them as
      refused. Fixed on 2026-11-30: `decide` now asks where a handler asks
      (`validators.handler_asks`), and a test drives each of those handlers
      in the plugin with a value it doesn't take, to keep the two the same.
      v28's gate counts didn't change.
  - [x] **G.2b Measured swaps in the training data** (approved 2026-11-30):
    tried, **not adopted**. The tools are kept.
    - **Split before anything learned from the sets:** the eight Kokoro
      voices above, and every other ATCOSIM controller in name order (gm1,
      sm1, sm3, zf1, zf3 set aside; `ATCOSIM_MEASURE`).
    - **The swap table:** `voice_sets.py swaps` counts, from the other halves
      only, how each word was heard: 49 words (level → lower 166,
      flight → fly 144, two → tune 75, to → two 72, confirm → confirmed 57;
      "level" lost 24% of the time). It's written to
      `ML/data/measured_swaps.json`.
    - **Data v21:** `ML/data/add_measured_noise.py` adds those swaps to 20%
      of v20's clean training rows (14,077 rows) and leaves every other row
      as it was. A swap is kept only if:
      - every value is still in the text;
      - what's left is still the command (`_replaceable`);
      - it puts in none of the command's own values ("off" for "on") and
        makes no other command possible. This blocks "flight lower" (a
        descent) and "fly level" (an altitude), the two largest swaps.
    - **One run against its twin:** v29-a (v28's recipe, seed 1, data v21)
      against v28-a (seed 1, data v20), on the set-aside halves:

      | | v28-a | v29-a |
      | --- | --- | --- |
      | Controllers (right / refused / wrong) | 446 / 642 / 136 | 443 / 633 / 148 |
      | Kokoro, clean | 339 / 10 / 3 | 337 / 12 / 3 |
      | Kokoro, room with noise | 276 / 57 / 19 | 272 / 61 / 19 |
      | Lone words acted on | 13 | 26 |

      It also got worse on the halves it learned from (65 → 76 wrong on the
      controllers). It learned to act on more mangled text, the wrong among
      it. Not trained further, not gated.
    - **Reading "flight lower" and "fly level" as "flight level"** (a rule,
      no training): +150 right on the controllers it was measured from,
      nothing on the set-aside ones. The swaps belong to particular speakers,
      so the rule isn't recommended.
- [x] **G.2d A flight level never flown, a turn with no heading** (approved
  2026-11-30), measured the same way after G.2c. Of the 49 wrong actions
  left on the set-aside controllers, 30 were a flight level ending in a
  misheard digit ("two six zero" heard "two six seven": FL 267) and 8 a
  heading whose number was lost, read as the heading mode ("turn left
  heading zero two zero" heard "turn left heading").
  - A flight level that isn't a multiple of five: "Say the whole number".
    None is flown or cleared. It refuses 2 clips heard right, where a
    controller in the simulation said FL 272.
  - "turn left heading", "turn right heading" or "fly heading" with no
    number and no mode word ("mode", "select", "on" …): "Say the heading",
    instead of pressing the heading mode.

  | | after G.2c | after G.2d |
  | --- | --- | --- |
  | ATCOSIM, the 5 set aside (right / refused / wrong) | 451 / 724 / 49 | 451 / 762 / **11** |
  | ATCOSIM, all 10 controllers | 789 / 1,698 / 68 (2.7%) | 787 / 1,736 / **29 (1.1%)** |
  | Kokoro voices | 2,104 / 242 / 66 | the same |
  | Lone words acted on | 11 | 11 |
  | Gate: old data, owner's 118, held-out 57, gold | 24,340 / 872 / 2; 89 / 29 / 0; 48 / 9 / 0; 127 of 127 | the same |

  ATCOSIM's base is 2,552 clips (not 2,555), because the three FL 272 and
  FL 233 transcripts are refused even as said. Neither the training data
  nor the gate's sets has such a value or such a turn.
  - Installed (#143) and checked in the sim on the 737, by text and by
    generated voice:
    - Asked again, nothing set: "climb flight level two six seven",
      "turn left heading", "fly heading". #142's handler questions held
      too: "autopilot up" got "On or off?", "select flaps" got "Flaps up
      or down?".
    - Set: "flight level two six zero", "turn left heading two seven zero",
      "turn right heading one eight zero". "heading mode" is still the mode.
    - Tier 1 passed 33/33.
- [x] **G.3 Recipe and calibrated confidence:** closed 2026-11-30 after
  measuring; nothing changed, and the floor stays at 0.55. On every command
  v28 acts on in the set-aside halves, no score tells a right action from a
  wrong one (AUROC, where 0.5 is chance and 1.0 always ranks right above
  wrong):

  | Set-aside half | Intent confidence | Top two apart | Weakest slot word |
  | --- | --- | --- | --- |
  | Controllers (451 right, 49 wrong) | 0.53 | 0.53 | 0.54 |
  | Kokoro voices (615 right, 22 wrong) | 0.62 | 0.62 | 0.60 |

  - Stopping half the controllers' wrong actions by confidence would refuse
    264 of the 451 right ones.
  - Calibration (temperature, for one) keeps the order, so it can't change
    any of this.
  - Most wrong actions are commands that read right with a wrong number, so
    no score from the text can see them; the refusals above (G.2c, G.2d)
    do.
  - On the other five controllers intent confidence did separate (0.97),
    but over 19 wrong actions and not on new speakers.
  - The "fewer epochs" half was done in #58: runs stop at their best
    epoch, 1 to 5.
  - Script: `~/Vimaan_Logs/measuring/g3/separation.py`.
- [ ] **G.4 More voices:** the owner's new flights (one session held out as a
  fresh test, the 118 clips never trained on), and other people reading the
  checklist.
  - [x] **Held-out set** (owner's OK, 2026-11-16):
    `tests/fixtures/real_voice_heldout.jsonl`, 57 clips from the owner's
    Tier 3 voice check (737, EarPods, session 20261116_205022).
    - Built with `build_real_voice_set.py --set heldout`. Heard with the
      shipped grammar, it comes out exactly as in flight (57 of 57).
    - The three "cancel" replies are left out: they never reach the model.
    - The gate reports its counts and decides nothing with them. It never
      prints the clips, and nothing is trained or tuned on them.
    - First measurement: v26 50 right / 7 refused / 0 wrong; v25, which
      predates the Tier 3 switches, 17 / 36 / 4.
    - The rule in #61 was designed from three of these clips, so they are
      not a fresh test of #61 itself. The gate's decision chain doesn't
      model #61's question either: those clips stay "refused".
- [x] **G.5 Recognizer comparison** (approved 2026-11-14; measuring only,
  nothing installed). Closed 2026-11-21: **Vosk stays**.
  - Each recognizer runs through the same harness as Vosk: the owner's 118
    clips, the ATCOSIM set and the one-word set. Counted: right / refused /
    wrong with the current model, and the delay after key-up with X-Plane
    running.
  - Candidates (offline, on a Mac; each licence checked before anything
    ships): Whisper (MIT, already a backend in `stt.py`), NVIDIA Parakeet
    (CC BY 4.0), Moonshine (MIT), sherpa-onnx streaming models with word
    biasing (Apache).
  - Also measured: refusing a command when Vosk's confidence in a number or
    switch word is low. Vosk gives a confidence for each word, unused so far.
  - Judged by actions, not by exact words. A recognizer that can hear any word
    gives the model words it never trained on, so its own output goes into
    the training text before it is compared fairly.
  - Vosk stays the default unless a candidate is better on all three sets
    with no more wrong actions on the owner's voice.
  - **Measured 2026-11-21** with v27 on a Mac CPU, two threads, X-Plane not
    running. Each recognizer's text goes through the gate's decision
    (`model_gate.judge` and `decide`). Prose ("Heading 180.") is only
    lowercased and stripped of punctuation. Nothing was tuned on any set.

    | Recognizer | Owner's 118 (right / refused / wrong) | Held-out 57 | Recordings 22 | Lone words acted on (of 3,500) | After key-up (median) |
    | --- | --- | --- | --- | --- | --- |
    | **Vosk + command grammar** (shipped) | 88 / 28 / 2 | 50 / 7 / 0 | 22 / 0 / 0 | 4 | 1.3 ms |
    | Whisper small.en | 92 / 26 / 0 | 40 / 13 / 4 | 22 / 0 / 0 | 0 | 1.4 s |
    | Whisper small.en, command prompt | 94 / 20 / 4 | 39 / 15 / 3 | 22 / 0 / 0 | not run | 1.4 s |
    | Whisper base.en | 80 / 36 / 2 | 38 / 18 / 1 | 21 / 1 / 0 | 0 | 0.37 s |
    | Parakeet TDT 0.6B v2 | 82 / 33 / 3 | 42 / 13 / 2 | 20 / 1 / 1 | 0 | 86 ms |
    | Moonshine base | 39 / 76 / 3 | 36 / 19 / 2 | 8 / 13 / 1 | 0 | 20 ms |
    | Zipformer (streaming) | 31 / 85 / 2 | 13 / 44 / 0 | 12 / 10 / 0 | 0 | 12 ms |
    | Zipformer with command hotwords | 37 / 77 / 4 | 20 / 36 / 1 | 13 / 9 / 0 | 0 | 13.5 ms |
    | Vosk, no grammar | 53 / 54 / 11 | 29 / 26 / 2 | 14 / 8 / 0 | 0 | 2.6 ms |

    - "After key-up": a streaming recognizer (Vosk, Zipformer) hears the
      audio while the pilot talks, so only its finish is timed. An offline
      one (Whisper, Parakeet, Moonshine) starts when the key is released, so
      its whole decode is timed.
    - "Recordings 22" are the owner's L.1.6 takes. Each is judged by the
      decision on what was heard against the decision on what was said.
    - The lone words are Speech Commands (CC BY 4.0), the first 100 clips of
      each of 35 words. The open recognizers write the word itself
      ("forward"), and the model doesn't act on it. Through the grammar,
      Vosk acted on 4: five → "ident", forward → "four right" (a 4° turn),
      happy → "heading", left → "nav".
    - Only Whisper small beat Vosk on the 118 clips. It did worse on the
      held-out set (4 wrong), and it adds 1.4 s.
    - Parakeet's wrong actions were number slips: "heading one eighteen" for
      180, "heading to seventy" for 270.
    - Whisper writes things that weren't said on clipped audio ("thank you",
      "like comment and subscribe").
    - The model never trained on these recognizers' text ("1 to 1 decimal
      75"), so the fair comparison would have needed a retrain on each
      one's output.
    - Vosk's word confidence as a refusal: at the lowest threshold tried
      (0.5), it lost about 5 right actions to save at most 1 wrong one. Not
      used.
    - Not done: the ATCOSIM set (its cutting tool needs rebuilding) and the
      delay with X-Plane running. Neither can change the outcome.
  - **Owner's decision (2026-11-21): Vosk stays.** "I don't want lag to
    increase." Every candidate adds delay after key-up, so none is a
    candidate, and there is no retrain to compare them fairly.
- [x] **G.6 Two recognizers agree** (approved 2026-11-14; measuring first).
  Closed 2026-11-21, not built.
  - Vosk plus the best G.5 candidate: act when both give the same command;
    when they differ, ask "Say again".
  - Measured: wrong actions saved against right ones lost, and the extra delay.
  - Vosk with Whisper small (command prompt): 0 wrong on all three sets, but
    right falls to 81 of 118 (from 88), 37 of 57 (from 50) and 18 of 22
    (from 22). It also adds Whisper's 1.4 s. Not built.
- **Not doing: fine-tuning the recognizer** (owner, 2026-11-14).
  - Vosk is Kaldi, with a training toolchain of its own.
  - There is no licence-clean, many-voice recording of our commands to
    train it on.
  - Its settings are already measured (Tier 2): the larger model, 10-best
    fallback, and no `[unk]` were each no better.
- **Licences:** Vimaan will be public, so a shipped model trains only on CC0,
  CC BY, Apache or ATCOSIM data. Non-commercial and academic sets are for
  measuring only.
- Also approved and built: the mic pre-roll (#57; the mic stays open and each
  command starts with the last 300 ms) and the "pitot heat off" in-flight
  hold (#56).

---

## Tier 4: questions (read-only) → v27

| Intent | Answer from | Spoken |
| --- | --- | --- |
| `ask_altitude` | `gauges/indicators/altitude_ft_pilot` | "Altitude seven thousand four hundred" (nearest 10 ft) |
| `ask_heading` | `gauges/indicators/heading_AHARS_deg_mag_pilot` | "Heading two seven zero" |
| `ask_airspeed` | `gauges/indicators/airspeed_kts_pilot` | "Airspeed one six five knots" |
| `ask_vertical_speed` | `gauges/indicators/vvi_fpm_pilot` | "Descending one thousand two hundred" (nearest 50) |
| `ask_fuel` | `flightmodel/weight/m_fuel_total` (kg) | "Fuel two thousand three hundred kilograms" |
| `ask_frequency` | `radio`, `port`, active/standby → the radio datarefs | "COM one one two one decimal five" |
| `ask_autopilot_status` | servos + `*_status` datarefs | "Autopilot one on, heading and altitude hold" |
| `ask_time` (existing) | `time/zulu_time_sec` | "Time one four three five zulu" |
| `ask_status_generic` (existing) | altitude, speed, heading | short summary |

No safety rules, no writes; the overlay shows the answer. Checklist: ask each
in cruise and compare against the instruments.

**Questions read as commands (found 2026-11-16).** v26 knows no questions,
so it reads most of them as the command: "is the autopilot off" switches it
off, "is the parking brake off" releases it, "is the gear up" commands gear
up, and "what's the heading" sets heading mode.
- Generated voices (about 35, 20 questions each) kept the question word only
  19 times in about 700 ("the autopilot off"); 273 would have acted.
- The owner's voice (40 recordings, X-Plane closed) kept it in 24 of 28
  questions: "is" every time, "are" as the letter "r", "what" nearly always.
  9 of 10 yes/no questions would have acted.
- Missed in the owner's voice: "where are the flaps" (heard "vertical
  flaps") and "do we have ..." ("degree have ..."). "where", "do" and "we"
  are not in the grammar.

- [x] **Backstop (owner's OK, 2026-11-16):** a transcript that starts like a
  question (`vimaan_nlu.questions`: is, are, what, how, where, do, does, or
  "r the") is never acted on: "I can't answer questions yet". It stops 13 of
  the 15 of the owner's questions that would act, and blocks none of the
  owner's commands or of 1,476 command clips (the 118 real-voice clips, 1,240
  heard dev, 118 generated checklist clips). ATCOSIM: 5 of 3,334, all
  fragments ("are five two") already refused. The gate's decision chain has
  it too.
- **Design (owner: option C, "for now"):** a question key, a second
  push-to-talk binding whose words are only answered, never acted on; and
  questions without on/off ("autopilot status", "what's the heading")
  answered on the normal key, with a bare system name never acting.
- **Scope (owner, 2026-11-16):** the table above plus squawk, altimeter
  setting, flaps, gear, ground speed, wind, outside temperature, the state
  of every switch Vimaan can set, radio altitude, Mach, fuel endurance, the
  next waypoint, and engine readings.
- [x] **Probe (2026-11-16):** the four aircraft in cruise, read-only: fuel
  and altimeter units, engine readings, waypoint datarefs
  (`AIRCRAFT_PROFILES.md`, "Tier 4 findings"). The 737 shows fuel in pounds.
- **Two grammars.** The question words in the one grammar changed 17 of the
  owner's 118 clips, mostly for the worse ("flight level" as "light level",
  "heading one eighty" as "heading quantity", "com one" as "cold one"). So the
  command grammar stays exactly as it was (v26's, checked by a test) and the
  questions get their own (`question_words.txt`). The question key decodes
  with it; on the talk key a transcript that starts like a question is decoded
  again with it. On the owner's 40 recordings it heard what the command
  grammar garbled: "how long will our fuel last" (was "how longer lower
  fuel"), "what the outside temperature" (was "what the"), "how far to the
  next way point" (was "how"), "what the wind" (was "what the window").
- **Contractions (2026-11-29).** The grammar builder kept only words made of
  letters, so every contraction was dropped: "what's" (in 141 question
  templates) was in neither grammar, and the readiness sweep heard "what's our
  altitude" as "modes our altitude" or "want slower altitude", so nothing was
  answered (32 of tier 4's 34 failures). The builder now keeps them. The
  question grammar gains "what's" and "how's". The command grammar gains
  "what's" only (owner's choice), so a question on the talk key or after the
  wake word looks like one and goes to the question grammar. "let's",
  "that's" and "i'm" stay out: with "let's" in, two of the owner's held-out
  commands came back with it in their garbled start.
  - Measured with five decodes per clip, since Vosk isn't repeatable on
    borderline clips (one clip, ten fresh recognisers: "feet per minute" 8,
    "feet for minute" 2). In the owner's voice nothing changed on any set
    (their "what's" mostly came out "what", which the question model already
    read). Six generated voices: the question key went from 652 to 812 right
    of 990 decodes, the talk key from 454 to 658, commands from 2,699 to 2,715
    of 3,150, with no clip reliably worse. The "what's only" command option
    was chosen after seeing the held-out results, so those can't vouch for it.
    The scripts and results are in `~/Vimaan_Logs/measuring/whats`.
  - The real-voice fixtures rebuilt with the new grammar heard all 175 clips
    exactly as before (only the grammar fingerprint changed). The model gate
    for v28 gave the same result as when it passed (89/29/0 real voice, gold
    127/127, held-out 48/9/0). The question gate doesn't use the grammars.
- [x] **Part A (no retraining):** 12 question families in the command table
  (`answer`, never `handler`: not actionable); answers in the cockpit's units
  (`vimaan_nlu.answers`); the question key (Shift+Z, "Vimaan: ask a
  question"); the question grammar; bare readings answered ("heading",
  "what the heading"); data generator questions (as the recogniser hears
  them: "what are altitude", "r the landing lights on"; the question word
  never dropped; no stray words; never a command's text). Works with v26
  (bare readings only).
- [x] **Part B, first try: one model (data v18 → v27) failed the gate
  (2026-11-17).** v26's commands plus 4,000 rows per question family, four
  runs, the #58 recipe. Gate against v26: FAIL 1 (question families on
  phrasings never seen: ask_nav 0.475, ask_waypoint 0.671, ask_fuel_time
  0.766, ask_autopilot 0.873; set_autopilot_mode fell to 0.853), FAIL 2 (right
  98.01% vs 98.61%, wrong 5 vs 3: 131 commands v26 does were refused, mostly
  "autopilot heading / vertical speed / approach"), FAIL 3 (gold 106/107:
  "what's our vertical speed" read as airspeed), FAIL 4 (real voice 89/28/1:
  "flaps down again", heard "flaps down ident", set the transponder to
  ident). Causes:
  - the dev score (`utils/dev_score.score`) counts commands and negatives
    only, so the runs and the average were chosen blind to the questions;
  - 15–34 phrasings per family and one dev template each, some ideas in one
    phrasing only ("is the flight director on": held out, so never trained);
  - questions share words with commands ("what's the autopilot heading" /
    "autopilot heading"), and one model learning both moved the commands.
- **Part B, chosen (owner, option B, 2026-11-17): a question model beside the
  command model.** v26 stays the command model, untouched: its gates and the
  owner's 175 real-voice clips keep today's results by construction. The
  question model (`qN`) knows the 12 question families and "not a question"
  (every command, greeting and negative), so whatever it reads, the plugin
  can only answer. Trade-offs considered:

  | | One model (A) | Question model beside v26 (B) |
  | --- | --- | --- |
  | Commands | retrained with every question change; v27 lost 131 | untouched |
  | A mistake | a question can act, a command can be refused | at worst a wrong answer |
  | Memory, disk | one model | +250 MB memory, +253 MB per version, +0.4 s load |
  | Routing | none | Shift+Z, a question-looking transcript, or what v26 wouldn't act on |
  | Question word lost by Vosk | the model may still tell | v26 acts, as today (the question key avoids it) |
  | Gates | one | v26's as they are, plus the question gate (existing bars) |

  - **Data `questions_v1`** (`generate_v2.py --questions`): 12 families ×
    4,000 rows, 35–85 phrasings each (doubled; every idea in at least two;
    "{reading_verb}" replaced by real forms: it made rows like "what's our
    fast"), five dev templates per family (three until attempt 3); every
    command × 1,000 rows as "not a question", keeping its own held-out
    templates; negatives; each question word alone (data v2 on).
  - **Dev scored on questions** (`dev_score.question_score`, `--select
    questions`, the greedy average too): right answers, less one per wrong
    answer, less five per command or negative answered.
  - **Question gate** (`scripts/question_gate.py`), existing bars only: Q1 new
    phrasings (98.5% / 0.99 per family), Q2 gold (all 20 Tier 4 gold questions
    right, no gold command or fragment answered), Q3 ≥ 95% of held-out
    commands and negatives not answered, Q4 latency.
  - **Routing (plugin, worker):** the worker runs both models; on the question
    key, or a transcript that looks like a question, the question model's
    answer is spoken, else "I can't answer that"; on the talk key it answers
    only when v26 would not act (`questions.complete_command`), after a bare
    system name ("flaps") has asked which way. Without a question model, v26's
    own question intents answer, as in part A.
  - **Install:** `install_plugin.py --question-model q1`, never as "the latest".
- [x] **q1 attempt 1 failed the question gate (2026-11-17), on gold only.**
  Runs q1-a…d; the greedy average kept q1-d + q1-b (dev 3,409 right, 0
  misanswered, 13 declined, 1 other answered). Q1 new phrasings passed
  (0.9993 / 1.0000, every family ≥ 0.994), Q3 99.97%, Q4 6.5 ms. Q2 failed:
  - "what's our vertical speed" answered as airspeed: **a bug in part A's
    code, not the model.** The canonicalizer tried synonyms before values, so
    the airspeed synonym "speed" matched inside "vertical speed" and "ground
    speed" (it was also v27's gold miss). Q1 couldn't see it: the expected
    labels went through the same function. Fixed: a tagged value that is
    exactly a name the slot knows keeps it. Of all 328 names, only those two
    change; no command can.
  - The fragment "armed" answered as the autopilot. A class, not one word: no
    question word alone was in the data, and each run answered 14–23 of the
    64 (different ones per seed). **Both fixes (owner):** a word alone is
    never answered by the question model (`questions.one_word`, in the
    plugin and the gate; a reading alone is still answered by the
    bare-reading rule), and data v2 has the 64 words alone as "not a
    question", held out whole like templates (47 train, 6 dev, 11 test), the
    gold fragment "armed" in test only. The gate also prints, deciding
    nothing, how many held-out lone words the model alone would answer.
  - The owner's 40 recordings (measured; they share phrasings with the
    data): Shift+Z 33/34 right, nothing acted; talk key 30 right, all 6
    commands act, and the 2 mishearings v26 acts on alone ("vertical flaps",
    "degree have the seatbelt sign on") still act, since commands come first.
- [x] **q1 attempt 2 failed the question gate (2026-11-17), on Q1 only.**
  Runs q1-e…h on data v2; the greedy average was q1-h alone (dev 3,412 /
  1 / 9; q1-h + q1-f scored one point less and was left out). Q2 gold passed
  (20/20, nothing else answered), Q3 99.98%, Q4 6.0 ms, and the model alone
  answered 0 of 264 held-out lone-word rows (the data idea works). Q1 failed
  on four held-out phrasings: "flight director status" → status in general
  (ask_autopilot 0.877), "quick update" → not a question (ask_status_generic
  0.870), "what is our fuel time" → the time (0.964), "is the n two normal"
  → reading "normal" (slot F1 0.990). Attempt 1's average passed the same
  phrasings, so this was the run. Dev chose it badly: one dev phrasing,
  "where are we headed" (~110 of 3,422 rows), flipped from run to run and
  decided the choice.
- [ ] **q1 attempt 3 (owner, "Both"):** data v3 has five dev phrasings per
  question family instead of three (the gate's test phrasings unchanged;
  "what's our baro setting" added so every pinned value is still trained);
  dev scored per phrasing (each worth 100 points, whatever its rows, less 5
  per command or negative answered); four fresh seeds (5–8, runs q1-i…l).
  The candidate, fixed before training: every run within 2% of the best on
  dev, averaged with equal weight (`average_models.py --within 0.02`), then
  the question gate. **Failed Q1 (2026-11-17), on one phrasing:** all four
  runs kept, and the average is better on dev than any of them (5,708 right,
  0 misanswered, 6 declined). Q2 20/20 and 96/96, Q3 99.97%, Q4 6.3 ms; no
  question misanswered anywhere; every family 1.000 except
  ask_status_generic 0.888, all of it "quick update" declined (74 of 119
  rows). That phrasing was on the edge before (runs that declined most of
  it: 1 of 4 in attempt 1, 2 of 4 in attempt 2) and v3 made it every run
  (69–111 of 119), so averaging could not help: the larger dev draw took
  "give me quick status", the only status phrasing with "quick", out of
  training, and training says "update" only after "give me". The gap:
  short requests with no verb and no "status" word.
- [ ] **q1 round 4 (owner: "try all 3 options", and what research turns
  up):** a dev probe first (`ML/data/question_probe_v1.jsonl`: 91 fresh
  questions over all 12 families and 5 commands, written before any round-4
  data, never "update" or "quick", none of it a v3 row), so dev can see the
  gap without the test. It does: every earlier model declines requests with
  no carrier ("transponder code please", "autopilot modes please", "all
  good"), 5–9 of 91. Six candidates, each four runs and the within-2%
  average: fresh seeds on v3 (option 3); LP-FT (`--lp-epochs 1`: the heads
  first on frozen features, Kumar et al. 2022); R-Drop (`--rdrop 1.0`, Liang
  et al. 2021); carrier dropout (data v6: training templates without "give
  me", "tell me", "what's the"); option 1 (v4: "{topic} check/status/
  reading/report"); option 2 (v5: the same with "update"). v3 is the first
  84,154 rows of v4–v6, byte for byte; the extras are train only, never a
  test or dev template, a test, dev or None row, a probe phrasing, or
  "quick". Fixed before training: the highest dev + probe total wins, but a
  more invasive candidate (order: seeds, LP-FT, R-Drop, carrier, option 1,
  option 2) must beat a less invasive one by more than two phrasings; only
  the winner is gated, once. Added before any comparison (owner approved): a
  seventh candidate on an Ettin encoder (MIT, ModernBERT; 32M or 68M and
  its rate chosen by five dev pilots), ranked most invasive. The model,
  loader and trainer now take any encoder; v26 and q1-soup3 predict the
  same on 2,504 texts before and after. Ettin-32M, int8: p95 4.6 ms (the
  DistilBERT model 5.4 ms). And the owner's own questions, written blind in
  `~/Vimaan_Logs/blind_questions.txt`, read once on the final model.
  **Result (2026-11-18): carrier dropout won and passed the question gate.**
  Dev + probe totals: carrier 14,800 (dev 6,000, the maximum; probe 88 of
  91, no command answered); carrier + LP-FT 14,787.5 (trained because the
  best data option and the best method each beat fresh seeds by more than
  two phrasings; it shares carrier's rank, so the higher total wins); LP-FT
  14,595; option 1 14,586.5; option 2 14,431.9; R-Drop 14,386.5; fresh seeds
  14,287.9; Ettin 13,215.7 (32M at 1e-4, the best of five pilots; two of its
  four seeds more than 2% below the best; it declines 16 of the 91 probe
  questions). The gate, run once on the winner: Q1 intent 0.9990 and slot F1
  1.0000, every question family 1.000 ("quick update" now answered); Q2
  20/20 and 96/96; Q3 99.91% (6 of 6,380 answered, among them "autopilot
  heading": the talk key still sets the mode with v26, and an answer never
  acts); Q4 6.0 ms. Named q1, not installed. The owner's 40 recordings: on
  Shift+Z 33 of 34 answered right and nothing acted (the miss: "parking
  brakes", a plural the names don't know); on the talk key 30 right, and
  the 2 that act are the 2 v26 alone acts on (mishearings: "vertical flaps",
  "degree have the seatbelt sign on"). The blind questions: not written
  yet.
- [x] **Part C:** `simtest run tier4` (each answer against the datarefs),
  then the owner's check. Built 2026-11-18
  (`simtest/tier4.py`; docs/IN_SIM_TESTING.md): every question family on the
  question key, each answer's value against the sim read just before and after it in the
  cockpit's units, no sim write or command from any question, commands on the
  question key refused. Writing it found that q1 reads "what's the n one" as
  engine_reading "n 1" (number words become digits), which the plugin's
  engine readings don't know ("I can't read that now"). Fixed: the
  postprocessor reads a choice name in digits back as its name ("n 1" ->
  "n one"; only "n one" and "n two" change; q1's gate and data unchanged).
  **Run in the sim 2026-11-18** (`run tier4 all --text`, v26 + q1): Baron
  34/34, King Air 35/35, 737 36/37, A330 38/38. The miss: the 737 said "E G T
  620" and the sim read 608 just after (the autothrottle hunting; 1-3 °C per
  half second); the 737 again: 37/37. The check now reads the sim just before
  the question too. No question wrote to or commanded the sim. 87 fps
  median, frames during commands as in the rest of the flight (10.7 vs 10.8
  ms), the worker at 2% of a core.
  - **Owner's real-voice check (2026-11-19, 737 at 10,000 ft, EarPods,
    v26 + q2, session 230050).** The script had 51 lines: 43 questions on
    the question key covering every family, 2 commands on it that must not
    act, 2 commands on the talk key, and 4 questions on the talk key. 50 were said
    (one skipped), and **46 were right first time; nothing was acted on that
    shouldn't have been**.
    - Two needed another try: "how fast are we going" (nothing heard the
      first time) and "what's the E G T on the left engine" (heard "the t",
      answered with every engine reading; right on the third try).
    - "what's engine one n one" was heard "an one" and answered with every
      engine reading, the N1 among them.
    - On the talk key "what phase of flight are we in" was heard "flight
      are we in" ("phase" is only in the question grammar) and answered
      with the status summary. Nothing acted; on the question key the same
      question was answered "Cruise".
    - Refused, nothing changed: "gear down" and "autopilot off" on the
      question key ("I can't answer that"; the gear stayed up and the
      autopilot on), and "turn back north" (a heading of the script, read
      aloud, 7 tries; relative turns are phase C's).
    - Answers checked against the sim: fuel 22,700 lb, 4 h 28 min at 2,530
      lb/h per engine; outside air −5 °C (ISA at 10,000 ft); COM 1 118.70
      and COM 2 standby 132.45, as set; local time Zulu − 8; "This aircraft
      shows no manifold pressure".
    - Speech to action p50 342 ms; 97.7 fps median; the worker at 1.2% of a
      core.
    - **Tier 4 closed.**

---

## Phase F: flight context → after T4

Today Vimaan knows the aircraft only when a command asks (each safety rule
reads its own datarefs) and logs its state at intervals. Phase F keeps a
model of the flight, updated every second:

- **Phase of flight**: parked, taxi, takeoff roll, initial climb, climb,
  cruise, descent, approach, landing, rollout, from on-ground, ground speed,
  vertical speed, height above ground, gear, flaps and thrust.
- **Envelope margins**: airspeed against stall, flap, gear and maximum speeds
  (from the `.acf`, as the flap limits already are), Mach, bank, sink rate,
  configuration for the height (gear down by 1,000 ft on approach).
- **Uses**: safety rules read the phase instead of separate datarefs;
  optional callouts ("Speed", "Gear", "Approaching flap limit"), ranked and
  rate-limited so they don't chatter; Tier 4 answers and phase C get it as
  context. Phase changes are logged and shown on the dashboard's Flights tab.
- **Tests**: recorded flights (the A3 takeoffs and A4 landings) replayed
  through the tracker; the transitions must match. Pure Python, no training.

Steps (2026-11-18). Each use of the phase (F.4) changes what Vimaan does,
so each needs the owner's approval; F.1 to F.3 only observe.

- [x] **F.1 Phase tracker, observe only.** *Merged and installed 2026-11-19
  (#71); flown in F.3.* `vimaan_nlu/flight_phase.py`: from a sample once a second
  (on-ground, height above the ground, ground and air speed, vertical
  speed, gear, flap handle), the phases above plus go-around; a new phase
  must hold 3 s (1 s for the ground/air change; a bounce below 50 ft after
  landing stays the rollout). The plugin records every sample in the events
  file (`flight`, not the log), logs each change (`flight_phase`), starts
  again on a new aircraft, airport or test-bridge move (an air start is not a
  takeoff), skips paused time, and gives the phase to the test bridge. The
  session report shows the phases and replays the recorded samples through
  today's tracker. Nothing reads the phase yet. Tested on synthetic flights:
  a whole flight in order, go-around, touch-and-go, bounces, a rejected
  takeoff, air starts, a wandering level-off.
- [x] **F.2 Envelope margins, observe only.** *Merged and installed
  2026-11-19 (#72); flown in F.3.* `vimaan_nlu/envelope.py`: with each sample, the knots between
  the airspeed and each limit (Mach for Mmo), positive inside, negative
  beyond: the stall (airborne only; Vso with flaps out, Vs clean), the flap
  limit for the notch set (first notch to full flaps, evenly between, as the
  flap safety rule does), Vle while the gear isn't up (retractable gear),
  Vno, Vne (Vmo on jets) and Mmo. The profile now also reads Vs and Vle
  (`acf_Vs`, `overflow/acf_Vle`). The .acf stall speeds are for one weight,
  so the stall margin is a guide. The report lists the lowest margin in each
  phase and every stretch beyond a limit (Vno left out: above it is normal
  in smooth air). Nothing acts on them.
- [x] **F.3 In-sim check.** *Flown 2026-11-19 with #72 installed.*
  - Tier 1 air starts, all four aircraft: 121/121. The samples showed two
    tracker faults, fixed: an air start's airspeed reads 0 for about 2 s at
    250 kt over the ground (a "stall" in every first sample), so the plugin
    skips the first 5 running samples after a load; and the Baron's dip in
    altitude hold (-311 fpm at 2,400 ft above the hills, clean, 164 kt) was
    called an approach, so a clean aircraft is in approach only after a
    descent.
  - Takeoff, landing and go-around flights (`simtest/flights.py`, A3 and
    A4 below), at Portland 10R. Takeoffs, all four: Baron 24/24, King Air
    24/24, 737 28/28, A330 30/30. Landings: Baron and King Air 22/22, 737
    26/26 (first 25/26: it stopped from 40 kt inside a phase's 3 s, rollout
    straight to parked, now accepted). Go-arounds: Baron 25/25, King Air
    26/26, 737 26/26. The A330 didn't capture the ILS (its ILS receivers
    start off, see A4): fixed, to fly with the next install.
  - The margins caught real exceedances, all the test's own: the A330 left
    at takeoff thrust to 1,000 ft went through its flaps-1 limit (215 kt) to
    242 kt (16 kt with climb thrust after the gear), and the King Air on full
    throttle levelled off 22–24 kt over Vne after a takeoff and a go-around.
    With climb thrust and speed straight after the autopilot (jets) and a
    climb speed held on the pistons, the re-flown A330 takeoff stayed 15 kt
    inside its flap limit and the King Air 68–76 kt below Vne.
  - X-Plane's final-approach start (1,500 ft, -1,600 fpm), levelled off by
    the autopilot at +700 fpm, read as three go-arounds: a go-around is now
    only below 1,000 ft (higher up, a climb from an approach is a climb).
  - Crashes on the way (a fixed piston throttle on the approach, a pitch
    "held" through the slow bridge, the 737's second autopilot engaged at
    950 ft) were read as what they were: approach, then taxi and parked.
  - Thirteen recorded flights are test fixtures (`tests/fixtures/flights/`,
    `tests/test_flight_replays.py`): takeoffs, landings and go-arounds, a
    bounce, the 737 floating along the runway and climbing away, a takeoff
    flown back into the runway. Every replay must give its phases.
  - Installed with #73 and seen live in every flight since: air starts
    (no false stall after the load), landings, go-arounds, restarts, each
    checking its phases. The owner's flight (the Tier 4 voice check, 737 air
    start) replays to the same phases.
- [x] **F.4 Uses, each with the owner's OK.** *Owner's OK 2026-11-19 for the
  three rules and three callouts below; flown 2026-11-19 (#84).*
  - [x] Safety rules read the phase (`vimaan_nlu/safety.py`): "gear up" asks
    to confirm on an approach or landing at any height ("Confirm gear up, on
    approach"; a go-around climbs, one press); "speed brake" extended on the
    takeoff roll asks ("…, takeoff roll"); new rule `flaps_up_slow`: "flaps
    up" airborne less than 10 kt above the clean stall speed asks ("Confirm
    flaps up, slow"; an aircraft with no stall speed in its file isn't
    judged). Before the tracker has a phase, the rules stand as they were.
    The model gates don't read the rules: unchanged.
  - [x] Callouts (`vimaan_nlu/callouts.py`), opt-in (`vimaan/toggle_callouts`
    or `VIMAAN_CALLOUTS=1`): "Speed" (within 5 kt of the stall), "Overspeed",
    "Mach", "Gear speed", "Flap speed" (within 5 kt of the limit), "Gear not
    down" (approach, below 500 ft); most urgent first, each at most once
    every 30 s, never on the ground or in the last 100 ft. Replayed on the
    13 recorded flights they fire only where something was wrong: "Speed" on
    the Baron slowing to its stall on the approach (8 s before its autopilot
    let go), "Flap speed" on the A330 through its flap limit, "Overspeed" on
    the King Air over Vne; nothing on the clean flights.
  - [x] The Flights tab shows each phase change (height, speed, gear, flaps),
    the callouts, and the route of phases; the session report counts the
    callouts.
  - [x] The phase as an answer: "what phase of flight are we in" (owner's go
    2026-11-19, "retrain or whatever"). A new reading, `phase`, in
    ask_flight_data ("phase", "phase of flight", "flight phase"; 5 templates
    appended at the end so the held-out templates stay put; "phase" added to
    the question grammar, not the command grammar), answered from the
    tracker ("Cruise", "On approach", "Takeoff roll", …; "I can't tell the
    phase of flight yet" before it has one). Data questions_v7 = v6's recipe
    (v6 regenerates byte for byte) with the new reading: 413 phase rows (388
    train, 21 test, 4 dev). Model q2 = q1's recipe (carrier, seeds 5-8,
    within-2% soup) on v7; Tier 4 asks it on every aircraft. **q2 passed
    the question gate** (2026-11-19, against q1 on v7's held-out rows): Q1
    intent 0.9990 / slot F1 1.0000 (q1 0.9975 / 0.9992), every family 1.000;
    Q2 20/20 and 96/96; Q3 99.92% not answered (q1 99.91%); Q4 p95 7.2 ms.
    Measured, deciding nothing: the owner's 45 blind questions by voice, on
    the same transcripts, q1 39 right / 1 wrong / 5 declined, q2 38 / 3 / 4
    on the question key; 2 lines differ, both misheard ("what the altimeter
    set two" → an autopilot answer; "how flight looking oil" → engine oil);
    typed, identical. Installed 2026-11-19 (#76); Tier 4 in X-Plane with q2:
    Baron 35/35, King Air 36/36, 737 38/38, A330 39/39, the phase answered
    right on every aircraft. Same session: the A330 landing and go-around
    with #75's radio fix 26/27 each (captured, landed / climbed away; the
    one miss: its FCU won't select 140 kt below VLS, the dial went to 144 —
    the checklist now uses 150); the Baron restart 27/27.
  - **Flown 2026-11-19 (#84):** the flights now say each rule's phrase and
    cancel it. The speed brake on the takeoff roll ("extend the speed
    brakes": "Confirm speed brake, takeoff roll") on the 737 and A330, the
    takeoffs 32/32 and 34/34. Gear up on the approach ("Confirm gear up, on
    approach") on all four. Flaps up when slow ("Confirm flaps up, slow") on
    the 737 and A330, whose finals (145 and 150 kt) are within 10 kt of the
    clean stall speed in their files (139 and 175); the Baron's and King
    Air's finals are faster, so it's not said there. Each was held and, after
    "cancel", nothing had moved. Landings: Baron 26/26, King Air 26/26, 737
    30/30, A330 31/31. With the callouts on for all eight flights, one:
    "Flap speed" on the A330 from X-Plane's final start, flaps 1 at 211 kt
    and rising to 217 (limit 215), right. The first piston landings
    floated 30 s at 2-4 ft on the runner's throttle hold: the runner now
    takes their throttle to idle at 50 ft, as the jets' already was.

## Phase C: conversational copilot → last

The trained model stays the fast path for commands (6–11 ms, offline,
predictable). What it doesn't take as a command (questions, conversation, low
confidence) can go to a language model given the phase F context and tools
mapped to the existing handlers. Every action it proposes goes through the
same validators, safety rules and read-backs: it never writes to the sim
itself. Also a better speaking voice and free-speech recognition. Opt-in.

**Owner's decisions (2026-11-21):**
- **A local model only.** There is no cost per use of any kind, so no cloud
  service.
- **The last phase of the build.** It is designed once the other features
  (L.2–L.5, O.5) are done.

Still to decide when it is designed: which local model (it shares the Mac
with X-Plane), and the delay allowed for free speech. Commands keep Vosk's
instant path (G.5).

## Later (L)

Designed only after T4: relative commands ("turn left twenty", "climb
another thousand"; L.1, below), two commands in one breath ("heading two seven
zero, climb five thousand"), checklists read and verified, profiles for add-on
aircraft (Zibo 737, ToLiss A3xx: per-aircraft dataref lists), wake word.

The owner chose all of them on 2026-11-21, in this order. Each is designed
and approved before it is built, and each passes the usual gates. The
designs come later in this document.
- [ ] **L.2 Aircraft profiles.** More aircraft flown with the tier
  checklists.
  - First the default aircraft not yet profiled (the Cessna 172, Cirrus
    SR22, Citation X, MD-82 and others).
  - Then the add-ons, once they are installed: the Zibo 737 (free) and
    ToLiss A3xx (paid; the owner decides). The Zibo was started on
    2026-11-22 and parked by the owner until the existing aircraft are
    production ready (branch `feat/zibo`, `docs/ZIBO_NOTES.md` there).
  - Engine starts on the Citation X, MD-82 and SF50 (2026-11-22): their
    restart flight was blocked as not profiled. Each start was found by hand
    and profiled (`docs/AIRCRAFT_PROFILES.md`, "Per-aircraft start steps").
  - The owner approved the default list on 2026-11-21: Cessna 172, Cirrus
    SR22, Citation X, MD-82 and Vision SF50. Free add-ons are installed;
    paid ones are skipped.
  - [x] L.2.1 Tier 1 by text on the five (`run tier1 new --text`,
    2026-11-21):

    | Aircraft | Passed | What failed |
    | --- | --- | --- |
    | C172 | 26/28 | level change (its S-Tec 55 has none); gear up on fixed gear (a checklist bug) |
    | SR22 | 25/28 | nav and approach (no signal); gear up |
    | Citation X | 28/31 | its autopilot dropped out after a bad air start |
    | MD-82 | 18/32 | nothing engaged |
    | SF50 | 28/32 | no autothrottle; nav and approach |

    Findings and probes: `docs/AIRCRAFT_PROFILES.md`, "L.2 findings".
  - [x] L.2.2 Fixes, from the probes:
    - overrides `md82_autopilot` and `citx_autopilot`;
    - `AUTOPILOT_LACKS` (the S-Tec 55 has no level change);
    - "needs a navigation signal";
    - `files_mention` skips Lua comments (the SF50);
    - the checklist: fixed gear, a VOR before nav mode, the Citation X's
      start speed.

    Done when merged, installed, and Tier 1 passes on all five.
    - Installed 2026-11-21 (#95, main 33645ad).
    - Tier 1 by text: C172 26/26, SR22 30/30, Citation X 31/31, SF50 33/33.
    - MD-82 28/32 at first. Its autopilot took no "autopilot on" 9 s after
      the air start, while it was still pitching up. Every later step
      passed, its own A/T switch included.
    - With 15 s for the air start to settle before the first command: MD-82
      33/33.
  - [x] L.2.3 Tiers 2–4, the relative checklist and the flights on the five;
    then they join "all". **Done 2026-11-22: the five are in "all".**
    - First run by text (2026-11-21, #96's code installed), before this
      step's fixes:

      | Aircraft | Tier 2 | Relative | Tier 4 |
      | --- | --- | --- | --- |
      | C172 | 23/23 | 16/16 | 35/35 |
      | SR22 | 23/23 | 15/16: a long-way turn | 35/35 |
      | Citation X | 23/24: TA/RA for "transponder alt" | 20/20 | 37/38: fuel in kg |
      | MD-82 | 24/25: NAV 2 course read back 0 | 23/23 | 38/39: fuel in kg |
      | SF50 | 23/24: TA/RA | 17/20: one long-way turn | 37/38: fuel in kg |

    - Fixes (`docs/AIRCRAFT_PROFILES.md`, "L.2.3"):
      - which switches a cockpit has, read from its files for any aircraft;
      - generators counted on their own;
      - switch overrides for the Citation X, MD-82, SR22 and SF50;
      - the MD-82's NAV 2 course is the copilot's;
      - selector steps read array elements;
      - fuel units: Citation X and MD-82 pounds, SF50 gallons (its display);
      - X-Plane's GFC-700 autopilot (SR22, SF50) turns the heading knob, as
        the A330 does: a written bug went the short way 5 of 8 times on
        each, the knob 8 of 8 (a probe outside Vimaan);
      - the checklists: TA/RA reports altitude, one engine, fixed gear, each
        jet's own Mach, no autothrottle measured from the airspeed.
    - Tier 3 needs the new switch code installed before it can run.
    - The flights follow in their own step: fixed gear, jets with no
      autothrottle and one engine need the flights checklist reworked.
    - **#97 installed 2026-11-22 (main 90de770).** By text on the five, with
      X-Plane not crashing once in 20 loads:

      | Aircraft | Tier 2 | Tier 3 | Tier 4 | Relative |
      | --- | --- | --- | --- | --- |
      | C172 | 23/23 | 26/26 | 35/35 | 16/16 |
      | SR22 | 23/23 | 27/27 | 35/35 | 16/16 |
      | Citation X | 24/24 | 30/32 | 38/38 | 20/20 |
      | MD-82 | 25/25 | 34/34 | 39/39 | 22/23 |
      | SF50 | 24/24 | 27/27 | 38/38 | 20/20 |

      The GFC-700's heading knob held: no long-way turns on the SR22 or SF50.
      The three misses, fixed next:
      - **"Fuel pumps on" reached pump 1 only, on every aircraft.** With no
        number said, the postprocessor filled in "1", where the plugin reads
        no number as all. The checks missed it before because the pumps were
        already on after an air start. Plural "pumps" / "generators", or
        "all", now means every one; a singular with no number is still the
        first.
      - The Citation X has no armed speed brake position: its script undoes
        one every frame. Vimaan now says it can't be armed.
      - The MD-82's autothrottle held the air start's bug, 161 kt (clean
        stall 150): it caught the altitude after a V/S descent, then sank
        2,000 ft. Every checklist now sets the cruise speed right after the
        autothrottle engages.
    - **X-Plane crashing on the first flight load** (5 of about 16 first
      loads on 2026-11-21/22, in X-Plane's own object reader, before Vimaan
      had loaded an aircraft): not reproduced since, in 27 loads with and
      without Vimaan, X-Plane in front or behind. The runner now recovers by
      itself (reopens X-Plane, retries) and logs every crash, and the launcher
      reports X-Plane's fatal alerts (`docs/IN_SIM_TESTING.md`).
    - **The phase tracker held a balloon as a go-around to touchdown**
      (flying the five's landings, 2026-11-22). The MD-82's flaps 28 at
      172 kt pitched it up at +1,100 fpm at 926 ft on the glideslope; it
      dived back to the runway at up to 1,700 fpm and floated along it at
      40 ft. Below 1,000 ft a go-around held until 1,000 ft, so the phase
      stayed go-around for three minutes, to touchdown, while the approach
      rules were off ("gear up" would not have been held). Now, below
      1,000 ft, a go-around that is configured (gear or flaps out) and
      coming down (300 fpm or more, for the 3 s dwell) is the approach
      again, or the landing below 100 ft. A real go-around climbs, and a
      sink shorter than the dwell keeps it. The flight is a replay fixture
      (`tests/fixtures/flights/md82_balloon_on_the_glideslope.jsonl`); the
      other 14 replay as before. Owner's OK 2026-11-22.
    - **The flights on the five** (2026-11-22, #98 and #99 installed, by
      text), the last run of each:

      | Aircraft | Takeoff | Landing | Go-around | Restart |
      | --- | --- | --- | --- | --- |
      | C172 | 25/25 | 24/24 | 26/26 | 29/29 |
      | SR22 | 25/25 | 25/25 | 27/27 | 29/29 |
      | Citation X | 32/32 | 30/30 | 33/33 | not yet (engine start) |
      | MD-82 | 33/33 | 32/32 | 33/33 | not yet |
      | SF50 | 30/30 | 18/20: crashed | 31/31 | not yet |

      Restart since (the jets' starts profiled, #103): in the readiness sweep
      (voice, 2026-11-28) C172 29/29, SR22 29/29, Citation X 36/36, MD-82
      37/37, SF50 34/34 (and the A330 39/39); every step passed.

      The SF50's landing passed 28/28 earlier the same day; in the last run
      it porpoised on the glideslope (the runner's throttle hold against its
      autopilot) and hit short. Most of the day's failures were the runner
      learning to fly these aircraft (`docs/IN_SIM_TESTING.md`, "The five L.2
      aircraft"): the rudder on the takeoff roll, climb rates, approach
      starts, flap settings. Found in Vimaan: the phase tracker's balloon
      (#99); fixed gear counted as configured (low level flight in a C172
      read as an approach): now recorded as no gear, so only flaps count
      (owner's OK 2026-11-22); and an "approach" said right after tuning the
      ILS never arms the C172's glideslope, unsaid.
- [ ] **L.3 Two commands in one breath:** "heading two seven zero, climb five
  thousand". Each part is read back and goes through the same rules.
  - [x] L.3.1 Two commands are found and refused ("One command at a time"),
    neither done (2026-11-22). Design and results: "L.3 Two commands in one
    breath", below.
  - [ ] L.3.2 Both done, each read back and through its own rules, on the
    same detector (owner: later).
- [x] **L.4 Checklists:** read out, and each item checked against the sim.
  Design and results: "L.4 Checklists", below.
  - [x] L.4.1 Design, the owner's decisions and the checklists, approved
    (2026-11-22).
  - [x] L.4.2 Grammar: four new words, measured (2026-11-22). Installed only
    together with v28.
  - [x] L.4.3 The checklist command, data v20, gold (2026-11-22).
  - [x] L.4.4 v28 (v27's recipe), gated against v27; the gates unchanged
    (2026-11-24): the equal average of eight runs passes all six. Not
    installed: it goes in with the grammar and the engine.
  - [x] L.4.5 The plugin: the checklist engine, offers, opt-in suggestions
    (2026-11-22). Installed only together with v28.
  - [x] L.4.6 Checklists in the sim on the nine aircraft (2026-11-26): after
    four readings were fixed (#109), 90 of 90 on the runway and 91 of 91 in
    the air. The owner's voice (2026-11-26): every phrase heard word for word.
- [x] **L.5 Wake word:** hands-free, offline, a licence-clean model. The two
  talk keys stay. Design and measurements: "L.5 Wake word", below.
  - [x] L.5.1 The options and their licences; the one that needs no
    download, measured; the owner's decisions (2026-11-26).
  - [x] L.5.2 The wake word in the worker and the plugin, on the fake sim
    (2026-11-26). Not installed.
  - [x] L.5.3 In the sim, and the owner's voice saying it (2026-11-26): the
    owner's voice 144 of 145 on all nine aircraft with the fix installed, talk
    without the wake word never woke it.
- [x] **Readiness sweep and its open items** (2026-11-27 to 2026-11-30):
  every scenario on the nine aircraft, then the owner's list of what it left
  open, closed one by one. Results: "Readiness sweep and open items", below.
  The full sweep ran 2026-12-01 (below). Left: the owner's unplug test.

### Readiness sweep and open items

The sweep (2026-11-27/28) ran every scenario on the nine aircraft. Its
findings: X-Plane's trim-only altitude hold (#123–#125; see
[AIRCRAFT_PROFILES.md](AIRCRAFT_PROFILES.md)), "what's" missing from the
grammars (#126), and the wake word losing commands with a laptop's built-in
microphone (#127, then the speech detector #129–#130; see "L.5 Wake word").
On 2026-11-29 the owner asked for the rest to be closed one by one:

- **The trainer's default data set** (#131): without `--dataset` it took the
  old pipeline's merged set, unused since v11. It now takes the newest
  generator-v2 set.
- **"an one" for N1** (#132): "what's the n one" was heard "what's the an
  one", since "an" is in the question grammar for "give me an update". The
  text now reads "an one" / "an two" as "n one" / "n two". Generated voices,
  five decodes each: N1 and N2 questions right 23 → 88 of 210, the other
  questions 887 → 887 of 1,050.
- **A microphone that goes away** (#133): on macOS an unplugged microphone's
  stream just goes quiet, and Vimaan heard nothing without saying so. An open
  stream with no sound for 1 s is now taken as lost: "Microphone lost.", the
  devices scanned again, the default input tried every 2 s, then
  "Microphone: MacBook Pro Microphone." The owner's check, unplugging a real
  microphone, is still to do.
- **The landing test** (#134), three test-tool fixes:
  - **King Air:** its throttle hold climbed it back to 206 ft at the 50 ft
    check, so the planes without an autothrottle now leave the throttle where
    it is for the last 100 ft.
  - **Rollout:** the King Air swung 19° and the SR22 15° at full rudder.
    The rollout now steers with the brakes, left and right, as well as the
    rudder. It uses the plugin braking added to the pilot's (`l_brake_add`,
    `r_brake_add`): X-Plane resets the toe-brake ratios every frame. The
    added braking is reset on the C172, SR22 and SF50 too, so the parking
    brake at 0.4 still does the stopping. Measured again on 2026-12-02
    (#148): that braking sent the Baron and King Air off the runway, so the
    twins now roll out on the parking brake at 0.2 with the rudder alone.
  - **SF50:** it porpoised after full flaps, its phase reading a climb at the
    peaks. "Gear up on approach" is now said only after 10 s descending in
    the approach phase (`SimCheck.steady_sec`).
  - **Results in a fresh session:** A330 33/33, SR22 26/26, C172 25/25, SF50
    landing 29/29 and takeoff 30/30, 737 32/32, and the A330 again after the
    SF50 33/33.
- **The A330 not levelling off** (two runs in the sweep): not reproduced in
  fresh sessions then, before or after an SF50 flight; it levelled within
  40 s, where the check allows 60. Both failures came in sessions where the
  737 was zooming too, so they were taken as the same X-Plane state. The full
  sweep of 2026-12-01 reproduced it after the SF50's runs: the A330's
  autopilot (type 12) goes trim-only as the 737's does, and #145 covers it.
- **The full sweep again:** ran 2026-12-01 (below).
- **The full sweep** (2026-12-01, installed main 063598b: v28, q2, the
  speech detector): every scenario on the nine aircraft, the eight others
  first and the SF50's runs last, in one X-Plane session of about 6 hours.
  **103 of 108 runs passed.** The plugin logged 2,323 commands with no
  errors, and 7 of 1.43 million overlay draws took over 1 ms. None of the
  five failures was a fault in Vimaan:
  - **Landing, Baron and King Air:** the runner's own rudder and brakes let
    the rollout swing (15.5° and 112.6°; calm weather). Both passed when
    re-run (29/29).
  - **Go-around, A330:** the glideslope stayed armed and wasn't captured in
    the wait. It passed in a fresh session (34/34, and again in the #145
    check).
  - **Tier 3, A330:** the generated voice's "prop heat on" was heard "probe
    heat on", so its pitot heat went from auto to on. This has happened on
    every A330 run since 2026-11-14 ("No prop heat" is a jet check).
  - **Wake, King Air:** "heading one eight zero" after a pause was heard
    "heading one h zero", and Vimaan asked "Say the heading as three digits"
    (the same twice more, re-run and in the SF50's wake run in the #145
    check; first seen 2026-11-26).
  - **The A330's trim-only altitude hold:** the A330 go-around re-run, just
    after the SF50's runs, sank on altitude hold, and the A330 flew into the
    ground after the run. Vimaan's warning and the runner's check covered
    only the 737's and MD-82's autopilot type. #145 adds the A330's, and was
    installed and checked in the sim: no warning on a healthy A330, one
    after the SF50's wake run (see
    [AIRCRAFT_PROFILES.md](AIRCRAFT_PROFILES.md), "The A330 too").
- **Test-tool fixes after the sweep** (#148, 2026-12-02):
  - **"No prop heat" on the jets** now says "propeller heat on", as the
    other prop-heat steps already did: "prop heat on" in the test voice was
    heard "probe heat on" on every A330 run. A330 tier 3: 36/36.
  - **A wake command heard with a word swapped and refused** ("heading one h
    zero") is said again once, by voice. King Air wake: 15/15 twice; the
    third run missed the wake-word-alone step: a breath after a bare "hey
    copilot" was heard as "south" and Vimaan said "Please repeat that"
    (5 earlier runs heard a word there too, but stayed silent). Left as it
    is: that step wants nothing said.
  - **The twins' rollout:** traced tick by tick, every Baron and King Air
    rollout drifted away from the side being braked, passes included, and
    faster as the braking grew. Measured on the runway: their added brakes
    don't steer as toe brakes do (one side alone turned the King Air the
    wrong way, 80° in 2.5 s), and that much braking makes both unstable.
    Mini rollouts from 60 kt, worst heading error, two each: the old setup,
    King Air 177° and 179°, Baron 3°; the parking brake at 0.2 with the
    rudder alone, 0.3-0.4° and 0.5°. Six landings with it: every rollout
    within limits, Baron 0.3° ×3, King Air 5.3° and 5.0°. The sixth landing,
    a King Air, crashed before the rollout: it came through the last 100 ft
    at 1,850 fpm (once in 33 twin landings on record; not this change's).
- **Release pass for v0.2.0** (#149, 2026-12-03). The repository was already
  public, with v0.1.0 (2026-08-11) its last code release.
  - **The README's quick start, word for word, in a fresh clone** (Python 3.14,
    the newest on the Mac): every step worked, and the install, into a stand-in
    X-Plane folder, matched the installed plugin and models file for file (the
    published model metadata has local paths taken out). Tests: 3,949 passed,
    once `requirements-dev.txt` was installed, which no doc said to do; now the
    README and CONTRIBUTING do.
  - **Audit:** no personal paths, email addresses or secrets in the files or
    in any of the 554 commits; nothing binary in git (the overlay's font is
    X-Plane's own). Python dependencies: no copyleft at runtime (num2words,
    LGPL, only builds training data).
  - **The models' licence** (owner, 2026-12-03): Apache 2.0, as DistilBERT,
    their base, is. The model releases had no licence or attribution; each now
    has the licence and a model card (`scripts/model_docs.py`), the published
    ones as extra files beside their unchanged archives.
- **How X-Plane speaks** (#135): measured with the built-in microphone's
  loudness (no audio kept), with the 737 paused.

  | Sent | Sound |
  | --- | --- |
  | one status reply | 7.5 s |
  | a long reply, then a short one 1 s later | until 4.9 s |
  | two long replies 1 s apart | until 10.6 s, where a queue would run to about 17 s |

  **X-Plane stops what it is saying when given something new.** Vimaan had
  added each reply's time to the last, so after a run of replies the wake
  word stayed muted for the total (2 min 15 s once, after tier 4). Now only
  the latest reply counts.

  Numbers now count as the words said ("8210" is five words): the status
  reply above had been estimated at 6.4 s. In the sim: six status replies in
  a row, then the wake scenario passed 17/17. Its first wake was taken 25 s
  before the old sum would have let it through.
- **The owner's voice in a loud cabin** (2026-11-30), on the built-in
  microphone, with the 737 at about 4,700 ft through the laptop's speakers.
  The cabin read 680–950 at the microphone and the owner's voice 1,900–2,700.

  | Said | Result |
  | --- | --- |
  | 9 lines with "hey copilot" | the wake word caught all 9 |
  | 1 line without it | nothing done |
  | right first time | 7 of 9 |
  | "heading one eight zero" | heard "heading one heat zero", refused ("Say the heading as three digits"), right when said again |
  | "heading two seven zero" | **heard "heading to seven zero", and 070 was set** |
- **"To" and two digits** (#136): the "to or two?" question was asked only
  when "two" was heard. Measured first, in every set kept:

  | Set | Heading commands | Heard as "to" and two digits |
  | --- | --- | --- |
  | Flight logs | 548 | 2 |
  | Test voices | 194 | 0 |
  | The owner's recordings | 25 | 0 |
  | Training examples | 4,000 | 0 |
  | Real controllers (ATCOSIM) | 717 | 1 |

  The owner chose the existing question, for headings, courses and flight
  levels: "Heading zero seven zero or two seven zero? Say all three digits."
  Run over every transcript kept, it asks for three that it didn't ask for
  before (the two in the flight logs and the ATCOSIM one), and changes
  nothing else. A flight level heard that way was already refused by the
  lost-digit check, which runs first. In the sim, by text and by generated
  voice, it asked, set nothing, and "two seven zero" then set 270.

Known and minor: the probe, a developer tool, says its last step and "Probe
complete" back to back, so X-Plane cuts the first off.

### L.5 Wake word

Started 2026-11-26. Already decided: offline, a licence-clean model, Vosk
stays the recogniser, nothing slower, and the two talk keys stay. The
roadmap (R-14) names "Hey Vimaan".

**The options.** Licence-clean depends on the model and what it was trained
on, not only on the code.

| Option | Wake phrase | Licence | What it needs |
| --- | --- | --- | --- |
| A. Vosk listening for one phrase (a grammar of the phrase or anything else), on the microphone stream the worker already keeps open | Words Vosk knows: "hey copilot". "Vimaan" isn't in its vocabulary | The model Vimaan already uses (Apache 2.0) | Nothing new. Measured below |
| B. openWakeWord, with a "Hey Vimaan" model we train | Any, so "Hey Vimaan" | Its code and backbone (Google's speech embedding) are Apache 2.0. Its own models are CC BY-NC-SA 4.0, as is the negative data its training uses (ACAV100M). So we would train on licence-clean data: Piper's LibriTTS-R voices (CC BY 4.0) saying the phrase; Common Voice (CC0), Speech Commands and MUSAN (CC BY 4.0) as everything else; RIRS rooms (Apache 2.0) | Downloads (the owner's approval), a few hours of training, and onnxruntime added to X-Plane's Python |
| C. sherpa-onnx keyword spotting | Any, with no training | The English model is labelled Apache 2.0 but was trained on GigaSpeech, whose audio is for non-commercial research. Not licence-clean | onnxruntime and sherpa-onnx |

Left out: Porcupine (proprietary, needs an online access key), and Mycroft
Precise and Snowboy (unmaintained).

**Option A measured (2026-11-26, `~/Vimaan_Logs/measuring/l5`).** Each clip
was decoded on its own by the installed Vosk model with the grammar
[phrase, "[unk]"]. A wake is the phrase decoded.

| Played to it | Clips | "hey copilot" | "okay copilot" | "copilot" |
| --- | --- | --- | --- | --- |
| Six macOS voices saying it, clean and with background noise (10 dB) | 12 per phrase | 12 found | 12 found | 12 found |
| ATC transmissions (ATCOSIM, 4.4 h) | 4,000 | 0 false | 0 false | 1 false |
| The owner's command recordings (0.9 h) | 1,883 | 0 false | 2 false | 4 false |
| Speech Commands words (0.95 h) | 3,500 | 2 false | 0 false | 6 false |

- **"hey copilot":** every real detection scored full confidence (1.000), and its two false ones scored 0.64 and 0.87 ("backward"). Kept only at 0.95 or more, it had no false wakes in the 6.3 hours.
- **"copilot" alone can't be the wake word.** The owner's "autopilot on", "autopilot point" and "pilot" were heard as it at full confidence. "Okay copilot" fired once on "autopilot on".
- **The cost:** listening for one phrase takes about 0.3 % of one core.
- **Not measured yet:** the owner's own voice saying the wake phrase (only generated voices did), and listening without a break through a whole flight (each clip here was decoded on its own).

**Owner decisions (2026-11-26):**

1. **"Hey copilot", with Vosk, for now.** If we train our own model later,
   the wake word moves to "Hey Vimaan" then.
2. **Either way after the wake word.** Listening starts right after the
   phrase, so the command can follow in one breath ("hey copilot, gear
   down"), or after a pause and the chime.
3. **On by default.** A command switches it off (and on again). It never
   listens while Vimaan is speaking or a talk key is held, and the two talk
   keys stay.
4. **The same rules as the talk key.** A false wake only opens the
   listening window. What is heard in it goes through the same rules: one
   command, the safety holds, the refusals. Every wake is logged, so false
   ones can be counted in flight.
5. **Testing as proposed:** the owner records the wake phrase about 20
   times, plus a stretch of ordinary cockpit talk, and a simtest run checks
   the wake path in the sim.

**L.5.2 The wake word, built (2026-11-26; `vimaan_nlu/wake_word.py`).**

- **Where it listens:** in the voice worker, on the microphone it already
  keeps open between presses. The recorder hands over that sound when the
  wake word is on, in memory only and never saved. Nothing listens while a
  key is held, and the plugin mutes it for as long as Vimaan speaks.
- **The wake:** Vosk, already loaded for commands, decodes that sound with
  the grammar "hey copilot" or anything else. A wake is "hey" then "copilot",
  side by side, each at 0.95 or more. The grammar also lets "copilot" come
  alone ("autopilot on" was heard as "[unk] copilot").
- **The command, in one breath or after a pause:**
  - It is the sound from the wake phrase to the end of what is said. It is
    decoded with the command grammar plus the wake words, then the phrase is
    taken off the front.
  - Cut at the end of "copilot" instead, one breath lost the command's
    first word ("down" for "gear down", "pilot on" for "autopilot on"), as
    Vosk's end of "copilot" runs into the next word.
  - Questions go the same way, with the question grammar.
- **When the command ends:** at loudness, since Vosk's partial results
  come only about once a second. A frame is speech when its loudness over
  100 ms is twice the background measured just before the phrase (and at
  least 300). The command ends 0.7 s after the last speech. It is no command
  if nothing is said within 4 s, and it is cut off at 8 s.
- **The plugin takes it or drops it:**
  - A wake taken is a command as if a key were pressed: source "wake" in
    the log and the Flights tab, a short chime on X-Plane's UI bus, then the
    same rules (one command, the safety holds, the refusals).
  - It is dropped while a command is in hand or Vimaan is speaking. Every
    wake is logged (`wake_word`), taken or not.
  - A key pressed while it listens wins. Nothing said after it ends
    quietly.
  - On by default. `vimaan/toggle_wake_word` switches it off and on, and
    `VIMAAN_WAKE_WORD=0` starts it off.

**Measured on the finished spotter, fed as the worker feeds it (50 ms polls),
on continuous streams (`~/Vimaan_Logs/measuring/l5`):**

| Stream | Length | False wakes |
| --- | --- | --- |
| ATC transmissions (ATCOSIM, 4,000) | 4.95 h | 0 |
| The owner's command recordings (1,883) | 1.19 h | 0 |
| Speech Commands words (3,500) | 1.44 h | 0 |

| Six macOS voices × five commands, in one breath and after a pause | Woken | Command right |
| --- | --- | --- |
| Clean | 58 of 60 | 52 of 60 |
| With background noise 20 dB under the voice | 58 of 60 | 45 of 60 |
| With background noise 10 dB under the voice | 59 of 60 | 46 of 60 |

- **Missed wakes:** all five were "hey copilot autopilot on" in one breath
  ("copilot autopilot" runs together).
- **Wrong commands:** most are the generated voices heard wrong ("flaps
  off", "set anti two seven zero"), as on the talk key.
- **At 10 dB of noise** the end isn't found: 41 of 60 commands waited the
  full 8 s. At 20 dB and clean, none did. The owner's microphone has about
  60 dB between voice and quiet (frames of about 5,000 against 5).
- **Listening costs** about 0.35 % of one core.
- **Not measured yet:** the owner's voice saying it (L.5.3).

**L.5.3 The wake word in the sim (built 2026-11-26).**

- **The bridge's `hear`** hands the plugin a WAV, and its worker feeds it to
  the spotter as if heard on the open microphone. A wake taken answers as a
  `say` does. Nothing woken within 3 s answers `"woke": false`, and a wake
  dropped answers why.
- **`simtest run wake`** (`simtest/wake.py`): Tier 1's air start, hands off,
  then each step heard on the open mic, never pressed on the talk key and
  never redone as text:
  - in one breath: a heading, an altitude and the landing lights;
  - after a pause: a heading, the altitude back and the landing lights off;
  - the wake word alone (no command);
  - four lines of talk without it, which may not wake: command words, a
    radio call, "copilot" alone, and chat;
  - a question after it.
- **`simtest record wake all`** asks for 21 phrases: the 15 heard on the open
  mic, and Tier 1's hands-off phrases. " ... " is a pause of about a second.
- **Order:** this PR merged and installed, then the run in the generated
  voice, then the owner's recordings and the run with them.

**The first run in the sim (2026-11-26, main 556e677, generated voice):
113 of 145 steps.** The four lines of talk without the wake word never woke
it: 36 of 36. The failures:

| Count | What | Fixed by |
| --- | --- | --- |
| 26 | Wakes dropped: the runner played the next phrase while Vimaan was still reading back the last one ("speaking"); 2 more failed after them (the heading bug left where a dropped step left it) | The bridge's `hear` now waits for Vimaan to be quiet, as a pilot would |
| 2 | After a pause, "heading one eight zero" heard "heading one h zero" | After a pause, the command is decoded alone, from 0.5 s before its speech |
| 1 | "Hey copilot" alone on the MD-82: "not understood" (the end of "copilot" taken for speech after it) | Nothing heard but the phrase is no command, said nothing about |
| 1 | The SF50's question heard "want slower altitude" | (the generated voice) |

- **The pause fix:** cut at the end of "copilot" or decoded from the phrase,
  the pause case went wrong once each way. After a pause (0.4 s of quiet,
  then speech) the cut falls in the quiet, so it is clean.
- **The lead before the speech:** 0.25 s lost words at the edges ("flaps"
  for "flaps up", "fuel down" for "gear down"). 0.5 s didn't.
- **The 180 offline cases** (six voices × five commands × both ways, clean
  and with noise): 146 right, against 143 before. Clean: 54 of 60, after a
  pause 28 of 30.

**With those fixes installed (main df2486c), all nine aircraft:**

| Voice | Steps passed | Talk without the wake word woke it |
| --- | --- | --- |
| Generated (Daniel) | 139 of 145 | 0 of 36 |
| The owner's (21 recordings, EarPods microphone) | 143 of 145 | 0 of 36 |

- **The generated voice:** no wake was dropped any more. Its "heading one
  eight zero" after a pause was still heard "heading one h zero" on three
  aircraft (737, A330, SR22), each with the step after it.
  - Each time, the command had been decoded alone after the pause.
  - Offline, the same recording decoded alone came out right 12 of 12 times,
    against four room levels.
  - The command recogniser in the sim has heard the session's earlier
    commands. It is the talk key's own, so this isn't the wake word's.
- **The owner's voice:**
  - Every command through the wake word was right on all nine aircraft, in
    one breath and after a pause.
  - The question ("hey copilot what's our altitude") was answered on eight
    of them, heard "what are altitude" or "what r altitude". On the SR22 it
    was heard "heading number" (no change).
  - "Hey copilot" alone was no command on eight. On the MD-82, a breath
    after a pause decoded to nothing, and that was "not understood".
- **Fixed since:** nothing heard after the wake phrase, in one breath or
  after a pause, is now no command, said nothing about. The question grammar
  is tried first.

**The owner's voice again, the fix installed (main 704a2d1): 144 of 145.**

- Every command through the wake word was right on all nine aircraft, and
  the question was answered on all nine.
- Talk without the wake word never woke it (0 of 36).
- "Hey copilot" alone was no command on eight, the MD-82 included. On the
  SR22, a breath after the pause was heard "new", which is no command:
  nothing done and nothing said, the same to the pilot. The step now takes
  either.

L.5 is closed.

**The built-in microphone (2026-11-28/29).** After the EarPods were unplugged
mid-session, X-Plane used the MacBook's own microphone, and wake commands were
lost or cut short ("landing lights off" heard "landing lights").
- The cause: the spotter ends a command by loudness, twice the background in
  the 3 s before the phrase. Through the built-in mic that background is
  X-Plane from the speakers: about 1,300–3,000 RMS (bursts to 7,000; the 737
  about 7,400) against speech at about 3,400.
- Most of the in-sim failures were the test: the bridge played a clean file
  after the room's sound. Wake steps now get 3 s of quiet before the phrase
  (#127); in the sim with the built-in mic all four aircraft then passed every
  wake step.
- A bench (`~/Vimaan_Logs/measuring/wake_mic`, `wake_vad`): 6 voices × the
  wake scenario's 8 phrases × 3, mixed into the live room sound Vimaan saved
  (10 captures from the built-in mic, plus the 737's). Commands right of 126,
  a voice in the room: headset 105, quiet room 111, moderate 101, **737 0**.
  Lowering the threshold to 1.5× made moderate worse (97 → 90) and turned
  room noise into commands; the recogniser itself got 31 of 36 at the 737's
  level with a clean cut, so the loss was the cut.
- **A speech detector** (owner's choice): Silero VAD (MIT, 2.2 MB, only the
  model file, on the worker's torch, `scripts/fetch_vad_model.py`) decides
  speech per 32 ms, and the first 0.25 s after "copilot" is skipped (its late
  release had read as the command starting; set on the bench). Commands right
  of 126: headset 105, quiet 114, moderate 99, **737 111**; through the test
  bridge 105 at every level; "hey copilot" alone never a command. On the
  owner's 12 wake recordings mixed the same way (settings fixed first):
  loudness 33 / 18 / 6 / 3 of 36, the detector 33 / 24 / 12 / 21. Without
  the model file the wake word ends commands by loudness as before; the worker
  reports which (`wake_end`).
- Installed (#129) and checked in the sim: the wake scenario passed every step
  on the Baron, King Air, 737 and A330 (15, 15, 17, 18), `wake_end=speech
  detector`. But the voice worker went from 1.5% to 4.5% of a core during the
  wake test: the detector ran on all of torch's threads, which for a model this
  small cost more than the work (the bench had used one). It now runs on one
  thread and puts torch's count back (#130): 0.24% of a core offline, against
  1.13% on every thread.

### L.4 Checklists

Started 2026-11-22. **Owner decisions (2026-11-22):**

1. Vimaan reads each item, checks it in the sim and says the result ("Gear
   down, checked"), moving on by itself, then sums up what is open.
2. A wrong item: Vimaan offers to set it ("Set landing lights on? Say confirm
   or cancel"), and on "confirm" sets it through the usual handler and safety
   rules.
3. A checklist starts when the pilot asks; also suggested at phase changes,
   opt-in like the callouts.
4. The model learns the checklist commands (data v20, v28), not a word rule.

**The checklists (approved 2026-11-22).** Vimaan's own wording, generic,
only items it can read; an item an aircraft lacks is skipped (fixed gear, no
autobrake, one engine). "Offers" = sets it on "confirm".

| Checklist | Items: checked (offered if wrong) | Suggested at (opt-in) |
| --- | --- | --- |
| Before takeoff | flaps set for takeoff (jets: out, offers the first notch; props: up or first notch, check only); transponder altitude reporting; landing lights on; strobes on; autobrake RTO or set (jets with one); speed brakes retracted; fuel pumps on; seat belt signs on; yaw damper on (if fitted); autopilot off | starting to taxi after an engine start |
| After takeoff | gear up (retractable); flaps up (the "flaps up when slow" hold still applies); autobrake off | climbing through 1,000 ft |
| Approach | seat belt signs on; landing lights on; autobrake set for landing (jets; offers its lowest setting) | entering the approach phase |
| Before landing | gear down; flaps out for landing (check only); speed brakes armed (jets that can arm); landing lights on | gear down on the approach |
| After landing | speed brakes retracted; flaps up; autobrake off; strobes off; landing lights off; taxi lights on | slowing to taxi speed after landing |
| Shutdown | parking brake set; engines off; beacon off (once the engines are off); fuel pumps off; seat belt signs off; taxi and landing lights off | parked after landing, engines running |

"Cancel" stops a running checklist. Offers use the words Vimaan already
hears ("confirm", "cancel"); "yes" is not in the grammar.

**L.4.2 The grammar grows by four words** (checklist, before, after,
takeoff; "landing", "approach", "shutdown" and "taxi" are in it already).
Measured as for L.1 (`~/Vimaan_Logs/measuring/l4`):

| Check | Result |
| --- | --- |
| Speech Commands (CC BY 4.0), 300 clips of each of its 35 words | command words heard exactly 4,974 before, 4,971 after; a new word heard 5 times in 10,500 ("four" as "before" once, "backward" as "after" once, "visual" as "before" 3 times); "off" never as "takeoff" |
| The owner's 118 clips, re-heard | 5 differently: "autopilot new on" now "autopilot two on" (right); two "parking brake off" clips that already failed ("parking the more" or nothing, "parking brake request") now "parking takeoff", and Vimaan asks on or off; two garbled ones still garbled. The one heard right stays right: no right lost |
| The 57 held-out clips | 1 garbled clip garbled differently |
| The names as joined lines ("before takeoff checklist") instead of four words | no better: "parking takeoff" still heard (the words are heard alone by backoff) |

**v27 must not hear these words.** Typed, "approach checklist" arms approach
mode with v27 (the rest are no command). So the grammar is installed only
together with v28, which knows the checklist commands. The real-voice
fixtures are re-heard with the new grammar in L.4.3, and gate 4 compares v27
and v28 on those.

**L.4.3 The checklist command (2026-11-22).** `run_checklist` with one
slot, `checklist` (before takeoff, after takeoff, approach, before landing,
after landing, shutdown), its command word "checklist". Its 20 phrasings use
only words the grammar had plus the four L.4.2 measured, so the generated
grammar gained exactly those four. The plugin knows the command and, until
the engine (L.4.5), says "Checklists aren't ready yet".

- **A guard for any install in between:** "checklist" is in no other
  command, so a phrase with it read as another command is refused ("Which
  checklist?", or "Checklists need a newer model" when the model predates
  them). With v27, "approach checklist" is now refused, not approach mode.
  The gate mirrors it (`checklist_misread`).
- **The real-voice fixtures re-heard** with the new grammar: 3 of 118 clips
  and 1 of 57 differently (the two "parking brake off" clips that already
  failed now "parking takeoff"; garbled ones still garbled).
- **Data v20 = data v19 byte for byte + 4,400 rows** (`generate_v2.py
  --extend ... --intents run_checklist --per-intent 4000`): 4,000 checklist
  rows and 400 negatives; v19's sha256 `d43a77c8…` is a prefix of v20's
  (`375c4f1a…`); 159,720 rows. New rows: 3,481 train, 237 dev, 682 test; none
  dropped. Held-out phrasings: "checklist {checklist} please", "now the
  {checklist} checklist", "start the {checklist} checklist please"; dev: "get
  the {checklist} checklist".
- **Gold (written before any v28 result):** 12 checklist rows (among them
  "approach checklist", the one v27 acted on wrongly), 2 that stay what they
  were ("approach mode on", "parking brake off"), and 5 fragments that must
  not act ("checklist", "before landing", "after takeoff", "takeoff",
  "before").

**L.4.4 v28 (2026-11-22 to 2026-11-24).** v27's recipe (#58) on data v20,
eight seeds fixed before training (v28-a to v28-h, seeds 1–8), a greedy soup
on dev, one gate against v27. All eight trained (best checkpoints at epochs
1–4).

- **First candidate, v28-soup1 (the greedy soup): failed gate 2 only.** The
  greedy soup kept one run, v28-b (dev 7,717 / 342 / 0; adding any other run
  scored 1–8 points lower), so the candidate was a single run, not an
  average. Gate 2: 24,333 / 876 / 5 against v27's 24,341 / 871 / 2, the
  right rate within the bar but three more wrong:
  - "twenty eight degrees right away" (heading 028) turned right 28°;
  - "alt brake off", twice (parking brake off, "parking" garbled by noise),
    set the auto brake off.

  Gates 1 and 3–6 passed.
- **The two texts, run by run** (for diagnosis; nothing was picked from it):

  | Text | v27's runs (e–l) | v28's runs (a–h) | v28-b |
  | --- | --- | --- | --- |
  | "twenty eight degrees right away" | 6 right, 1 refused, 1 wrong | 5 right, 3 wrong | wrong |
  | "alt brake off" | 6 right, 2 wrong | 4 right, 1 refused, 3 wrong | wrong |

  Single runs of both models split on these. v27-e makes v28-b's two
  mistakes, and v27's average gets both right; v28-b is the worst of the
  eight here. Mostly one run's luck, as with q1's second attempt, though
  v28's runs act wrong on them a little more often (6 of 16 against 3).
- **Owner's decision (2026-11-24):** a variance re-roll, the equal average of
  all eight runs, gated once. The rule picks no runs, so the table above plays
  no part in it.
- **Second candidate, v28-soup2 (the equal average of v28-a to v28-h): all
  six gates pass.** v28 = v28-soup2.

  | Gate | v28 | v27 |
  | --- | --- | --- |
  | 1 New phrasings | intent 0.9997, slot F1 0.9999 (the checklist command 1.000) | 0.9784 / 0.9786 (it has no checklist command) |
  | 2 Old data, right / refused / wrong | 24,340 / 872 / 2 (96.53 %) | 24,341 / 871 / 2 (96.54 %) |
  | 3 Gold | 127 / 127; 19 / 19 fragments not acted on | |
  | 4 Real voice | 89 / 29 / 0 | 88 / 28 / 2 |
  | 5 Negatives refused | 2,239 / 2,240 | 2,239 / 2,240 |
  | 6 Latency, p95 | 21.8 ms | |

  - Gate 2's two wrong are the two v27 gets wrong too ("radial brake off
    please", "please turn left forty eight if you would"). No row v27 gets
    right is wrong; three are now refused ("a put the transponder in alt",
    "confirm put the transponder in alt strobes", "thirty degrees for
    parking").
  - Gate 4: of v27's two wrong clips, "flaps down ident" now lowers the
    flaps and the "tune com two" clip heard as "fuel current auto one ..." is
    refused.
  - The held-out voice set (measured, deciding nothing): 48 / 9 / 0, the same
    as v27.
  - Gate 6: v27 and v28 measure the same, about 20 ms each, timed in turn on
    today's code. The rise from v27's 6.3 ms at its own gate is the code
    since then (the two-command detector, L.3.1, reads the parts too), not
    the model; it leaves about 5 ms under the 25 ms bar.
- **Not installed.** v28 goes in together with the grammar (L.4.2) and the
  engine (L.4.5): with v27, "approach checklist" would be refused at best.

**L.4.5 The checklist engine (2026-11-22).** The lists, the check of each
item, its words and the suggestions are `vimaan_nlu/checklists.py` (pure
Python); the plugin reads the sim and dispatches the offers.

- **Read item by item:** each one once the last is said, and never over the
  pilot talking, a safety hold waiting for its answer, or anything else
  Vimaan is saying (a read-back, an answer, a callout: each line's length is
  guessed at 0.42 s a word plus 0.9 s, since X-Plane does not say when it is
  done). "Gear down, checked"; "Flaps up. Not set for landing" (checked
  only); "I can't read the autopilot" (left open); then "Before landing
  checklist complete", or "... done, 2 items open: flaps and landing lights".
- **Offers:** "Landing lights off. Set landing lights on? Say confirm, or
  cancel." "Confirm" sends the command through the usual dispatch, so the
  aircraft check and the safety rules apply: "Raise the gear?" confirmed on
  the ground gets the gear-up hold, and the checklist waits for "override"
  or "cancel". The next item waits for the command's own switch steps and
  read-back (at most 10 s). The pilot saying the command themselves sets it
  too; another command, "cancel" or no answer within 12 s leaves it open.
- **"Cancel"** with an offer open declines it (the item stays open, the
  checklist goes on); between items it stops the checklist ("Checklist
  cancelled"). A hold is always the newer question: "confirm" and "cancel"
  answer it first.
- **Skipped** where the item's own command would say "This aircraft has no
  ...": fixed gear, no auto brake (props), no speed brakes, speed brakes that
  don't arm, a switch the aircraft lacks (the A330's yaw damper).
- **Words the table left open:** jets' takeoff flaps offer the first notch
  ("flaps down" from up); the approach auto brake offers "one" (the A330's
  "low"); RTO before takeoff is offered where the aircraft has it, and any
  setting passes; fuel pumps on "auto" count as on; the beacon on with the
  engines running is "on, until the engines are off" (open, not offered).
- **Suggestions (opt-in, `vimaan/toggle_checklist_suggestions` or
  `VIMAAN_CHECKLISTS=1`):** at the phase changes in the table, "Before
  takeoff checklist? Say confirm, or cancel."; "confirm" starts it. Each once
  until the flight comes round to it again (a takeoff or go-around for the
  ones after it, a landing or an engine start for before takeoff); never
  after the pilot ran it, over a running checklist, or on the first phase
  seen after a load or air start (no "approach" on an air start on final).
  One due while Vimaan speaks waits for it, at most 10 s. Fixed gear has no
  gear coming down, so no "before landing" suggestion (asked for, it runs).
- **Tests:** `tests/test_checklists.py` (the lists against the approved
  table, every offer a command the plugin takes, the words, the suggestions
  over whole flights with a go-around) and `tests/test_checklists_plugin.py`
  (the fake sim: confirm, cancel, no answer, a hold waited out, an
  override, the 737's first notch and RTO, the A330's "low", skips,
  shutdown with the engines running, suggestions).

**L.4.6 The checklists in the sim (2026-11-26).** Two runs per aircraft
(`simtest run checklists-ground` and `checklists-air`; docs/IN_SIM_TESTING.md
"Checklists"). The runner follows each checklist in Vimaan's events and
answers its offers. What each run must show follows from what was offered
and how it was answered, not from a list per aircraft. Run with v28, main
4a05e64 installed, in the generated voice (Daniel).

| Run | Result |
| --- | --- |
| On the runway | 87 of 90: every confirm, cancel, offer left to run out, gear-up hold, stop and engine shutdown as wanted; 3 "asked again" checks failed (below) |
| In the air | 91 of 91: the gear down where 10 kt under its limit speed (Baron, King Air, 737, MD-82, SF50; declined on the A330 and Citation X), speed brakes armed (737, A330, MD-82) |

**What the runs found: four readings the checklist got wrong.** Each one is
fixed and tested on the fake sim (#109), then installed (main 2bb9e07) and
run again on all nine (below).

- **The 737's and A330's transponder** read "on" while reporting altitude.
  Both modes' selector positions hold there, and "on" came first. So
  before takeoff offered "Set the transponder to altitude?", and the command
  said "already reporting altitude". The mode that does the most is now read
  first, which also corrects the Tier 4 answer.
- **The King Air's seat belt sign** couldn't be turned off after being
  turned on: "Seat belt sign not set: it took too many clicks". Probed in
  the sim, X-Plane's sign steps 0, 1, 2, 0 on its toggle. Its switch leaves
  it at 1 going to OFF, and the one press the plan allowed gave 2. A button
  can now cycle: it is pressed again each time it has moved, until it reads
  what is wanted.
- **The A330's taxi lights** read as neither on nor off at T.O, where the
  nose light starts ("I can't read the taxi lights"). At T.O the taxi light
  is lit too, so that now counts as on.
- **The Citation X's fuel pumps** read as neither at NORM, where its boost
  pumps start. NORM runs them when needed, so it now reads as auto, which
  before takeoff counts as on. The command still takes only on or off.

**The voice: "after" was never heard.** In the generated voice, "after
takeoff checklist" and "after landing checklist" were heard as "to" or
"two takeoff/landing checklist", 45 times out of 45. Vimaan answered "Which
checklist?" and did nothing, and the runner redid each as text. Every other
phrase was heard right: "confirm" 116 of 116, "cancel" 31 of 31, and the
other four checklist names 90 of 90. L.4.2 measured
the new words on Speech Commands, which has no "after", so the owner's
voice is not measured yet.

**The rerun, with the fixes installed (2026-11-26): every step passes.**

| Run | First run | Rerun |
| --- | --- | --- |
| On the runway | 87 of 90 | 90 of 90 |
| In the air | 91 of 91 | 91 of 91 |

- **737:** the transponder was set to altitude, then read as "Transponder
  altitude, checked" when asked again. The A330 read altitude from the start.
- **A330 taxi lights:** read as "Taxi lights on, checked" at T.O, and turned
  off in the shutdown.
- **King Air:** "Seat belt sign off" was read back in the shutdown, and
  checked when asked again.
- **Citation X fuel pumps:** read as "Fuel pumps auto, checked" before
  takeoff, then set off in the shutdown.
- **The voice:** the same as the first run. "After ... checklist" was heard 0
  of 45 times; "confirm" 115 of 115, "cancel" 31 of 31, and the other four
  names 90 of 90.

**The owner's voice (2026-11-26): every phrase heard word for word.** The
owner recorded the eight phrases once each (`simtest record checklists-ground
all`, EarPods microphone). Played on the runway run on all nine aircraft:

- 90 of 90 steps passed.
- The eight takes were heard word for word every time they were played (190
  plays), "after takeoff checklist" and "after landing checklist" included.

The generated voice's "after" was the generated voice's alone. L.4 is closed.

### L.3 Two commands in one breath

Started 2026-11-22. **What v27 did with two commands said together (typed,
2026-11-22): 19 of 20 acted on one and dropped the other, silently.** "Gear
down flaps fifteen" set flaps 15 and never lowered the gear; "gear up and
flaps up" raised the flaps only; "climb five thousand speed two two zero" set
the speed only; in some the second command's words leaked into the first
("parking brake off and taxi lights on" came out as the parking brake with
both "on" and "off"). One was refused, by the clipped-number rule.

**Owner decisions (2026-11-22):**

1. A safety refusal first (L.3.1): Vimaan finds two commands and says "One
   command at a time", doing neither. Both done comes later (L.3.2) on the
   same detector.
2. When one part is refused, held or needs an answer: do neither, and say
   why (L.3.2).
3. At most two commands in one breath.
4. Any two actions; questions stay one at a time.

**The detector (`vimaan_nlu.multi`, run by the worker; the gate mirrors it).**
Words alone can't tell: of the 29,849 single-command decision texts, 2,760
have "and" ("go ahead and arm the speed brakes") and 4,199 have two or more
command words ("auto brake", "parking brake", "flight level"). So the
utterance is split where a second command can begin, at "and" or between two
words, and the model reads each part. It is two commands only if each part is
a whole command by itself: confident, an action, its own command word said,
every slot it needs there and valid, and an on / off or up / down said (or a
number: "flaps fifteen"), unless its name says on ("heading mode"). And it is
one command when:

- a split falls inside a number, or between two words side by side in any
  command's own phrasing ("nav standby", "auto brake", "on nav");
- the whole utterance reads as a third kind of command ("set vertical speed
  | climb two thousand" is a vertical speed; a turn and a heading are one
  kind, as L.1 flies a turn as a heading);
- the whole reads as one part's kind, holds only that command's settings,
  and the other part's own command words are that command's too ("set
  heading | go ninety degrees" is a heading of 090);
- both parts are the same command with the same settings ("set parking |
  brake on").

Two names sharing one verb at an "and" are two ("landing and taxi lights
on", "gear and flaps up"): the second part is whole, and the first names a
command but not its on / off or up / down, or names another value of the
second's own setting (another light), with nothing else said ("beacon ahead
and ..." was "go ahead and ...").

**Measured (v27):**

| Check | Result |
| --- | --- |
| Gold, written before any detector code (`tests/fixtures/two_commands.json`) | 40/40 pairs and 4/4 shared-verb pairs found; 0/40 tricky single commands split |
| Fresh set, written once the rules were frozen (`two_commands_fresh.json`) | 30/30 pairs found; 0/40 single commands split |
| The 29,849 single-command decision texts | 4 changed, act to refused: turns with a stray number in front ("eighty right turn sixty degrees", which acted as a 60° turn) |
| The owner's clips (118) and held-out clips (57), re-heard | none changed |
| Lone words | none can change: one command word, no "and" |
| Time added (the worker passes its reading of the whole) | no extra model run for 60 % of utterances; p95 14-15 ms, p99 22-34 ms (a model run is 5-7 ms) |

The rules were refined while measuring: on the gold's misses (flaps with a
number, two lights, shared verbs) and on the decision texts' wrong splits
(811, then 241, 97, 5). The fresh set was then written and measured once (30
pairs, 0 singles split). Two later fixes followed: the leftover part's own
command words only, and a whole reading holding another command's setting
(the transponder code with a mode). The first was found on a decision text
and on one owner clip that the detector had wrongly refused ("set heading to
ninety degrees", heard "set heading go ninety degrees", which v27 flew
right). The fresh set and the clips were re-run after both, with the results
in the table. No data or model changed.

### L.1 Relative commands → v27

Started 2026-11-20, after F closed. Four new commands; the plugin works out
each target from the aircraft (`vimaan_nlu.relative`) and reads back the
value it set, so the pilot always hears the result:

| Command | Said | Measured from | Read back |
| --- | --- | --- | --- |
| `turn_by` | "turn left twenty", "come right ten degrees", "fifteen degrees right" | the heading flown now (never a stale bug) | "Left 20, heading two five zero" |
| `change_altitude_by` | "climb another thousand", "down five hundred feet", "two thousand feet lower" | the selected altitude while the autopilot climbs or descends to it; otherwise the altitude now, to 100 ft | "Up 1000. Altitude 11000 feet" |
| `change_speed_by` | "speed up ten knots", "slow down twenty", "ten knots faster" | the bug when the autothrottle (or level change) flies it; otherwise the airspeed now, to 5 kt | "10 knots faster. Speed two six zero" |
| `set_compass_heading` | "turn north", "heading south", "fly west" | (absolute) 360, 180, 270, 090 | "Heading three six zero" |

**Owner decisions (2026-11-20):** all four kinds. A bare "climb/descend N
feet" asks when both readings are valid and go the way said. A turn with
heading mode off moves only the bug and says "Heading mode is off"; the
autopilot's mode never changes unasked.

**What v26 did with these (typed, 2026-11-20).** "Turn left twenty degrees"
was refused only because the lost-digit rule caught it, and "speed up ten
knots" as out of range. But **"descend two thousand feet", "climb one
thousand feet" and "descend one thousand" acted: the window was set to 2,000 or
1,000 ft.** At 10,000 ft a pilot meaning "two thousand lower" would have been
taken down to 2,000. "Heading north" turned heading mode on and ignored "north".

**Rules (pure Python, unit-tested):**

- **Target or change?** "To", "maintain", "altitude", "level", "at" and
  "heading" make the number the target. "Another", "more", "by", "up", "down",
  "higher", "lower" and "degrees" make it the change. With neither:
  - "descend two thousand feet" (up to 5,000 ft) is read both ways from the
    aircraft. Each reading must be a valid altitude and go the way said (a
    climb ends above us). Two readings left: "Altitude 2000 or 8000 feet?",
    answered with the number as for "to" or "two". One left: it acts on that.
    None: refused.
  - "turn right one two zero" (100–179) asks "Heading one two zero or two one
    zero? Say all three digits."
  - A turn of 180 or more, or said with a leading zero ("turn left zero two
    zero"), is a heading: the autopilot would take the short way.
- **Limits:** turns 1–179°, altitude changes 100–5,000 ft in steps of 100,
  speed changes 1–50 kt. The result still passes the absolute checks (altitude
  1,000–50,000; the aircraft's stall and never-exceed speeds). A speed change
  is refused in Mach mode, and a climb that would end below us is refused.
- **"A thousand":** "a" and "another" count as one only where a word makes the
  number a change ("up a thousand feet", "climb another thousand"). Vosk hears
  "eight" as "a" (Speech Commands: 22 of 200). "Climb a thousand feet" is
  still refused ("Say the whole number").
- **Lost digits:** "turn left want seven zero" (one seven zero) is refused, as
  for headings.
- **Compass with a number or a side is refused** ("turn west twenty"): through
  the grammar, Speech Commands' "left" came out "west" once in 300, and
  "five" and "seven" "south" once each. "North" alone names nothing to do.
- The gate's `decision` mirrors all of it. Without the aircraft's state, a
  number that may be the target or the change counts as asked.

**The grammar grows by nine words** (another, more, higher, faster, slower,
north, south, east, west). Measured on Speech Commands (CC BY 4.0), 300
clips of each of its 35 words through the old and new grammar:

- the command words were heard exactly 4,977 times before and 4,973 after;
- words outside the grammar are now sometimes heard as a new word ("marvin"
  → "more" 24, "wow" → "west" 13), and nothing acts on one alone.

Re-heard with the new grammar, 2 of the owner's 118 clips and 1 of the 57
held-out clips came out differently. **One cost v26 a right: "parking brake
off", heard as "parking the off" (acted) before, is now "parking the more"
(refused).** Gate 4 compares both models on the re-heard clips, so its bar
becomes 90/28/0. The new words were not chosen or dropped by the clips.

**Data v19 = data v17 byte for byte + 16,000 new rows** (`generate_v2.py
--extend`). v17's sha256 `2528f119…` is a prefix of v19's file, so every row
v26 learned from and was tested on is unchanged. The new commands have their
own held-out and dev templates (4,000 rows each, 3,257 test), plus 1,600
negatives. 155,320 rows.

**Gold (written before any v27 result):** 22 relative and compass rows, 4
absolute phrasings that must stay absolute, and 4 fragments that must not
act ("north", "left", "another thousand", "more").

Steps:

- [x] L.1.1 Design and the owner's decisions (2026-11-20).
- [x] L.1.2 Commands, rules, plugin handlers and the asks; gate decision;
  grammar; gold; data v19; tests (#85).
- [x] L.1.3 v27: four runs on data v19 with v26's recipe (#58), greedy soup
  on dev, gate once against v26. The gates are unchanged. Done with the
  owner's gate-4 exception (below).
  - **First candidate (v27-soup2 = greedy(e, f, g, h), all four kept, dev
    7731/110/0): failed gates 1, 2 and 4.**
    - Passed: 3 (gold 113/113, 14/14 fragments refused), 5 (2157/2158) and
      6 (p95 7.1 ms).
    - The held-out voice set was 50/7/0, the same as v26.
  - **Gate 1:** turn_by 0.932, set_autopilot_heading 0.969. The rest were
    ≥ 0.997.
    - Only two held-out templates: "turn {side} N" (53 of 192 read as a
      heading) and "turn left to N" (26 of 200 read as a turn).
    - The heading phrasings in training say "turn right to N" and "turn
      left heading N", and their mirror images are held out. The model took
      the side for the cue instead of "to".
    - Adding the mirror phrasings to the data would add held-out phrasings.
  - **Gate 2:** 7 wrong against v26's 3.
    - Four were "turn left zero two four" read as a turn of 2°. WordPiece
      splits "024" into "02" + "##4", and only "02" was tagged, so the
      leading-zero rule never saw a three-digit number.
    - One was "turn left to one forty eight right away" read as a turn to
      the right: "right away" was taken as the side.
    - One is "please turn left forty eight if you would". The old data
      labels it heading 048 (the noise dropped "to"), but by the L.1 rules
      it is a 48° turn. It is the only old test row whose meaning changed.
  - **Gate 4:** 88/28/2 against 89/29/0.
    - The clip heard as "flaps down ident" set the flaps with v26; v27 chose
      the transponder.
    - The clip heard as "fuel current auto one co one decimal seven five"
      came out as autobrake with no setting. The plugin refuses that ("Auto
      brake off, one, two, three, or max?"), but the gate counts it as an
      action. The gate is left as it is.
    - No data cause was found for either.
  - **Owner's decisions (2026-11-20, after the first gate):**
    1. **The words decide turn or heading** (`relative.resolve_turn`, in
       `predict` after the model, for a model that knows turns only, so v26
       is unchanged):
       - "heading", or "to" right before the number: a heading;
       - one side said and nothing else: a turn, unless the number can't be
         one (180 or more, or a leading zero);
       - 100–179 is still asked.
       Two more fixes: "right away" names no side, and a slot value always
       ends at a word's end ("024", never "02"; for every model).
       - The two failing templates were seen while diagnosing. Gate 1's
         score on them now tests this rule, not the model.
    2. **Four new seeds (5–8)**, the same data v19 and recipe. A greedy soup
       on dev over all eight runs, then one gate.
       - This is a variance re-roll for gate 4, an exception to "every
         retrain needs a diagnosed change". If it fails again, stop and
         report.
  - **Second candidate (v27-soup3 = greedy over seeds 1–8; it kept seven
    and left out v27-k; dev 7732/109/0): failed gate 4 only.**
    - Gate 1: intent 0.9997, slot F1 0.9999 (v26: 0.8901 / 0.8902).
    - Gate 2: 21880/308/2 against v26's 21879/308/3.
      - One wrong is "please turn left forty eight if you would", the row
        whose meaning changed.
      - The other is "radial brake off please", which v26 gets wrong too.
    - Gates 3 and 5 as before. Gate 6: p95 6.3 ms.
    - The held-out voice set was 50/7/0, the same as v26.
    - **Gate 4:** 88/28/2 against 89/29/0, on the same two clips as the
      first candidate.
  - **The two clips, run by run.** Every single run of both models was run on
    each clip:

    | Clip (said → heard) | v26's runs (n, o, p, q) | v26 | v27's runs (e–l) | v27 |
    | --- | --- | --- | --- | --- |
    | "flaps down again" → "flaps down ident" | flaps: p only; o, n, q chose the transponder | flaps | flaps: f, g, j, k, l; e, h, i chose the transponder | transponder |
    | "tune com two to one two one decimal seven five" → "fuel current auto one co one decimal seven five" | refused: n, o, q; p acts (autobrake) | refused | refused: e, g, j, l; f, h, i, k act | autobrake, no setting |

    - Single runs of both models split on both clips. v26's average won both
      and v27's averages lost both.
    - The plugin refuses the autobrake one (no setting), so in the plugin v27
      is 88/29/1. The one real difference is "flaps down ident", where v27
      presses ident.
  - **Owner's decision (2026-11-20, after the second gate):** accept gate 4's
    result as an exception, for these two clips only. v27 = v27-soup3.
    - Its gate.json is the gate's own output, unchanged (gate 4 failed).
      `gate_exception.json` beside it records this decision.
    - No more seeds: picking runs until these clips come out right would
      select on the voice fixture.
  - **Is v26 still safe?** v26's decisions with main's code and with this
    code were compared on 29,849 texts (old data, the new phrasings and the
    voice fixtures).
    - That check found a bug: "a" and "another" counted as one for any
      command. v26 reads "climb another thousand" as altitude 1,000, so it
      would have flown 1,000 ft.
    - Fixed: they count only for a change command (`clipped_number(text,
      intent)`). v27's decisions are the same with and without the fix.
    - After the fix, 42 decisions differ:
      - 40 now ask instead of acting: a bare turn of 100–179 (33), and a
        bare climb or descent of 5,000 ft or less (7);
      - 1 acts the same way, with the whole value ("engine ignite strobes");
      - 1 now acts where it refused: "descend five hundred feet
        alternator". 500 ft can't be the altitude, so it is a 500 ft descent.
    - Already on main and not changed here: v26 sets 1,000 ft for "climb
      another one thousand feet". v27 reads it as a change.
  - **A change read as an altitude is refused** (the owner's OK, 2026-11-20).
    - Of data v19's altitude-change phrasings, v26 acted on 1,904 as the
      altitude. "Climb another two thousand" flew to 2,000 ft.
    - Now an altitude command is refused when a word says a change:
      another, more, by, further, extra, higher or lower. "Up" or "down" is
      refused too, unless a word makes the number the target ("climb up to
      eight thousand" is the altitude). This is
      `relative.change_said_as_altitude`, in the plugin and the gate.
    - Vimaan says "Say the altitude to fly to" with v26, and "Say it again:
      the altitude, or the change" with a model that knows changes.
    - On the 29,849 texts, v26's decisions changed on 2,330, all of them
      altitude-change phrasings: the 1,904 acted on, plus 426 it already
      refused. v27's didn't change.
  - **A turn read as a heading is refused too** (the owner's OK, the same
    day).
    - v26 acted on 708 of data v19's turn phrasings as the heading. "Forty
      five degrees to the right" set heading 045.
    - Now a heading command is refused when a word says a change, or when a
      side is said with "degrees". It is not refused when "heading", or "to"
      before the number, makes it the target. "Right away" names no side.
      This is `relative.change_said_as_heading`.
    - Vimaan says "Say the heading to fly" with v26, and "Say it again: the
      heading, or the turn" with a model that knows turns.
    - On the 29,849 texts, v26's decisions changed on 2,404, all of them turn
      phrasings: the 708 acted on, plus 1,696 already refused, which now get
      this reply. v27's didn't change.
- [x] L.1.4 In the sim: `python -m simtest run relative all --text` (turns
  from the heading flown, both questions answered, a climb from the altitude
  held, speed from the bug or the airspeed, Mach refused). Flown 2026-11-20
  with v27 installed (main dd65881).
  - **First run: 55/77.** The failures were the checklist's, not Vimaan's:
    - It expected "climb another thousand" to give the start altitude +
      1,000. Altitude hold had caught each aircraft 100–500 ft off it, and
      Vimaan measured from the altitude held, as designed (Baron 6,300 →
      7,300).
    - Its 1,000 fpm V/S climb, with no one on the throttle, stalled the
      Baron (106 → 79 kt, then into the terrain) and the King Air (68 kt).
      Every step after that ran on the wreck. Vimaan refused "speed up ten
      knots" there ("Speed 85 is below this aircraft's stall speed").
  - **The checklist fixed** (#86): targets are from the altitude held, the
    climb is set but not flown, and the altitude flown is a V/S descent.
  - **Second run: 76/77.** Baron 16/16, King Air 16/16, 737 22/22, A330
    22/23.
  - **The A330 sometimes turns the long way** when its heading bug is
    written. Its miss was "come right thirty", which went left.
    - In a test afterwards, 4 of 14 turns of 20–30° went the long way, both
      left and right.
    - A direct write of the bug, without Vimaan, did it too. Vimaan writes
      the bug once, with the right value.
    - Every heading command on the A330 writes that dataref, absolute ones
      included, so this isn't new with L.1. The 737, Baron and King Air
      never did it.
    - **The knob fix (#87, the owner's go-ahead, 2026-11-20).**
      - Its xlua (A333.autopilot) only animates the knob on
        `sim/autopilot/heading_up/down`, so the direction is X-Plane's.
      - In the sim, the same session alternated direct writes with knob
        clicks, in the reversal pattern that had failed. Writes went the
        right way 3 of 8 times, knob clicks 7 of 7, each bug exactly on
        target. The run stopped when X-Plane's "Missing scenery" dialog
        paused it.
      - Now on the A330 (`heading_by_knob`) Vimaan clicks the knob, a
        degree a frame, the way the aircraft should turn: the side said for
        a turn, the short way from the heading flown for a heading. It reads
        back when the knob arrives.
      - Every heading command goes this way (absolute, compass, turns, the
        question's answer); the other aircraft still write the bug.
      - **Confirmed in the sim** (installed 2026-11-20, main 4830ef0, v27 +
        q2): the A330's relative checklist 23/23 and Tier 1 33/33. Vimaan's
        heading commands in the reversal pattern that had failed went the
        right way 10 of 10 (turns of 20–30° and headings, both ways), each
        bug on target.
- [x] L.1.5 Install v27 with the owner's OK (v26 kept as the fallback):
  installed 2026-11-20 (main dd65881, v27 + q2; backup taken first).
- [x] L.1.6 The owner's voice check, recorded (2026-11-21, installed main
  f15b8ac, v27 + q2). The owner recorded each of the relative checklist's 22
  phrases once, on the EarPods they fly with (`python -m simtest record
  relative all`, #90), and the runner played them in the sim on all four
  aircraft (`run relative all --recordings`). Measurement only: nothing is
  trained or tuned on the recordings.
  - Heard word for word: 74 of 76 phrases played. Both misses were the same
    take, "turn left twenty degrees" heard as "down left twenty degrees" on
    the Baron and the 737 (the King Air and A330 heard that file right). The
    model added `direction=down`, which a turn ignores: Vimaan turned left 20
    both times. Nothing was acted on wrongly.
  - In the sim: King Air 16/16, 737 22/22, A330 23/23. The Baron's first run
    was 14/16 from a runner bug: it said the misheard turn again as text, so
    the turn was set twice. Fixed (#91: a misheard phrase already acted on is
    not repeated); the Baron again with the same recordings: 16/16.
  - The checklist's phrases aren't blind (the owner knew them); the blind
    real-voice measures stay in Phase G.
- [x] L.1.7 A small turn needs a word that says it is a turn (the owner's
  choice, 2026-11-21).
  - Speech Commands' lone word "forward" came out "four right" through the
    command grammar, and v27 turned right 4° (2 of 300 clips).
  - Now a turn of under 10° with none of "turn", "come" or "degrees" is
    refused, and Vimaan says "Say turn right 4". "Turn right four", "come
    left five" and "right four degrees" still turn, and so do 10° and more
    ("left twenty"). This is `relative.small_turn_unsaid`, in the plugin and
    the gate. It runs after the lost-digit check, so a turn refused there
    keeps "Say the whole number".
  - On the 29,849 decision texts, 28 of v27's decisions changed, all of
    them from acting to refused, and all of them a small turn with no turn
    word ("left five", "four right", "could you five left"). v26's didn't
    change: it has no turn command.
  - Lone words (Speech Commands, 300 clips of each of 35 words): v27 acted
    on 13 of 10,500 before and 11 after. Both "four right" turns are gone.
    The two runs also heard two clips differently ("five" as "ident",
    "happy" as "heading"), which has nothing to do with the rule.
  - No retrain, and nothing to fly: none of the checklists says a small
    turn without a turn word.

---

## Risks and how they're handled

| Risk | Mitigation |
| --- | --- |
| A tier's new phrases confuse old intents | Gate compares every intent with the previous model; real-voice clips must not regress |
| Vosk grammar grows and accuracy drops | Benchmark on saved real audio after each tier; larger Vosk model as fallback |
| Aircraft ignore generic bindings (A330 did) | Step 1 reads each aircraft's scripts; read-back failures are spoken and logged |
| Confident wrong values (seen: "one eighty" → 81) | Round-trip tests for every spoken number form; command-word guard; per-type plausibility (3-digit headings) |
| Squawk/frequency digits merged with other numbers | Type-aware normalisation (`Digits` keeps zeros; port absorption rules for COM and NAV) |
