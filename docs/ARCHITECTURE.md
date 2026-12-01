# Architecture

How Vimaan is put together: what runs inside X-Plane, what runs beside it, and how a model gets from the command table to the sim.

- Setup and everyday use: [README.md](../README.md).
- Every command and question: [COMMANDS.md](COMMANDS.md) (generated).
- Where each file lives: [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md).
- History, measurements and the owner's decisions: [PHASE_PLAN.md](PHASE_PLAN.md).

Vimaan has been developed and tested only on macOS (Apple Silicon).

---

## 1. Overview

At runtime there are two processes:

- **The plugin** (`plugin/PI_VimaanCoPilot.py`) runs inside X-Plane under XPPython3. It owns every X-Plane call: reading and writing datarefs, firing commands, speaking, drawing the overlay. It loads only pure-Python modules. torch never loads into X-Plane.
- **The voice worker** (`ML/vimaan_nlu/voice_worker.py`) is a child process the plugin starts. It owns the microphone, Vosk speech recognition, the wake word and both models.

They talk through JSON lines on the worker's stdin and stdout.

Two models do the understanding. Both are DistilBERT with a joint intent and slot head, served quantized (dynamic int8) on the CPU:

- **The command model (v28)** reads commands: intent ("set_autopilot_heading") and slots (degrees = 270).
- **The question model (q2)** only answers questions. Nothing it predicts can change the sim.

Everything about a command is declared once, in the **command table** (`ML/vimaan_nlu/commands.py`). The training data, the speech grammars, the plugin's dispatch map and [COMMANDS.md](COMMANDS.md) are all derived from it (section 9).

```mermaid
flowchart TB
    subgraph WK["Voice worker process: ML/vimaan_nlu/voice_worker.py"]
        MIC["Microphone, sounddevice<br/>open between presses"]
        WW["Wake word: hey copilot<br/>wake_word.py"]
        VC["Vosk, command grammar<br/>command_words.txt"]
        VQ["Vosk, question grammar<br/>question_words.txt"]
        TX["Transcript"]
        CM["Command model v28"]
        QM["Question model q2"]
        MIC --> WW
        MIC --> VC
        VC -->|"question key, or it looks like a question"| VQ
        VC --> TX
        VQ --> TX
        TX --> CM
        TX --> QM
    end
    subgraph XP["X-Plane process: plugin/PI_VimaanCoPilot.py"]
        KEY["Z, Shift+Z,<br/>bound vimaan/ commands"]
        PRESS["Press, or wake taken"]
        CHK["Checks and refusals"]
        SAFE["Safety rules<br/>safety.py"]
        HND["Handler named in commands.py"]
        RB["Read-back check"]
        ANS["Answer<br/>answers.py"]
        CTX["Every second: phase of flight,<br/>speed margins, autopilot watch"]
        SAY["Spoken reply and overlay"]
        KEY --> PRESS
        CHK -->|command| SAFE
        SAFE --> HND
        CHK -->|question| ANS
        CTX --> SAFE
        HND --> SAY
        RB --> SAY
        ANS --> SAY
        CTX -->|"callouts, checklist suggestions"| SAY
    end
    SIM[("X-Plane<br/>datarefs and commands")]
    WW -->|wake| PRESS
    PRESS -->|"start, stop, wake_take"| MIC
    CM -->|result| CHK
    QM -->|result| CHK
    HND -->|writes| SIM
    SIM -->|reads| RB
    SIM -->|reads| ANS
    SIM -->|reads| CTX
```

---

## 2. The plugin

XPPython3 loads `plugin/PI_VimaanCoPilot.py` from `Resources/plugins/PythonPlugins/`. On import it puts the ML package on `sys.path`: `<repo>/ML` when run from a clone, or `PythonPlugins/ML` when installed by `scripts/install_plugin.py`. It uses whichever exists.

Every `xp.*` call runs on X-Plane's main thread, in the flight loop: dispatch, safety checks, dataref writes, read-backs and engine starts. Replies are spoken with X-Plane's own speech (`xp.speakString`).

| Hook | What it does |
| --- | --- |
| `__init__` | Opens the session logs, builds the intent to handler map from the command table, sets up the overlay state, and starts the voice worker. |
| `XPluginStart` | Registers the hot keys and the `vimaan/*` commands (below), hooks the autopilot-off commands for disconnect diagnosis, starts the overlay, and creates two flight loops: the main one, and a per-frame timer that only records frame times. |
| `XPluginEnable`, `XPluginDisable` | Log only. |
| `XPluginReceiveMessage` | On a new aircraft or airport: resets the autopilot watch, keeps disconnect callouts quiet for 10 s, and starts the phase tracker, callouts and checklist suggestions again. |
| `XPluginStop` | Ends any engine start in progress (a starter is never left engaged), stops the overlay and the worker, unregisters everything, and closes the logs. |

The main flight loop runs every 0.2 s, and every frame while a reply is due or a knob is being stepped. Each pass it reads worker messages, checks the worker is alive, and services the pending work: engine starts, deferred actions, checklists, knob steps, Vimaan's own altitude capture, read-backs, the aircraft probe, the test bridge, the phase of flight and the autopilot watch. Then it updates the overlay.

### Keys and commands

| Key | Action |
| --- | --- |
| Hold `Z` | Talk: a command (or a question that can't be mistaken for one). |
| Hold `Shift`+`Z` | Ask: only ever answered, never acted on. |
| `Ctrl`+`Z` | Self-test: each command's typed test phrase through the models, for the commands the loaded models know. No speech, nothing actuated. |

Commands to bind to buttons in X-Plane's settings:

| Command | What it does |
| --- | --- |
| `vimaan/push_to_talk` | Hold to talk (as `Z`). |
| `vimaan/ask` | Hold to ask (as `Shift`+`Z`). |
| `vimaan/self_test` | Run the self-test. |
| `vimaan/toggle_overlay` | Overlay auto, pinned, off. |
| `vimaan/toggle_callouts` | Callouts on or off. |
| `vimaan/toggle_checklist_suggestions` | Checklists suggested at phase changes on or off. |
| `vimaan/toggle_wake_word` | The wake word on or off. |
| `vimaan/toggle_capture` | Altitude capture by Vimaan, for aircraft whose autopilot can't capture. |
| `vimaan/probe_aircraft`, `vimaan/probe_stop`, `vimaan/probe_skip`, `vimaan/probe_back` | The aircraft probe, one step per press ([AIRCRAFT_PROFILES.md](AIRCRAFT_PROFILES.md)). |

### Settings at launch

Environment variables, read when X-Plane starts:

| Variable | Default | Meaning |
| --- | --- | --- |
| `VIMAAN_WAKE_WORD` | on | `0` turns the wake word off. |
| `VIMAAN_CALLOUTS` | off | `1` turns callouts on. |
| `VIMAAN_CHECKLISTS` | off | `1` turns checklist suggestions on. |
| `VIMAAN_CAPTURE` | off | `1` turns on Vimaan's own altitude capture. |
| `VIMAAN_OVERLAY` | `auto` | `auto`, `pinned` or `off`. |
| `VIMAAN_SAVE_AUDIO` | on | `0` stops saving each command's audio to `~/Vimaan_Logs/audio/`. |
| `VIMAAN_MIC_PREROLL_MS` | `300` | Sound kept from before the key goes down. `0` opens the mic on each press (and turns the wake word off). |
| `VIMAAN_STT_BACKEND` | `vosk` | `google` (online) or `whisper`, for comparison. |
| `VIMAAN_BACKEND` | `torch` | `onnx` uses ONNX Runtime (section 10.5). |

---

## 3. The voice worker

The plugin starts the worker in its `__init__` with `vimaan_nlu.worker_client.WorkerClient`, as `python -u -m vimaan_nlu.voice_worker ...`. The interpreter is XPPython3's own (`xp.pythonExecutable`): inside X-Plane `sys.executable` is X-Plane itself. The worker gets `PYTHONPATH` set to the ML folder and `HF_HUB_OFFLINE=1`, so it never goes to the network for a model. Its stderr goes to `~/Vimaan_Logs/vimaan_<ts>.worker.log`.

At start the worker:

1. Loads the newest command model (`vN`) and the newest question model (`qN`) under `ML/models/vimaan_nlu_model_best/`, quantizes both to int8 (not with the ONNX backend), and runs one warm-up prediction each. Without a `qN`, questions go to the command model's own question intents.
2. Loads Vosk (`vosk-model-small-en-us-0.15`) with the command grammar, and a second recogniser with the question grammar. If Vosk can't load, it falls back to Google and the plugin logs `stt_fallback`.
3. Opens the microphone and keeps it open between presses, so each recording starts with the last 300 ms before the key went down. If the open stream gives no sound at all for 1 s (on macOS an unplugged headset just goes quiet), the device is taken as lost: the worker tells the plugin ("Microphone lost."), looks for devices again and opens the default input every 2 s until one opens, then names it ("Microphone: MacBook Pro Microphone.").
4. Starts the wake word spotter, if Vosk loaded and the mic stays open, with the speech detector if its model is there (the ready message's `wake_end` says which).
5. Sends `ready`. The plugin then says "Vimaan AI CoPilot ready".

The installer copies only the models it is told to, but it never removes model folders already in X-Plane. Since the worker loads the newest `vN` and `qN` it finds, installing an older version over a newer one does not switch back to it.

The protocol is described at the top of `voice_worker.py`. In short:

- Requests (`op`): `start`, `stop`, `text`, `selftest`, `ping`, `quit`, and for the wake word `wake`, `wake_mute`, `wake_take`, `wake_drop`, `hear`.
- Replies (`type`): `ready`, `fatal`, `recording`, `partial`, `captured`, `result`, `error`, `selftest`, `pong`, `log`, `usage`, `wake`.

If the worker dies, the plugin restarts it up to 3 times per session ("Voice engine restarting"). A command with no reply 20 s after release ends with "Voice engine timed out".

---

## 4. One command, end to end

1. **Press.** On `Z` down the plugin gives the command an id (`c0007`) and sends `start`. Every log event for that command carries the id.
2. **Record and decode.** The worker feeds audio to Vosk as it arrives, so decoding happens while you speak. Live partial transcripts go to the overlay.
3. **Release.** The plugin sends `stop`. The worker records 0.3 s more (the end of the last word), then finishes decoding. A press shorter than 0.3 s is ignored; a silent mic is reported ("Microphone appears silent").
4. **Question grammar.** On the question key, when the command grammar heard nothing, or when the transcript starts like a question, the audio is decoded again with the question grammar. If that hears something, its transcript is used.
5. **Understand.** The command model reads the transcript: spoken numbers normalized (`normalization.py`), DistilBERT, slot values tidied (`postprocessor.py`). The worker also checks whether one "two" was really "to" (`ambiguity.py`) and whether two commands were said in one breath (`multi.py`). The question model reads the same transcript. All of it goes back in one `result`.
6. **Decide** (`_execute_command`). In order:
   - "Override", "confirm" or "cancel" answers something Vimaan asked: a held command, a checklist offer or suggestion (`pilot_replies.py`).
   - A question is answered, never acted on (section 5).
   - Two commands in one breath are refused.
   - A bare number answers an open "to or two?" question.
   - A command's name alone ("landing gear") goes to its handler, which asks which way.
   - Below the 0.55 confidence floor nothing is dispatched.
   - Fragments and misheard numbers are refused (table below).
   - A relative command whose number could be the target or the change is asked about (`relative.py`).
7. **Dispatch** (`_dispatch`). A command the aircraft can't do is refused ("This aircraft has fixed gear"). Then the safety rules may hold it. Otherwise the handler runs.
8. **Act.** The handler checks its values (`validators.py`), writes datarefs or fires X-Plane commands, and says what it set ("Altitude 7000 feet").
9. **Read back.** About 1 s later the plugin reads the sim again. If the value didn't take, it says so ("Altitude did not respond"). The aircraft is also logged 10 s and 30 s after a target is set, to compare the target with what the aircraft did.

What Vimaan says when it doesn't act:

| Situation | Reply |
| --- | --- |
| Confidence below 0.55 | "Please repeat that" |
| No word that names the command (a fragment such as "seventy") | "Please repeat that" |
| Two commands in one breath | "One command at a time" |
| A question it can't answer | "I can't answer that" |
| The start of a number missing ("altitude thousand") | "Say the whole number" |
| A flight level below FL50 not said as three digits ("flight level three three") | "Say the whole number" |
| A heading or course said as two digits ("heading one zero") | "Say the heading as three digits" |
| A flight level that isn't a multiple of five ("two six seven") | "Say the whole number" |
| "turn left heading" / "fly heading" with no number, read as the heading mode | "Say the heading" |
| "To" or "two" changes the value | e.g. "Altitude 1000 or 21000 feet? Say it again without the word to."; a heading, course or flight level heard as "to" and two digits: "Heading zero seven zero or two seven zero? Say all three digits." |
| A value out of range | refused, never clamped: e.g. "Altitude out of range", "Invalid heading value" |
| A safety rule holds it | the warning, then "Say override, or repeat to confirm." |
| The aircraft can't do it | e.g. "This aircraft has fixed gear" |
| A command's name alone ("landing gear") | the handler asks, e.g. which way |

---

## 5. Questions

On the question key everything is a question. On the talk key, a transcript that starts like one (`questions.looks_like_question`) is treated as one, so "is the autopilot off" can never switch the autopilot off.

The plugin answers from the question model's reading when it is confident (at the same 0.55 floor), more than one word long, and its words were said. A question said like a command ("landing lights status") is also answered, when the command model found nothing it would act on. A question command in the table has an `answer` field naming the plugin method that answers it. That method reads datarefs and returns words; `answers.py` turns readings into spoken answers ("Altitude 7400 feet"). Nothing on this path writes to the sim.

---

## 6. Validation, safety and confirmation

**Validation.** Each slot's valid values are declared in `SLOT_VALIDATORS` in `commands.py` (ranges, word sets, digit patterns). Handlers call `validators.validate_slot` before touching a dataref, and an invalid value is refused, never clamped. The postprocessor uses the same ranges when it picks which number in the words is the slot's value.

**Safety rules** (`safety.py`). A rule holds a command that is dangerous in the current flight context, for example gear up near the ground or on an approach, flaps above their limit speed, an engine shutdown in flight, or an emergency squawk. The full table is in the [README](../README.md#safety-interlocks). Rules fail safe: if a dataref they need is unavailable, the command is held. The plugin fills a `SafetyContext` from the sim, including the phase of flight and the aircraft's flap and stall speeds.

**Confirmation.** A held command waits 12 s. Repeating it, or saying "override" (or "confirm", "affirmative"), runs it. "Cancel" (or "negative", "disregard") drops it. These replies are matched on the words, never sent to the model.

---

## 7. Flight context

Once a second, except while paused, the plugin samples the aircraft (`FlightSample`) and feeds it to the phase tracker (`flight_phase.PhaseTracker`). The phases are `parked`, `taxi`, `takeoff_roll`, `initial_climb`, `climb`, `cruise`, `descent`, `approach`, `landing`, `go_around`, `rollout` (and `unknown` until it knows). With each sample it computes the speed margins to the aircraft's limits (`envelope.margins`: stall, flap limit, gear limit, Vno, Vne, Mmo). Samples are recorded in the session log, so a flight can be replayed through the tracker without the sim (`tests/fixtures/flights/`).

The phase is read by:

- the safety rules (gear up on an approach, speed brake on the takeoff roll),
- the callouts (`callouts.py`, opt-in), which also use the margins,
- the checklist suggestions (`checklists.Suggestions`, opt-in),
- the answer to "what phase are we in".

Also once a second, the **autopilot watch** reads the autopilot's modes and logs every change, including ones Vimaan didn't make. When the autopilot drops out on its own, `disconnect.py` uses the recent stick input and the autopilot-off commands anyone fired to name the likely cause ("Autopilot disconnected. Stick moved."). It also spots X-Plane's trim-only altitude hold: after the SF50 has flown, X-Plane's airliner autopilot (737, MD-82) and the A330's can hold altitude with the elevator servo at 0. When altitude hold has been in that state for 3 s, Vimaan says "Caution: autopilot pitch isn't working. Watch your altitude, and restart X-Plane."

---

## 8. Other features

**Checklists** (`checklists.py`). "Before landing checklist" runs the `run_checklist` handler. Vimaan reads each item, checks it in the sim, and offers to set a wrong one ("Set landing lights on? Say confirm, or cancel."). Confirm sets it through the same handler and safety rules as saying the command. Items the aircraft lacks are skipped.

**Wake word** (`wake_word.py`). Between presses the worker listens for "hey copilot" with a Vosk grammar of just that phrase. A wake goes to the plugin, which takes it (as if a key were pressed, with a chime) or drops it when busy or speaking. The command that follows, in one breath or after a pause, goes through the same path as a key press. If nothing is said within 4 s of the wake, there is no command. Where the command starts and ends is decided per 32 ms by a speech detector (`SileroVad`: Silero VAD's model file on the worker's torch, from `scripts/fetch_vad_model.py`), which tells a voice from engine noise; without the model file, by loudness against the background before the phrase. While Vimaan speaks, the plugin mutes the wake word, for as long as its latest reply takes to say: X-Plane stops what it is saying when given something new, so earlier replies don't add up.

**Overlay** (`overlay.py`, `overlay_state.py`). A panel at the top left shows what was heard (live), what the model understood with a confidence bar, what happened, and a short fading history. `overlay_state.py` is a pure state machine fed by the same telemetry events that go to the log. `overlay.py` draws it with XPPython3's ImGui, and falls back to X-Plane's text drawing if ImGui can't load.

**Aircraft profiles** (`aircraft.py`). How Vimaan drives the loaded aircraft is resolved in layers: X-Plane's standard controls, what X-Plane reports about the aircraft (engines, flaps, gear, autopilot type, V-speeds), overrides that apply only when the aircraft has the custom control they use, probe results measured on that aircraft, and the read-back after every action. Nothing is keyed to an aircraft's name. Cockpit switches are reached as step plans (`switches.py`). Details: [AIRCRAFT_PROFILES.md](AIRCRAFT_PROFILES.md).

**Test bridge** (`sim_bridge.py`). While `~/Vimaan_Logs/test/bridge.on` exists, the plugin takes requests from files in `~/Vimaan_Logs/test/`: say a command (typed, or a WAV through recognition), hear a WAV on the open mic, read or write datarefs, run X-Plane commands, place the aircraft. `simtest/` uses it to fly scenarios unattended. Commands from the bridge count as the pilot's. Details: [IN_SIM_TESTING.md](IN_SIM_TESTING.md).

**Logs** (`telemetry.py`). Each session writes to `~/Vimaan_Logs/`: `vimaan_<ts>.log`, `vimaan_<ts>.events.jsonl` (one JSON object per event, every stage of every command timed), `vimaan_<ts>.faults.log` (crash and hang stack dumps) and `vimaan_<ts>.worker.log`. Summarise a session with `python scripts/vimaan_log_report.py`.

---

## 9. The command table

`ML/vimaan_nlu/commands.py` holds one `Command` per intent. Today it has 50: 36 that act, 12 questions, and two that do neither (`None`, the reject class, and `chit_chat_greeting`). A `Command` declares:

- `intent`, and `display` (its name in the overlay),
- `templates`: how pilots phrase it, with slot placeholders (`"set heading {degrees}"`),
- `slots`, and which are `required`,
- `command_words`: at least one must be in the words before Vimaan acts (the fragment guard),
- `handler`: the plugin method that does it, or `answer`: the plugin method that answers it,
- `reply`: what to say for an intent that does nothing,
- `safety`: names of rules in `safety.RULES`,
- `self_test`: the `Ctrl`+`Z` phrase,
- `params` and `bindings`: the X-Plane datarefs and commands it uses.

Valid slot values are in `SLOT_VALIDATORS` in the same file. Generated from the table:

- the training data (`ML/data/generate_v2.py`),
- `ML/config/schema_config.SCHEMA`, a derived view kept for the old data scripts (edit `commands.py`, not this),
- the Vosk grammars `command_words.txt` and `question_words.txt` (`scripts/build_stt_vocabulary.py`),
- [COMMANDS.md](COMMANDS.md) (`scripts/build_command_docs.py`),
- the plugin's dispatch map: `_setup_intent_handlers` returns `{c.intent: getattr(self, c.handler)}` for every command with a handler,
- the validators, the fragment guard's words, which safety rules apply, the self-test probes and the overlay's names.

Every dataref and command named in the table is checked against X-Plane's own lists by `scripts/check_xplane_refs.py`, and the tests' fake X-Plane (`tests/fake_xplane.py`) knows only verified names.

### Adding or changing a command

1. **Declare it** in `COMMANDS` in `ML/vimaan_nlu/commands.py`. An acting command needs at least 15 templates, command words, bindings, and a validator in `SLOT_VALIDATORS` for each slot. A new safety rule goes in `safety.py` and is named in `safety`. A question uses `answer` instead of `handler`.
2. **Write the method** in `plugin/PI_VimaanCoPilot.py`. A handler takes `(slots, intent)` and returns an outcome (`"executed"`, `"rejected"`, `"failed"`, ...). An answer takes `(slots, text)` and returns the words to say. A missing handler stops the plugin from loading. A missing or failing answer method only shows when the question is asked ("I can't read that now"), so give a new question a test in `tests/test_questions_plugin.py`.
3. **New X-Plane names:** check them against X-Plane's `DataRefs.txt` and `Commands.txt` (`python scripts/check_xplane_refs.py --xplane "<X-Plane 12>"`) and add them to `tests/fake_xplane.py`.
4. **Regenerate** the grammars and the command list:

   ```bash
   python scripts/build_stt_vocabulary.py
   python scripts/build_command_docs.py
   ```

5. **Run `pytest`.** `tests/test_commands.py` fails if a command is incomplete, if a binding is unknown to the fake sim, or if the generated files are out of date.
6. **Train a model that knows it** (section 10). The shipped model can't predict an intent it was never trained on. The self-test skips intents the loaded model doesn't know.

Grammar changes and safety-rule changes are measured first and approved by the owner. A new model replaces the shipped one only through the model gate.

---

## 10. The models

### 10.1 Architecture

`JointIntentAndSlotModel` (`ML/vimaan_nlu/model.py`):

```
                    ┌──────────────────────────────┐
                    │   DistilBERT body (shared)   │
                    └──────────────┬───────────────┘
                                   │
                  ┌────────────────┴────────────────┐
                  │                                 │
        [CLS] hidden                       per-token hidden
                  │                                 │
           Linear layer                  token classification head
                  │                                 │
         intent_logits (I)                 slot_logits (T × S)
```

- **Intent head:** a linear layer on the `[CLS]` representation, one of `I` intents.
- **Slot head:** the token classification head that `AutoModelForTokenClassification` builds, one of `S` BIO tags per token.
- **Loss:** cross-entropy on the intent plus cross-entropy on the slots.
- **Labels:** slot values are found in the text at word boundaries, and each token inside a value's character span gets `B-` (first token) or `I-` (`ML/utils/slot_alignment.py`). Special tokens get `-100` and are ignored.
- **Confidence:** the softmax probability of the predicted intent, summed over the intents of one command family (`inference.predict`).

### 10.2 Training data

`ML/data/generate_v2.py` fills every template in the command table with values said the ways pilots say them (`ML/data/spoken.py`), wraps them in polite or terse variants, adds recognition noise seen in real flights, and adds negatives (chatter, fragments, word salad) labelled `None`. Each row is normalized as at runtime and dropped unless every slot value appears in it. About 15% of each command's templates are held out for the test split, and one more per command for dev, so the scores measure new phrasings.

```bash
python ML/data/generate_v2.py               # ML/datasets/07_v2/aviation_v2_vN.jsonl
python ML/data/generate_v2.py --questions   # ML/datasets/07_v2/questions_vN.jsonl
```

v28 was trained on `aviation_v2_v20.jsonl`, q2 on `questions_v7.jsonl`.

### 10.3 Training, averaging, gates and release

```mermaid
flowchart LR
    CT["commands.py<br/>the command table"] --> GEN["ML/data/generate_v2.py<br/>with spoken.py"]
    GEN --> DS["ML/datasets/07_v2/"]
    DS --> TR["ML/train_nlu_model.py<br/>several runs"]
    TR --> AV["ML/average_models.py<br/>model soup"]
    AV --> GT["scripts/model_gate.py<br/>scripts/question_gate.py"]
    GT --> PUB["scripts/publish_model.sh<br/>GitHub Release model-vN"]
    PUB --> FE["scripts/fetch_model.sh"]
    FE --> INS["scripts/install_plugin.py"]
```

- **Train:** `python ML/train_nlu_model.py --dataset ML/datasets/07_v2/aviation_v2_vN.jsonl`. Without `--dataset` it takes the newest generator-v2 set (`aviation_v2_vN.jsonl`, or `questions_vN.jsonl` with `--select questions`); until 2026-11-29 it took the old pipeline's `05_final_merged/` set. The run writes the next free `vN` under `ML/models/vimaan_nlu_model_best/`, or the folder given by `--name` (runs meant to be averaged are named like `v28-a`; question models `qN`). The settings each model was trained with are in its `train_manifest.json`.
- **Average:** `python ML/average_models.py v28-a v28-b ... --out v28`. v28 is an equal average of eight runs; q2 of four.
- **Gate:** `python scripts/model_gate.py vN --baseline v28` runs six gates (new phrasings, old data judged by the action the plugin would take, gold utterances, the owner's real voice, negatives, latency) and writes `gate.json`. `python scripts/question_gate.py qN --baseline q2` does the same for a question model.
- **Release:** `scripts/publish_model.sh vN` uploads `vimaan-nlu-vN.tar.gz` as the GitHub Release `model-vN`. `scripts/fetch_model.sh vN` downloads it. See [MODEL_DISTRIBUTION.md](MODEL_DISTRIBUTION.md).

Watch a run with `python ML/training_monitor.py` (http://localhost:8788) or the dashboard's Training tab.

### 10.4 What a model folder holds

```
ML/models/vimaan_nlu_model_best/v28/
├── config.json, model.safetensors     DistilBERT body and slot head
├── intent_classifier.bin              the intent head
├── intent_map.json, slot_map.json     label <-> id
├── tokenizer.json, tokenizer_config.json
├── train_manifest.json                dataset, git revision, hyperparameters, soup members
├── gate.json                          the gate's results
├── holdout_dev.jsonl                  dev rows (held-out templates)
└── holdout_test.jsonl                 test rows (the gate's new phrasings)
```

`ML/export_onnx.py` adds an `onnx/` folder. `--save-last` adds a `<name>-last` folder with the final weights. Model folders are gitignored and never committed; models ship as GitHub Releases.

### 10.5 Inference backends

`ModelLoader.load_all()` (`ML/vimaan_nlu/model_loader.py`) builds the model straight from the checkpoint folder (no hub download) and, in the voice worker, quantizes its linear layers to int8. `inference.predict()` truncates at the length the model was trained at (`max_length` in `train_manifest.json`) and doesn't pad a single utterance; padding shifted the int8 model's quantization range.

An ONNX Runtime backend exists: export with `python ML/export_onnx.py --model-path ML/models/vimaan_nlu_model_best/vN`, then start X-Plane with `VIMAAN_BACKEND=onnx`. On v17 it was about twice as fast as fp32 torch and made the same decisions (`scripts/backend_parity.py`), but the model is a small part of the time from end of speech to action, so int8 torch stays the default. v28's p95 latency in its gate, quantized on the CPU, was 21.8 ms.

---

## 11. Paths and imports

- `ML/` is a package root, not an installed distribution. The plugin, the worker, the tests (`tests/conftest.py`) and the scripts put it on `sys.path`, then import `vimaan_nlu` and `utils`.
- Scripts under `ML/` find their data relative to their own file, so they run from any working directory. Moving a script means updating those paths.
- `vimaan_nlu/__init__.py` imports torch lazily, so the pure-Python modules load in CI and in X-Plane without it. CI doesn't install torch; tests that need it are skipped.

---

## 12. Not built

- **Two commands from one breath.** Refused for now: "One command at a time".
- **A conversational copilot.** Planned last, with a local model only.
- **Some add-on aircraft profiles.** The Zibo 737 is parked.

What is left, and why, is in [ROADMAP.md](ROADMAP.md).

The original data pipeline (templates paraphrased by Pegasus and FLAN-T5, then cleaned and merged) is kept in `ML/data/` and `ML/` but no longer used. See [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md).
