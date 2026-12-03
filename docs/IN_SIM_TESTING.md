# In-sim testing runbook (X-Plane 12, macOS)

How to get Vimaan running inside X-Plane for the first time, and how to read
what happened afterwards. Every step leaves a trace in `~/Vimaan_Logs/`, so a
failure at any point can be diagnosed from the logs alone.

**macOS only.** Vimaan has been developed and tested only on macOS (Apple
Silicon), and every path and command here is a macOS one: Steam's X-Plane
folder under `~/Library/Application Support`, XPPython3's `mac_x64` Python,
the quarantine flag, macOS `say` for the test voices. On Windows or Linux it
is untested (README, "Platform notes").

Verified environment: X-Plane **12.4.4** (Steam, Apple Silicon/Metal) with
XPPython3 4.7.1 on an M-series Mac. X-Plane's `Info.plist` declares
microphone access for plugins, so macOS will ask for permission once on
first use.

From a fresh clone, start with the README's
[quick start](../README.md#quick-start-from-a-fresh-clone): it fetches the
models and sends you here for sections 1 and 2.

---

## 1. Install XPPython3 (once)

1. Download **XPPython3 4.7.x for X-Plane 12** from
   <https://xppython3.readthedocs.io/en/latest/usage/installation_plugin.html>.
2. Unzip it into `<X-Plane 12>/Resources/plugins/` so you have
   `Resources/plugins/XPPython3/`.
3. Remove the macOS quarantine flag, or XPPython3 will not load:
   ```bash
   xattr -dr com.apple.quarantine "<X-Plane 12>/Resources/plugins/XPPython3"
   ```
4. Start X-Plane once. The **Plugins** menu should now show **XPPython3**, and
   `Resources/plugins/PythonPlugins/` will exist.

XPPython3 bundles its own Python (3.12). Vimaan's packages must be installed
into **that** Python, not the project venv.

## 2. Install Vimaan's Python packages into XPPython3 (once)

In X-Plane: **Plugins → XPPython3 → Pip Package Installer**, then install:

```
torch transformers tokenizers safetensors numpy SpeechRecognition sounddevice soundfile vosk word2number
```

or, equivalently, from a terminal with XPPython3's own interpreter:

```bash
PY="<X-Plane 12>/Resources/plugins/XPPython3/mac_x64/python3.12/bin/python3.12"
"$PY" -m pip install torch transformers tokenizers safetensors numpy \
    SpeechRecognition sounddevice soundfile vosk word2number
```

> **Apple Silicon gotcha (XPPython3 4.7.x):** the standalone
> `python3.12` executable XPPython3 ships is **not code-signed for arm64**, so
> macOS kills it on launch (exit 137) and the command above fails. XPPython3
> itself is fine — inside X-Plane it runs Python from the signed
> `libpython3.12.dylib`. Install with any other arm64 Python 3.12 instead
> (e.g. `uv python install 3.12`), targeting XPPython3's `site-packages`:
>
> ```bash
> SP="<X-Plane 12>/Resources/plugins/XPPython3/mac_x64/python3.12/lib/python3.12/site-packages"
> python3.12 -m pip install --target /tmp/xpp3_site "torch>=2.6,<3" "transformers>=5.9,<6" \
>     "tokenizers>=0.21,<0.23" safetensors "numpy>=1.26,<3" "SpeechRecognition>=3.10,<4" \
>     "sounddevice>=0.4" "soundfile>=0.12" "vosk>=0.3.44,<0.4" word2number==1.1
> rsync -a /tmp/xpp3_site/ "$SP/"      # do NOT exclude nested bin/ — torch/bin is required
> ```
>
> The version ranges are `requirements.txt`'s. Leave out `vosk` and speech
> recognition falls back to Google (online), which also turns off the wake
> word.
>
> The bundled `charset_normalizer` 3.3.2 is also x86_64-only (breaks
> `import requests` on arm64); replace it with
> `python3.12 -m pip install --no-deps --target ... "charset_normalizer>=2,<4"`.

No PyAudio, Homebrew or compiler is needed: microphone capture uses
`sounddevice`, whose wheel bundles PortAudio.

If anything is missing, the plugin still loads, but its voice worker can't:
Vimaan says *"Vimaan could not load its model. Check the log."* and logs a
`worker_fatal` event with the failed import and its traceback. A missing
`sounddevice` only disables the microphone (the `mic` field of the
`model_load` event holds the error, and a press answers "Microphone error");
the self-test still works.

## 3. Install the plugin

With X-Plane closed:

```bash
X="$HOME/Library/Application Support/Steam/steamapps/common/X-Plane 12"
scripts/fetch_model.sh v28                             # command model (GitHub Release model-v28)
scripts/fetch_model.sh q2                              # question model (model-q2)
python scripts/fetch_vosk_model.py                     # offline speech model (once)
python scripts/fetch_vad_model.py                      # the wake word's speech detector (once)
python scripts/check_xplane_refs.py --xplane "$X"      # every dataref/command exists
python scripts/install_plugin.py --xplane "$X" --model v28 --question-model q2 --dry-run
python scripts/install_plugin.py --xplane "$X" --model v28 --question-model q2
```

`fetch_model.sh` uses the GitHub CLI (`gh`) when it is logged in, else
`curl` from the public release. `install_plugin.py` copies the plugin, the
runtime `ML/` package (`vimaan_nlu` and `utils`), the command model, the
question model and the offline speech model into
`Resources/plugins/PythonPlugins/`. Without `--model` it takes the highest
`vN` under `ML/models/vimaan_nlu_model_best/`; without `--question-model` no
question model is installed, and only bare readings ("heading") are
answered. The models load from disk; no network is needed at startup.

## 4. First flight: test sequence

Use the **Beechcraft Baron 58** (Laminar default): two engines, retractable
gear, flaps, autopilot and flight director, so every command can be exercised.

| # | Do | Expect to hear | If not |
| --- | --- | --- | --- |
| 1 | Load the Baron on a runway, engines running | "Vimaan AI CoPilot ready" | `model_load` / `worker_fatal` in the log |
| 2 | **Ctrl-Z** (self-test, no mic) | "Self test complete. 48 of 48 passed." (v28 + q2; it counts only what the installed models know: 38 with v28 alone) | `self_test_probe` events with `ok: false` |
| 3 | **Hold Z**, say "set heading two seven zero", release | "Heading two seven zero"; HDG bug moves | see the command trace (§5) |
| 4 | "set altitude seven thousand five hundred" | "Altitude 7500 feet" | |
| 5 | "tune com one to one one eight decimal seven five" | "COM 1 set to …"; COM1 shows 118.750 | |
| 6 | "parking brake on" then "parking brake off" | each confirmed | |
| 7 | "gear up" **on the ground** | "Confirm gear up, low altitude. Say override, or repeat to confirm." — do **not** repeat (then say "cancel") | `safety_hold` event |
| 8 | Take off and, once climbing, "gear up" | "Gear up" (no confirmation while climbing at 300 fpm or more) | |
| 9 | "flaps up" | "Flaps up" | |
| 10 | "flight director on", "autopilot on" | each confirmed; AP engages | `verify` event with `ok: false` |
| 11 | "climb to flight level one two zero" | "Flight level one two zero" | |
| 12 | "autopilot off" | "Autopilot 1 off" | |
| 13 | "shut down engine two" (airborne) | asks to confirm — say it again only if you mean it | |

On the ground with engines off you can also try "start engine one": the
plugin holds the starter until the engine runs (up to 20 s) and says
"Engine 1 running", or "did not start" with mixture/ignition/battery values in
the log.

**Voice worker process:** the microphone, speech recognition and the model run in a
separate process started with XPPython3's `xp.pythonExecutable` (logged as
`worker_spawn`; its own output goes to `~/Vimaan_Logs/vimaan_<ts>.worker.log`).
Inside X-Plane, Python background threads only run when the sim's main thread
releases the GIL, so doing this work in-process cost a ~118 ms frame hitch per
command (measured in-sim). Now the plugin only sends start/stop messages and
reads replies without blocking: measured ≤0.4 ms per frame in every phase,
~27 MB in X-Plane instead of ~900 MB, and X-Plane keeps rendering while the
worker starts (Vimaan says "ready" about 20–30 s after the plugin starts;
loading the models themselves takes about 3 s of that). If the worker crashes it
is logged (`worker_exit` with the tail of its log) and restarted up to 3 times.

To replay a recording instead of using the mic (debugging):
`VIMAAN_WORKER_AUDIO_FILE=/path/to/16k-mono.wav` before launching X-Plane.

**Talking:** push-to-talk is *hold*-to-talk — recording runs while Z (or the
bound button) is held and stops on release (12 s cap; taps under 0.3 s are
ignored). You can start speaking as you press: the mic stays open and each recording starts with the last 300 ms before the key went down (`VIMAAN_MIC_PREROLL_MS`, #57; checked in flight on 2026-11-16). The copilot stays quiet while you talk so its voice isn't recorded.

The keys: **Z** talks, **Shift+Z** asks (only ever answered, below), **Ctrl+Z** runs the self-test. One command per press: two in one breath ("gear down and flaps full") are refused with "One command at a time", and neither is done.

**The wake word:** say "hey copilot" and then the command, in one breath ("hey copilot, gear down") or after a pause. A short chime says Vimaan heard it, and the overlay shows WAKE where a key press shows KEY. The command then goes through the same rules as on the talk key. Nothing said within 4 s of the wake is no command. It is on by default: `VIMAAN_WAKE_WORD=0` before launch starts without it, and **Vimaan: the wake word ("hey copilot") on/off** (`vimaan/toggle_wake_word`) switches it. It listens between presses, never while Vimaan is speaking, and needs the offline recogniser (Vosk) and the mic open between presses (so `VIMAAN_MIC_PREROLL_MS=0` turns it off too). Where the command after "hey copilot" starts and ends is found by a speech detector (Silero VAD, `scripts/fetch_vad_model.py`), so a laptop's built-in microphone hearing the sim through its speakers doesn't lose it; without the detector's model the command ends by loudness, which is fine with a headset. The session log's `model_load` line says which: `wake_end=speech detector` or `wake_end=loudness`. More: the README's "Wake word".

**No joystick?** Then X-Plane flies the aircraft with the mouse while its button is held in the 3-D view. To give X-Plane the keyboard for Z, click once and let go. On 2026-11-16 a drag pulled the yoke fully back: the autopilot dropped out ("Autopilot disconnected. Stick moved.") and the 737 climbed and slowed to 90 kt.

**Overlay:** a panel at the top left of the screen (clear of the controls)
shows what Vimaan hears *while you talk* (Vosk), then what it heard (HEARD),
what it will do (ACTION), and how sure the model was (CONF: a bar with a mark
at 55%, the line below which Vimaan does nothing and asks you to repeat;
green above it, amber below). The tag at the top left says what happened:
DONE, CAUTION (a safety hold: what to say and a countdown to when it
expires), WHICH?, REPEAT, REFUSED, WORKING (a switch stepping or an engine
starting), NOT HEARD, NO RESPONSE; next to it, KEY or WAKE says how the
command started. A running checklist shows its items as they are read, the
one being offered boxed. Under the panel, your last three commands stay for
90 s, newest first, dimming as they age; then the panel goes. When idle (or
pinned) the top line shows the wake word, callouts and checklist suggestions
when they are on, and the phase of flight.

Click **PIN** to keep it up, **OFF** to hide it. It's an ordinary X-Plane
window: drag it or pop it out to another monitor. Bind **Vimaan: overlay auto
/ pinned / off** (command `vimaan/toggle_overlay`) to cycle modes (and to bring
it back after OFF), or set `VIMAAN_OVERLAY=pinned|off` before launch. Drawn
with ImGui (bundled with XPPython3) in B612 Mono, the cockpit-display font
X-Plane ships, falling back to X-Plane's own text if ImGui can't load; the
log report shows which, and the worst draw time per frame.

**Questions (Tier 4).** Hold **Shift+Z** (or bind **Vimaan: ask a question (hold)** to a button) to ask: whatever is said on it is only answered, never acted on. A command said there gets "I can't answer that". Questions are decoded with their own word list (`question_words.txt`); the talk key keeps the command word list, which holds only the few question words it always had, plus "what's" (#126): more of them made commands worse ("flight level" heard as "light level").

- On the talk key a question works too, as long as Vosk hears how it starts (is, are, what, what's or how, the question words in the command grammar, or "r the" / "our the" for "are the"): it is decoded again with the question words and answered, or refused with "I can't answer that". It is never acted on. A question whose first word went unheard can't be told from the command ("is the autopilot off" heard as "the autopilot off" switches it off), so for yes/no questions use Shift+Z, or ask without on/off: "autopilot status", "landing lights status".
- A reading named on its own is answered, never acted on: "heading", "what the heading", "say altitude", "what are squawk". Switch names on their own ("flaps", "gear") still ask which way.
- The questions are read by a question model of their own (`q2`, installed with `install_plugin.py --question-model q2`) beside the command model (v28), so they never change how commands are read. On the talk key it answers only what the command model would not do ("landing lights status" is not "landing lights on"); a system named alone ("flaps") still asks which way. Without a question model only those bare readings are answered.
- What you can ask, and how it answers (each answer names what it answers):

| Ask | Answer |
| --- | --- |
| what's our altitude / heading / airspeed / ground speed / vertical speed / mach | "Altitude 7400 feet", "Heading two seven zero", "Descending 1200 feet per minute", "Mach point seven eight" |
| how high above the ground are we | "1250 feet above the ground" (every aircraft, the Baron too) |
| what's the wind / outside temperature | "Wind two seven zero at 35 knots", "Outside air temperature minus 5 degrees Celsius" |
| what's the altimeter | "Altimeter two niner niner two", "Q N H one zero one three" (737/A330 set to hPa), "Altimeter standard" |
| how much fuel do we have / how long will our fuel last | "Fuel 23000 pounds" (Baron gallons, King Air and 737 pounds, A330 kg); "About 2 hours 10 minutes of fuel at this fuel flow" |
| what's the N1 / RPM / torque / ITT / EGT / oil pressure / fuel flow, engine status, is engine two running | "N1 85 percent on both engines"; only the readings this kind of engine shows |
| what's com one / nav two standby / the course on nav two / our squawk | "COM 1 one two one decimal niner, standby one three two decimal four five", "Squawk four two one seven, transponder altitude" |
| is the autopilot on, autopilot status, what altitude is set | "Autopilot on, heading two seven zero, altitude hold, altitude set 8000 feet", "Altitude set 8000 feet" |
| are the landing lights on, is the gear down, where are the flaps, is the parking brake set, what's the auto brake set to | "Landing lights on", "Gear down", "Flaps 15", "This aircraft has no auto brake" |
| how far to the next waypoint | "Next waypoint 12 miles, 4 minutes", or "No waypoint set" |
| what time is it / the local time, status report | "Time one four three five Zulu"; "Altitude 8400 feet, heading two seven zero, airspeed 250 knots, autopilot on" |

**"To" and "two":** they sound the same, so avoid "to" before a value. Say "altitude one thousand" and "heading zero one zero". When both readings of a heading, altitude or flight level are valid and differ, Vimaan changes nothing and asks which you meant (overlay: WHICH?). You can answer with the number alone ("one thousand", "zero two zero"). It is used only if it is one of the two values offered and you reply within 12 seconds. Any other number on its own is answered with "Say the full command" or "Say it with the word heading", and nothing changes. Heading and flight level given as all three digits ("two seven zero") are taken as digits, which means "heading to seven zero" can still set 270.

A frequency, auto brake setting or squawk that is impossible as heard, but valid with one "two" read as "to", is asked about instead of refused. For example, "set com one standby to one two two decimal eight" heard as "... standby two one two two decimal eight" (212.28) gets "Did you mean COM 1 standby one two two decimal eight? Say confirm, or cancel." "Confirm" (or "override") sets it, and so does saying the command again; "cancel" or any other command drops it. The aircraft check still applies (no auto brake on the Baron), and so do the safety holds: an emergency squawk asked about this way is then held for its own confirmation.

**Baron autopilot:** HDG follows the heading bug, so a voice heading turns the aircraft once HDG is on. ALT holds the altitude you are at, and pressing it replaces the selected altitude with the current one. A voice altitude is only a number on the display until there is a mode that climbs or descends to it.

**Climbs and descents (Tier 1):** "descend at one thousand five hundred" engages V/S, sets the rate, and has the autopilot level off at the selected altitude ("Descend 1500 feet per minute, to 3000"). Where the aircraft can arm altitude capture, Vimaan arms it (if the aircraft hasn't already). Where it can't, Vimaan can level off for you: bind **Vimaan: altitude capture by Vimaan on/off** (`vimaan/toggle_capture`), or set `VIMAAN_CAPTURE=1` before launch. It presses altitude hold just before the target and stands down if you change mode, move the target, or say "cancel". Otherwise the read-back says to say "altitude hold" at the target.

**Target vs aircraft:** commands other than modes and climbs set targets and don't engage autopilot modes. `aircraft_state` events record modes, actual heading and altitude, and COM values when a target or radio is set and 10 s and 30 s later; `autopilot_state_change` records changes Vimaan didn't make. The log report shows both.

**Autopilot disconnects:** when the autopilot drops and Vimaan didn't do it, Vimaan says so with the likely cause: "Autopilot disconnected. Stick moved." (pilot stick input in the last 4 s), "…by a switch or button." (an autopilot-off command from a key, joystick button or cockpit click), "…Overspeed." (above the aircraft's Vne / Vmo or Mmo: Airbus high-speed protection takes the autopilot), "…The autopilot has no power.", "…Autopilot failure.", or just "Autopilot disconnected." It stays quiet when you asked Vimaan for "autopilot off", during the probe, and for 10 s after a flight or aircraft loads. A drop seconds after Vimaan turned the autopilot on is called out: Vimaan's "autopilot on" fires the same toggle as "off", so each command Vimaan fires is logged with what it meant (`meant`: on or off), and only an "off" counts as Vimaan's doing. Each one is logged as `autopilot_disconnect` with the stick peak, the commands seen, power and fail flags and the joystick null zone; the null zone is also logged per aircraft as `joystick`. A null zone of 0% lets a resting stick fly the aircraft (and, on airliners, take the autopilot off): 10–15% is usual.

**Autopilot pitch not working (X-Plane's trim-only altitude hold):** after the SF50 has flown on its autopilot, X-Plane's airliner autopilot (the 737 and MD-82) and the A330's can hold altitude on trim alone until X-Plane restarts: the elevator servo (`sim/joystick/servo_pitch_ratio`) reads 0 and the jet zooms, porpoises or sinks. When one of them is on altitude hold with that servo at exactly 0 for 3 s, Vimaan says "Caution: autopilot pitch isn't working. Watch your altitude, and restart X-Plane." once per altitude hold, and logs `autopilot_trim_only` (`vimaan_nlu/disconnect.py`, `TrimOnlyWatch`). Restarting X-Plane clears it; reloading the jet doesn't. Details: [AIRCRAFT_PROFILES.md](AIRCRAFT_PROFILES.md), "X-Plane's trim-only altitude hold".

**Push-to-talk on a yoke button:** Settings → Joystick → search `vimaan` →
bind **Vimaan: push to talk** (and optionally **Vimaan: run self test**).

## 4b. Probing a new aircraft

To find out which controls an aircraft honours (Tier 1), run the probe once
on the ground and once in the air. It is pilot-paced, one key press per step,
and puts everything back after each step. Key bindings, steps and what to
expect are in [AIRCRAFT_PROFILES.md](AIRCRAFT_PROFILES.md#running-the-probe).
Results land in `~/Vimaan_Logs/aircraft/` and are used from the next load of
that aircraft.

## 4c. Automated tests: the test bridge (Phase A)

With X-Plane running and Vimaan loaded, a script on this Mac can say
commands to Vimaan and read or set the sim, with no one at the controls. The
bridge is **off** unless you switch it on, and Vimaan says "Test bridge on" /
"Test bridge off" when it changes. Don't fly while it's on.

```bash
python -m simtest launch           # X-Plane through Steam (pick "X-Plane" if Steam asks)
python -m simtest fly baron        # in the air west of Portland at 6,000 ft, running (or any of the nine below)
python -m simtest bridge on        # creates ~/Vimaan_Logs/test/bridge.on
python -m simtest status           # Vimaan ready? aircraft, autopilot, altitude, speed
python -m simtest say "autopilot on"           # generated voice (macOS 'say'), through recognition
python -m simtest say --text "autopilot on"    # straight to the model: no recognition
python -m simtest say --wav ~/Vimaan_Logs/audio/20261107_203741_c0014.wav   # a real recording
python -m simtest read sim/cockpit2/autopilot/servos_on "sim/flightmodel/engine/ENGN_running[0]"
python -m simtest write sim/cockpit2/autopilot/altitude_dial_ft 5000
python -m simtest command sim/autopilot/heading            # counts as the pilot's, not Vimaan's
python -m simtest place --lat 47.45 --lon -122.31 --alt-ft 6000 --hdg 180 --kt 150
python -m simtest quit             # bridge off, then X-Plane quits
```

Flying by hand after `fly`: the autopilot is off and the throttle at idle (the
scenarios set both themselves). Set the throttle first (`write
sim/cockpit2/engine/actuators/throttle_ratio_all 0.45`), then say "autopilot
on", then "altitude hold" and a heading. "Autopilot on" alone holds whatever
pitch the aircraft had when it engaged, and said after the modes it puts them
back to pitch and roll hold; on 2026-11-30 the 737 zoomed and dived that way.
A pause (`command sim/operation/pause_toggle`) carries over into the next
`fly`, which then reports the flight still paused: toggle it again.

**The Tier 1 checklist, unattended (A2):**

```bash
python -m simtest launch
python -m simtest run tier1 baron        # or another aircraft, all, new; --text skips recognition
```

Every `run` takes one of nine aircraft: `baron`, `kingair`, `737`, `a330`,
`c172`, `sr22`, `citx`, `md82`, `sf50`; or `all`, the nine in that order, or
`new`, the last five (phase L.2's). The SF50 is last in both on purpose: once
its autopilot has flown, X-Plane may hold the 737's and MD-82's altitude on
trim alone (see "When X-Plane misbehaves" below). Scenarios: `tier1` to
`tier4`, `relative`, `checklists-air`, `checklists-ground`, `takeoff`,
`landing`, `go-around`, `restart`, `wake`. Options: `--text` (no generated
voice), `--recordings` (your voice, below), `--launch` (start X-Plane first),
`--quit` (quit it at the end), `--no-fly` (the flight already running).

Each aircraft starts in the air west of Portland (every scenery tile around
it is installed; over Seattle X-Plane stops with "Missing scenery"). 30 to 36
steps are said in a generated voice and each is checked against the sim:
values, modes, the turn to the new heading, the level-off after a V/S descent,
the autothrottle answer, altimeter, COM, the flap-speed hold, the autopilot
off without a callout, and a pilot disconnect with one. A voice that's
misunderstood is scored, then the step is redone as text so the check is about
the sim, unless Vimaan already acted on what it heard: then the sim checks
judge that (redone, a turn or climb "by" would be flown twice). Reports: `~/Vimaan_Logs/test/reports/<time>_<aircraft>.json`.
`python -m simtest screenshot` shows what has the sim paused, if it stops.

**The Tier 2 checklist (radios and transponder):**

```bash
python -m simtest run tier2 baron        # or another aircraft, all, new
```

The same start, with the autopilot flying (and the jets' thrust managed),
then: COM 1 standby and flip, COM 2 standby, NAV 1 110.50 and course 090,
NAV 2 standby, flip and course 180, squawk 4217, 0120 and 1200, an emergency
squawk held and cancelled, then the transponder: alt, standby, ident refused
in standby, on, ident, off (refused on the 737 and A330, which have none),
and alt again. The transponder is checked the way each aircraft shows it:
X-Plane's mode on the Baron and King Air, the selector position on the 737,
TA or TA/RA on the A330. It needs a model that knows Tier 2 (v20 or later; v25 passed the gate)
and refuses to start on an older one.

**The Tier 3 checklist (switches):**

```bash
python -m simtest run tier3 baron        # or another aircraft, all, new
```

The same start, then lights (beacon, landing, strobes, nav, taxi off, and
logo and strobes auto where the aircraft has them), cabin signs, yaw damper,
anti-ice (pitot / probe and window heat, wing and engine anti-ice, prop heat),
avionics, fuel pumps on, and on the 737 and A330 speed brake armed and stowed
and the autobrake set and off. Every switch is checked the way its aircraft
shows it: the 737's own switch positions, the A330's buttons, the King Air's
selectors, X-Plane's values on the Baron. A switch the aircraft lacks must be
refused ("This aircraft has no auto brake"), and generator, fuel pumps or
probe heat off in the air must be held for confirmation, then cancelled:
nothing is switched off for real (the A330's probe heat has no off, so there
the repeat confirms it and Vimaan asks "on or auto?"). 28 steps on the Baron,
31 on the King Air, 34 on the 737, 36 on the A330 (C172 26, SR22 27,
Citation X 32, MD-82 35, SF50 27). It needs a model that knows Tier 3 (v26 or later).

**The Tier 4 checklist (questions):**

```bash
python -m simtest run tier4 baron --text   # or another aircraft, all, new
```

The same start, landing lights on, then every question family asked on the
question key (as Shift+Z): altitude, airspeed, heading, vertical speed,
ground speed, wind, outside temperature, altimeter, height above ground, the
phase of flight (checked against Vimaan's tracker; q2 or later), Mach on the
jets, fuel, endurance, oil pressure and what the engine kind shows
(manifold pressure; torque and N1; E G T and N1), COM 1 and its standby, NAV
1, the squawk, autopilot status, altitude set and heading bug, landing
lights, gear, flaps, next waypoint, time and status. Each answer is checked
against the sim read just before the question and just after the answer (it
passes on either: the 737's EGT moved 9 °C between the answer and the read
after it): the numbers it says, within what moves in that time (60 ft, 5 kt, 3°, 1 °C, ...), in the cockpit's units from the
2026-11-16 probe (fuel in gallons on the Baron, pounds on the King Air and
737, kilograms on the A330; the altimeter in inches or hPa as the 737's and
A330's selectors show). No question may write to or command the sim. Then
"gear down" and "autopilot off" on the question key must be refused ("I
can't answer that") with nothing changed, and on the talk key "landing lights
status" and "what's our altitude" must be answered. 35 steps on the Baron, 36
on the King Air, 39 on the 737, 40 on the A330 (C172 and SR22 35, Citation X
and SF50 38, MD-82 40). It needs the question model (q2, which knows the
phase question) installed beside the command model. `--text` sends the
questions as text; without it a generated voice says them through the
question grammar.

**Your own voice, recorded once:**

```bash
python -m simtest record relative all          # Enter starts, Enter stops, per phrase
python -m simtest run relative all --recordings ~/Vimaan_Logs/recordings/relative-<date>
```

`record` shows each phrase the checklist says, once each (24 for `relative
all`), and saves your take as 16 kHz mono WAV through the plugin's own
recorder and pre-roll. The microphone is the system's input, so choose the one
you fly with. At the prompt, `r` redoes the one before, `s` skips, `q` stops;
run it again with `--out <folder>` to go on. A take with nothing in it (under
0.4 s, or silent) is asked for again. Nothing about how Vimaan hears it is
shown while you record.

`run --recordings` plays your takes through the bridge in place of generated
speech, and the report counts how many Vimaan understood. A misheard take is
then sent as text, so the rest of the checklist still tests the sim, unless
Vimaan acted on it as heard (the step's line says so): then the sim checks
judge what it did. A phrase
not recorded is sent as text too. The recordings stay in `~/Vimaan_Logs`: they
measure, nothing is trained on them.

The checklists record the same way. `record checklists-ground all` is eight
phrases: the six checklist names, then "confirm" and "cancel", which answer
the offers. `checklists-air` adds Tier 1's hands-off phrases. The generated
voice's "after ... checklist" was heard as "to" or "two" every time (L.4.6),
so these recordings show whether a real voice is heard better.

```bash
python -m simtest record checklists-ground all
python -m simtest run checklists-ground all --recordings latest --launch --quit
```

`--recordings latest` takes your newest recordings for that checklist (any
`--out` folder). `--launch` starts X-Plane first if it isn't up (Steam may
still ask for the launch option), and `--quit` closes it at the end.

**Relative commands (phase L.1):**

```bash
python -m simtest run relative baron --text   # or another aircraft, all, new
```

The same start, heading 180. Each relative command is checked against the
target it should give from what the steps before set up:

- **Turns:** "turn left twenty degrees" (bug 160, from the heading flown),
  then "come right thirty degrees" (190). Each waits for the aircraft to
  settle within 2°.
- **Heading or turn:** "turn right one two zero" must ask "Heading one two
  zero or …", with nothing set. It is answered "one two zero" (always one of
  the two offered).
- **Compass:** "turn south".
- **Climb:** "climb another thousand" sets the altitude held + 1,000 (to 100
  ft). That is where altitude hold caught the aircraft after the air start,
  often 100–500 ft from the start altitude. The bug moves and the aircraft
  stays: nothing climbs. The Baron and King Air have no autothrottle, and a
  V/S climb with no one on the throttle stalled them both (2026-11-20).
- **Altitude or change:** "descend two thousand feet" must ask "Altitude 2000
  or …", with nothing written. It is answered "two thousand".
- **Down:** "down five hundred feet" sets the altitude held − 500. A 1,500
  fpm V/S descent then levels at the bug, as in Tier 1.
- **Speed:** on the jets the bug goes 250 → 260 → 240, and a change in Mach is
  refused. On the pistons "speed up ten knots" sets the airspeed + 10, within
  6 kt.

It needs a command model that knows relative commands (v27 or later).

**Flights: takeoff, landing, go-around (Phase F.3):**

```bash
python -m simtest run takeoff baron --text     # any aircraft, all, or new (the L.2 five)
python -m simtest run landing baron --text
python -m simtest run go-around baron --text
python -m simtest run restart baron --text     # shut down both, start both, take off
```

Whole flights at Portland, runway 10R, so the phase of flight and the speed
margins are recorded on real takeoffs and landings (the tier checklists only
fly in the air). Every step checks the phase Vimaan's tracker shows.

- **Takeoff:** on the runway, engines running, parked. "gear up" is held on
  the ground (cancelled); altitude 4,000 and heading 103 set; jets set
  takeoff flaps; "parking brake off"; takeoff thrust. "parking brake on" at
  speed is held (cancelled), and on the jets "extend the speed brakes" on
  the takeoff roll ("Confirm speed brake, takeoff roll", cancelled). At Vr the runner pulls the stick until the nose
  is up and lets go; "autopilot on" and a 1,500 fpm climb straight after;
  "gear up" from 200 ft; then climb thrust at once: jets the autothrottle
  and speed 210, flaps up from 190 (737) or 200 kt (A330); the Baron and
  King Air hold 120 and 140 kt on the runner's throttle. Phases: parked,
  taxi (the first 40 kt), takeoff roll, initial climb, climb, cruise at
  4,000 ft.
- **Landing:** from an 8 nm final (X-Plane starts it about 1,500 ft up,
  gear and flaps up, autopilot off). Autopilot on, altitude hold, heading
  103, the 10R ILS (110.50, course 103), approach mode; on the glideslope,
  gear down, landing flaps and the final speed. In the approach phase
  "gear up" is held ("Confirm gear up, on approach", cancelled; said once
  the approach is steady, 10 s in the approach phase and descending: the SF50
  porpoises for a minute after full flaps, its phase a climb at the peaks,
  where gear up is a go-around and allowed), and on the jets, once below their clean stall speed + 8 kt,
  "flaps up" ("Confirm flaps up, slow", cancelled). Thrust idle at 50 ft
  (jets: autothrottle off first). The aircraft without an autothrottle stop
  their throttle hold at 100 ft and leave the throttle where it is: holding
  the speed there, the King Air added power once its autopilot left the
  approach for a pitch hold at 60 ft, and climbed back to 206 ft. On the
  ground: thrust idle, the parking brake partly on, autopilot off.
  Phases: approach, landing (the last 100 ft), rollout, taxi, parked.
- **Go-around:** the same approach to 500 ft, then full thrust and a
  1,500 fpm climb to 3,000 ft, gear up, flaps one step up (the pistons then
  hold their climb speed). Phases: approach, go-around, climb, cruise.
- **Restart:** on the runway, "shut down both engines" ("the engine" on a
  single), then "start both engines", then the takeoff (A3's engines-off
  start, started warm: a cold aircraft's switches are its own procedure,
  which "start engine" doesn't do). It passes on all nine aircraft: the
  Baron, C172 and SR22 on their starters; the King Air with its igniters on
  while it cranks; a jet with no starting air has Vimaan start its APU first
  ("No starting air. Starting the A P U first." … "A P U running"), open its
  bleed, then the engines; the A330 starts through its engine mode selector
  (IGN/START) and masters, its engine control doing the rest. On the 737 the
  APU's air doesn't reach the right duct: for engine 2 Vimaan turns the packs
  off (its right isolation valve opens), as its autostart does, and back on
  once the engines run. The Citation X, MD-82 and SF50 have start steps of
  their own (#103; [AIRCRAFT_PROFILES.md](AIRCRAFT_PROFILES.md), "Per-aircraft
  start steps"). The jets' step allows 4 minutes. Every flight that ends in
  the air turns back west (heading 283): left flying east, it leaves the
  installed scenery and X-Plane pauses under a dialog only a click closes.

What the runner does as the pilot: the thrust levers, the stick for the
rotation, the throttle on the Baron and King Air (held on an airspeed, as
they have no autothrottle) and the brakes. At the end of a flight, or if it
stops, the throttle hold stops and the stick is centred.

**The five L.2 aircraft (C172, SR22, Citation X, MD-82, SF50; 2026-11-22).**
What flying them added to the runner:

- **The rudder.** With no one on it, the C172 at full power swung 55° left in
  6 s and left the runway before 20 kt (no wind; a single's torque and
  slipstream). The runner now holds the centreline with the rudder from
  takeoff thrust to a second after liftoff, and the runway heading on the
  rollout, straight through X-Plane's web API about ten times a second
  (Vimaan's bridge is too slow). On the rollout it steers with the brakes
  too, more on the side to turn towards (X-Plane's added braking, as the
  toe brakes follow the pedals every frame): at full rudder below about
  50 kt the King Air swung 19° and the SR22 (a castering nosewheel) 15°.
  X-Plane keeps the added braking on seven of the nine; on the C172, SR22
  and SF50 it is reset, and the rudder steers alone there. The Baron and
  King Air are the exception (2026-12-02): under the parking brake at 0.4
  and the added brakes they went off the runway (from 60 kt the King Air
  spun round, twice), and their added brakes don't steer as toe brakes do.
  They roll out on the parking brake at 0.2 with the rudder alone
  (`Plane.rollout_park`): 0.5° at worst from 60 kt, and in six landings
  0.3° (Baron) and 5.3° (King Air). Each roll's steering is kept tick by
  tick in the report (`steering`), so a swing shows when and with what.
  Checks: the takeoff roll within 15 m of the centreline (worst 9.6 m, the
  C172), the rollout within 10° of the heading.
- **Climb rates each aircraft can hold:** C172 500 fpm, SR22 700, SF50 1,000,
  the rest 1,500 (at 1,500 the C172 stalled off its autopilot at 650 ft).
  The level-off waits scale with the rate.
- **The approach starts in the air** on the extended centreline at the
  approach speed: 8 nm out, 1,500 ft above the field (SR22 2,500 ft, as it
  dives at any low slow start; Citation X and MD-82 14 nm out, as they climb
  out of the start and must level under the glideslope). X-Plane's own final
  start left the SR22 diving at 4,700 fpm and the Citation X climbing at
  1,500 fpm. The first four keep X-Plane's start.
- **Before "approach mode":** level; 5 s after tuning the ILS for the needles
  (the C172's S-Tec 55 never armed the glideslope when "approach" came right
  after the tuning; Vimaan itself now waits too: "approach" within 5 s of an
  ILS frequency being tuned, by Vimaan or by hand, says "Arming approach in
  N seconds" and presses it then, unless it came on meanwhile; a VOR has no
  glideslope and doesn't wait); the SR22's and SF50's Garmin HSI switched to NAV 1 (it
  starts on GPS); the MD-82 waits 15 s after loading and sets its gear, flaps
  28 and 145 kt before the glideslope (flaps out on the glideslope ballooned
  it).
- **Landing flaps:** the C172 and SR22 fly the coupled ILS with one notch;
  the MD-82 lands on flaps 28 (40 ballooned it twice). Approach speeds are
  under the full-flap limit in each .acf.
- **A failed approach or landing turns back west, level,** so a runaway can't
  fly out of the installed scenery (the Citation X once climbed to 20,000 ft
  and X-Plane paused under "Missing scenery").

Known limits: the SF50's landing on the runner's throttle hold can porpoise
on the glideslope (it passed once and crashed once on the swings); the
MD-82's autopilot swings after an air start; 14 nm out the jets start about
470 ft above the West Hills (the MD-82 once sank to 222 ft above them).
The restart flight first ran on the C172 and SR22 only; the Citation X, MD-82
and SF50 starts were profiled the same day (#103), and it now passes on all
nine (Restart, above).

**The A330's ILS receivers start switched off.** Its NAV 1 and 2 are its
ILS receivers (its VOR displays read NAV 3 and 4) and an air or final start
leaves them off, so "tune nav one" reached nothing and LOC and G/S stayed
armed. Vimaan now switches a NAV radio on when it tunes one ("NAV 1 on, set
to …"); with them on, the A330 captured both, flared itself and landed.

**Checklists (Phase L.4.6):**

```bash
python -m simtest run checklists-ground all    # on the runway, engines running
python -m simtest run checklists-air all       # Tier 1's air start, hands off
```

The runner says the checklist's name, then follows it in Vimaan's events
(`checklist_item`, `checklist_offer`, `checklist_end`) and answers each
offer as a pilot would: "confirm", "cancel", or nothing (the offer runs out
after 12 s). Then it checks:

- each offer settled as it was answered (confirmed: set; else open);
- what is left open is exactly the wrong items it couldn't offer and the
  offers not set, and Vimaan says that summary ("... complete", or "...
  done, 2 items open: ...");
- the gear, flaps, parking brake, speed brakes and engines it set, read
  from the sim itself;
- asked again, every item it set last time reads right ("checked").

Nothing is listed aircraft by aircraft: what each run must show follows
from what Vimaan offered and how it was answered.

- **On the runway:**
  - before takeoff and then after landing (which undoes it), each with
    every offer confirmed and asked again;
  - the approach, with the landing lights declined and the auto brake not
    answered;
  - after takeoff, where "Raise the gear?" confirmed is held by the gear-up
    rule, the hold cancelled and the gear checked still down;
  - before landing, stopped by "cancel" said straight after its name;
  - the shutdown, engines and all, then asked again (the beacon is offered
    once the engines are off).
- **In the air:**
  - after takeoff, the approach and before landing, every offer confirmed;
    the last two asked again;
  - the gear comes down only 10 kt or more below its limit speed (the
    .acf's Vle), else its offer is declined;
  - after takeoff stopped by "cancel".

It needs a command model that knows the checklists (v28).

**The wake word (Phase L.5.3):**

```bash
python -m simtest run wake all                       # generated voice
python -m simtest record wake all                    # your voice: 21 phrases
python -m simtest run wake all --recordings latest --launch --quit
```

Each step is heard on the open microphone, as the wake word listens: the
bridge's `hear` hands the plugin a WAV, and its worker feeds it to the wake
word's spotter. A wake taken answers as a `say` does; nothing woken answers
`"woke": false` (the step's outcome `no_wake`). It is never pressed on the
talk key and never redone as text: hearing it is the test. A word heard as
another that Vimaan refuses, asking for it again ("heading one eight zero"
heard "heading one h zero", "h" being for "q n h"), is said again once by
voice, wake word and all, as a pilot would; it still counts as misheard. A
word lost, a wake word missed, an action or a hold is never said again. Every wake step's
sound gets 3 s of quiet before it (`simtest.voice.wake_lead`, #127): the wake
word measures its background in the 3 s before the phrase, and without the
quiet a built-in microphone hearing X-Plane through the speakers made that
background as loud as the speech, so commands were lost. How loud a room can
be is measured offline instead, not by this scenario. Tier 1's air start,
hands off, then:

- **In one breath:** a heading, an altitude and the landing lights. **After
  a pause** (" ... " in a phrase is a second's pause): a heading, the
  altitude back and the landing lights off. Each must set what it says.
- **The wake word alone:** `no_command`, nothing done.
- **Talk without it:** command words ("autopilot on, heading mode, gear
  down"), a radio call, "copilot, check the flaps for me" ("copilot" alone)
  and chat. None may wake.
- **A question after it:** answered, nothing done.

`record wake all` asks for 21 phrases: the 15 heard on the open mic, and
Tier 1's hands-off phrases (said on the talk key). Say " ... " as a pause of
about a second. It needs the wake word on (L.5.2 or later installed, with
the offline recogniser).

A flight that misses the glideslope turns back west and holds its altitude,
and the rest of it isn't run: flying on east, it leaves the installed
scenery (east of about 122° W), where X-Plane pauses under a "Missing
scenery" dialog that only a click closes and the bridge stops answering.

Recorded flights from these runs replay through the tracker as test
fixtures (`tests/fixtures/flights/`, `tests/test_flight_replays.py`).

Two clicks remain until they're switched off once: Steam's launch-option
question (set a default for X-Plane 12 in Steam), and X-Plane's "Quit the
simulator?" (tick "Don't ask again").

**When X-Plane misbehaves (learned 2026-11-21/22):**
- At the main menu X-Plane has no datarefs yet and its `Log.txt` stops at
  the scenery list. That is normal, not a hang: both fill in when a flight
  loads.
- X-Plane 12.4.4 sometimes crashes while loading the first flight of a
  session, inside its own object reader. The runner recovers by itself: it
  waits for X-Plane to go, closes only the crash reporter, opens X-Plane
  again and retries (three tries). Every crash is logged in
  `~/Vimaan_Logs/test/xplane_crashes.jsonl`, with the crash dump and whether
  Vimaan was installed.
- Never force-close X-Plane to "unstick" it. A force-close counts as a crash,
  and the next start waits on X-Plane's recovery prompt.
- Quit X-Plane before restarting the Mac. Otherwise macOS reopens it at
  login before Steam, and it stops at "X-Plane must be restarted through
  Steam". `simtest launch` reads that from the log and says so.
- `simtest launch` keeps the display awake while X-Plane runs. A sleeping
  display, or a window that's off screen, slows X-Plane to a crawl.
- **The 737 or MD-82 zooms or porpoises, or the A330 sinks, on altitude
  hold (found 2026-11-28; the A330 2026-12-01).** After the SF50 has flown on
  its autopilot, X-Plane's airliner autopilot (preconfigured type 1: the 737
  and MD-82) and the A330's (type 12) can hold altitude on trim alone until
  X-Plane restarts; the elevator servo reads 0. It is X-Plane's state, not
  Vimaan's, so the runner reports it instead of failing Vimaan for it: after
  each step it looks for one of those autopilots on altitude hold with
  `sim/joystick/servo_pitch_ratio` at exactly 0, twice a second apart, and
  from then on every failed sim check carries `xplane_state`
  (`simtest/scenario.py`, `XPLANE_TRIM_ONLY`). A 737, A330 or MD-82 run also
  warns at the start if the SF50's autopilot flew earlier in the same X-Plane
  session. Restart X-Plane for a clean run; that is why the SF50
  is last in `all` and `new`.

A said command answers when it's done and its read-backs are checked: what
was heard and understood, the outcome, Vimaan's replies, what was sent to
X-Plane, and the checks. It shows in the overlay and the Flights tab like a
spoken one (push-to-talk source `test`).

Generated voices are recognised like a real one, mistakes included. To see
which voices Vosk hears correctly, without X-Plane:

```bash
python -m simtest voices "descend at one thousand five hundred feet per minute" "mach point seven eight"
```

On ten Tier 1 phrases, Daniel (the default) was heard right 9 times out of 10,
Samantha, Karen and Moira 7, Fred 4 and Ralph 3. Use `--text` when a check is
about what the sim does, not what was heard.

How it works: requests are files in `~/Vimaan_Logs/test/inbox/`, results in
`test/outbox/` (`ML/vimaan_nlu/sim_bridge.py` documents the format). The
plugin looks four times a second, only for the switch file while the bridge
is off.

## 5. Reading what happened

**In the browser:** `python -m dashboard`, open http://127.0.0.1:8765/?tab=flights.
Every session is listed, the newest is followed live, and each command can be
replayed from its recording. See [dashboard/README.md](../dashboard/README.md#flights-what-happened-in-the-sim).

**In the terminal:**

```bash
python scripts/vimaan_log_report.py          # newest session
python scripts/vimaan_log_report.py --list
```

The report shows how the session ended (clean stop vs **crash**), startup and
per-stage latency (p50/p95/max), every command with its transcript, intent,
slots and outcome, and every problem: errors with tracebacks, slow stages,
sim stalls, failed dataref writes, and post-command verifications that didn't
match. Two performance sections answer "does Vimaan slow the game?":

- **Game performance**: X-Plane's frame rate and frame times per minute
  (median, p95, worst, frames over 50 and 100 ms), and the same for the frames
  from each key press to done, next to the whole flight's.
- **Mac usage**, sampled every 15 s by the voice worker (outside X-Plane):
  CPU (% of one core) and memory of X-Plane and of the worker, GPU
  utilisation and memory, macOS's free-memory level, swap and load.
  `--usage-every 0` on the worker turns it off.
- **Flight phases** (Phase F.1, observe only): the phase of flight as it
  changed (parked, taxi, takeoff roll, initial climb, climb, cruise,
  descent, approach, landing, go-around, rollout), with height, speeds, gear
  and flaps at each change, the time spent in each, and whether the
  recorded samples replay to the same phases through today's tracker
  (`vimaan_nlu/flight_phase.py`; where they don't, when and how: "t=193s
  approach -> descent"). The aircraft is sampled once a second and
  recorded in the events file (`flight`), not the log, from the sixth second
  after a load on (an air start's airspeed reads 0 for a couple of seconds). With it, the speed
  margins (Phase F.2, `vimaan_nlu/envelope.py`): the lowest margin to the
  stall, flap, gear, Vne and Mmo limits in each phase, and every stretch
  beyond one; and with callouts switched on (Phase F.4,
  `vimaan/toggle_callouts`), each callout said and when it was first said.
  The dashboard's Flights tab shows the phase changes and callouts in the
  timeline ("Phases of flight" hides them) and the route of phases.

Raw files in `~/Vimaan_Logs/` per session:

| File | Contents |
| --- | --- |
| `vimaan_<ts>.log` | human-readable log (also mirrored into XPPython3's log) |
| `vimaan_<ts>.events.jsonl` | one JSON event per line; `grep c0007` follows one command end to end |
| `vimaan_<ts>.faults.log` | native-crash stack traces and hang dumps (empty is good) |

X-Plane's own logs, for crashes outside Python: `<X-Plane 12>/Log.txt` and
`<X-Plane 12>/XPPython3Log.txt`.

### What the telemetry catches

| Symptom | Event | Notes |
| --- | --- | --- |
| Plugin crashed X-Plane | no `plugin_stop`; stack in `faults.log` | `faulthandler` writes every thread's stack on SIGSEGV/SIGABRT |
| X-Plane froze | `faults.log` hang dump | the main thread hasn't called back for 30 s |
| Sim hitched / stalled | `sim_stall`, `main_thread_overrun` | >2 s between frames we saw; >20 ms spent in our callback |
| Slow command | `stage` with `slow: true` | budgets: STT 3 s, NLU 150 ms, dispatch 30 ms, total 4 s |
| Wrong action | `stage nlu` (transcript, normalized text, intent, slots, confidence) → `sim_write` / `sim_command` → `verify` | |
| Mic dead/muted | `command_done outcome=silent_mic`; `rms` on the `capture` stage | `mic` on the `model_load` stage shows the input devices and which one is used |
| No mic permission | an `error` in `mic` on `model_load`, or capture with `rms` ≈ 0 | System Settings → Privacy & Security → Microphone → enable X-Plane (and Steam, if launched from Steam) |
| Game slowed | `frames` (once a minute), `frames` on `command_done` | X-Plane's own frame times, recorded by a callback that runs every frame and does nothing else |
| Mac busy | `usage` (every 15 s) | from `ps`, `ioreg` and `sysctl`, run by the worker; no admin rights needed |
| Memory | `peak_rss_mb` on `heartbeat` / `session_end` | X-Plane's whole process (scenery included, ~5 GB in flight); torch + model live in the worker process, not here |

## 6. Speech recognition

Default is `vosk` (offline, streaming, restricted to one of two grammars: the
command words on the talk key, the question words on the question key);
`google` is the online alternative. Vosk stays the default: compared with
other recognisers in G.5, every one added delay after key-up. See
[OFFLINE_STT.md](OFFLINE_STT.md); set `VIMAAN_STT_BACKEND` before launching
X-Plane. Every command's audio is saved
to `~/Vimaan_Logs/audio/` for comparing recognisers on real voices
(`VIMAAN_SAVE_AUDIO=0` turns it off).

The mic stays open while X-Plane runs, so macOS shows its mic indicator the
whole time. Each command starts with the last 300 ms of sound from before the
key went down, so the first word isn't cut off by the mic opening (~85 ms) or by
speaking as you press. Between presses the wake word listens to the open mic:
Vosk decodes it with a grammar of just "hey copilot", anything else coming out
as `[unk]` (`ML/vimaan_nlu/wake_word.py`). What it hears is kept in memory only (at most
the last 15 s) and is neither saved nor logged, unless it is the wake phrase:
then the wake is logged, and the command after it is saved and logged like a
pressed one. With the wake word off, only the newest 300 ms is kept, in
memory. `VIMAAN_MIC_PREROLL_MS=0` opens the mic on each press instead, as
before (which also turns the wake word off); another number changes the
length.
