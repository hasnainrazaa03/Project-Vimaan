# Speech recognition

Vimaan recognises speech **offline by default**, with
[Vosk](https://alphacephei.com/vosk/) (Kaldi). No audio leaves the machine and
no network is needed. Google Web Speech (online) is still available.

```bash
export VIMAAN_STT_BACKEND=vosk      # default
export VIMAAN_STT_BACKEND=google    # online
```

Set the variable before launching X-Plane. The worker reports which backend it
actually uses in the `model_load` event; if Vosk can't load (package or model
missing) it falls back to Google and logs a `stt_fallback` warning with the
reason.

## How it works

- **Streaming.** Audio is fed to the recogniser while you hold the key, so on
  release only the final bit is decoded: 2–5 ms, versus ~460 ms (p50) for a
  Google round trip in-sim.
- **Two grammars.** Vosk may only output the entries of a grammar, plus
  `[unk]`:
  - [`ML/vimaan_nlu/command_words.txt`](../ML/vimaan_nlu/command_words.txt)
    (313 entries on 2026-11-29) on the talk key, and for the command after
    the wake word;
  - [`ML/vimaan_nlu/question_words.txt`](../ML/vimaan_nlu/question_words.txt)
    (318) on the question key (Shift+Z), and for a question heard on the talk
    key, which is decoded again with it.

  An entry is a word, or one of a few terms held whole ("anti ice", "fuel
  pump"). Both files are generated from the commands table
  (`ML/vimaan_nlu/commands.py`) by `python scripts/build_stt_vocabulary.py`
  (`--check` exits 1 if either is out of date); a test fails if they are
  stale. Since #126 (2026-11-29) the builder keeps contractions: "what's" is
  in both grammars and "how's" in the question grammar, while "let's",
  "that's" and "i'm" are left out ("let's" crept into garbled commands).
  The command grammar keeps only the question words it always had (is, are,
  what, what's, how): more of them made commands worse ("flight level"
  heard as "light level"). Out-of-grammar speech becomes `[unk]` (dropped),
  so chatter doesn't turn into commands.
- **The wake word** ("hey copilot", phase L.5) also runs Vosk, on the open
  microphone between presses, with a grammar of just the phrase and `[unk]`
  ([`ML/vimaan_nlu/wake_word.py`](../ML/vimaan_nlu/wake_word.py)): a wake
  needs both words at 0.95 confidence or more. Said in one breath, the
  command is decoded with the phrase's words added to the grammar and the
  phrase then taken off; after a pause it is decoded alone, as on the talk
  key. It needs this backend and the mic open between presses
  (`VIMAAN_MIC_PREROLL_MS` above 0); with Google it is off. Where the
  command starts and ends is found by a speech detector, Silero VAD (MIT,
  2.2 MB, `scripts/fetch_vad_model.py`, run on the worker's torch), not by
  loudness: through a laptop's own microphone the sim's speakers made the
  background as loud as the voice or louder, and loudness lost the command.
  Without the model file it falls back to loudness (`--no-vad` forces it).

**Real voice** (first A330 flight, 33 labelled commands, replayed with
`python scripts/stt_benchmark.py`; the grammar then had about 145 words):

| Recogniser | Right command | Time after key-up |
| --- | --- | --- |
| **Vosk, command grammar** | **30 / 33** | 10 ms |
| Vosk, full vocabulary | 20 / 33 | 46 ms |
| Google | 32 / 33 | 424 ms |

Vosk's 3 misses were all safe: "AP2 on" heard as "eighty two on" (twice;
low confidence, asked to repeat) and a stray leading word on "engine two
off" (executed correctly anyway). Google's labels were the starting point
for the label file, which flatters Google slightly. The same flight found
that Vosk hears "two" as "do" (now excluded from the grammar) and that the
normalizer read "one eighty" as 81 (fixed: pilot number groups).

Measured on 108 synthetic clips (6 macOS voices × 18 commands), right intent
and slots end to end, through the v11 model:

| Recogniser | Correct | Notes |
| --- | --- | --- |
| Vosk, full vocabulary | 62 / 108 | "gear" → "you're", "set" → "that" |
| **Vosk, command grammar + `[unk]`** | **94 / 108** | default |
| Vosk, command grammar, no `[unk]` | 99 / 108 | but chatter becomes commands ("let me check the chart" → "retract start" = start engine 1) |
| Google | 49 / 108 | returns nothing on many synthetic clips; real voices are the fair test (see below) |

## Setup

The README's [quick start](../README.md#quick-start-from-a-fresh-clone) has
the whole sequence. For speech:

```bash
python scripts/fetch_vosk_model.py      # ~40 MB, SHA-256 checked -> ML/models/vosk/
python scripts/install_plugin.py --xplane "<X-Plane 12>" --model v28 --question-model q2   # ships the Vosk model too
```

Both grammar files ship inside `vimaan_nlu`. Without `--question-model` no
question model is installed. You also need `vosk` in XPPython3's Python (see
[IN_SIM_TESTING.md](IN_SIM_TESTING.md) §2 for installing packages there on
Apple Silicon).

## Saved audio and the benchmark

Each command's audio is saved to `~/Vimaan_Logs/audio/<session>_<cmd>.wav`
(16 kHz mono, ~32 KB per second, stops at 500 MB). The file name joins it to
that session's `events.jsonl`, which holds the transcript and outcome. These
recordings are how recognisers are compared on real voices ("Phase S" and
"G.5" under "Phase G" in [PHASE_PLAN.md](PHASE_PLAN.md)). Turn off with
`VIMAAN_SAVE_AUDIO=0`. What the wake word hears between presses is not
saved; the command after a wake is, like a pressed one.

Each recording starts with 300 ms from before the key went down (the mic stays
open; `VIMAAN_MIC_PREROLL_MS`, 0 = open on each press). The saved WAV includes
it, and the `capture` stage event says how much (`preroll_sec`). The
accidental-tap check (0.3 s) counts only the time the key was held.

```bash
python scripts/stt_benchmark.py --seed-labels   # Google's guess for new clips -> labels.jsonl
# review ~/Vimaan_Logs/audio/labels.jsonl: fix what was actually said
python scripts/stt_benchmark.py --backends vosk,vosk-open,google
```

## Why Vosk stays (G.5, 2026-11-21)

Phase G's recogniser comparison put offline candidates through the same
harness as Vosk, judged by the action the plugin would take with v27: the
owner's 118 clips, a held-out 57, 22 recordings, and 3,500 lone words.

| Recogniser | Owner's 118 (right / refused / wrong) | After key-up (median) |
| --- | --- | --- |
| **Vosk + command grammar** (shipped) | 88 / 28 / 2 | 1.3 ms |
| Whisper small.en | 92 / 26 / 0 | 1.4 s |
| Whisper base.en | 80 / 36 / 2 | 0.37 s |
| NVIDIA Parakeet TDT 0.6B v2 | 82 / 33 / 3 | 86 ms |
| Moonshine base | 39 / 76 / 3 | 20 ms |
| Zipformer, streaming (sherpa-onnx) | 31 / 85 / 2 | 12 ms |
| Vosk, no grammar | 53 / 54 / 11 | 2.6 ms |

Only Whisper small beat Vosk on the owner's clips, and it did worse on the
held-out set (4 wrong) and adds 1.4 s. Every other recogniser adds delay
after key-up too (the offline ones start decoding only when the key is
released), so the owner's decision was that **Vosk stays** ("I don't want
lag to increase"). Two recognisers having to agree (G.6) was measured and
not built. The full table and notes: "G.5" under "Phase G" in
[PHASE_PLAN.md](PHASE_PLAN.md).

## Other backends

| Backend | Offline | Install | Notes |
| --- | --- | --- | --- |
| `vosk` | ✅ | `vosk` + model | Default. Streaming, grammar-restricted. |
| `google` | ❌ | (included) | Free tier, rate-limited, needs internet. |
| `whisper` | ✅ | `pip install openai-whisper` | Starts after key-up; 0.3–1 s on CPU; can invent text on silence. `VIMAAN_WHISPER_MODEL` (default `base.en`). |
| `sphinx` | ✅ | `pip install pocketsphinx` | Lowest accuracy. |

Words the small Vosk model doesn't know (warned in the worker log): compounds
such as *autothrottle*, *speedbrake*, *autobrake*. New commands must use the
split forms ("auto throttle") in the grammar and have the normalizer rejoin
them.
