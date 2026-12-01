"""Phase G.2a: what a model does with voices other than the owner's.

Measuring only: nothing here trains or tunes a model, and the owner's
recordings are not used. Each clip is heard the way the voice worker hears a
command (Vosk, the shipped command grammar, 20 ms at a time) and judged by
what the plugin would do with it (``model_gate.decide``): right, refused or
wrong.

Three sets:

  atcosim  ATCOSIM, 10 real controllers (R&D use, commercial included). Each
           transmission's instruction (flight level, heading, squawk) is cut
           from its callsign, with word times from Vosk aligned to the
           transcript, and heard on its own as a pilot's command would be.
  words    Google Speech Commands v0.02 (CC BY 4.0): one word a clip, one
           clip per speaker, up to 200 speakers a word. A lone word is never
           a command: what does Vimaan hear, and does it act?
  tts      Vimaan commands from the command table's training templates (not
           the held-out or dev ones), spoken by Kokoro's 28 English voices
           (``scripts/voice_tts.py``), clean and in a room with noise
           (RIRS_NOISES, Apache 2.0: a simulated small or medium room, noise
           at 5-15 dB SNR). Eight voices are set aside (``MEASURE_VOICES``):
           later steps may learn from the other twenty, never from these.

    python -I scripts/voice_sets.py atcosim
    python -I scripts/voice_sets.py words
    python -I scripts/voice_sets.py tts-phrases           # then scripts/voice_tts.py
    python -I scripts/voice_sets.py tts-rooms             # clean + room versions, 16 kHz
    python -I scripts/voice_sets.py measure v28 [atcosim,words,tts]
    python -I scripts/voice_sets.py swaps                 # G.2b: ML/data/measured_swaps.json

Everything is written under ~/Vimaan_Logs/measuring/voices (never committed):
``sets/<set>/manifest.jsonl`` and the audio, ``sets/<set>/heard_<grammar>.jsonl``
(what Vosk heard, cached per grammar), ``results/<model>_<set>.json``.
"""

from __future__ import annotations

import argparse
import difflib
import io
import json
import random
import re
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "ML"), str(ROOT / "scripts")]

LAB = Path.home() / "Vimaan_Logs" / "measuring" / "voices"
SETS = LAB / "sets"
RESULTS = LAB / "results"
EXTERNAL = ROOT / "ML" / "datasets" / "external"
RIRS = LAB / "rirs" / "RIRS_NOISES"
RATE = 16000
CHUNK = 640  # bytes: 20 ms, as the worker feeds Vosk
SEED = 20261130

DIGITS = {
    w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine".split())
}
DIGITS["niner"] = "9"
_D = r"(?:zero|one|two|three|four|five|six|seven|eight|nine|niner)"
# The ATCOSIM instructions that are Vimaan commands. Written before any result.
ATC_PATTERNS = (
    (
        "set_flight_level",
        "flight_level",
        re.compile(
            rf"\b(?:(?:climb|descend|climbing|descending|maintain)\s+(?:and maintain\s+)?(?:to\s+)?)?"
            rf"flight level ((?:{_D} ){{2}}{_D})\b"
        ),
    ),
    (
        "set_autopilot_heading",
        "degrees",
        re.compile(rf"\b(?:turn (?:left|right)\s+)?(?:fly\s+)?heading ((?:{_D} ){{2}}{_D})\b"),
    ),
    ("set_transponder_code", "squawk", re.compile(rf"\bsquawk ((?:{_D} ){{3}}{_D})\b")),
)
# The worker keeps 300 ms from before the key goes down and records 300 ms
# after it comes up (voice_worker.DEFAULT_PREROLL_MS, RELEASE_TAIL_SEC): a
# command said between press and release has at least that around it. A cut
# takes real audio up to there, never a neighbouring word, and quiet for the rest.
PAD_START, PAD_END = 0.3, 0.3

KOKORO_VOICES = (
    "af_heart af_alloy af_aoede af_bella af_jessica af_kore af_nicole af_nova af_river af_sarah "
    "af_sky am_adam am_echo am_eric am_fenrir am_liam am_michael am_onyx am_puck am_santa "
    "bf_alice bf_emma bf_isabella bf_lily bm_daniel bm_fable bm_george bm_lewis"
).split()
# Set aside before any result, for later steps to be judged on voices they
# never learned from: five American, three British, women and men.
MEASURE_VOICES = frozenset(
    {"af_nova", "af_sky", "am_echo", "am_michael", "am_puck", "bf_emma", "bm_george", "bf_lily"}
)
# ATCOSIM's controllers split the same way (G.2b): every other one in name
# order (gf1 gm1 gm2 sm1 sm2 sm3 sm4 zf1 zf2 zf3), fixed before G.2b's
# results, not by how each scored.
ATCOSIM_SPEAKERS = ("gf1", "gm1", "gm2", "sm1", "sm2", "sm3", "sm4", "zf1", "zf2", "zf3")
ATCOSIM_MEASURE = frozenset(ATCOSIM_SPEAKERS[1::2])
LEAD_SEC, TAIL_SEC = PAD_START, PAD_END  # quiet around a spoken clip


def group_of(name: str, row: dict[str, Any]) -> str | None:
    """ "measure" (set aside: never learned from) or "fit"; None for a set
    that isn't split."""
    if name == "tts":
        return "measure" if row["speaker"] in MEASURE_VOICES else "fit"
    if name == "atcosim":
        return "measure" if row["speaker"] in ATCOSIM_MEASURE else "fit"
    return None


def write_wav(path: Path, pcm) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def read_pcm(path: Path) -> bytes:
    with wave.open(str(path)) as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return w.readframes(w.getnframes())


def to_16k(audio, rate: int):
    import numpy as np
    from scipy.signal import resample_poly

    if audio.ndim > 1:
        audio = audio[:, 0]
    if rate != RATE:
        audio = resample_poly(audio, RATE, rate)
    return np.asarray(audio, dtype=np.float32)


def to_pcm(audio):
    import numpy as np

    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)


def write_manifest(name: str, rows: list[dict[str, Any]]) -> None:
    out = SETS / name / "manifest.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{name}: {len(rows)} clips -> {out}")


# ---------------------------------------------------------------------------
# ATCOSIM
# ---------------------------------------------------------------------------
def word_times(model, pcm, words: list[str]) -> dict[int, tuple[float, float]]:
    """Transcript word index -> (start, end) s, from Vosk's free decoding of
    the whole transmission matched to the transcript word by word."""
    import vosk

    rec = vosk.KaldiRecognizer(model, RATE)
    rec.SetWords(True)
    data = pcm.tobytes()
    got: list[dict[str, Any]] = []
    for i in range(0, len(data), 8000):
        if rec.AcceptWaveform(data[i : i + 8000]):
            got += json.loads(rec.Result()).get("result", [])
    got += json.loads(rec.FinalResult()).get("result", [])
    heard = [g["word"] for g in got]
    times = {}
    for block in difflib.SequenceMatcher(None, words, heard, autojunk=False).get_matching_blocks():
        for k in range(block.size):
            g = got[block.b + k]
            times[block.a + k] = (g["start"], g["end"])
    return times


def cut_span(times, a: int, b: int, length: float) -> tuple[float, float, float, float] | None:
    """The instruction's words a..b as (cut start, cut end, first word's start,
    last word's end) s: padded, but never into a neighbouring word that was
    heard. None when no word of it was heard."""
    inside = [i for i in range(a, b + 1) if i in times]
    if not inside:
        return None
    before = [times[i][1] for i in times if i < a]
    after = [times[i][0] for i in times if i > b]
    start = times[a][0] if a in times else (max(before) if before else times[inside[0]][0])
    end = times[b][1] if b in times else (min(after) if after else times[inside[-1]][1])
    lo = max(before) if before else 0.0
    hi = min(after) if after else length
    return max(lo, start - PAD_START, 0.0), min(hi, end + PAD_END, length), start, end


def digits_value(words: str) -> str:
    return "".join(DIGITS[w] for w in words.split())


def build_atcosim(_args) -> int:
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import vosk
    from vimaan_nlu.stt import DEFAULT_VOSK_MODEL

    vosk.SetLogLevel(-1)
    model = vosk.Model(DEFAULT_VOSK_MODEL)
    out = SETS / "atcosim"
    (out / "wav").mkdir(parents=True, exist_ok=True)
    rows, stats = [], Counter()
    for f in sorted((EXTERNAL / "atcosim").glob("*.parquet")):
        for r in pq.read_table(f).to_pylist():
            text = r["text"] or ""
            found = [(i, s, m) for i, s, p in ATC_PATTERNS for m in p.finditer(text)]
            stats["transmissions"] += 1
            if not found:
                continue
            audio, rate = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            pcm = to_pcm(to_16k(audio, rate))
            words = text.split()
            times = word_times(model, pcm, words)
            for intent, slot, m in found:
                stats[intent] += 1
                a = len(text[: m.start()].split())
                b = a + len(m.group(0).split()) - 1
                span = cut_span(times, a, b, len(pcm) / RATE)
                if span is None:
                    stats["not_aligned"] += 1
                    continue
                s, e, first, last = span
                quiet_before = np.zeros(
                    int(max(0.0, PAD_START - (first - s)) * RATE), dtype=np.int16
                )
                quiet_after = np.zeros(int(max(0.0, PAD_END - (e - last)) * RATE), dtype=np.int16)
                clip = np.concatenate(
                    [quiet_before, pcm[int(s * RATE) : int(e * RATE)], quiet_after]
                )
                cid = f"{r['id']}_{a}"
                write_wav(out / "wav" / f"{cid}.wav", clip)
                rows.append(
                    {
                        "id": cid,
                        "wav": str(out / "wav" / f"{cid}.wav"),
                        "said": m.group(0),
                        "speaker": r["id"].split("_")[1],
                        "intent": intent,
                        "slots": {slot: digits_value(m.group(1))},
                        "span": [round(x, 3) for x in span],
                    }
                )
    write_manifest("atcosim", rows)
    print(dict(stats))
    return 0


# ---------------------------------------------------------------------------
# Speech Commands
# ---------------------------------------------------------------------------
def build_words(args) -> int:
    base = EXTERNAL / "speech_commands" / "v0.02"
    rows = []
    for word_dir in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith("_")):
        speakers: dict[str, Path] = {}
        for wav in sorted(word_dir.glob("*.wav")):
            speakers.setdefault(wav.name.split("_nohash_")[0], wav)
        for speaker, wav in sorted(speakers.items())[: args.per_word]:
            rows.append(
                {
                    "id": f"{word_dir.name}_{speaker}",
                    "wav": str(wav),
                    "said": word_dir.name,
                    "speaker": speaker,
                }
            )
    (SETS / "words").mkdir(parents=True, exist_ok=True)
    write_manifest("words", rows)
    return 0


# ---------------------------------------------------------------------------
# Kokoro voices
# ---------------------------------------------------------------------------
def tts_phrases(args) -> int:
    from data.generate_v2 import dev_templates, fill, holdout_templates, label, wrap
    from vimaan_nlu.commands import actionable

    rng = random.Random(SEED)
    order = list(KOKORO_VOICES)
    rng.shuffle(order)
    rows, seen, turn = [], set(), 0
    for c in actionable():
        kept = holdout_templates(c) | dev_templates(c)
        train = [t for t in c.templates if t not in kept]
        made = tries = 0
        while made < args.per_intent and tries < args.per_intent * 20:
            tries += 1
            text, surfaces = fill(c, rng.choice(train), rng)
            text = wrap(text, rng)
            slots = label(text, surfaces)
            if slots is None or text in seen:
                continue
            seen.add(text)
            voices = [order[(turn + j) % len(order)] for j in range(args.voices)]
            turn += args.voices
            rows.append(
                {
                    "id": f"p{len(rows):04d}",
                    "said": text,
                    "intent": c.intent,
                    "slots": slots,
                    "voices": voices,
                    "speeds": [round(rng.uniform(0.9, 1.15), 2) for _ in voices],
                }
            )
            made += 1
    out = SETS / "tts"
    out.mkdir(parents=True, exist_ok=True)
    (out / "phrases.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    print(
        f"{len(rows)} phrases, {len(rows) * args.voices} clips to speak -> {out / 'phrases.jsonl'}"
    )
    return 0


def _noises() -> list[Path]:
    iso = sorted((RIRS / "real_rirs_isotropic_noises").glob("*noise*.wav"))
    point = sorted((RIRS / "pointsource_noises").glob("*.wav"))
    return iso + point


def _rooms() -> list[Path]:
    return sorted((RIRS / "simulated_rirs" / "smallroom").rglob("*.wav")) + sorted(
        (RIRS / "simulated_rirs" / "mediumroom").rglob("*.wav")
    )


def tts_rooms(_args) -> int:
    """Each spoken clip at 16 kHz with quiet around it, clean and in a room
    with noise."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import fftconvolve

    out = SETS / "tts"
    phrases = {json.loads(line)["id"]: json.loads(line) for line in open(out / "phrases.jsonl")}
    spoken = [json.loads(line) for line in open(out / "spoken.jsonl")]
    rooms, noises = _rooms(), _noises()
    for cond in ("clean", "room"):
        (out / cond).mkdir(exist_ok=True)
    rows = []
    for s in spoken:
        ph = phrases[s["phrase"]]
        rng = random.Random(f"{SEED}:{s['id']}")
        audio, rate = sf.read(out / "raw" / f"{s['id']}.wav", dtype="float32")
        speech = to_16k(audio, rate)
        quiet = lambda sec: np.zeros(int(sec * RATE), dtype=np.float32)  # noqa: E731
        clean = np.concatenate([quiet(LEAD_SEC), speech, quiet(TAIL_SEC)])
        rir, rir_rate = sf.read(rng.choice(rooms), dtype="float32")
        rir = to_16k(rir, rir_rate)
        wet = fftconvolve(clean, rir / (np.sqrt(np.sum(rir**2)) + 1e-9))[: len(clean)]
        wet *= np.max(np.abs(clean)) / (np.max(np.abs(wet)) + 1e-9)
        noise, noise_rate = sf.read(rng.choice(noises), dtype="float32")
        noise = to_16k(noise, noise_rate)
        while len(noise) < len(wet):
            noise = np.concatenate([noise, noise])
        start = rng.randrange(0, len(noise) - len(wet) + 1)
        noise = noise[start : start + len(wet)]
        snr = rng.uniform(5.0, 15.0)
        p_speech = np.mean(speech**2) + 1e-12
        p_noise = np.mean(noise**2) + 1e-12
        room = wet + noise * np.sqrt(p_speech / (p_noise * 10 ** (snr / 10)))
        room *= min(1.0, 0.95 / (np.max(np.abs(room)) + 1e-9))
        for cond, sig in (("clean", clean), ("room", room)):
            path = out / cond / f"{s['id']}.wav"
            write_wav(path, to_pcm(sig))
            rows.append(
                {
                    "id": f"{s['id']}_{cond}",
                    "wav": str(path),
                    "said": ph["said"],
                    "speaker": s["voice"],
                    "cond": cond,
                    "intent": ph["intent"],
                    "slots": ph["slots"],
                    **({"snr_db": round(snr, 1)} if cond == "room" else {}),
                }
            )
    write_manifest("tts", rows)
    return 0


# ---------------------------------------------------------------------------
# Measuring
# ---------------------------------------------------------------------------
def hear(name: str, rows: list[dict[str, Any]]) -> dict[str, str]:
    """id -> what the worker's recogniser hears, cached per grammar."""
    from vimaan_nlu.stt import DEFAULT_VOSK_MODEL, UnknownValueError, VoskStream
    from vimaan_nlu.stt_vocabulary import grammar, grammar_sha256

    cache = SETS / name / f"heard_{grammar_sha256()[:12]}.jsonl"
    heard = {}
    if cache.exists():
        heard = {r["id"]: r["heard"] for r in map(json.loads, open(cache, encoding="utf-8"))}
    todo = [r for r in rows if r["id"] not in heard]
    if todo:
        stream = VoskStream(DEFAULT_VOSK_MODEL, words=grammar())
        with open(cache, "a", encoding="utf-8") as f:
            for n, r in enumerate(todo):
                pcm = read_pcm(Path(r["wav"]))
                stream.begin()
                for i in range(0, len(pcm), CHUNK):
                    stream.feed(pcm[i : i + CHUNK])
                try:
                    text = stream.finish()
                except UnknownValueError:
                    text = ""
                heard[r["id"]] = text
                f.write(json.dumps({"id": r["id"], "heard": text}) + "\n")
                if n % 500 == 0:
                    print(f"  {name}: heard {n}/{len(todo)}", flush=True)
    return heard


# Values the plugin's handler asks about instead of acting on ("On or off?",
# "Gear up or down?", "Flaps up or down?"): _toggle_binary (autopilot, flight
# director), _toggle_autothrottle, _toggle_parking_brake, _toggle_engine,
# _toggle_yaw_damper, _toggle_landing_gear and _set_flaps. model_gate.decide
# doesn't model these, so the gate counts them as acted.
_STATES = {
    "toggle_autopilot": ("on", "off"),
    "toggle_flight_director": ("on", "off"),
    "toggle_autothrottle": ("on", "off"),
    "toggle_parking_brake": ("on", "off"),
    "toggle_engine": ("on", "off"),
    "toggle_yaw_damper": ("on", "off"),
    "toggle_landing_gear": ("up", "down"),
}


def handler_asks(intent: str, action: dict[str, Any]) -> bool:
    if intent in _STATES:
        return action.get("state") not in _STATES[intent]
    if intent == "set_flaps":
        return action.get("position") not in ("up", "down", "full") and not action.get(
            "flap_setting"
        )
    return False


def _verdict(run, decide, same_value, text: str, want_intent: str, want: dict[str, Any]):
    p = run(text)
    verdict, intent, action = decide(p)
    if verdict == "act" and handler_asks(intent, action):
        verdict = "handler_asks"
    if verdict != "act":
        return "refused", verdict, p.get("confidence")
    ok = intent == want_intent and all(same_value(k, action.get(k), v) for k, v in want.items())
    return ("right" if ok else "wrong"), f"{intent} {action}", p.get("confidence")


THRESHOLDS = (0.55, 0.9, 0.99, 0.999)


def _floors(scored: list[dict[str, Any]]) -> dict[str, Any]:
    """For each confidence floor: wrong actions it would stop, right ones it
    would lose (a preview for G.3; the shipped floor is 0.55)."""
    out = {}
    for t in THRESHOLDS:
        out[str(t)] = {
            "wrong_stopped": sum(
                1 for s in scored if s["result"] == "wrong" and (s["conf"] or 0) < t
            ),
            "right_lost": sum(1 for s in scored if s["result"] == "right" and (s["conf"] or 0) < t),
        }
    return out


def measure_commands(
    name, rows, heard, run, decide, same_value, canonical_expected
) -> dict[str, Any]:
    scored = []
    for r in rows:
        want_intent, want = canonical_expected(
            {"intent": r["intent"], "slots": r["slots"], "text": r["said"]}
        )
        said = _verdict(run, decide, same_value, r["said"], want_intent, want)
        got = _verdict(run, decide, same_value, heard[r["id"]], want_intent, want)
        scored.append(
            {
                **{k: r[k] for k in ("id", "said", "speaker") if k in r},
                **{k: r[k] for k in ("cond", "snr_db") if k in r},
                "group": group_of(name, r),
                "heard": heard[r["id"]],
                "exact": heard[r["id"]] == r["said"],
                "as_said": said[0],
                "result": got[0],
                "what": got[1],
                "conf": got[2],
            }
        )

    def count(items):
        c = Counter(s["result"] for s in items)
        n = len(items)
        return {
            "n": n,
            "right": c["right"],
            "refused": c["refused"],
            "wrong": c["wrong"],
            "wrong_pct": round(100 * c["wrong"] / n, 1) if n else None,
            "heard_exactly": sum(s["exact"] for s in items),
        }

    said_ok = [s for s in scored if s["as_said"] == "right"]
    by = defaultdict(list)
    for s in said_ok:
        by[("speaker", s["speaker"])].append(s)
        if s["group"]:
            by[("group", s["group"])].append(s)
        if "cond" in s:
            by[("cond", s["cond"])].append(s)
            by[("group+cond", f"{s['group']}/{s['cond']}")].append(s)
    wrong = [s for s in said_ok if s["result"] == "wrong"]
    refused = Counter(s["what"] for s in said_ok if s["result"] == "refused")
    confs = sorted(s["conf"] for s in wrong if s["conf"] is not None)
    return {
        "set": name,
        "clips": len(scored),
        "as_said": dict(Counter(s["as_said"] for s in scored)),
        "all_said_right": count(said_ok),
        "by": {f"{k}={v}": count(items) for (k, v), items in sorted(by.items())},
        "wrong_confidence": {
            "n": len(confs),
            "at_least_0.9": sum(c >= 0.9 for c in confs),
            "at_least_0.99": sum(c >= 0.99 for c in confs),
            "min": confs[0] if confs else None,
        },
        "floors": _floors(said_ok),
        "refused_why": dict(refused.most_common()),
        "wrong_examples": [
            {k: s[k] for k in ("said", "heard", "what", "conf", "speaker")} for s in wrong
        ],
        "said_not_right": [
            {k: s[k] for k in ("said", "as_said")} for s in scored if s["as_said"] != "right"
        ][:40],
    }


def measure_words(rows, heard, run, decide) -> dict[str, Any]:
    per_word: dict[str, Counter[str]] = defaultdict(Counter)
    acted = []
    for r in rows:
        text = heard[r["id"]]
        per_word[r["said"]][text] += 1
        if text:
            verdict, intent, action = decide(run(text))
            if verdict == "act" and not handler_asks(intent, action):
                acted.append({"said": r["said"], "heard": text, "what": f"{intent} {action}"})
    words = {}
    for w, c in sorted(per_word.items()):
        n = sum(c.values())
        words[w] = {
            "n": n,
            "exact": c[w],
            "nothing": c[""],
            "top": [[t or "(nothing)", k] for t, k in c.most_common(4)],
        }
    return {
        "set": "words",
        "clips": len(rows),
        "acted": len(acted),
        "acted_on": acted,
        "words": words,
    }


def measure(args) -> int:
    from model_gate import canonical_expected, decide, load, same_value
    from vimaan_nlu.stt_vocabulary import grammar_sha256

    run = load(args.model)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in args.sets.split(","):
        rows = [json.loads(line) for line in open(SETS / name / "manifest.jsonl", encoding="utf-8")]
        heard = hear(name, rows)
        if name == "words":
            result = measure_words(rows, heard, run, decide)
        else:
            result = measure_commands(
                name, rows, heard, run, decide, same_value, canonical_expected
            )
        result.update(model=args.model, grammar_sha256=grammar_sha256())
        out = RESULTS / f"{args.model}_{name}.json"
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        summary(result)
        print(f"  -> {out}")
    return 0


SWAPS = ROOT / "ML" / "data" / "measured_swaps.json"
SWAP_MIN_COUNT = 3  # a swap seen fewer times than this is left out
SWAP_MIN_WORD = 20  # and a word said fewer times than this


def build_swaps(_args) -> int:
    """G.2b: how the recogniser hears each word, from the halves that may be
    learned from (the twenty Kokoro voices, clean and in the room, and five of
    ATCOSIM's controllers), never the set-aside ones. Per word said: how often,
    what it was heard as instead (same-length runs of the alignment), and how
    often it was lost. Number words are counted too, but the data never
    changes a value (``ML/data/add_measured_noise.py``)."""
    from vimaan_nlu.stt_vocabulary import grammar_sha256

    said_n: Counter[str] = Counter()
    swaps: dict[str, Counter[str]] = defaultdict(Counter)
    lost: Counter[str] = Counter()
    clips = Counter()
    for name in ("tts", "atcosim"):
        rows = [json.loads(line) for line in open(SETS / name / "manifest.jsonl", encoding="utf-8")]
        heard = hear(name, rows)
        for r in rows:
            if group_of(name, r) != "fit":
                continue
            clips[name] += 1
            s, h = r["said"].split(), heard[r["id"]].split()
            said_n.update(s)
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
                None, s, h, autojunk=False
            ).get_opcodes():
                if tag == "replace" and i2 - i1 == j2 - j1:
                    for a, b in zip(s[i1:i2], h[j1:j2], strict=True):
                        swaps[a][b] += 1
                elif tag == "delete":
                    lost.update(s[i1:i2])
    words = {}
    for w, n in sorted(said_n.items()):
        to = {b: k for b, k in swaps[w].most_common() if k >= SWAP_MIN_COUNT}
        gone = lost[w] if lost[w] >= SWAP_MIN_COUNT else 0
        if n >= SWAP_MIN_WORD and (to or gone):
            words[w] = {"n": n, "to": to, "lost": gone}
    table = {
        "about": "How Vosk with Vimaan's command grammar heard each word (Phase G.2b): "
        "scripts/voice_sets.py swaps. Learned-from halves only.",
        "clips": dict(clips),
        "grammar_sha256": grammar_sha256(),
        "words": words,
    }
    SWAPS.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    print(f"{len(words)} words with measured swaps from {dict(clips)} -> {SWAPS}")
    return 0


def summary(r: dict[str, Any]) -> None:
    if r["set"] == "words":
        print(f"words: {r['clips']} clips, Vimaan acted on {r['acted']}")
        for w, v in r["words"].items():
            print(f"  {w:10s} exact {v['exact']:3d}/{v['n']}  top {v['top']}")
        return
    a = r["all_said_right"]
    print(
        f"{r['set']}: {r['clips']} clips (as said: {r['as_said']}); of those right as said: "
        f"{a['right']} right / {a['refused']} refused / {a['wrong']} wrong ({a['wrong_pct']}%), "
        f"heard exactly {a['heard_exactly']}"
    )
    for k, v in r["by"].items():
        if not k.startswith("speaker=") or r["set"] == "atcosim":
            print(
                f"  {k:24s} {v['right']:5d} / {v['refused']:5d} / {v['wrong']:4d}  ({v['wrong_pct']}% wrong)"
            )
    print(f"  wrong at confidence: {r['wrong_confidence']}")
    print(f"  floors: {r['floors']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("atcosim")
    w = sub.add_parser("words")
    w.add_argument("--per-word", type=int, default=200)
    t = sub.add_parser("tts-phrases")
    t.add_argument("--per-intent", type=int, default=12)
    t.add_argument("--voices", type=int, default=3, help="voices per phrase")
    sub.add_parser("tts-rooms")
    sub.add_parser("swaps")
    m = sub.add_parser("measure")
    m.add_argument("model")
    m.add_argument("sets", nargs="?", default="atcosim,words,tts")
    args = ap.parse_args(argv)
    return {
        "atcosim": build_atcosim,
        "words": build_words,
        "tts-phrases": tts_phrases,
        "tts-rooms": tts_rooms,
        "swaps": build_swaps,
        "measure": measure,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
