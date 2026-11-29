"""Spoken commands without a pilot: speech generated with macOS ``say``, as
16 kHz mono 16-bit WAV (what Vimaan's recogniser takes), and an offline check
of what Vosk hears in it, so a test only uses voices it can understand."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from .bridge import default_log_dir

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "ML") not in sys.path:
    sys.path.insert(0, str(_REPO / "ML"))

# Clear system voices on a stock macOS install ("say -v ?"). Offline, on ten
# Tier 1 phrases (2026-11-12), Vosk heard Daniel right 9/10, Samantha, Karen
# and Moira 7/10, Fred 4/10, Ralph 3/10.
DEFAULT_VOICE = "Daniel"
CANDIDATE_VOICES = ("Daniel", "Samantha", "Karen", "Moira", "Fred", "Ralph")
SAMPLE_RATE = 16_000
_VOICE_LINE = re.compile(r"^(?P<name>.+?)\s+(?P<locale>[a-z]{2}_[A-Z]{2})\s+#")
XPLANE_ML = (
    Path.home()
    / "Library/Application Support/Steam/steamapps/common/X-Plane 12"
    / "Resources/plugins/PythonPlugins/ML"
)


def available() -> bool:
    return shutil.which("say") is not None


def voices() -> list[str]:
    """Installed English voices, by the name ``say -v`` takes."""
    if not available():
        return []
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    names: list[str] = []
    for line in out.splitlines():
        m = _VOICE_LINE.match(line)
        if m and m["locale"].startswith("en_"):
            name = m["name"].split(" (")[0]
            if name not in names:
                names.append(name)
    return names


def vosk_model_path() -> Path:
    """Vimaan's Vosk model: $VIMAAN_VOSK_MODEL, this checkout, the main
    checkout (from a git worktree), or the copy installed in X-Plane."""
    from vimaan_nlu import stt

    name = Path(stt.DEFAULT_VOSK_MODEL).name
    candidates = (
        [Path(os.environ["VIMAAN_VOSK_MODEL"])] if os.environ.get("VIMAAN_VOSK_MODEL") else []
    )
    candidates.append(_REPO / "ML" / "models" / "vosk" / name)
    git = _REPO / ".git"
    if git.is_file():  # a worktree: ".git" names the main repository's git folder
        common = Path(git.read_text().split("gitdir:", 1)[1].strip()).parents[2]
        candidates.append(common / "ML" / "models" / "vosk" / name)
    candidates.append(XPLANE_ML / "models" / "vosk" / name)
    for c in candidates:
        if (c / "am").is_dir():
            return c
    raise FileNotFoundError(f"no Vosk model {name}; set VIMAAN_VOSK_MODEL")


PAUSE_MS = 1000  # " ... " in a phrase
# Quiet before the words, as after a key press. macOS say starts speaking at
# the very first sample, and Vosk then drops the first words: "is the gear
# down" was heard as "gear down", "tune com one to one two one decimal five"
# as "decimal five" (every run since 2026-11-12). With 300 ms of quiet both
# were heard whole (2026-11-27).
LEAD_MS = 300


def synthesize(
    text: str,
    voice: str = DEFAULT_VOICE,
    rate_wpm: int | None = None,
    cache_dir: Path | None = None,
) -> Path:
    """A WAV of ``text`` in ``voice`` (cached by text, voice and rate)."""
    if not available():
        raise RuntimeError("macOS 'say' is not available here")
    folder = cache_dir or default_log_dir() / "test" / "voice"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{voice}|{rate_wpm}|{LEAD_MS}|{text}".encode()).hexdigest()[:16]
    # " ... " in a phrase is a pause of a second (the wake word, then the
    # command): macOS say's own silence command.
    text = text.replace(" ... ", f" [[slnc {PAUSE_MS}]] ")
    path = folder / f"{voice.split()[0].lower()}_{key}.wav"
    if not path.exists():
        raw = path.with_name(path.stem + ".say.wav")
        cmd = ["say", "-v", voice, "-o", str(raw), "--file-format=WAVE"]
        cmd += [f"--data-format=LEI16@{SAMPLE_RATE}"]
        if rate_wpm:
            cmd += ["-r", str(rate_wpm)]
        subprocess.run([*cmd, text], check=True, capture_output=True)
        lead_silence(raw, path, LEAD_MS)
        raw.unlink()
    return path


# A wake step's sound gets this much quiet before it. The wake word measures
# the background in the 3 s before the phrase (vimaan_nlu.wake_word.FLOOR_SEC)
# and takes speech to be twice as loud; the bridge plays the file into the
# detector clean, so with the built-in mic that background was the room (X-Plane
# from the speakers), as loud as the speech, and commands were lost or cut short.
# With the quiet in the file every background scored as a headset does (99 of
# 126 on ~/Vimaan_Logs/measuring/wake_mic, 2026-11-29). How loud a room may be
# is measured there, not in the sim.
WAKE_LEAD_MS = 3000


def wake_lead(src: Path | str, cache_dir: Path | None = None) -> Path:
    """A copy of ``src`` with ``WAKE_LEAD_MS`` of quiet before it, cached in the
    voice folder (a recording of the pilot's is never changed)."""
    src = Path(src)
    folder = cache_dir or default_log_dir() / "test" / "voice"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{src.resolve()}|{WAKE_LEAD_MS}".encode()).hexdigest()[:16]
    dst = folder / f"wake_{key}.wav"
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        lead_silence(src, dst, WAKE_LEAD_MS)
    return dst


def lead_silence(src: Path, dst: Path, ms: int) -> None:
    """``src`` with ``ms`` of quiet before it, written to ``dst``."""
    import wave

    with wave.open(str(src)) as w:
        params = w.getparams()
        frames = w.readframes(w.getnframes())
    quiet = b"\x00" * (params.sampwidth * params.nchannels * params.framerate * ms // 1000)
    with wave.open(str(dst), "wb") as out:
        out.setparams(params)
        out.writeframes(quiet + frames)


@lru_cache(maxsize=1)
def _recogniser_factory() -> Any:
    import vosk
    from vimaan_nlu import stt, stt_vocabulary

    vosk.SetLogLevel(-2)  # errors only: the grammar's "vimaan" warns on every recogniser
    model = vosk.Model(str(vosk_model_path()))
    words = stt_vocabulary.grammar()
    return lambda: stt.VoskStream(model, SAMPLE_RATE, words, vosk=vosk)


def hear(path: Path) -> str:
    """What Vimaan's recogniser (Vosk, with its grammar) hears in a WAV."""
    import wave

    with wave.open(str(path)) as w:
        raw = w.readframes(w.getnframes())
    stream = _recogniser_factory()()
    stream.begin()
    stream.feed(raw)
    return stream.finish()
