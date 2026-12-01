"""Phase G.2a: Vimaan commands spoken by Kokoro's English voices.

Runs in its own environment (Kokoro needs Python 3.10-3.12), not the
project's, with ``-I``:

    uv venv --python 3.12 ~/Vimaan_Logs/measuring/voices/tts_venv
    VIRTUAL_ENV=~/Vimaan_Logs/measuring/voices/tts_venv uv pip install kokoro==0.9.4 soundfile
    HF_HOME=~/Vimaan_Logs/measuring/voices/hf \\
      ~/Vimaan_Logs/measuring/voices/tts_venv/bin/python -I scripts/voice_tts.py \\
      ~/Vimaan_Logs/measuring/voices/sets/tts

Reads ``phrases.jsonl`` there (``python scripts/voice_sets.py tts-phrases``)
and writes ``raw/<id>.wav`` (24 kHz, as Kokoro speaks) and ``spoken.jsonl``.
Resumable: a clip already written is skipped.

Kokoro-82M is Apache 2.0, as are its ``kokoro`` and ``misaki`` packages.
Kokoro's English G2P can fall back to espeak-ng (GPL) for words outside its
dictionary; that fallback is switched off here, and a phrase with such a word
is left out (``skipped.jsonl``) rather than spoken with the word missing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ID = "hexgrad/Kokoro-82M"
RATE = 24000


def main(argv: list[str]) -> int:
    import numpy as np
    import soundfile as sf
    import torch
    from kokoro import KPipeline

    torch.set_num_threads(4)
    out = Path(argv[0]).expanduser()
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    phrases = [json.loads(line) for line in open(out / "phrases.jsonl", encoding="utf-8")]
    pipes = {}
    for lang in ("a", "b"):  # American, British
        pipe = KPipeline(lang_code=lang, repo_id=REPO_ID)
        pipe.g2p.fallback = None  # never espeak-ng
        pipes[lang] = pipe

    done = set()
    spoken_path = out / "spoken.jsonl"
    if spoken_path.exists():
        done = {json.loads(line)["id"] for line in open(spoken_path, encoding="utf-8")}
    skipped_path = out / "skipped.jsonl"
    with (
        open(spoken_path, "a", encoding="utf-8") as spoken,
        open(skipped_path, "a", encoding="utf-8") as skipped,
    ):
        for n, ph in enumerate(phrases):
            for voice, speed in zip(ph["voices"], ph["speeds"], strict=True):
                clip = f"{ph['id']}_{voice}"
                if clip in done:
                    continue
                pipe = pipes[voice[0]]
                _, tokens = pipe.g2p(ph["said"])
                unknown = [t.text for t in tokens if t.text.strip().isalpha() and not t.phonemes]
                if unknown:
                    skipped.write(json.dumps({"id": clip, "unknown": unknown}) + "\n")
                    continue
                audio = [
                    r.audio.numpy()
                    for r in pipe(ph["said"], voice=voice, speed=speed)
                    if r.audio is not None
                ]
                if not audio:
                    skipped.write(json.dumps({"id": clip, "unknown": ["<no audio>"]}) + "\n")
                    continue
                sf.write(raw / f"{clip}.wav", np.concatenate(audio), RATE, subtype="PCM_16")
                spoken.write(
                    json.dumps({"id": clip, "phrase": ph["id"], "voice": voice, "speed": speed})
                    + "\n"
                )
                spoken.flush()
            if n % 50 == 0:
                print(f"{n}/{len(phrases)} phrases", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
