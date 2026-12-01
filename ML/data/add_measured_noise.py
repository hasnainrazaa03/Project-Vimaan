"""Phase G.2b: recognition noise as measured, on top of an existing data set.

Every row of the base data set is kept as it was, except that a share of the
clean training rows of each command get words swapped or lost the way Vosk
was measured to hear them (``ML/data/measured_swaps.json``, from
``scripts/voice_sets.py swaps``: Kokoro voices and ATCOSIM controllers, the
halves that may be learned from). Held-out (test) and dev rows are never
touched, so the gate's new-phrasing set and model selection see what they saw.

A swap is kept only when:
- every slot value is still in the normalized text, as the generator checks
  every row: a value is never changed, so the label stays right;
- the word lost doesn't leave something another command could be as much
  (``generate_v2._replaceable``, as for a stray word);
- the word put in is no value of the command's own ("off" for "on") and
  makes no other command possible.

Each chosen row draws each eligible word's swap at its measured rate, and at
least one, drawn in proportion to those rates.

    python ML/data/add_measured_noise.py ML/datasets/07_v2/aviation_v2_v20.jsonl
    # -> the next aviation_v2_vN.jsonl, and its .stats.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_ML = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ML not in sys.path:
    sys.path.insert(0, _ML)

from vimaan_nlu.commands import BY_INTENT, Command  # noqa: E402
from vimaan_nlu.normalization import normalize_aviation_input  # noqa: E402

from data import generate_v2 as gen  # noqa: E402

SWAPS = Path(_ML) / "data" / "measured_swaps.json"
MEASURED_SHARE = 0.2  # of each command's clean training rows
SEED = 2026_11_30


def load_swaps(path: Path = SWAPS) -> dict[str, dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))["words"]


def keeps_values(text: str, slots: dict[str, str]) -> bool:
    norm = normalize_aviation_input(text)
    return all(
        re.search(r"(?<![\w.])" + re.escape(str(v)) + r"(?![\w.])", norm) for v in slots.values()
    )


def _own_values(c: Command) -> set[str]:
    return {
        w
        for slot in c.slots.values()
        for v, syns in slot.synonyms.items()
        for s in (v, *syns)
        for w in str(s).split()
    }


def swap_ok(c: Command, words: list[str], i: int, put: str | None, slots: dict[str, str]) -> bool:
    """May ``words[i]`` be lost (``put`` None) or heard as ``put``?"""
    new = [*words[:i], *([put] if put else []), *words[i + 1 :]]
    if not new or not keeps_values(" ".join(new), slots):
        return False
    if not gen._replaceable(c, words, i, set(), dict(slots)):
        return False
    if put is None:
        return True
    if put in _own_values(c) and put != words[i]:
        return False
    if gen._STRAY_POOL is None:
        gen._STRAY_POOL = gen._stray_pool()
    owners = gen._STRAY_POOL.get(put, [])
    return not any(b.intent != c.intent and gen._could_make(b, set(new)) for b in owners)


def add_measured(
    c: Command,
    text: str,
    slots: dict[str, str],
    table: dict[str, dict[str, Any]],
    rng: random.Random,
) -> str | None:
    """``text`` heard with measured swaps, or None when none can be made."""
    words = text.split()
    eligible = []  # (index, word put in or None for lost, rate)
    for i, w in enumerate(words):
        e = table.get(w)
        if not e:
            continue
        eligible += [(i, b, k / e["n"]) for b, k in e["to"].items()]
        if e["lost"]:
            eligible.append((i, None, e["lost"] / e["n"]))
    eligible = [(i, b, p) for i, b, p in eligible if swap_ok(c, words, i, b, slots)]
    if not eligible:
        return None
    chosen: dict[int, str | None] = {}
    for i, b, p in eligible:
        if i not in chosen and rng.random() < p:
            chosen[i] = b
    if not chosen:
        i, b, _ = rng.choices(eligible, weights=[p for *_, p in eligible])[0]
        chosen = {i: b}
    out = list(words)
    for i in sorted(chosen, reverse=True):  # later words first: earlier indices stay put
        if swap_ok(c, out, i, chosen[i], slots):
            out[i : i + 1] = [chosen[i]] if chosen[i] else []
    return " ".join(out) if out != words else None


def add_noise(
    rows: list[dict[str, Any]],
    table: dict[str, dict[str, Any]],
    share: float = MEASURED_SHARE,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    stats: Counter[str] = Counter()
    out = []
    for n, r in enumerate(rows):
        c = BY_INTENT.get(r["intent"])
        if c is None or not c.actionable or r["split"] != "train" or r["noise"] != "none":
            out.append(r)
            continue
        rng = random.Random(f"{seed}|{n}|{r['text']}")
        if rng.random() >= share:
            out.append(r)
            continue
        heard = add_measured(c, r["text"], r["slots"], table, rng)
        if heard is None:
            stats["measured:none_possible"] += 1
            out.append(r)
            continue
        stats["measured:rows"] += 1
        stats[f"measured:{c.intent}"] += 1
        out.append({**r, "text": heard, "noise": "measured"})
    return out, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("base", help="the data set to add to (kept row for row)")
    ap.add_argument("--share", type=float, default=MEASURED_SHARE)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rows = [json.loads(line) for line in open(args.base, encoding="utf-8")]
    out_rows, stats = add_noise(rows, load_swaps(), args.share)
    stats["rows"] = len(out_rows)
    out = args.out or gen._next_path(os.path.join(_ML, "datasets", "07_v2"), "aviation_v2_v")
    with open(out, "w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r) + "\n")
    meta = {
        "base": os.path.basename(args.base),
        "share": args.share,
        "seed": SEED,
        **dict(sorted(stats.items())),
    }
    with open(out.replace(".jsonl", ".stats.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    print(f"wrote {len(out_rows)} rows to {out}: {stats['measured:rows']} with measured noise")
    return 0


if __name__ == "__main__":
    sys.exit(main())
