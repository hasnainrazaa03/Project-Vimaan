from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

try:
    from word2number import w2n
except ImportError as _w2n_err:
    raise ImportError(
        "The 'word2number' package is required for vimaan_nlu.normalization. "
        "Install it from the project requirements: pip install -r requirements.txt"
    ) from _w2n_err


PHONETIC_MAP: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "niner": "9",
    "nine": "9",
    "point": ".",
    "decimal": ".",
}


# Single spoken digits (phonetic alphabet). Used to build the digit-run and
# group-form patterns below.
_DIGIT_WORDS = "zero|oh|one|two|three|four|five|six|seven|eight|niner|nine"

# Cardinal-number words for the compound pass. A run that contains a MAGNITUDE
# word is handed to word2number as a whole ("seven thousand five hundred"->7500);
# a run without one (a pure spoken-digit sequence like "two seven zero") is left
# for the phonetic pass to concatenate.
_CARDINAL_WORDS = {
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "niner",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
    "million",
    "billion",
    "and",
}
_MAGNITUDE_WORDS = {"hundred", "thousand", "million", "billion"}

# ATC group-form: two-or-more spoken digits then a magnitude, e.g.
# "one five thousand" = 15000, "two five hundred" = 2500. Must run BEFORE the
# phonetic pass, which would otherwise collapse "one five" -> "15" and leave a
# dangling "thousand" (the old code produced "15 1000").
_GROUP_FORM_RE = re.compile(
    rf"\b((?:{_DIGIT_WORDS})(?:[\s-]+(?:{_DIGIT_WORDS}))+)\s+(thousand|hundred)\b",
    flags=re.IGNORECASE,
)

_DECIMAL_SEQUENCE_RE = re.compile(
    rf"\b(?:(?:{_DIGIT_WORDS})[\s-]*)+(?:\s+(?:point|decimal)\s+)(?:(?:{_DIGIT_WORDS})[\s-]*)+\b",
    flags=re.IGNORECASE,
)
_PHONETIC_SEQUENCE_RE = re.compile(
    rf"\b((?:{_DIGIT_WORDS})(?:\s+(?:{_DIGIT_WORDS}))+)\b",
    flags=re.IGNORECASE,
)
_SIMPLE_NUMBER_RE = re.compile(
    r"\b(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|niner|ten|eleven"
    r"|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty"
    r"|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)"
    r"(?:\s+(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|niner|ten|eleven"
    r"|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty"
    r"|thirty|forty|fifty|sixty|seventy|eighty|ninety))?\b",
    flags=re.IGNORECASE,
)


def _digits_only(words: Iterable[str]) -> str:
    return "".join(PHONETIC_MAP[w] for w in words if PHONETIC_MAP.get(w, ".") != ".")


def _group_form_repl(match: re.Match[str]) -> str:
    digits = _digits_only(re.split(r"[\s-]+", match.group(1).lower()))
    if not digits:
        return match.group(0)
    multiplier = 1000 if match.group(2).lower() == "thousand" else 100
    return str(int(digits) * multiplier)


def _convert_decimal_sequence(match: re.Match[str]) -> str:
    text = match.group(0)
    # The pattern also consumes the space after the last digit word; keep it,
    # or "decimal five on com two" becomes "121.5on com 2".
    trailing = text[len(text.rstrip(" -")) :]
    parts = re.split(r"\b(?:point|decimal)\b", text)
    result_parts = [_digits_only(p.split()) for p in parts]
    result_parts = [p for p in result_parts if p]
    if len(result_parts) == 2:
        return result_parts[0] + "." + result_parts[1] + trailing
    if len(result_parts) == 1:
        return result_parts[0] + trailing
    return text


_UNIT_WORDS = {
    w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine".split())
}
_UNIT_WORDS.update({"oh": "0", "niner": "9"})
_TEEN_WORDS = {
    w: str(10 + i)
    for i, w in enumerate(
        "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_TENS_WORDS = {
    w: str(20 + 10 * i)
    for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())
}


def _join_pilot_number_groups(text: str) -> str:
    """Pilots say numbers in groups that are written side by side, not added:
    "one eighty" = 180, "two seventy" = 270, "one twenty one" = 121,
    "one eighteen" = 118, "flight level two forty" = 240. word2number would
    *add* them ("one eighty" -> 81), which in-sim set the heading to 81.

    A run of spoken digits and two-digit groups (teens, or tens with an
    optional unit) that contains at least one group and at least two parts is
    joined. A lone group ("eighty"), a pure digit run ("two seven zero") and
    anything followed by hundred/thousand (cardinals: "twenty five hundred")
    are left to the later passes, except "<group> hundred" ("twenty five
    hundred" = 2500), which word2number gets wrong (200).
    """
    words = text.split()
    out: list[str] = []
    i = 0
    while i < len(words):
        parts: list[str] = []
        has_group = False
        j = i
        while j < len(words):
            w = words[j]
            if w in _TEEN_WORDS:
                parts.append(_TEEN_WORDS[w])
                has_group, j = True, j + 1
            elif w in _TENS_WORDS:
                nxt = words[j + 1] if j + 1 < len(words) else ""
                if nxt in _UNIT_WORDS and _UNIT_WORDS[nxt] != "0":
                    parts.append(str(int(_TENS_WORDS[w]) + int(_UNIT_WORDS[nxt])))
                    j += 2
                else:
                    parts.append(_TENS_WORDS[w])
                    j += 1
                has_group = True
            elif w in _UNIT_WORDS:
                parts.append(_UNIT_WORDS[w])
                j += 1
            else:
                break
        followed_by_magnitude = j < len(words) and words[j] in _MAGNITUDE_WORDS
        if has_group and len(parts) == 1 and j < len(words) and words[j] == "hundred":
            # "twenty five hundred" = 2500 (word2number says 200).
            out.append(str(int(parts[0]) * 100))
            i = j + 1
        elif has_group and len(parts) >= 2 and not followed_by_magnitude:
            out.append("".join(parts))
            i = j
        else:
            out.append(words[i])
            i += 1
    return " ".join(out)


def _convert_phonetic_sequence(match: re.Match[str]) -> str:
    return _digits_only(match.group(0).split())


def _convert_word_number(match: re.Match[str]) -> str:
    try:
        return str(w2n.word_to_num(match.group(0)))
    except (ValueError, IndexError):
        return match.group(0)


def _convert_cardinals(text: str) -> str:
    """Convert maximal cardinal-word runs that include a magnitude word.

    Pure spoken-digit runs (no hundred/thousand) are left untouched for the
    phonetic pass, so "two seven zero" stays a digit run (270), while
    "seven thousand five hundred" becomes 7500 in one piece.
    """
    words = text.split()
    out = []
    i = 0
    while i < len(words):
        if words[i].lower() in _CARDINAL_WORDS and words[i].lower() != "and":
            j = i
            while j < len(words) and words[j].lower() in _CARDINAL_WORDS:
                j += 1
            run = [w.lower() for w in words[i:j]]
            while run and run[-1] == "and":
                run = run[:-1]
                j -= 1
            if any(w in _MAGNITUDE_WORDS for w in run):
                # A run that starts with its magnitude lost its first word:
                # "altitude (one) thousand five hundred" was heard as "bug
                # thousand five hundred", and word2number can't parse a leading
                # "thousand", so the halves became "1000 500" (1,000 ft set).
                spoken = ["one", *run] if run[0] in _MAGNITUDE_WORDS else run
                try:
                    out.append(str(w2n.word_to_num(" ".join(spoken))))
                    i = j
                    continue
                except (ValueError, IndexError):
                    pass
        out.append(words[i])
        i += 1
    return " ".join(out)


# Instance words: a lone digit right after one of these is the radio/engine/
# autopilot number, not part of a spoken digit run ("com 1 1 1 8" = port 1).
_INSTANCE_WORDS = {"com", "comm", "radio", "engine", "autopilot", "director", "number", "nav"}


def _clean_asr_formatting(text: str) -> str:
    """Undo the formatting real speech recognizers add (Google/Whisper write
    "Climb to 10,000 ft." where the training data says "climb to 10000 feet").

    Runs on lowercased text before any number conversion.
    """
    # Thousands separators: "7,500" -> "7500" (otherwise the tokenizer splits
    # it and the slot tagger keeps only "500").
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    # Google writes some digit runs as clock times: "1:18 75" -> "118.75"
    # (a frequency), otherwise just drop the colon ("1:18" -> "118").
    text = re.sub(r"\b(1):(1[89]|2\d|3[0-7]) (\d{1,3})\b", r"\1\2.\3", text)
    text = re.sub(r"(?<=\d):(?=\d)", "", text)
    # Sentence punctuation. A period is only kept when it sits between digits
    # (a decimal point: "118.75").
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    text = re.sub(r"[,!?;:\"“”()]", " ", text)
    # "com" misheard as "cam" / "calm" / "come" before a radio number.
    text = re.sub(r"\b(?:cam|calm|come|comm)\b(?=\s+(?:\d|one\b|two\b))", "com", text)
    # "set com" run together; "flaps" heard as "slaps".
    text = re.sub(r"\bsecom\b", "set com", text)
    text = re.sub(r"\bslaps\b", "flaps", text)
    # Vosk heard "landing gear" as "landing get" / "landing it" three times in
    # flight; "landing" is only ever said before "gear".
    text = re.sub(r"\blanding (?:get|it)\b", "landing gear", text)
    # The engine's N1/N2 heard as "an one" / "an two" (the question grammar has
    # "an" for "give me an update", and it sounds like the letter): tier 4 in
    # the sim on three aircraft, and the owner's voice check (2026-11-19).
    # Generated voices, five decodes each: N1/N2 questions right 23 -> 88 of
    # 210, nothing else changed (~/Vimaan_Logs/measuring/an_one, 2026-11-29).
    text = re.sub(r"\ban (?=(?:one|two|1|2)\b(?!\s+(?:hundred|thousand)\b))", "n ", text)
    # Aviation abbreviations ASR emits for words the model was trained on.
    text = re.sub(r"\bfl(?=\s|\d|$)", "flight level ", text)
    text = re.sub(r"(?<=\d)ft\b|\bft\b", " feet", text)
    return re.sub(r"\s+", " ", text).strip()


def _join_spaced_digits(text: str) -> str:
    """Join digit-by-digit dictation: "heading 2 7 0" -> "heading 270".

    A single digit right after an instance word stays separate, so
    "com 1 1 1 8.75" keeps port 1 apart from the frequency.
    """
    words = text.split()
    out: list[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        if len(w) == 1 and w.isdigit() and not (out and out[-1] in _INSTANCE_WORDS):
            j = i
            while j < len(words) and len(words[j]) == 1 and words[j].isdigit():
                j += 1
            out.append("".join(words[i:j]))
            i = j
        else:
            out.append(w)
            i += 1
    return " ".join(out)


# "com 1118.75": a port digit absorbed into the frequency when the pilot says
# "com one one one eight decimal ...". No real VHF frequency has four integer
# digits, so a leading 1-4 followed by a valid 118-137 MHz value is the port.
# Google also hears "com one TO one one eight ..." as "com 12118.75": the "to"
# becomes a 2 between port and frequency, so it is dropped too.
_ABSORBED_PORT_RE = re.compile(r"\b(com|comm|radio)\s+([1-4])2?(1[1-3]\d)(\.\d+)?\b")


def _split_absorbed_com_port(match: re.Match[str]) -> str:
    word, port, mhz, frac = match.groups()
    if 118 <= int(mhz) <= 137:
        return f"{word} {port} {mhz}{frac or ''}"
    return match.group(0)


# The same for NAV radios (Tier 2): "nav 1110.5" -> "nav 1 110.5", NAV
# frequencies being 108.00-117.95 MHz. A portless "nav 110.5" is untouched.
_ABSORBED_NAV_PORT_RE = re.compile(r"\b(nav)\s+([12])(1[01]\d)(\.\d+)?\b")


def _split_absorbed_nav_port(match: re.Match[str]) -> str:
    word, port, mhz, frac = match.groups()
    if 108 <= int(mhz) <= 117:
        return f"{word} {port} {mhz}{frac or ''}"
    return match.group(0)


def normalize_aviation_input(text: str) -> str:
    text_lower = _clean_asr_formatting(text.lower())
    # 0. Split a word fused to its number ("heading109" -> "heading 109",
    #    "com2" -> "com 2", "15000ft" -> "15000 ft") so the number can be
    #    tokenised and slot-tagged. Paraphrasers drop the space; real ASR/typing
    #    does too. Digit<->digit glue (e.g. "com 2135.79") is left alone.
    text_lower = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", text_lower)
    # 0b. Pilot-style groups: "one eighty" -> "180", "one twenty one" -> "121".
    #     Before the decimal pass, which would otherwise read "one twenty one
    #     decimal five" as "one twenty" + "1.5".
    text_lower = _join_pilot_number_groups(text_lower)
    # 1. Decimals (frequencies): "one one eight decimal seven five" -> "118.75".
    #    Must precede the phonetic pass, which would collapse the integer part.
    text_lower = _DECIMAL_SEQUENCE_RE.sub(_convert_decimal_sequence, text_lower)
    # 2. ATC group-form altitudes: "one five thousand" -> "15000". Before the
    #    phonetic pass so "one five" is not collapsed to "15" first.
    text_lower = _GROUP_FORM_RE.sub(_group_form_repl, text_lower)
    # 3. Cardinals with a magnitude word: "seven thousand five hundred" -> "7500".
    text_lower = _convert_cardinals(text_lower)
    # 4. Phonetic digit runs: "two seven zero" -> "270".
    text_lower = _PHONETIC_SEQUENCE_RE.sub(_convert_phonetic_sequence, text_lower)
    # 5. Remaining single/paired word-numbers: "twenty" -> "20".
    text_lower = _SIMPLE_NUMBER_RE.sub(_convert_word_number, text_lower)
    # 6. Digit-by-digit dictation in numerals: "heading 2 7 0" -> "270".
    text_lower = _join_spaced_digits(text_lower)
    #    ...and numerals around a spoken decimal: "121 decimal 5" -> "121.5".
    text_lower = re.sub(r"\b(\d+) (?:point|decimal) (\d+)\b", r"\1.\2", text_lower)
    #    A decimal with no whole part is a fraction: "mach point 78" -> "mach 0.78".
    text_lower = re.sub(r"(?<!\d)(?<!\d )\b(?:point|decimal) (\d+)\b", r"0.\1", text_lower)
    # 7. Port digit absorbed into a frequency: "com 1118.75" -> "com 1 118.75".
    text_lower = _ABSORBED_PORT_RE.sub(_split_absorbed_com_port, text_lower)
    text_lower = _ABSORBED_NAV_PORT_RE.sub(_split_absorbed_nav_port, text_lower)
    return text_lower


def normalize_slot_value(value_str: Any) -> str:
    value_str = str(value_str).lower().strip()

    if value_str.replace(".", "").replace("-", "").isdigit():
        if "." not in value_str:
            try:
                return str(int(value_str))
            except:
                return value_str
        return value_str

    try:
        result = w2n.word_to_num(value_str)
        return str(result)
    except:
        pass

    normalized = value_str
    for word, digit in PHONETIC_MAP.items():
        normalized = re.sub(r"\b" + word + r"\b", digit, normalized, flags=re.IGNORECASE)

    if normalized.replace(".", "").replace("-", "").isdigit():
        return normalized

    return value_str


def normalize_dataset_item(item: dict[str, Any]) -> dict[str, Any]:
    if "slots" in item:
        for slot_name, slot_value in item["slots"].items():
            item["slots"][slot_name] = normalize_slot_value(slot_value)
    return item


def normalize_dataset(data: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [normalize_dataset_item(item) for item in data]
