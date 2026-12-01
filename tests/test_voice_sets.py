"""scripts/voice_sets.py (Phase G.2a): the parts that need no audio or data."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import voice_sets  # noqa: E402
from voice_sets import (  # noqa: E402
    ATC_PATTERNS,
    KOKORO_VOICES,
    MEASURE_VOICES,
    cut_span,
    digits_value,
)


def found(text):
    return [
        (intent, slot, m.group(0), digits_value(m.group(1)))
        for intent, slot, p in ATC_PATTERNS
        for m in p.finditer(text)
    ]


@pytest.mark.parametrize(
    ("text", "want"),
    [
        (
            "lufthansa four three nine three descend to flight level two seven zero",
            [("set_flight_level", "flight_level", "descend to flight level two seven zero", "270")],
        ),
        (
            "swiss air four eight eight climb to flight level three two zero",
            [("set_flight_level", "flight_level", "climb to flight level three two zero", "320")],
        ),
        (
            "alitalia two one turn left heading one seven zero",
            [("set_autopilot_heading", "degrees", "turn left heading one seven zero", "170")],
        ),
        (
            "speedbird one squawk four two one five",
            [("set_transponder_code", "squawk", "squawk four two one five", "4215")],
        ),
        (
            "air france one fly heading two niner zero climb flight level three five zero",
            [
                ("set_flight_level", "flight_level", "climb flight level three five zero", "350"),
                ("set_autopilot_heading", "degrees", "fly heading two niner zero", "290"),
            ],
        ),
    ],
)
def test_the_commands_found_in_a_transmission(text, want):
    assert found(text) == want


@pytest.mark.parametrize(
    "text",
    [
        "contact milan one three four five two good bye",  # a frequency
        "aero lloyd five one seven set course direct to karlsruhe",
        "flight level two seven",  # two digits
        "squawk four two one",  # three digits
    ],
)
def test_other_instructions_are_not_commands(text):
    assert found(text) == []


def test_the_cut_is_padded_but_never_into_a_neighbour():
    # "callsign" 0.0-0.5, instruction words 2..4 at 0.6-1.5, "goodbye" 1.6-2.0
    times = {
        0: (0.0, 0.3),
        1: (0.3, 0.5),
        2: (0.6, 0.9),
        3: (0.9, 1.2),
        4: (1.2, 1.5),
        5: (1.6, 2.0),
    }
    assert cut_span(times, 2, 4, 2.0) == pytest.approx((0.5, 1.6, 0.6, 1.5))
    # Room around it: the worker's 0.3 s each side.
    roomy = {0: (0.0, 0.2), 2: (0.6, 0.9), 4: (1.2, 1.5)}
    assert cut_span(roomy, 2, 4, 3.0) == pytest.approx((0.3, 1.8, 0.6, 1.5))


def test_an_unheard_end_word_takes_the_next_word_heard():
    times = {2: (0.6, 0.9), 3: (0.9, 1.2), 6: (2.0, 2.3)}
    start, end, first, last = cut_span(times, 2, 4, 3.0)
    assert (start, end, first, last) == pytest.approx((0.3, 2.0, 0.6, 2.0))


def test_nothing_heard_of_the_instruction_is_no_cut():
    assert cut_span({0: (0.0, 0.5), 9: (2.0, 2.5)}, 2, 4, 3.0) is None


def test_the_floors_count_what_each_would_stop_and_lose():
    scored = [
        {"result": "wrong", "conf": 0.95},
        {"result": "wrong", "conf": 0.5},
        {"result": "right", "conf": 0.999},
        {"result": "right", "conf": 0.98},
        {"result": "refused", "conf": 0.2},
    ]
    floors = voice_sets._floors(scored)
    assert floors["0.55"] == {"wrong_stopped": 1, "right_lost": 0}
    assert floors["0.99"] == {"wrong_stopped": 2, "right_lost": 1}


@pytest.mark.parametrize(
    ("intent", "action", "asks"),
    [
        ("toggle_autopilot", {"state": "up", "instance": "1"}, True),  # "autopilot up please"
        ("toggle_autopilot", {"state": "off", "instance": "1"}, False),
        ("toggle_autothrottle", {"state": "up", "instance": "2"}, True),
        ("toggle_landing_gear", {"state": "on"}, True),
        ("toggle_landing_gear", {"state": "down"}, False),
        ("set_flaps", {}, True),  # "select flaps": "Flaps up or down?"
        ("set_flaps", {"position": "full"}, False),
        ("set_flaps", {"flap_setting": "15"}, False),
        ("set_autopilot_heading", {"degrees": "270"}, False),
    ],
)
def test_what_the_plugins_handlers_ask_about(intent, action, asks):
    assert voice_sets.handler_asks(intent, action) is asks


def test_the_padding_is_the_workers():
    from vimaan_nlu.voice_worker import DEFAULT_PREROLL_MS, RELEASE_TAIL_SEC

    assert voice_sets.PAD_START == DEFAULT_PREROLL_MS / 1000
    assert voice_sets.PAD_END == RELEASE_TAIL_SEC
    assert (voice_sets.LEAD_SEC, voice_sets.TAIL_SEC) == (voice_sets.PAD_START, voice_sets.PAD_END)


def test_the_voices_set_aside_are_kokoro_voices():
    assert len(KOKORO_VOICES) == 28 and len(set(KOKORO_VOICES)) == 28
    assert MEASURE_VOICES <= set(KOKORO_VOICES) and len(MEASURE_VOICES) == 8
    assert {v[:2] for v in MEASURE_VOICES} >= {"af", "am", "bf", "bm"}
