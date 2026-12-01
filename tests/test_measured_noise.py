"""ML/data/add_measured_noise.py (Phase G.2b): measured recognition noise
added to training rows without ever changing a label."""

import random

import pytest
from data.add_measured_noise import add_measured, add_noise, keeps_values, swap_ok
from vimaan_nlu.commands import BY_INTENT

TABLE = {
    "confirm": {"n": 100, "to": {"confirmed": 50}, "lost": 0},
    "the": {"n": 100, "to": {}, "lost": 40},
    "level": {"n": 100, "to": {"lower": 30}, "lost": 20},
    "off": {"n": 100, "to": {"on": 30}, "lost": 10},
    "two": {"n": 100, "to": {"tune": 30}, "lost": 10},
    "to": {"n": 100, "to": {"two": 30}, "lost": 10},
}


def test_a_value_word_is_never_changed():
    c = BY_INTENT["toggle_autopilot"]
    words = "switch the autopilot off".split()
    assert not swap_ok(c, words, 3, "on", {"state": "off"})  # off -> on: another value
    assert not swap_ok(c, words, 3, None, {"state": "off"})  # off lost
    heading = BY_INTENT["set_autopilot_heading"]
    words = "heading two seven zero".split()
    assert not swap_ok(heading, words, 1, "tune", {"degrees": "270"})  # 270 -> 70


def test_a_carrier_word_may_be_heard_another_way_or_lost():
    c = BY_INTENT["toggle_autopilot"]
    words = "confirm switch the autopilot off".split()
    assert swap_ok(c, words, 0, "confirmed", {"state": "off"})
    assert swap_ok(c, words, 2, None, {"state": "off"})


def test_the_only_word_that_names_the_command_stays():
    # "autopilot off" without "autopilot" is nobody's command.
    c = BY_INTENT["toggle_autopilot"]
    assert not swap_ok(c, "autopilot off".split(), 0, None, {"state": "off"})


def test_no_swap_makes_another_command():
    # "flight lower three three zero" reads as a descent of 330 ft.
    c = BY_INTENT["set_flight_level"]
    words = "climb to flight level three three zero".split()
    assert not swap_ok(c, words, 3, "lower", {"flight_level": "330"})


def test_a_row_heard_with_measured_noise_keeps_its_label():
    c = BY_INTENT["toggle_autopilot"]
    slots = {"state": "off"}
    outs = {
        add_measured(c, "confirm switch the autopilot off", slots, TABLE, random.Random(k))
        for k in range(40)
    }
    outs.discard(None)
    assert outs and all(
        keeps_values(o, slots) and "off" in o.split() and "autopilot" in o for o in outs
    )


def test_only_clean_training_rows_change_and_labels_never():
    rows = [
        {
            "text": "confirm switch the autopilot off",
            "intent": "toggle_autopilot",
            "slots": {"state": "off"},
            "split": split,
            "noise": noise,
        }
        for split in ("train", "dev", "test")
        for noise in ("none", "lead")
        for _ in range(30)
    ]
    out, stats = add_noise(rows, TABLE, share=1.0)
    assert len(out) == len(rows)
    for before, after in zip(rows, out, strict=True):
        assert after["intent"] == before["intent"] and after["slots"] == before["slots"]
        if after != before:
            assert (
                before["split"] == "train"
                and before["noise"] == "none"
                and after["noise"] == "measured"
            )
    assert stats["measured:rows"] == 30


@pytest.mark.parametrize(
    ("text", "slots", "ok"),
    [
        (
            "transponder code zero two seventy three",
            {"squawk": "0273"},
            True,
        ),  # same value said another way
        (
            "tune com two one twenty six point six one five",
            {"com_port": "2", "frequency": "126.615"},
            True,
        ),
        (
            "tune come two one twenty six point six one five",
            {"com_port": "2", "frequency": "126.615"},
            True,
        ),
        (
            "tune com two one twenty six point six one",
            {"com_port": "2", "frequency": "126.615"},
            False,
        ),
    ],
)
def test_keeps_values(text, slots, ok):
    assert keeps_values(text, slots) is ok
