"""Tests for vimaan_nlu.validators (Phase 6A) — declarative slot validation.

Pure-Python, no torch. Also guards that the postprocessor's bounds stay in
sync with the validator definitions (single source of truth).
"""

import pytest
from vimaan_nlu.validators import (
    SLOT_VALIDATORS,
    Enum,
    Range,
    bare_command,
    in_range,
    validate_slot,
)


class TestRange:
    def test_contains_integer_bounds(self):
        r = Range(1000, 50000)
        assert r.contains("1000")
        assert r.contains("50000")
        assert r.contains("15000")
        assert not r.contains("999")
        assert not r.contains("50001")

    def test_contains_matches_int_truncation(self):
        # Historical behaviour: integer ranges compared as int(float(num)).
        assert Range(1000, 50000).contains("50000.9")  # int -> 50000, in range
        assert not Range(1000, 50000).contains("50001.0")  # int -> 50001, out
        assert Range(0, 360).contains("360.9")  # int -> 360, in range

    def test_non_numeric_is_not_contained(self):
        assert not Range(0, 360).contains("abc")
        assert not Range(0, 360).contains(None)

    def test_validate_in_range(self):
        value, ok, _ = Range(1000, 50000).validate("12000")
        assert ok and value == "12000"

    def test_validate_reject_out_of_range(self):
        value, ok, reason = Range(1000, 50000).validate("80000")
        assert not ok and value is None and "out of range" in reason

    def test_exact_checks_the_raw_number(self):
        r = Range(0, 360, exact=True)
        assert r.contains("360") and not r.contains("360.9") and not r.contains("-0.5")
        assert r.validate("360.9")[1] is False

    def test_float_range_keeps_decimals(self):
        r = Range(118.0, 137.0, integer=False)
        assert r.contains("121.75")
        value, ok, _ = r.validate("121.75")
        assert ok and value == "121.75"
        assert not r.contains("140.0")


class TestEnum:
    def test_contains_case_insensitive(self):
        e = Enum(("on", "off"))
        assert e.contains("ON")
        assert e.contains(" off ")
        assert not e.contains("maybe")

    def test_validate(self):
        value, ok, _ = Enum(("up", "down")).validate("UP")
        assert ok and value == "up"
        value, ok, reason = Enum(("up", "down")).validate("sideways")
        assert not ok and value is None


class TestSlotRegistry:
    def test_validate_slot_known(self):
        value, ok, _ = validate_slot("altitude", "12000")
        assert ok and value == "12000"

    def test_validate_slot_unknown_passes_through(self):
        value, ok, reason = validate_slot("mystery", "whatever")
        assert ok and value == "whatever" and reason == "no validator"

    def test_in_range_helper(self):
        assert in_range("flight_level", "350")
        assert not in_range("flight_level", "9")
        assert not in_range("flight_level", "431")

    @pytest.mark.parametrize("value", ["0", "1", "90", "090", "270", "359", "360"])
    def test_valid_headings_accepted(self, value):
        coerced, ok, _ = validate_slot("degrees", value)
        assert ok and int(coerced) == int(value)

    @pytest.mark.parametrize("value", ["361", "450", "720", "2040", "360.9", "-1", "abc"])
    def test_out_of_range_headings_rejected_never_wrapped(self, value):
        coerced, ok, _ = validate_slot("degrees", value)
        assert not ok and coerced is None


class TestBoundsMatchReadme:
    """The README documents these numeric guards; pin them so a drift is loud."""

    def test_documented_bounds(self):
        assert (SLOT_VALIDATORS["altitude"].lo, SLOT_VALIDATORS["altitude"].hi) == (1000, 50000)
        assert (SLOT_VALIDATORS["degrees"].lo, SLOT_VALIDATORS["degrees"].hi) == (0, 360)
        assert (SLOT_VALIDATORS["flight_level"].lo, SLOT_VALIDATORS["flight_level"].hi) == (10, 430)
        assert (SLOT_VALIDATORS["frequency"].lo, SLOT_VALIDATORS["frequency"].hi) == (118.0, 137.0)


class TestPlausibility:
    @pytest.mark.parametrize(
        ("intent", "text", "ok"),
        [
            ("set_autopilot_heading", "set heading 270", True),
            ("set_autopilot_heading", "turn to 090 degrees", True),
            ("set_autopilot_heading", "180", False),
            ("set_flight_level", "climb to flight level 240", True),
            ("set_flight_level", "70", False),
            ("toggle_flight_director", "city 8 on", False),
            ("toggle_flight_director", "fd one on", True),
            ("toggle_parking_brake", "parking off", True),
            ("toggle_parking_brake", "on", False),
            ("toggle_engine", "shut down engine 2", True),
            ("ask_time", "what time is it", True),  # no list: never blocked
        ],
    )
    def test_has_command_word(self, intent, text, ok):
        from vimaan_nlu.validators import has_command_word

        assert has_command_word(intent, text) is ok

    def test_every_actionable_intent_has_command_words(self):
        from config.schema_config import SCHEMA
        from vimaan_nlu.validators import COMMAND_WORDS

        actionable = {i for i, d in SCHEMA.items() if d.get("slots")}
        assert actionable <= set(COMMAND_WORDS)

    @pytest.mark.parametrize(
        ("value", "short"),
        [("1", True), ("5", True), ("05", False), ("090", False), ("270", False)],
    )
    def test_heading_too_short(self, value, short):
        from vimaan_nlu.validators import heading_too_short

        assert heading_too_short(value) is short

    @pytest.mark.parametrize(
        ("text", "clipped"),
        [
            # Heard in the Tier 2 tests: the number's start went unheard.
            ("altitude thousand", True),
            ("altitude full thousand", True),  # "four" heard as "full"
            ("thousand five hundred see minute", True),
            ("hundred knots", True),
            ("altitude eight thousand", False),
            ("altitude four thousand five hundred", False),
            ("descend at one thousand five hundred feet per minute", False),
            ("squawk twelve hundred", False),
            ("flight level two hundred", False),
            ("altitude 4 thousand", False),
            ("heading two seven zero", False),
        ],
    )
    def test_clipped_number(self, text, clipped):
        from vimaan_nlu.validators import clipped_number

        assert clipped_number(text) is clipped
        assert clipped_number(text, "set_autopilot_altitude") is clipped

    @pytest.mark.parametrize(
        ("text", "intent", "clipped"),
        [
            # Phase L.1: "a" and "another" count as one only in a change
            # command with a word that makes the number a change.
            ("climb another thousand", "change_altitude_by", False),
            ("up a thousand feet", "change_altitude_by", False),
            ("a thousand feet higher", "change_altitude_by", False),
            ("climb a thousand feet", "change_altitude_by", True),  # "eight" heard as "a"
            ("altitude a thousand", "change_altitude_by", True),
            # Read as an altitude, "another thousand" would fly 1,000 ft (v26
            # reads it so): it stays clipped for every other command.
            ("climb another thousand", "set_autopilot_altitude", True),
            ("descend another thousand feet", "set_autopilot_altitude", True),
            ("climb another thousand", None, True),
            ("up a thousand feet", "set_vertical_speed", True),
        ],
    )
    def test_clipped_number_in_a_change(self, text, intent, clipped):
        from vimaan_nlu.validators import clipped_number

        assert clipped_number(text, intent) is clipped

    @pytest.mark.parametrize(
        ("intent", "value", "text", "lost"),
        [
            # Real controllers through the grammar (ATCOSIM): a digit heard
            # as another word, the rest a shorter valid number.
            ("set_autopilot_heading", "70", "turn left heading want seven zero", True),
            (
                "set_autopilot_heading",
                "10",
                "turn right setting to one zero",
                False,
            ),  # "to" is a phrasing word
            ("set_flight_level", "90", "descend flight level tune nine zero", True),
            ("set_flight_level", "90", "descend two flight level tune niner zero", True),
            # Two digits said as a phrasing says them.
            ("set_autopilot_heading", "70", "heading seven zero", False),
            ("set_autopilot_heading", "70", "turn left heading seventy", False),
            ("set_autopilot_heading", "10", "set the heading to one zero", False),
            ("set_autopilot_heading", "90", "please nine zero degrees", False),
            ("set_flight_level", "90", "flight level niner zero", False),
            ("set_flight_level", "90", "nine zero", False),  # nothing in front
            # Three digits are never in doubt here.
            ("set_autopilot_heading", "170", "heading want one seven zero", False),
            # Other commands are not checked.
            ("set_autopilot_speed", "75", "mach seven five", False),
            # Phase L.1: a turn's amount, after its side or "by".
            ("turn_by", "70", "turn left want seven zero", True),
            ("turn_by", "20", "turn left twenty", False),
            ("turn_by", "20", "twenty degrees right", False),
            ("turn_by", "30", "come right by thirty", False),
        ],
    )
    def test_lost_digits(self, intent, value, text, lost):
        from vimaan_nlu.validators import lost_digits

        slot = {
            "set_flight_level": "flight_level",
            "set_autopilot_speed": "speed",
            "turn_by": "turn_degrees",
        }.get(intent, "degrees")
        assert lost_digits(intent, {slot: value}, text) is lost

    def test_lost_digits_allows_every_phrasings_word_before_the_number(self):
        # Every template, filled with a two-digit value, passes.
        import re

        from vimaan_nlu.commands import PREFIXES, command
        from vimaan_nlu.validators import lost_digits

        for intent, slot in (
            ("set_autopilot_heading", "degrees"),
            ("set_flight_level", "flight_level"),
            ("turn_by", "turn_degrees"),
        ):
            for template in command(intent).templates:
                # The number's slot gets the number, any other slot a value.
                filled = template.replace("{" + slot + "}", "seven zero")
                filled = re.sub(r"\{turn\}", "left", filled)
                for prefix in PREFIXES:
                    text = f"{prefix} " + re.sub(r"\{[^}]*\}", "seven zero", filled)
                    assert not lost_digits(intent, {slot: "70"}, text.strip()), text

    @pytest.mark.parametrize(
        ("value", "ok"),
        [
            ("0", True),
            ("50", True),
            ("1500", True),
            ("6000", True),
            ("20", False),
            ("30", False),
            ("1520", False),
            ("6050", False),
        ],
    )
    def test_vertical_speed_steps_of_fifty(self, value, ok):
        # "we should be there in twenty minutes" was heard as "twenty minute".
        assert validate_slot("vs", value)[1] is ok


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("landing gear", "toggle_landing_gear"),
        ("the landing gear", "toggle_landing_gear"),
        ("gear", "toggle_landing_gear"),
        ("flaps", "set_flaps"),
        ("parking brake", "toggle_parking_brake"),
        ("autopilot", "toggle_autopilot"),
        ("landing", None),
        ("landing gear up", None),  # has its choice: an ordinary command
        ("heading", None),  # needs a number, not a choice
        ("gear flaps", None),  # two things
        ("", None),
    ],
)
def test_bare_command(text, intent):
    assert bare_command(text) == intent


# ---------------------------------------------------------------------------
# Phase G.2c: a three-digit level or heading that lost a digit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "value", "low"),
    [
        ("flight level three three", "33", True),  # "three three zero"
        ("climb flight level forty", "40", True),  # "two forty"
        ("flight level four", "4", True),
        ("flight level zero four zero", "40", False),  # all three digits: meant
        ("flight level oh four zero", "40", False),
        ("flight level eight zero", "80", False),  # FL 80, as Europe says it
        ("flight level three three zero", "330", False),
    ],
)
def test_a_flight_level_below_fifty_lost_a_digit(text, value, low):
    from vimaan_nlu.validators import flight_level_too_low

    assert flight_level_too_low("set_flight_level", {"flight_level": value}, text) is low
    assert not flight_level_too_low("set_autopilot_altitude", {"flight_level": value}, text)


@pytest.mark.parametrize(
    ("intent", "text", "lost"),
    [
        ("set_autopilot_heading", "heading one zero", True),  # "one eight zero"
        ("set_autopilot_heading", "turn left heading seven zero", True),
        ("set_autopilot_heading", "heading one zero degrees", True),
        ("set_course", "course one eight", True),
        ("set_course", "nav two course one eight", True),
        ("set_autopilot_heading", "heading to seven zero", False),  # asked: "to" or "two"
        ("set_autopilot_heading", "heading zero one zero", False),
        ("set_autopilot_heading", "heading ninety", False),  # a number, not digits
        ("set_autopilot_heading", "heading one ten", False),
        ("set_autopilot_heading", "heading two seven zero", False),
        ("set_flight_level", "flight level eight zero", False),  # not a heading
        ("set_autopilot_heading", "heading mode", False),
    ],
)
def test_a_heading_said_as_two_digits_lost_one(intent, text, lost):
    from vimaan_nlu.validators import heading_digit_lost

    assert heading_digit_lost(intent, text) is lost


# Phase G.2d: a flight level never flown, and a heading whose number was lost
@pytest.mark.parametrize(
    ("value", "odd"),
    [
        ("267", True),
        ("357", True),
        ("233", True),
        ("270", False),
        ("350", False),
        ("55", False),
        ("80", False),
    ],
)
def test_a_flight_level_not_a_multiple_of_five_was_misheard(value, odd):
    from vimaan_nlu.validators import flight_level_not_flown

    assert flight_level_not_flown("set_flight_level", {"flight_level": value}) is odd
    assert not flight_level_not_flown("set_autopilot_altitude", {"flight_level": value})


@pytest.mark.parametrize(
    ("text", "lost"),
    [
        ("turn left heading", True),  # "turn left heading zero two zero"
        ("turn right heading", True),
        ("fly heading", True),
        ("and fly heading", True),
        ("heading mode", False),
        ("heading select", False),
        ("turn heading mode on", False),
        ("heading on", False),
        ("fly heading mode", False),
    ],
)
def test_a_turn_or_fly_heading_with_no_number_is_no_mode(text, lost):
    from vimaan_nlu.validators import heading_number_lost

    assert heading_number_lost("set_autopilot_mode", {"mode": "heading"}, text) is lost
    assert not heading_number_lost("set_autopilot_mode", {"mode": "nav"}, text)


# The gate's mirror of the handlers that ask which way (model_gate.decide)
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
    from vimaan_nlu.validators import handler_asks

    assert handler_asks(intent, action) is asks
