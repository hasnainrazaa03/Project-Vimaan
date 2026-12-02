"""Autopilot-off diagnosis (vimaan_nlu.disconnect), without X-Plane."""

import pytest
from vimaan_nlu import disconnect as d


def test_dropped_needs_on_then_off():
    on = {"servos_on": 1, "autopilot_on": 1}
    assert d.dropped(on, {"servos_on": 0, "autopilot_on": 0})
    assert d.dropped(on, {"servos_on": 0, "autopilot_on": 1})
    assert not d.dropped(None, {"servos_on": 0})
    assert not d.dropped({"servos_on": 0}, {"servos_on": 0})
    assert not d.dropped({"servos_on": None}, {"servos_on": 0})


def test_stick_peak_keeps_the_sign_and_only_the_lookback():
    s = d.StickTrace(keep_sec=6.0, every_sec=0.0)
    s.add(0.0, {"pitch": -0.9})  # too old for a 4 s lookback at t=5
    s.add(2.0, {"pitch": 0.3, "roll": -0.25})
    s.add(4.0, {"pitch": 0.1, "roll": 0.05, "yaw": None})
    assert s.peak(5.0, lookback=4.0) == {"pitch": 0.3, "roll": -0.25}
    s.add(20.0, {"pitch": 0.0})  # everything older than keep_sec is dropped
    assert s.peak(20.0, lookback=100.0) == {"pitch": 0.0}


def test_stick_sampling_is_throttled():
    s = d.StickTrace(every_sec=0.1)
    assert s.due(0.0)
    s.add(0.0, {"pitch": 0.0})
    assert not s.due(0.05) and s.due(0.1)


def test_recent_commands():
    c = d.CommandTrace(keep_sec=6.0)
    c.add(1.0, "sim/autopilot/servos_toggle", by_vimaan=True)
    c.add(3.5, "sim/autopilot/servos_fdir_off", by_vimaan=False)
    assert c.recent(5.0, lookback=2.0) == [
        {"command": "sim/autopilot/servos_fdir_off", "sec_before": 1.5, "by_vimaan": False}
    ]


def test_what_vimaan_meant_is_kept_for_its_own_commands_only():
    c = d.CommandTrace()
    c.add(1.0, "sim/autopilot/servos_toggle", by_vimaan=True, meant="on")
    c.add(1.5, "sim/autopilot/servos_fdir_off", by_vimaan=False, meant="off")  # not Vimaan's
    assert c.recent(2.0) == [
        {
            "command": "sim/autopilot/servos_toggle",
            "sec_before": 1.0,
            "by_vimaan": True,
            "meant": "on",
        },
        {"command": "sim/autopilot/servos_fdir_off", "sec_before": 0.5, "by_vimaan": False},
    ]


def diag(**kw):
    args = {"stick_peak": {}, "commands": [], "has_power": 1, "fail_warn": 0}
    return d.diagnose(**{**args, **kw})


BUTTON = {"command": "sim/autopilot/servos_fdir_off", "sec_before": 0.5, "by_vimaan": False}
OURS = {"command": "sim/autopilot/servos_toggle", "sec_before": 0.5, "by_vimaan": True}
OURS_OFF = {**OURS, "meant": "off"}
OURS_ON = {**OURS, "meant": "on"}  # "autopilot on": the same toggle


@pytest.mark.parametrize(
    ("kw", "cause"),
    [
        ({"reloading": True, "commands": [BUTTON]}, "reload"),
        ({"probe_running": True, "has_power": 0}, "probe"),
        ({"vimaan_turned_off": True, "stick_peak": {"pitch": 0.8}}, "vimaan"),
        ({"commands": [OURS]}, "vimaan"),  # fired without saying what for: as before
        ({"commands": [OURS_OFF]}, "vimaan"),
        ({"commands": [OURS, BUTTON]}, "command"),  # someone else's too
        ({"commands": [OURS_ON]}, "unknown"),  # turned on, then it dropped: say so
        ({"commands": [OURS_ON], "stick_peak": {"pitch": 0.8}}, "stick"),
        ({"commands": [OURS_ON, BUTTON]}, "command"),
        ({"commands": [OURS_ON], "overspeed": "335 kt, limit 330"}, "overspeed"),
        ({"commands": [OURS_ON, OURS_OFF]}, "vimaan"),  # on, then off: Vimaan's off
        ({"has_power": 0, "stick_peak": {"pitch": 0.8}}, "power"),
        ({"fail_warn": 1}, "failure"),
        ({"commands": [BUTTON], "stick_peak": {"pitch": 0.8}}, "command"),
        ({"stick_peak": {"roll": -0.35}}, "stick"),
        ({"stick_peak": {"pitch": 0.1}}, "unknown"),  # below STICK_MOVED
        ({"has_power": None, "fail_warn": None}, "unknown"),
    ],
)
def test_causes_in_order(kw, cause):
    assert diag(**kw)["cause"] == cause


def test_detail_names_everything_seen():
    got = diag(commands=[BUTTON], stick_peak={"pitch": 0.62, "roll": 0.05})
    assert got["detail"] == "command sim/autopilot/servos_fdir_off; stick pitch +0.62"
    assert got["say"] == "Autopilot disconnected by a switch or button."
    assert diag()["detail"] is None and diag()["say"] == "Autopilot disconnected."


def test_silent_causes():
    for cause in ("reload", "probe", "vimaan"):
        assert d.CALLOUTS[cause] is None
    assert set(d.CALLOUTS) == set(d.CAUSES)


def test_watched_commands_are_unique_and_namespaced():
    assert len(set(d.WATCHED_COMMANDS)) == len(d.WATCHED_COMMANDS)
    assert all(n.startswith(("sim/autopilot/", "laminar/B738/")) for n in d.WATCHED_COMMANDS)


def test_overspeed_comes_after_a_command_and_before_the_stick():
    fast = "335 kt, limit 330"
    assert diag(overspeed=fast)["cause"] == "overspeed"
    assert diag(overspeed=fast)["detail"] == "overspeed 335 kt, limit 330"
    assert diag(overspeed=fast)["say"] == "Autopilot disconnected. Overspeed."
    assert diag(overspeed=fast, commands=[BUTTON])["cause"] == "command"
    assert diag(overspeed=fast, stick_peak={"pitch": 0.8})["cause"] == "overspeed"


# ---- X-Plane's airliner autopilot on trim alone (after the SF50, 2026-11-28) ----
def _hold(w, now, ap_type=d.AIRLINER_AP, servo_pitch=0.0, servos_on=1, vertical_mode=d.ALT_HOLD):
    return w.update(
        now,
        ap_type=ap_type,
        servo_pitch=servo_pitch,
        servos_on=servos_on,
        vertical_mode=vertical_mode,
    )


def test_trim_alone_is_warned_once_it_lasts():
    w = d.TrimOnlyWatch(hold_sec=3.0)
    assert not _hold(w, 0.0) and not _hold(w, 2.9)  # not yet: maybe the servo starting
    assert _hold(w, 3.0)  # now
    assert not _hold(w, 4.0) and not _hold(w, 60.0)  # once per altitude hold


def test_the_a330_on_trim_alone_is_warned_too():
    # After the SF50's runs (2026-12-01) the A330's servo read exactly 0.0 in
    # 20 of 20 samples on altitude hold, sinking at up to 1,000 ft/min.
    w = d.TrimOnlyWatch(hold_sec=3.0)
    assert not _hold(w, 0.0, ap_type=d.A330_AP) and not _hold(w, 2.0, ap_type=d.A330_AP)
    assert _hold(w, 3.0, ap_type=d.A330_AP)
    assert not _hold(w, 4.0, ap_type=d.A330_AP)  # once per altitude hold


def test_a_healthy_a330_is_not_warned():
    # A fresh session's A330 levelling off on altitude hold, once a second
    # (2026-12-01): the servo crossed 0 without ever reading exactly 0.
    w = d.TrimOnlyWatch()
    servos = (0.092, 0.094, 0.084, 0.066, 0.043, 0.018, 0.007, -0.003, -0.006, -0.032, -0.061)
    for i, servo in enumerate(servos):
        assert not _hold(w, float(i), ap_type=d.A330_AP, servo_pitch=servo)


def test_the_servo_moving_starts_the_wait_again():
    w = d.TrimOnlyWatch(hold_sec=3.0)
    assert not _hold(w, 0.0)
    assert not _hold(w, 1.0, servo_pitch=-0.0001)  # it moved: working
    assert not _hold(w, 2.5)  # the wait starts again at 2.5
    assert _hold(w, 5.5)


def test_a_new_altitude_hold_is_warned_again():
    w = d.TrimOnlyWatch(hold_sec=0.0)
    assert _hold(w, 0.0)
    assert not _hold(w, 1.0, vertical_mode=4)  # V/S: altitude hold off
    assert _hold(w, 2.0)  # on again, still on trim alone
    assert not _hold(w, 3.0, servos_on=0)  # autopilot off
    assert _hold(w, 4.0)


def test_a_healthy_737_trimming_hard_is_not_warned():
    # Pulling out of an air start's dive, X-Plane's st55_trim read 1 for 7 s
    # while the servo worked (-0.07 to -0.01): two false warnings from #124.
    w = d.TrimOnlyWatch()
    for i, servo in enumerate((-0.068, -0.070, -0.057, -0.045, -0.032, -0.0157, -0.0095)):
        assert not _hold(w, float(i), servo_pitch=servo)


@pytest.mark.parametrize(
    "ap_type, servo_pitch, servos_on, vertical_mode",
    [
        (2, 0.0, 1, 6),  # a GFC 700 (the SF50, the C172) or an S-TEC may trim: their own way
        (9, 0.0, 1, 6),  # the King Air's
        (0, 0.0, 1, 6),  # the Citation X's (unaffected)
        (d.A330_AP, -0.061, 1, 6),  # the A330 holding altitude on its elevator
        (d.A330_AP, 0.5, 0, 6),  # the A330's servo parked at 0.5, the servos off
        (d.AIRLINER_AP, -0.04, 1, 6),  # the 737 holding altitude on its elevator, as it should
        (d.AIRLINER_AP, None, 1, 6),  # the servo not read
        (d.AIRLINER_AP, 0.0, 0, 6),  # autopilot off
        (d.AIRLINER_AP, 0.0, 1, 4),  # not altitude hold
        (None, None, None, None),  # nothing read (no aircraft yet)
    ],
)
def test_nothing_to_warn(ap_type, servo_pitch, servos_on, vertical_mode):
    w = d.TrimOnlyWatch(hold_sec=0.0)
    assert not _hold(w, 0.0, ap_type, servo_pitch, servos_on, vertical_mode)
    assert not _hold(w, 10.0, ap_type, servo_pitch, servos_on, vertical_mode)
