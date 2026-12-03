"""python -m simtest <command>: see simtest/__init__.py."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import (
    checklists,
    flights,
    relative,
    scenario,
    tier1,
    tier2,
    tier3,
    tier4,
    voice,
    wake,
    xplane,
)
from .bridge import Bridge, NoAnswer


def _print(data: Any) -> None:
    print(json.dumps(data, indent=2, default=str))


def _say_line(r: dict[str, Any]) -> str:
    if not r.get("ok", True) and r.get("error"):
        return f"✕ {r['error']}"
    slots = " ".join(f"{k}={v}" for k, v in (r.get("slots") or {}).items())
    checks = r.get("checks") or []
    checked = f"  checks {sum(c['ok'] for c in checks)}/{len(checks)} ok" if checks else ""
    return (
        f"heard “{r.get('heard')}” → {r.get('intent')} {slots} → {r.get('outcome')}"
        f"  said: {' / '.join(r.get('replies') or ['(nothing)'])}{checked}"
        f"  ({r.get('latency_ms')} ms)"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m simtest", description=__doc__)
    ap.add_argument("--log-dir", help="the plugin's log folder (default ~/Vimaan_Logs)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bridge", help="switch the test bridge on or off")
    b.add_argument("state", choices=("on", "off"))
    sub.add_parser("status", help="what Vimaan and the sim are doing")

    s = sub.add_parser("say", help="a command, as if spoken")
    s.add_argument("phrase", nargs="?")
    how = s.add_mutually_exclusive_group()
    how.add_argument("--text", action="store_true", help="straight to the model, no recognition")
    how.add_argument("--wav", help="a recording to play instead of generated speech")
    s.add_argument("--voice", default=voice.DEFAULT_VOICE)
    s.add_argument("--json", action="store_true", help="print the full result")

    r = sub.add_parser("read", help="read datarefs (name[i] for one element)")
    r.add_argument("datarefs", nargs="+")
    w = sub.add_parser("write", help="write a dataref")
    w.add_argument("dataref")
    w.add_argument("value", type=float)
    c = sub.add_parser("command", help="run an X-Plane command (counts as the pilot's)")
    c.add_argument("name")
    c.add_argument("--phase", choices=("once", "begin", "end"), default="once")
    pl = sub.add_parser("place", help="put the aircraft in the air, engines running")
    pl.add_argument("--lat", type=float, required=True)
    pl.add_argument("--lon", type=float, required=True)
    pl.add_argument("--alt-ft", type=float, required=True)
    pl.add_argument("--hdg", type=float, required=True, help="degrees true")
    pl.add_argument("--kt", type=float, required=True)
    a = sub.add_parser("airport", help="move to an airport")
    a.add_argument("icao")
    ac = sub.add_parser("aircraft", help="load an aircraft (.acf path)")
    ac.add_argument("path")

    sub.add_parser("launch", help="start X-Plane through Steam and wait for it")
    f = sub.add_parser("fly", help="start a flight in the air, engines running, and get it running")
    f.add_argument("aircraft", help=f"one of {', '.join(xplane.AIRCRAFT)}, or an .acf path")
    f.add_argument("--lat", type=float, default=xplane.TEST_AREA[0])  # west of Portland
    f.add_argument("--lon", type=float, default=xplane.TEST_AREA[1])
    f.add_argument("--alt-ft", type=float, default=6000)
    f.add_argument("--hdg", type=float, default=180, help="degrees true")
    f.add_argument("--kt", type=float, default=150)
    sub.add_parser("quit", help="switch the bridge off and quit X-Plane")
    sub.add_parser("screenshot", help="X-Plane's own screenshot of its window, to see a message")
    rn = sub.add_parser("run", help="run a checklist scenario, unattended, and write a report")
    rn.add_argument(
        "checklist",
        choices=(
            "tier1",
            "tier2",
            "tier3",
            "tier4",
            "relative",
            "checklists-air",
            "wake",
            *flights.FLIGHTS,
        ),
    )
    rn.add_argument("aircraft", choices=(*tier1.SETUPS, "all", "new"))
    rn.add_argument("--text", action="store_true", help="no generated voice: text to the model")
    rn.add_argument(
        "--recordings",
        help="a folder from 'record', or 'latest' (your newest for this checklist): "
        "your voice instead of generated speech",
    )
    rn.add_argument("--voice", default=voice.DEFAULT_VOICE)
    rn.add_argument("--no-fly", action="store_true", help="use the flight already running")
    rn.add_argument("--quit", action="store_true", help="quit X-Plane at the end")
    rn.add_argument("--launch", action="store_true", help="start X-Plane first if it isn't up")

    rec = sub.add_parser("record", help="record your voice for each phrase of a checklist")
    rec.add_argument(
        "checklist",
        choices=(
            "tier1",
            "tier2",
            "tier3",
            "tier4",
            "relative",
            "checklists-ground",
            "checklists-air",
            "wake",
        ),
    )
    rec.add_argument("aircraft", choices=(*tier1.SETUPS, "all", "new"))
    rec.add_argument(
        "--out", help="the folder (default ~/Vimaan_Logs/recordings/...); again to resume"
    )

    v = sub.add_parser("voices", help="offline: what Vimaan's recogniser hears in generated speech")
    v.add_argument("phrases", nargs="+")
    v.add_argument("--voice", action="append", help="voices to try (default: a few clear ones)")

    args = ap.parse_args(argv)
    if args.cmd == "voices":
        return _voices(args)
    if args.cmd in ("launch", "fly", "quit", "screenshot"):
        return _xplane(args)
    if args.cmd == "run":
        return _run(args)
    if args.cmd == "record":
        from . import record

        names = _aircraft(args.aircraft)
        folder = Path(args.out).expanduser() if args.out else record.default_folder(args.checklist)
        return 1 if record.record(args.checklist, names, folder) else 0

    br = Bridge(args.log_dir)
    if args.cmd == "bridge":
        if args.state == "on":
            br.enable()
            print(
                f"Bridge on ({br.flag}). While X-Plane runs, scripts on this Mac can now "
                "control Vimaan and the sim. Vimaan says “Test bridge on”.\n"
                "Turn it off with: python -m simtest bridge off"
            )
        else:
            br.disable()
            print("Bridge off.")
        return 0
    try:
        if args.cmd == "status":
            _print(br.state())
        elif args.cmd == "say":
            if args.wav:
                result = br.say_wav(args.wav)
            elif not args.phrase:
                ap.error("say needs a phrase (or --wav)")
            elif args.text:
                result = br.say_text(args.phrase)
            else:
                result = br.say_wav(voice.synthesize(args.phrase, args.voice))
            _print(result) if args.json else print(_say_line(result))
            return 0 if result.get("ok", True) else 1
        elif args.cmd == "read":
            _print(br.read(*args.datarefs))
        elif args.cmd == "write":
            _print(br.write(args.dataref, args.value))
        elif args.cmd == "command":
            _print(br.command(args.name, args.phase))
        elif args.cmd == "place":
            _print(br.place(args.lat, args.lon, args.alt_ft, args.hdg, args.kt))
        elif args.cmd == "airport":
            _print(br.airport(args.icao))
        elif args.cmd == "aircraft":
            _print(br.aircraft(args.path))
    except NoAnswer as exc:
        print(f"✕ {exc}", file=sys.stderr)
        return 2
    return 0


def _xplane(args: argparse.Namespace) -> int:
    try:
        if args.cmd == "launch":
            print("Starting X-Plane through Steam (pick “X-Plane” if Steam asks)...")
            xplane.launch()
            print("X-Plane is up.")
        elif args.cmd == "fly":
            if not xplane.running():
                raise xplane.XPlaneError("X-Plane isn't running: python -m simtest launch")
            body = xplane.air_start_body(
                args.aircraft, args.lat, args.lon, args.alt_ft, args.hdg, args.kt
            )
            xplane.start_flight_recovering(body)
            print(f"Flying: {args.aircraft} at {args.alt_ft:.0f} ft, {args.kt:.0f} kt.")
        elif args.cmd == "screenshot":
            print(xplane.screenshot() or "✕ no screenshot appeared")
        else:
            Bridge(args.log_dir).disable()
            xplane.quit_xplane()
            print("Asked X-Plane to quit (it asks to confirm unless told not to once).")
    except xplane.XPlaneError as exc:
        print(f"✕ {exc}", file=sys.stderr)
        return 2
    return 0


def _wait_ready(
    br: Bridge, icao: str, wait_sec: float = 240.0, airborne: bool = True
) -> dict[str, Any]:
    """Until Vimaan is ready, on this aircraft, in the air (or on the
    ground), and idle."""
    import time

    deadline = time.monotonic() + wait_sec
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        try:
            last = br.request("state", timeout=5)
        except NoAnswer:
            time.sleep(2)
            continue
        if (
            last.get("ready")
            and last.get("aircraft", {}).get("icao") == icao
            and bool(last.get("on_ground")) != airborne
            and not last.get("busy")
        ):
            return last
        time.sleep(2)
    raise NoAnswer(f"Vimaan not ready on {icao}: last state {last.get('aircraft')}")


def _model_lacks(checklist: str, state: dict) -> str | None:
    """Why the loaded model can't run this checklist, or None. A model from
    before Tier 2 would fail every step for not knowing the commands; Tier 4
    needs a question model (qN) beside the command model."""
    if checklist == "wake":
        if state.get("wake_word"):
            return None
        return (
            "the wake word is off or can't listen here (install L.5.2 or later, "
            "the offline recogniser, and switch it on: vimaan/toggle_wake_word)"
        )
    if checklist == "tier4":
        if tier4.NEEDS_QUESTION_INTENT in (state.get("question_intents") or ()):
            return None
        return (
            "no question model is loaded (install one first: "
            "scripts/install_plugin.py --question-model q2)"
        )
    known = state.get("model_intents")
    needs = {
        "tier2": (tier2.NEEDS_INTENT, "Tier 2", "v20"),
        "tier3": (tier3.NEEDS_INTENT, "Tier 3", "v26"),
        "relative": (relative.NEEDS_INTENT, "relative commands", "v27"),
        "checklists-air": (checklists.NEEDS_INTENT, "checklists", "v28"),
        "checklists-ground": (checklists.NEEDS_INTENT, "checklists", "v28"),
    }
    if checklist not in needs or known is None:
        return None
    intent, tier, version = needs[checklist]
    if intent in known:
        return None
    return f"the loaded model predates {tier} (install {version} or later first)"


def _aircraft(name: str) -> list[str]:
    """ "all": the fleet every checklist passes on; "new": phase L.2's."""
    if name == "all":
        return list(tier1.FLEET)
    if name == "new":
        return list(tier1.NEW)
    return [name]


def _run(args: argparse.Namespace) -> int:
    from datetime import datetime

    br = Bridge(args.log_dir)
    names = _aircraft(args.aircraft)
    failed = 0
    recordings = None
    if args.recordings:
        if args.text:
            print("✕ --text and --recordings: choose one", file=sys.stderr)
            return 2
        from .record import latest_folder, load_recordings

        if args.recordings == "latest":
            try:
                args.recordings = str(latest_folder(args.checklist))
            except FileNotFoundError as exc:
                print(f"✕ {exc}", file=sys.stderr)
                return 2
        recordings = load_recordings(args.recordings)
        print(f"Your voice: {len(recordings)} recordings from {args.recordings}")
    if args.launch and not args.no_fly and not xplane.running():
        print("Starting X-Plane through Steam (pick “X-Plane” if Steam asks)...")
        try:
            xplane.launch()
        except xplane.XPlaneError as exc:
            print(f"✕ {exc}", file=sys.stderr)
            return 2
    for name in names:
        setup = tier1.SETUPS[name]
        print(f"\n=== {args.checklist} on {name} ({setup.icao}) ===")
        flight = args.checklist in flights.FLIGHTS
        if flight and (cant := flights.cannot_fly(args.checklist, name)):
            print(f"· skipped: {cant}")
            continue
        try:
            if not args.no_fly:
                if not xplane.running():
                    raise xplane.XPlaneError("X-Plane isn't running: python -m simtest launch")
                xplane.start_flight_recovering(
                    flights.start_body(args.checklist, name)
                    if flight
                    else xplane.air_start_body(name, *xplane.TEST_AREA, setup.alt_ft, 180, setup.kt)
                )
            br.enable()
            state = _wait_ready(
                br, setup.icao, airborne=args.checklist not in flights.ON_THE_RUNWAY
            )
        except (xplane.XPlaneError, NoAnswer) as exc:
            print(f"✕ {exc}", file=sys.stderr)
            return 2
        if (why := _model_lacks(args.checklist, state)) is not None:
            print(f"✕ {why}", file=sys.stderr)
            return 2
        if name in tier1.TRIM_ONLY_FLEET and (
            since := scenario.sf50_autopilot_since(state.get("events"))
        ):
            print(
                f"⚠ The SF50's autopilot flew in this X-Plane session (from {since[11:16]}):"
                f" X-Plane may now hold the {name}'s altitude on trim alone (it zooms or sinks)."
                " Restart X-Plane for a clean run."
            )
        started = datetime.now().isoformat(timespec="seconds")
        if args.text:
            runner = scenario.Runner(br, voice=None)
        elif recordings is not None:
            from . import understand

            runner = scenario.Runner(
                br, voice=None, recordings=recordings, understood=understand.same
            )
        else:
            from . import understand

            runner = scenario.Runner(br, voice=args.voice, understood=understand.same)
        from .aircraft_file import flap_limits

        limits = flap_limits(state.get("aircraft", {}).get("acf") or "")
        if flight:
            runner.poll_sec = 0.5  # a wait for 50 ft is 7 ft a poll at 800 fpm
            hands = flights.new_hands(name)
            try:
                results = runner.run(flights.FLIGHTS[args.checklist](name, hands))
            except NoAnswer as exc:
                # X-Plane paused under a dialog ("Missing scenery" when a flight
                # wandered off the installed area), or quit.
                print(f"✕ {exc} (python -m simtest screenshot to see why)", file=sys.stderr)
                return 2
            finally:
                hands.release(br)  # the controls given back, whatever happened
        elif args.checklist == "tier2":
            results = runner.run(tier2.steps(name))
        elif args.checklist == "tier3":
            results = runner.run(tier3.steps(name))
        elif args.checklist == "tier4":
            results = runner.run(tier4.steps(name))
        elif args.checklist == "relative":
            results = runner.run(relative.steps(name))
        elif args.checklist == "checklists-air":
            results = runner.run(checklists.air(name))
        elif args.checklist == "wake":
            results = runner.run(wake.steps(name))
        else:
            results = runner.run(tier1.steps(name, vfe_full=limits.get("full")))
        total = scenario.summary(results)
        path = scenario.write_report(
            br.log_dir / "test" / "reports",
            {
                "checklist": args.checklist,
                "aircraft": name,
                "icao": setup.icao,
                "started": started,
                "session": state.get("session"),
                "voice": None
                if args.text
                else (f"recordings {args.recordings}" if recordings is not None else args.voice),
                "flap_limits": limits,
                "summary": total,
                "xplane_state": runner.xplane_state,
                # The rudder and brakes on the runway, tick by tick (flights).
                **({"steering": hands.steer.traces} if flight and hands.steer.traces else {}),
                "steps": results,
            },
        )
        failed += len(total["failed"])
        heard = (
            f", by voice: understood {total['understood_by_voice']}/{total['said_by_voice']}"
            f" (heard word for word {total['heard_exactly']})"
            if total["said_by_voice"]
            else ""
        )
        print(f"{name}: {total['passed']}/{total['steps']} passed{heard}. Report: {path}")
        if runner.xplane_state:
            print(
                f"⚠ {name}: {runner.xplane_state}. Sim checks that failed after it"
                " (marked) are X-Plane's, not Vimaan's."
            )
    if args.quit:
        br.disable()
        xplane.quit_xplane()
    return 1 if failed else 0


def _voices(args: argparse.Namespace) -> int:
    if not voice.available():
        print("✕ macOS 'say' is not available here", file=sys.stderr)
        return 2
    names = args.voice or list(voice.CANDIDATE_VOICES)
    installed = set(voice.voices())
    for name in names:
        if name not in installed:
            print(f"{name}: not installed")
            continue
        right = 0
        for phrase in args.phrases:
            heard = voice.hear(voice.synthesize(phrase, name))
            right += heard == phrase
            mark = "✓" if heard == phrase else "✕"
            print(f"  {mark} {name}: “{phrase}” → “{heard}”")
        print(f"{name}: {right}/{len(args.phrases)} heard exactly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
