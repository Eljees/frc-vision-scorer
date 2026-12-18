"""Run from the checkout with ./parallax or python -m launcher."""

import argparse
import getpass
import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

from web.version import VERSION

from .config import (
    ANALYSIS_MODES,
    DEFAULTS,
    KEYS,
    MAX_JOBS,
    MODES,
    PROFILES,
    RUNTIMES,
    UPDATE_POLICIES,
    WEB_PORT,
)
from .installer import install_blocker
from .reports import PROVIDERS, medians, report
from .runtime import Runtime, listening


def default_action():
    # X forwarding can set DISPLAY on SSH hosts. Prefer the tunnel there.
    if any(os.getenv(key) for key in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")):
        return "web"
    if platform.system() == "Linux" and not (
        os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
    ):
        return "web"
    return "desktop"


def automatic_count(value):
    if value == "auto":
        return 0
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Choose auto or a whole number.") from None


def parser():
    cli = argparse.ArgumentParser(
        prog="parallax",
        description="Open the desktop launcher, or the local web UI over SSH and on headless Linux.",
    )
    cli.add_argument("--version", action="version", version=VERSION)
    actions = cli.add_subparsers(dest="action")
    from . import dev

    dev.add_commands(actions.add_parser("dev", help="Prepare, run and compare reference matches"))
    for command, help_text in (
        ("desktop", "Request the desktop launcher explicitly"),
        ("web", "Serve the launcher on localhost without opening a window"),
        ("install-desktop", "Create a desktop application shortcut for this checkout"),
        ("profiles", "List hardware profiles"),
        ("update", "Check GitHub for a newer stable release"),
        ("config", "Show the resolved launch plan without secrets"),
        ("setup", "Save launch preferences and optionally enter credentials"),
        ("install", "Fetch missing LFS weights and install missing environments"),
        ("doctor", "Check dependencies, GPU access, model files and launch readiness"),
        ("benchmark", "Measure local inference, frame loading and HUD drawing"),
        ("start", "Start the server in the foreground, Ctrl+C stops it"),
    ):
        p = actions.add_parser(command, help=help_text)
        if command == "update":
            p.add_argument(
                "--install",
                action="store_true",
                help="Download and install the latest stable release if newer",
            )
            continue
        if command == "web":
            p.add_argument(
                "--port",
                type=int,
                metavar="PORT",
                help=f"Launcher port (default {WEB_PORT}, fall back to a free port if busy). Use 0 for a free port.",
            )
            continue
        if command in ("desktop", "install-desktop", "profiles"):
            continue
        p.add_argument("--profile", choices=["auto", *PROFILES])
        p.add_argument(
            "--runtime",
            choices=RUNTIMES,
            help="Use local Python environments or Docker Compose on NVIDIA or AMD Linux",
        )
        p.add_argument("--mode", choices=MODES)
        p.add_argument("--reader", choices=["auto", "local", "hosted"])
        p.add_argument("--port", type=int)
        p.add_argument(
            "--workers",
            type=automatic_count,
            help="auto or 0 for the profile recommendation, 1–3 for a fixed camera limit",
        )
        p.add_argument(
            "--frame-workers",
            type=automatic_count,
            help="auto for benchmark or scorer defaults, 1–64 for a fixed SAM 3 frame loading pool",
        )
        p.add_argument(
            "--jobs",
            type=automatic_count,
            metavar="COUNT",
            help=f"auto or 0 for the profile recommendation, 1–{MAX_JOBS} for a fixed match limit",
        )
        p.add_argument(
            "--parallel-analysis",
            choices=ANALYSIS_MODES,
            help="Use an extra CPU worker within each match (auto follows the profile and job count)",
        )
        p.add_argument("--chunk", type=int, help="SAM 3 frames per chunk")
        if command == "setup":
            p.add_argument(
                "--startup-updates",
                choices=UPDATE_POLICIES,
                help="Check or install stable releases when opening this checkout's desktop or web launcher",
            )
            p.add_argument(
                "--reset",
                action="store_true",
                help="Restore defaults, keeping credentials",
            )
            p.add_argument(
                "--keys", action="store_true", help="Enter credentials privately"
            )
        if command == "install":
            p.add_argument(
                "--dry-run",
                action="store_true",
                help="Show the dependency plan without installing",
            )
            p.add_argument(
                "--repair",
                action="store_true",
                help="Reapply pinned dependencies to existing native environments",
            )
        if command in ("doctor", "benchmark"):
            p.add_argument(
                "--json", action="store_true", help="Print a machine-readable report"
            )
        if command == "benchmark":
            p.add_argument(
                "--export",
                type=Path,
                metavar="FILE",
                help="Write a new shareable hardware report locally",
            )
            p.add_argument(
                "--provider",
                choices=PROVIDERS,
                default="local",
                help="Label the machine in the report",
            )
            choice = p.add_mutually_exclusive_group()
            choice.add_argument(
                "--presets",
                action="store_true",
                help="Compare Speed, Balanced and Detail with SAM 3 on one view and one job. Requires model access.",
            )
            choice.add_argument(
                "--apply",
                action="store_true",
                help="Use measured settings on matching launches",
            )
            choice.add_argument(
                "--clear",
                action="store_true",
                help="Forget saved tuning and return to profile defaults",
            )
        if command == "doctor":
            p.add_argument(
                "--models",
                action="store_true",
                help="Run SAM 3 and PARSeq inference, plus Gemma for local judging",
            )
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    action = args.action or default_action()
    if action == "dev":
        from .dev import dispatch

        return dispatch(args, argv if argv is not None else sys.argv[1:])
    if action == "profiles":
        for name, profile in PROFILES.items():
            print(f"{name:18} {profile.label}")
        return 0
    if action == "install-desktop":
        from .desktop import shortcut

        print(shortcut())
        return 0
    runtime = Runtime()
    if action == "update":
        runtime.check_update()
        if args.install and runtime.available:
            runtime.update()
        print(runtime.message)
        return 0
    if action in ("web", "desktop"):
        from .server import serve

        serve(runtime, desktop=action == "desktop", port=getattr(args, "port", None))
        return 0
    cfg = {} if getattr(args, "reset", False) else runtime.store.load()
    cfg.update({k: v for k, v in vars(args).items() if k in DEFAULTS and v is not None})
    if action == "setup":
        keys = {}
        if args.keys:
            for key in KEYS:
                reply = getpass.getpass(f"{key} (blank keeps, - clears): ")
                if reply:
                    keys[key] = "" if reply == "-" else reply
        runtime.store.save(cfg, keys)
    if action in ("config", "setup"):
        print(json.dumps(runtime.plan(cfg), indent=2))
    elif action == "start":

        def interrupt(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        try:
            runtime.start(cfg)
            print(f"Starting Parallax. Logs: {runtime.log}", flush=True)
            while runtime.running():
                if listening(runtime.port):
                    print(f"Ready at http://127.0.0.1:{runtime.port}", flush=True)
                    runtime.proc.wait()
                    break
                time.sleep(0.5)
            if not runtime.running():
                print(runtime.message, file=sys.stderr)
                return 1
        finally:
            runtime.stop()
    elif action == "install":
        if args.dry_run:
            plan = runtime.plan(cfg)
            blocker = install_blocker(plan, args.repair)
            print(
                json.dumps(
                    {
                        **plan["installation"],
                        "repair": args.repair,
                        "blocked": blocker,
                    },
                    indent=2,
                )
            )
            return int(bool(blocker))
        runtime.install(cfg, repair=args.repair)
        print(runtime.message)
    else:
        measurements = None
        tracking = None
        error = ""
        try:
            if action == "doctor":
                runtime.check(cfg, args.models)
            elif args.clear:
                if args.export:
                    raise ValueError("Cannot export a cleared benchmark.")
                runtime.clear_benchmark()
            else:
                if args.export and args.export.exists():
                    raise ValueError(f"Report already exists: {args.export}")
                if args.presets:
                    cfg = {"runtime": cfg["runtime"], "workers": 1, "jobs": 1}
                    tracking, measurements = runtime.preset_benchmark(cfg)
                else:
                    measurements = runtime.benchmark(cfg, apply=args.apply)
                if args.export:
                    record = report(
                        runtime.plan(cfg), args.provider, measurements, tracking
                    )
                    with args.export.open("x") as output:
                        print(
                            json.dumps(record, indent=2, allow_nan=False), file=output
                        )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            error = str(exc)
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": not error,
                        "checks": runtime.report,
                        "benchmark": measurements,
                        "tracking": tracking,
                        "message": error or runtime.message,
                    },
                    indent=2,
                )
            )
        else:
            for row in runtime.report:
                print(f"[{row['status']}] {row['name']} · {row['detail']}")
            if measurements:
                if tracking:
                    for mode, seconds in medians(tracking).items():
                        print(
                            f"{mode.title()} · {seconds:.2f} s median per 20 s synthetic clip"
                        )
                analysis = "on" if measurements["parallel_analysis"] else "off"
                print(
                    f"Suggested · {measurements['frame_workers']} frame loader workers · parallel analysis {analysis}"
                )
            print(error or runtime.message, file=sys.stderr if error else sys.stdout)
        return int(bool(error))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, TypeError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
