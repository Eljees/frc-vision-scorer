"""Manta auto-path experiments for an already calibrated event (requires Manta access).

Use ./parallax dev for ordinary local comparisons against the hand labels instead.
Current arms pin both sides of each change. Historical arms need --historical-profile.
"""
from __future__ import annotations
import asyncio, json, subprocess, sys, time
from pathlib import Path

import numpy as np
import websockets

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from scripts.compare_manta import (  # noqa: E402
    load_our_auto_paths, load_manta_auto_paths, assign_alliance, summarize_our_path,
)

HOST = "localhost:8004"
AUTO_ONLY = True  # module global; --full-match sets False (per-arm cfg still wins, see post_job)
# Defaults target qm8; override via CLI for other matches.
MATCH_KEY = "2026cur_qm8"
EVENT_KEY = "2026cur"
VIDEO = None
MATCH = 8
RESULTS = Path("/tmp/frc-ab-qm8.json")

from scripts.archive.qm8_profiles import PROFILES as HISTORICAL  # noqa: E402

_SPEED = {"team_reader": "jev", "read_census": True, "read_keep_evicted": True,
          "sam3_track_fps": 5, "corner_track_stride": 3, "stream_analysis": False}
_SELECTIVE = {**_SPEED, "selective_mask_prop": True, "selective_app_weight": 0.3}
_OLD = {"merge_main_guard": False, "sticky_max_dist_m": 0.0}
_CURRENT = {"merge_main_guard": True, "sticky_max_dist_m": 2.5}
PROFILES = {
    "single": [("baseline", {})],
    "validate": [("guard-off", _OLD), ("guard-on", _CURRENT)],
    "full": [
        ("guard-off", {**_OLD, "relink_max_dist_m": 0.0}),
        ("relink-gate", {**_OLD, "relink_max_dist_m": 3.0}),
        ("guard-on", {**_CURRENT, "relink_max_dist_m": 0.0}),
        ("both", {**_CURRENT, "relink_max_dist_m": 3.0}),
    ],
    "speed": [
        ("B1-fps5-cs3", {**_SPEED, "selective_mask_prop": False}),
        ("B2-+selective", _SELECTIVE),
        ("B3-+stream", {**_SELECTIVE, "stream_analysis": True}),
    ],
    "selective": [("uniform", {"selective_mask_prop": False}),
                  ("selective", {"selective_mask_prop": True})],
    "wl-deinterlace": [("plain", {"window_labels": True, "window_labels_deinterlace": False}),
                       ("deinterlace", {"window_labels": True, "window_labels_deinterlace": True})],
    "window-labels": [
        ("off", {"window_labels": False}),
        ("wl_08", {"window_labels": True, "window_labels_lineup_min_p": 0.8}),
        ("wl_065", {"window_labels": True, "window_labels_lineup_min_p": 0.65}),
    ],
    **{name: HISTORICAL[name] for name in ("wl-fill", "wl-elim", "wl-student", "s4-embedder")},
}
CONFIGS = PROFILES["single"]


def load_event() -> None:
    """Load EVENT_KEY (default 2026cur) so the server has a calibrated event (jobs read event_key
    from the global current_event); without it inference aborts immediately."""
    out = subprocess.run(
        ["curl", "-s", "-X", "POST", "-H", "Content-Type: application/json",
         "-d", json.dumps({"event_key": EVENT_KEY}), f"http://{HOST}/api/event/load"],
        capture_output=True, text=True, timeout=180).stdout
    if '"event_key"' not in out:
        raise RuntimeError(f"event load failed: {out[:200]}")


def restart_server() -> None:
    """Stop/start the app between arms (full-match VRAM hygiene) and reload
    the event. Mirrors web/stop_all.sh + web/start_all.sh + load_event()."""
    subprocess.run([str(REPO / "web/stop_all.sh")], check=False, timeout=120)
    subprocess.run([str(REPO / "web/start_all.sh")], check=True, timeout=120)
    deadline = time.time() + 90
    while time.time() < deadline:
        try:
            out = subprocess.run(
                ["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}",
                 f"http://{HOST}/"], capture_output=True, text=True,
                timeout=10).stdout
            if out in ("200", "404"):
                break
        except Exception:
            pass
        time.sleep(1)
    else:
        raise RuntimeError("server did not come back after restart")
    load_event()


def post_job(cfg: dict) -> str:
    """Create a job via /api/infer (curl multipart); return job_id."""
    config_json = json.dumps({"auto_period_only": AUTO_ONLY, **cfg})
    out = subprocess.run(
        ["curl", "-s", "-F", f"video_file=@{VIDEO}",
         "-F", f"match_key={MATCH_KEY}", "-F", f"config_json={config_json}",
         f"http://{HOST}/api/infer"],
        capture_output=True, text=True, timeout=300).stdout
    return json.loads(out)["job_id"]


def _replay_saved(job_id: str, tries: int = 10, delay: float = 0.5) -> bool:
    """True if a replay row with id == job_id exists (success writes one).
    Polls briefly: the row can lag the websocket close by a moment."""
    import sqlite3
    db = REPO / "frc_scorer.db"
    for _ in range(tries):
        try:
            con = sqlite3.connect(db)
            row = con.execute("SELECT 1 FROM replays WHERE id = ?", (job_id,)).fetchone()
            con.close()
            if row:
                return True
        except sqlite3.Error:
            pass
        time.sleep(delay)
    return False


def _wait_window_labels(job_id: str, timeout_s: float = 600.0, delay: float = 2.0) -> bool:
    """With window_labels on, the job reports "completed" before the finalize
    stage runs, so the replay row and meta.json appear minutes later. Wait for
    the replay and for its summary to carry the stage's stats. 600 s = the
    stage's 360 s deadline plus the re-resolve, reader shutdown and the
    replay's video encode. Warns (but still returns True) when the stage
    aborted."""
    meta = REPO / "web" / "replays" / job_id / "meta.json"
    end = time.time() + timeout_s
    while time.time() < end:
        if _replay_saved(job_id, tries=1, delay=0.0) and meta.exists():
            try:
                summary = json.loads(meta.read_text()).get("summary") or {}
                if "window_labels" in summary:
                    reason = (summary["window_labels"] or {}).get("aborted")
                    if reason:
                        print(f"  WARNING: window_labels aborted for {job_id}: {reason}",
                              flush=True)
                    return True
            except (OSError, ValueError):
                pass
        time.sleep(delay)
    print(f"  WARNING: replay {job_id} has no window_labels summary after {timeout_s:.0f}s",
          flush=True)
    return False


# Per-stage wall-time keys copied from the replay's timings JSON into each
# result row (prefix match for the stream_analysis "stream.*" stats).
# "sam2_tracking" is the pre-rename name of "sam3_tracking" (older replays).
TIMING_KEYS = ("total", "sam3_tracking", "sam2_tracking", "analysis_loop",
               "frame_export", "model_load")


def replay_timings(job_id: str | None) -> dict:
    """Stage wall times for ``job_id`` from the replays table (read-only):
    TIMING_KEYS plus any ``stream.*`` keys. {} if missing/unreadable."""
    import sqlite3
    if not job_id:
        return {}
    db = REPO / "frc_scorer.db"
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT timings FROM replays WHERE id = ?",
                              (job_id,)).fetchone()
        finally:
            con.close()
        t = json.loads(row[0]) if row and row[0] else {}
    except (sqlite3.Error, ValueError, TypeError):
        return {}
    return {k: v for k, v in t.items()
            if k in TIMING_KEYS or k.startswith("stream.")}


async def drive(job_id: str) -> str:
    """Connect the job websocket and drain until it completes; return status.

    The server signals success with a ``type:"complete"`` message and then
    closes the socket, so a close AFTER seeing 'complete' is a success, not a
    failure. Errors arrive as a status/error message before the close.

    The server can occasionally close the socket before the client reads the
    terminal message (observed on longer jobs). On an unexpected close we fall
    back to the durable record: a successful job saves a replay whose id equals
    the job_id, so a matching replay row means the job completed."""
    uri = f"ws://{HOST}/ws/infer/{job_id}"
    saw_complete = False
    async with websockets.connect(uri, max_size=None, ping_interval=20,
                                  ping_timeout=1200) as ws:
        while True:
            try:
                msg = json.loads(await ws.recv())
            except websockets.ConnectionClosed:
                if saw_complete or _replay_saved(job_id):
                    return "completed"
                return "closed"
            except (TypeError, ValueError):
                continue
            t = msg.get("type")
            if t == "complete":
                saw_complete = True                      # drain until the server closes
            if t == "status" and msg.get("status") in ("completed", "error"):
                return msg.get("status")
            if t == "error":
                return "error"


def score(expect_replay: str | None = None) -> dict:
    """Score the newest 2026cur_qm8 replay vs Manta: aggregate mean-NN and
    per-alliance red coverage/tracked-count.

    ``expect_replay``: the arm's job_id. load_our_auto_paths keeps the newest
    replay PER KEY THAT HAS PATHS, so a job that exports zero autonomous_paths
    silently inherits the previous replay's score (2026-07-20: the post-shim
    mux arm scored the prior gir arm's replay bit-for-bit). Refuse that."""
    # Score ONLY this job's replay: load_our_auto_paths is newest-per-SLOT,
    # so a replay missing a slot silently inherits it from an older run.
    ours = load_our_auto_paths(EVENT_KEY, only_replay=expect_replay)
    if expect_replay is not None:
        rids = {rec["replay_id"] for key, rec in ours.items() if key[0] == MATCH}
        if expect_replay not in rids:
            return {"error": f"stale replay scored (job {expect_replay[:8]} "
                             f"exported no paths; newest with paths: "
                             f"{sorted(r[:8] for r in rids)})"}
    tbf = {False: load_manta_auto_paths(EVENT_KEY, False),
           True: load_manta_auto_paths(EVENT_KEY, True)}
    pairs = []
    for alliance in ("blue", "red"):
        pairs += [dict(p, alliance=alliance)
                  for p in assign_alliance(ours, tbf, MATCH, alliance, "off")]
    if not pairs:
        return {"error": "no pairs"}
    red = [p for p in pairs if p["alliance"] == "red"]
    blue = [p for p in pairs if p["alliance"] == "blue"]
    return {
        "agg_meanNN": round(float(np.mean([p["mean_nn_m"] for p in pairs])), 3),
        "blue_meanNN": round(float(np.mean([p["mean_nn_m"] for p in blue])), 3) if blue else None,
        "red_meanNN": round(float(np.mean([p["mean_nn_m"] for p in red])), 3) if red else None,
        "n_blue": len(blue), "n_red": len(red),
        # Identity metrics: scoring pairs geometrically, so a label-only
        # feature (global_identity_resolve) is invisible to meanNN. Count
        # slot-label vs Manta-DS-position mismatches and keep the mapping
        # for cross-run stability diffs.
        "mislabel": sum(1 for p in pairs if p["our_slot"][1:] != str(p["manta_pos"])),
        "slot_map": {p["our_slot"]: f"{p['manta_pos']}:{p['manta_team']}"
                     for p in pairs},
        "red_cov": {str(p["manta_team"]): round(100 * p["coverage_frac"]) for p in red},
        "blue_cov": {str(p["manta_team"]): round(100 * p["coverage_frac"]) for p in blue},
        # Seconds each slot's path starts after the match window opens — a
        # late start is an untracked opening (qm11 6800's first sweep), which
        # span-relative coverage alone cannot see.
        "red_lag": {str(p["manta_team"]): round(p["start_lag_s"], 1) for p in red
                    if p.get("start_lag_s") is not None},
        "blue_lag": {str(p["manta_team"]): round(p["start_lag_s"], 1) for p in blue
                     if p.get("start_lag_s") is not None},
    }


def main(args) -> None:
    global AUTO_ONLY
    AUTO_ONLY = not args.full_match
    load_event()
    print(f"event {EVENT_KEY} loaded", flush=True)
    from urllib.request import urlopen
    with urlopen(f"http://{HOST}/api/settings", timeout=10) as response:
        settings = {k["name"]: k["effective"] for k in json.load(response)["knobs"]}
    results = []
    for idx, (name, cfg) in enumerate(CONFIGS):
        if args.restart_between and idx > 0:
            print("  restarting server between arms...", flush=True)
            restart_server()
        t0 = time.time()
        print(f"\n=== [{name}] config={cfg} ===", flush=True)
        jid, job_s = None, None
        try:
            jid = post_job(cfg)
            print(f"  job_id={jid}; driving...", flush=True)
            status = asyncio.run(drive(jid))
            job_s = round(time.time() - t0)
            print(f"  status={status} in {job_s}s", flush=True)
            if status == "completed" and cfg.get("window_labels", settings["window_labels"]):
                if not _wait_window_labels(jid):
                    raise TimeoutError("Final labels missing")
            time.sleep(3)  # let the replay finish writing
            metrics = score(expect_replay=jid) if status == "completed" else {"error": status}
        except Exception as e:
            metrics = {"error": repr(e)}
        row = {"config": name, "cfg": cfg, "job_id": jid, "job_s": job_s,
               "timings": replay_timings(jid), "metrics": metrics}
        results.append(row)
        RESULTS.write_text(json.dumps(results, indent=2))  # stream partial
        print(f"  metrics={metrics}", flush=True)
        if row["timings"]:
            print(f"  timings={row['timings']}", flush=True)
    # summary table
    print(f"\n\n===== A/B SUMMARY ({MATCH_KEY}) =====", flush=True)
    print(f"{'config':>13} {'aggMeanNN':>10} {'redMeanNN':>10} {'nRed':>5} {'redCov%':>28}", flush=True)
    for r in results:
        m = r["metrics"]
        if "error" in m:
            print(f"{r['config']:>13}  ERROR: {m['error']}", flush=True); continue
        print(f"{r['config']:>13} {m['agg_meanNN']:>10} {str(m['red_meanNN']):>10} "
              f"{m['n_red']:>5} {str(m['red_cov']):>28}", flush=True)
    print(f"\nresults -> {RESULTS}", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--match-key", default=MATCH_KEY)
    ap.add_argument("--match", type=int, help="Manta match number (defaults to the match key's number)")
    ap.add_argument("--video", type=Path, help="Defaults to prepared match footage")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--event", help="event loaded before the jobs (defaults to the match key's event)")
    ap.add_argument("--host", default=HOST, help="app server host:port (default localhost:8004)")
    profiles = ap.add_mutually_exclusive_group()
    profiles.add_argument("--profile", choices=list(PROFILES), default="single")
    profiles.add_argument("--historical-profile", metavar="NAME",
                          help="Replay archived overrides against CURRENT defaults, including possible duplicates")
    ap.add_argument("--full-match", action="store_true",
                    help="process whole matches (auto_period_only=False) unless an arm overrides it")
    ap.add_argument("--restart-between", action="store_true",
                    help="restart the app server between arms (VRAM hygiene for full-match sweeps)")
    a = ap.parse_args()
    from web.field.auto_calibrate import local_video_for
    from web.field.manta import match_number_from_key
    number = match_number_from_key(a.match_key)
    if not number and a.match is None:
        ap.error("Cannot infer Manta number. Specify --match.")
    MATCH_KEY, MATCH, RESULTS = a.match_key, a.match if a.match is not None else number[1], Path(a.results)
    VIDEO = a.video or local_video_for(MATCH_KEY)
    if not VIDEO or not VIDEO.is_file():
        ap.error(f"Use --video or ./parallax dev prepare {MATCH_KEY}")
    HOST = a.host
    EVENT_KEY = a.event or MATCH_KEY.split("_", 1)[0]
    if a.restart_between and HOST != "localhost:8004":
        sys.exit("--restart-between restarts the :8004 server via web/*_all.sh; not allowed with --host")
    if a.historical_profile:
        if a.historical_profile not in HISTORICAL:
            ap.error("Unknown archived profile. See scripts/archive/qm8_profiles.py")
        print("Historical overrides use today's defaults. Some arms may be identical.", file=sys.stderr)
        CONFIGS = HISTORICAL[a.historical_profile]
    else:
        CONFIGS = PROFILES[a.profile]
    main(a)
