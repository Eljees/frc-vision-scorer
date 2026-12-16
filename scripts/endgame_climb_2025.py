#!/usr/bin/env python3
"""2025 REEFSCAPE endgame climb / failed-attempt / intentional-park runner & visualiser.

Runs on the last ~25 s of 2025 broadcast footage using:
  * the calibrated endgame barge camera (``web/uploads/calibration_2025hop_barge.json``)
  * ``det_v5`` bumper detections in the barge camera (optional, fast on GPU: ~1.5 s/match)
  * resolved robot trajectories (``reef_attribution.team_tracks``)
  * official TBA endgame outcomes (``reef_gt.json``)

Outputs per match:
  * ``data/prior_years/<event>/endgame/<match>.json`` (per-cage + per-robot breakdown)
  * ``data/prior_years/<event>/endgame/<match>_endgame_sheet.jpg`` (visual verification
    sheet showing the 6 cages, tilted cage overlays, and every robot's final call)
  * ``data/prior_years/<event>/endgame/<match>_endgame.mp4`` (optional 25 s endgame
    clip with live cage tilt gauges, robot labels, and final verdict panel!)

Usage:
  .venv/bin/python scripts/endgame_climb_2025.py 2025hop_qm2 2025hop_qm3 2025hop_qm4
  .venv/bin/python scripts/endgame_climb_2025.py --all --video-clip
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import reef_events as E  # noqa: E402
from web.field import algae_geometry as ageo  # noqa: E402
from web.field import endgame_climb_2025 as ec  # noqa: E402
from web.field import reef_attribution as ra  # noqa: E402
from web.field import reef_reader as rr  # noqa: E402
from web.field import reef_timeline as rt  # noqa: E402
from web.field.calibration import CameraCalibration  # noqa: E402
from web.field.field_model import FieldModel  # noqa: E402

BARGE_CALIB_PATH = ROOT / "web/uploads/calibration_2025hop_barge.json"
ROBOT_WEIGHTS = ROOT / "runs/train/det_v5_yolo26l_1280/weights/best.pt"
OUT_DIR = ROOT / f"data/prior_years/{E.EVENT}/endgame"

CLASS_BGR = {
    "climb_success": (80, 235, 95),          # bright green
    "climb_attempted_failed": (40, 165, 255),  # vivid orange
    "intentional_park": (255, 210, 60),       # cyan-blue
    "no_attempt": (160, 160, 165),            # neutral grey
    "unknown_no_track": (140, 140, 200),
}
CLASS_SHORT = {
    "climb_success": "CLIMBED",
    "climb_attempted_failed": "ATTEMPT-FAIL",
    "intentional_park": "INTENT-PARK",
    "no_attempt": "NO-ATTEMPT",
    "unknown_no_track": "NO-TRACK",
}


def load_barge_view(calib_path: Path = BARGE_CALIB_PATH) -> rr.View:
    d = json.loads(calib_path.read_text())
    cal = CameraCalibration.from_json(d["calibration"])
    x, y, w, h = [int(v) for v in d["crop"]]
    masks = tuple(tuple(int(v) for v in m) for m in (cal.masks or ()))
    return rr.View("barge", cal, (x, y), (w, h), masks=masks)


def _find_video(match: str, explicit: Optional[str] = None) -> Path:
    if explicit:
        return Path(explicit)
    for p in (
        ROOT / f"data/test_footage/{match}.mp4",
        ROOT / f"data/prior_years/{E.EVENT}/{match}.mp4",
    ):
        if p.exists():
            return p
    raise FileNotFoundError(f"Video not found for {match}")


def _detect_endgame_start(cap, fps: float, match_end: float, seam_x: float) -> float:
    """Scan backward/forward around [match_end - 26s, match_end] to find the 3-panel barge switch."""
    t_lo = max(0.0, match_end - 26.0)
    for sec in np.arange(t_lo, match_end, 0.5):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(sec * fps)))
        ok, fr = cap.read()
        if not ok:
            break
        # Check for left & right vertical seams at x ~ 566..574 and x ~ 1348..1358
        hsv = cv2.cvtColor(fr[750:960, :], cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1].mean(axis=0)
        left_seam = sat[562:576].max() > 110
        right_seam = sat[1346:1360].max() > 110
        if left_seam and right_seam:
            return float(sec)
    return max(0.0, match_end - 19.0)


def _run_bumper_detector(model, frames: list[np.ndarray]) -> list[list[dict]]:
    """Batched det_v5 blue_bumper (3) / red_bumper (4) detections on barge crops."""
    if model is None or not frames:
        return [[] for _ in frames]
    out: list[list[dict]] = []
    bs = 16
    for i in range(0, len(frames), bs):
        res_list = model.predict(frames[i:i + bs], classes=[3, 4], conf=0.28, imgsz=960, verbose=False)
        for res in res_list:
            dets = []
            if res.boxes is not None and len(res.boxes):
                xyxy = res.boxes.xyxy.cpu().numpy()
                cls = res.boxes.cls.cpu().numpy()
                cfs = res.boxes.conf.cpu().numpy()
                for b, c, cf in zip(xyxy, cls, cfs):
                    dets.append({
                        "alliance": "blue" if int(c) == 3 else "red",
                        "box": [float(v) for v in b],
                        "conf": float(cf),
                    })
            out.append(dets)
    return out


def _draw_barge_overlay(
    barge_bgr: np.ndarray,
    t_s: float,
    clock_str: str,
    monitor: ec.BargeEndgameMonitor,
    cage_sums: dict[str, ec.CageSummary],
    results: list[ec.RobotEndgameResult],
    team_tracks=None,
) -> np.ndarray:
    vis = barge_bgr.copy()
    # Draw barge zone floor tape
    for al, col in (("blue", (255, 190, 40)), ("red", (60, 80, 255))):
        bz = monitor.barge_zones[al]
        uv, ok = monitor.view.project(bz.corners)
        if ok.sum() >= 3:
            for i in range(4):
                if ok[i] and ok[(i + 1) % 4]:
                    cv2.line(vis, tuple(np.round(uv[i]).astype(int)),
                             tuple(np.round(uv[(i + 1) % 4]).astype(int)), col, 1, cv2.LINE_AA)

    # Draw 6 cage boxes coloured by live engagement state
    ts = np.asarray(monitor.times, float)
    idx_t = int(np.argmin(np.abs(ts - t_s))) if len(ts) else 0
    for c in monitor.cages:
        g = monitor.geoms[c.key]
        cs = cage_sums[c.key]
        live_tilt = monitor._tilt_deg[c.key][idx_t] if len(ts) else 0.0
        col = (40, 180, 255) if (cs.engaged or live_tilt >= 15.0) else (120, 220, 120)
        if g.rest_poly is not None:
            cv2.polylines(vis, [g.rest_poly], True, col, 2, cv2.LINE_AA)
            u_top = int(g.rest_poly[:, 0].mean())
            v_top = max(14, int(g.rest_poly[:, 1].min()) - 6)
            lbl = f"{c.key}"
            if cs.assigned_team:
                lbl += f":{cs.assigned_team}"
            if live_tilt >= 12.0:
                lbl += f" {live_tilt:.0f}d"
            cv2.putText(vis, lbl, (u_top - 22, v_top), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, lbl, (u_top - 22, v_top), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    # Project tracked robots with their classification badge
    teams_map = getattr(team_tracks, "teams", team_tracks) if team_tracks is not None else {}
    res_by_team = {r.team: r for r in results}
    for tm, tr in teams_map.items():
        rts = np.asarray(tr["t"], float)
        if not len(rts):
            continue
        k = int(np.argmin(np.abs(rts - t_s)))
        if abs(rts[k] - t_s) > 1.2:
            continue
        rx, ry = float(tr["xy"][k, 0]), float(tr["xy"][k, 1])
        uv, ok = monitor.view.project(np.array([[rx, ry, 0.35]]))
        if not ok[0]:
            continue
        u, v = int(uv[0, 0]), int(uv[0, 1])
        if not (10 <= u < monitor.w - 10 and 10 <= v < 252):
            continue
        r = res_by_team.get(tm)
        col = CLASS_BGR.get(r.classification, (220, 220, 220)) if r else (220, 220, 220)
        tag = f"{tm} {CLASS_SHORT.get(r.classification, '')}" if r else tm
        cv2.circle(vis, (u, v), 5, col, -1)
        cv2.putText(vis, tag, (u - 30, min(248, v + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, tag, (u - 30, min(248, v + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    cv2.putText(vis, f"{clock_str} (t={t_s:.1f}s)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, f"{clock_str} (t={t_s:.1f}s)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return vis


def _render_verdict_banner(match: str, results: list[ec.RobotEndgameResult], width: int) -> np.ndarray:
    """Compact summary table strip attached to the bottom of the contact sheet."""
    h = 152
    img = np.full((h, width, 3), (24, 26, 30), np.uint8)
    cv2.putText(img, f"{match}  ENDGAME CLIMB ANALYSIS (TBA + Barge Camera + Robot Tracks)",
                (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (240, 240, 240), 2, cv2.LINE_AA)
    col_w = width // 2
    for ci, al in enumerate(("blue", "red")):
        x0 = 14 + ci * col_w
        al_col = (255, 175, 50) if al == "blue" else (70, 90, 255)
        cv2.putText(img, f"{al.upper()} ALLIANCE", (x0, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, al_col, 2, cv2.LINE_AA)
        sub = [r for r in results if r.alliance == al]
        for ri, r in enumerate(sub):
            y = 76 + ri * 24
            col = CLASS_BGR.get(r.classification, (220, 220, 220))
            cage_s = f" [{r.cage}]" if r.cage else ""
            txt = f"{r.team:5s}  TBA={r.tba_endgame:8s} -> {CLASS_SHORT[r.classification]:12s}{cage_s}  (tilt={r.max_cage_tilt_deg:.0f}d, att={r.attempt_score:.2f})"
            cv2.putText(img, txt, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
    return img


def run_match(
    match: str,
    video_override: Optional[str] = None,
    use_yolo: bool = True,
    render_clip: bool = False,
    out_dir: Path = OUT_DIR,
    yolo_model=None,
) -> dict:
    t0 = time.time()
    vid_path = _find_video(match, video_override)
    field = FieldModel.load(E.SEASON)
    barge_view = load_barge_view()
    base_views = E.base_views()
    seam_x = E.standard_seam_x(base_views)

    gt_all = json.loads((ROOT / f"data/prior_years/{E.EVENT}/reef_gt.json").read_text())
    gt = gt_all[match]
    replay = E.load_replay(match)

    cap = cv2.VideoCapture(str(vid_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or E.FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if replay is not None or match in E.CLOCK_CACHE:
        periods, _ = E.match_periods(match, replay)
        t_end = periods.match_end
    else:
        periods = None
        t_end = (n_frames / fps) - 18.0

    ttracks = None
    if replay is not None:
        lineups = {al: [tm.replace("frc", "") for tm in gt["teams"][al]] for al in ("blue", "red")}
        tracks = rt.RobotTracks.from_replay(replay, fps=fps)
        ttracks, _ = ra.team_tracks(tracks, lineups, identity=True)

    t_eg_start = _detect_endgame_start(cap, fps, t_end, seam_x)
    f0 = max(0, int(round(t_eg_start * fps)))
    f1 = min(n_frames - 1, int(round((t_end + 3.0) * fps)))

    # Read endgame barge-cam frames at 10 Hz (stop cleanly if broadcast leaves 3-panel layout!)
    eg_frames: list[tuple[int, float, np.ndarray]] = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    non_3panel_streak = 0
    for f in range(f0, f1 + 1):
        ok, fr = cap.read()
        if not ok:
            break
        if (f - f0) % 3 == 0:
            hsv = cv2.cvtColor(fr[750:960, :], cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1].mean(axis=0)
            if sat[562:576].max() > 110 and sat[1346:1360].max() > 110:
                non_3panel_streak = 0
                eg_frames.append((f, f / fps, barge_view.crop(fr).copy()))
            else:
                non_3panel_streak += 1
                if non_3panel_streak >= 6 and len(eg_frames) >= 10:
                    break

    # Optional det_v5 bumper detection on barge frames
    model = yolo_model
    if use_yolo and model is None and ROBOT_WEIGHTS.exists():
        from ultralytics import YOLO
        model = YOLO(str(ROBOT_WEIGHTS))
    bumper_lists = _run_bumper_detector(model, [im for _, _, im in eg_frames]) if use_yolo else [[] for _ in eg_frames]

    monitor = ec.BargeEndgameMonitor(field, barge_view)
    for (_, t_s, im), bdets in zip(eg_frames, bumper_lists):
        monitor.update(t_s, im, bumper_dets=bdets)

    cage_sums = monitor.summarize_cages()
    results = ec.solve_endgame_climbs(
        field, gt["reef"], gt["teams"], cage_sums,
        team_tracks=ttracks, barge_obs=monitor.barge_robot_obs,
        barge_view=barge_view, periods=periods,
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    # Render 6-panel visual contact sheet + verdict banner
    if eg_frames:
        pick_idx = np.linspace(0, len(eg_frames) - 1, 6, dtype=int)
        tiles = []
        for pi in pick_idx:
            _, t_s, im = eg_frames[pi]
            clk = periods.clock(t_s) if periods is not None else f"{t_s:.1f}s"
            ov = _draw_barge_overlay(im, t_s, clk, monitor, cage_sums, results, ttracks)
            tiles.append(cv2.resize(ov, (440, 196), interpolation=cv2.INTER_AREA))
        grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
        banner = _render_verdict_banner(match, results, grid.shape[1])
        sheet = np.vstack([grid, banner])
        cv2.imwrite(str(out_dir / f"{match}_endgame_sheet.jpg"), sheet)

    # Optional 30 fps endgame overlay clip (barge cam + verdict banner)
    clip_path = None
    if render_clip and eg_frames:
        clip_path = out_dir / f"{match}_endgame.mp4"
        banner = _render_verdict_banner(match, results, barge_view.size[0])
        out_w = barge_view.size[0]
        out_h = barge_view.size[1] + banner.shape[0]
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{out_w}x{out_h}", "-r", f"{fps:.6f}", "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            str(clip_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        for f in range(f0, f1 + 1):
            ok, fr = cap.read()
            if not ok:
                break
            t_s = f / fps
            clk = periods.clock(t_s) if periods is not None else f"{t_s:.1f}s"
            ov = _draw_barge_overlay(barge_view.crop(fr), t_s, clk, monitor, cage_sums, results, ttracks)
            proc.stdin.write(np.vstack([ov, banner]).tobytes())
        proc.stdin.close()
        proc.wait()

    cap.release()

    doc = {
        "match": match,
        "video": str(vid_path),
        "endgame_cam_start_s": round(t_eg_start, 2),
        "match_end_s": round(t_end, 2),
        "has_replay_tracks": ttracks is not None,
        "cages": {k: v.to_dict() for k, v in cage_sums.items()},
        "robots": [r.to_dict() for r in results],
        "runtime_s": round(time.time() - t0, 2),
    }
    (out_dir / f"{match}.json").write_text(json.dumps(doc, indent=2))
    return doc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("matches", nargs="*")
    ap.add_argument("--all", action="store_true", help="Run on 2025hop qm1..qm4")
    ap.add_argument("--no-yolo", action="store_true")
    ap.add_argument("--video-clip", action="store_true", help="Also render endgame MP4 overlay clip")
    args = ap.parse_args()

    matches = list(E.MATCHES.keys()) if args.all else args.matches
    if not matches:
        ap.error("Specify match keys or --all")

    model = None
    if not args.no_yolo and ROBOT_WEIGHTS.exists():
        from ultralytics import YOLO
        model = YOLO(str(ROBOT_WEIGHTS))

    for m in matches:
        doc = run_match(m, use_yolo=not args.no_yolo, render_clip=args.video_clip, yolo_model=model)
        print(f"\n=== {m} ({doc['runtime_s']}s, replay={doc['has_replay_tracks']}) ===")
        for ck, cs in doc["cages"].items():
            print(f"  CAGE {ck}: eng={str(cs['engaged']):5s} ({cs['engaged_score']:.2f}) tilt={cs['max_tilt_deg']:4.1f}d(p90={cs['p90_tilt_deg']:4.1f}d) "
                  f"shift={cs['max_shift_px']:4.1f}px wing={cs['max_wing_occ']:.3f} rest={cs['rest_occ_start']:.2f}->{cs['rest_occ_min']:.2f} team={cs['assigned_team']}")
        for r in doc["robots"]:
            print(f"  {r['alliance']:4s} {r['team']:5s} TBA={r['tba_endgame']:8s} -> {r['classification']:22s} "
                  f"conf={r['conf']:.2f} cage={str(r['cage']):4s} att={r['attempt_score']:.2f} lift={r['max_bumper_lift_px']:4.1f}px | {r['reason']}")


if __name__ == "__main__":
    main()
