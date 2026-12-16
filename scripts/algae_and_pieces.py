#!/usr/bin/env python3
"""2025 REEFSCAPE: unified unscored game-piece tracking + ALGAE scoring pipeline.

Runs on calibrated 2025 broadcast footage (e.g. ``2025hop``) and produces:
  1. **Staged REEF ALGAE** (12 slots): per-frame presence, removal ("dealgae")
     timestamps, confidence, and robot attribution.
  2. **Unscored Floor Pieces** (10 Hz, main + both REEF cams):
     - Floor ALGAE (including the 6 starting coral-mark ALGAE) tracked via
       ``FieldPieceTracker``.
     - Floor CORAL (including the 6 starting coral-mark CORAL) tracked via
       ``FieldPieceTracker``, using static carpet background subtraction +
       YOLO person/robot occlusion masking.
  3. **PROCESSOR ALGAE Scoring** (Blue near wall + Red far wall): entry times,
     robot attribution, and TBA ``wallAlgaeCount`` reconciliation.
  4. **BARGE NET ALGAE Scoring** (30 Hz airborne/elevated tracker + net-area
     step recovery): direct **robot** scores (team-attributed via 3-D vertical
     elevator column alignment) vs **Human Player** throws (constrained by
     opponent processor counts), reconciled against TBA ``netAlgaeCount``.

Usage:
  .venv/bin/python scripts/algae_and_pieces.py 2025hop_qm2
  .venv/bin/python scripts/algae_and_pieces.py --all
  .venv/bin/python scripts/algae_and_pieces.py 2025hop_f1m1 --video data/prior_years/2025hop/2025hop_f1m1.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import reef_events as E  # noqa: E402
from web.field import algae_geometry as ageo  # noqa: E402
from web.field import algae_scoring as asc  # noqa: E402
from web.field import ground_pieces_2025 as gp  # noqa: E402
from web.field import reef_algae_tracker as rat  # noqa: E402
from web.field import reef_attribution as ra  # noqa: E402
from web.field import reef_reader as rr  # noqa: E402
from web.field import reef_timeline as rt  # noqa: E402
from web.field.field_model import FieldModel  # noqa: E402

OUT_DIR = ROOT / f"data/prior_years/{E.EVENT}/algae_events"
PERSON_WEIGHTS = ROOT / "yolo26n.pt"
ROBOT_WEIGHTS = ROOT / "runs/train/det_v5_yolo26l_1280/weights/best.pt"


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


def _replay_positions_by_time(replay: Optional[dict]) -> tuple[np.ndarray, list[list]]:
    """Build (ts, [list of visible robot (x,y)]) lookup from a replay dict."""
    if not replay or not replay.get("frames"):
        return np.zeros(0, float), []
    ts = []
    pos_list = []
    for fr in replay["frames"]:
        ts.append(float(fr["t"]))
        pts = [
            r["field_pos"]
            for r in fr.get("robots", ())
            if r.get("field_pos") and r.get("state", "visible") == "visible"
        ]
        pos_list.append(pts)
    return np.asarray(ts, float), pos_list


def _nearest_robots(ts_arr: np.ndarray, pos_list: list, t_s: float) -> list:
    if not len(ts_arr):
        return []
    i = int(np.searchsorted(ts_arr, t_s))
    if i <= 0:
        idx = 0
    elif i >= len(ts_arr):
        idx = len(ts_arr) - 1
    else:
        idx = i if abs(ts_arr[i] - t_s) < abs(ts_arr[i - 1] - t_s) else i - 1
    if abs(ts_arr[idx] - t_s) > 1.5:
        return []
    return pos_list[idx]


def run_match(
    match: str,
    video_override: Optional[str] = None,
    use_yolo: bool = True,
    use_tba: bool = True,
    out_dir: Path = OUT_DIR,
) -> dict:
    """Run the full 2025 unscored pieces + algae scoring pipeline on one match."""
    t_wall0 = time.time()
    vid_path = _find_video(match, video_override)
    field = FieldModel.load(E.SEASON)
    views = E.base_views()
    vmain = views["main"]
    seam_x = E.standard_seam_x(views)

    # Load replay tracks & TBA GT if available
    replay = E.load_replay(match)
    gt_all = json.loads((ROOT / f"data/prior_years/{E.EVENT}/reef_gt.json").read_text())
    gt = gt_all.get(match)
    tba_proc = ({al: int(gt["reef"][al]["processor_algae"]) for al in ("blue", "red")}
                if (use_tba and gt and "reef" in gt) else None)
    tba_net = ({al: int(gt["reef"][al]["net_algae"]) for al in ("blue", "red")}
               if (use_tba and gt and "reef" in gt) else None)

    cap = cv2.VideoCapture(str(vid_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or E.FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Match periods (from replay / clock cache, or fallback to full match span)
    periods = None
    period_info = None
    if replay is not None or match in E.CLOCK_CACHE:
        periods, period_info = E.match_periods(match, replay)
        f_start = max(0, int((periods.auto_start - 3.0) * fps))
        f_end = min(n_frames, int((periods.match_end + 3.0) * fps))
    else:
        f_start = 0
        f_end = n_frames

    # Resolved robot team tracks for attribution (when replay + GT lineup exist)
    ttracks = None
    if replay is not None and gt is not None:
        lineups = {al: [tm.replace("frc", "") for tm in gt["teams"][al]] for al in ("blue", "red")}
        tracks = rt.RobotTracks.from_replay(replay, fps=fps)
        ttracks, _ = ra.team_tracks(tracks, lineups, identity=True)
    rob_ts, rob_pos_list = _replay_positions_by_time(replay)

    # Optional YOLO person & robot occluder models (makes floor CORAL/ALGAE super clean!)
    person_model = None
    robot_model = None
    if use_yolo:
        from ultralytics import YOLO
        if PERSON_WEIGHTS.exists():
            person_model = YOLO(str(PERSON_WEIGHTS))
        if ROBOT_WEIGHTS.exists():
            robot_model = YOLO(str(ROBOT_WEIGHTS))

    # Build trackers
    reef_algae_slots = ageo.reef_algae_slots(field)
    reef_geoms = {vn: rat.build_reef_algae_geometry(v, reef_algae_slots) for vn, v in views.items()}
    gp_tracker = gp.GroundPiecesTracker2025(field, views, reef_algae_slots=reef_algae_slots)
    proc_mon = asc.ProcessorMonitor(field, vmain)
    net_tracker = asc.BargeNetTracker(field, vmain)

    # 1) Build static carpet background from pre-match / early frames (main + REEF cams)
    bg_frames = {"main": [], "corner_left": [], "corner_right": []}
    pre_t = (periods.auto_start - 2.0) if periods is not None else 5.0
    for dt_s in (-2.0, -1.0, 0.0):
        fi = max(0, min(n_frames - 1, int(round((pre_t + dt_s) * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if ok:
            bg_frames["main"].append(vmain.crop(fr))
    # REEF cams appear once match starts (standard layout)
    early_t = (periods.auto_start + 3.0) if periods is not None else 12.0
    for dt_s in (0.0, 2.0, 4.0):
        fi = max(0, min(n_frames - 1, int(round((early_t + dt_s) * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if ok and rr.detect_layout(fr, seam_x) == "standard":
            bg_frames["corner_left"].append(views["corner_left"].crop(fr))
            bg_frames["corner_right"].append(views["corner_right"].crop(fr))
    gp_tracker.set_background(bg_frames)

    # 2) Pass 1 (30 Hz sequential decode):
    #    - 30 Hz: BargeNetTracker
    #    - 10 Hz (every 3rd frame): ProcessorMonitor + REEF ALGAE reads
    #    - Store 10 Hz frame indices + YOLO person/robot boxes for ground pieces
    ts_10 = []
    ra_scores = {vn: [] for vn in views}
    ra_weights = {vn: [] for vn in views}
    cached_10hz_meta: list[tuple[int, float, str]] = []  # (frame_idx, t_s, layout)

    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
    for f in range(f_start, f_end):
        ok, fr = cap.read()
        if not ok:
            break
        t_s = f / fps
        im_main = vmain.crop(fr)

        # 30 Hz barge net airborne tracker
        net_tracker.update(t_s, im_main)

        if (f - f_start) % 3 == 0:
            lay = rr.detect_layout(fr, seam_x)
            ts_10.append(t_s)
            cached_10hz_meta.append((f, t_s, lay))
            proc_mon.update(t_s, im_main)
            for vn, v in views.items():
                if vn != "main" and lay != "standard":
                    ra_scores[vn].append(np.full(len(reef_algae_slots), np.nan, np.float32))
                    ra_weights[vn].append(np.zeros(len(reef_algae_slots), np.float32))
                else:
                    am = rat.score_algae_mask(im_main if vn == "main" else v.crop(fr))
                    sc, wt = rat.read_reef_algae_frame(am, reef_geoms[vn], len(reef_algae_slots))
                    ra_scores[vn].append(sc)
                    ra_weights[vn].append(wt)

    # Solve REEF ALGAE removals FIRST so floor-piece tracking knows which REEF ALGAE are gone!
    ts_10_arr = np.asarray(ts_10, float)
    ra_s_arr = {k: np.stack(v) for k, v in ra_scores.items()} if len(ts_10_arr) else {}
    ra_w_arr = {k: np.stack(v) for k, v in ra_weights.items()} if len(ts_10_arr) else {}
    fused_s, fused_w = rat.fuse_reef_algae_reads(ra_s_arr, ra_w_arr)
    reef_algae_events, reef_algae_present = rat.solve_reef_algae_removals(
        ts_10_arr, fused_s, fused_w, reef_algae_slots, periods=periods, fps=fps,
    )
    rat.attribute_reef_algae_removals(reef_algae_events, reef_algae_slots, ttracks)

    # Solve PROCESSOR & BARGE NET scoring events
    proc_events = proc_mon.solve(
        team_tracks=ttracks, periods=periods, tba_counts=tba_proc, fps=fps,
    )
    net_events = net_tracker.solve(
        team_tracks=ttracks, processor_events=proc_events, periods=periods,
        tba_net_counts=tba_net, tba_proc_counts=tba_proc, fps=fps,
    )

    # 3) Pass 2 (5 Hz ground pieces: every 6th frame = 0.2 s, batched YOLO on GPU -> fast & crisp!)
    gp_timeline: list[dict] = []
    # Run at 5 Hz (every 2nd 10 Hz sample) for crisp floor tracking + fast GPU batching
    sample_indices = list(range(0, len(cached_10hz_meta), 2))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
    target_frames = {cached_10hz_meta[i][0]: i for i in sample_indices}

    batch_items = []

    def _flush_batch(items):
        if not items:
            return
        # Batch YOLO person & robot inference across views on GPU
        pboxes_list = [{} for _ in items]
        rboxes_list = [{} for _ in items]
        if person_model is not None or robot_model is not None:
            flat_imgs = []
            flat_meta = []
            for bi, item in enumerate(items):
                for vn, im in item["vf"].items():
                    flat_imgs.append(im)
                    flat_meta.append((bi, vn))
            if flat_imgs and person_model is not None:
                pres = person_model.predict(flat_imgs, classes=[0], conf=0.25, imgsz=960, verbose=False)
                for (bi, vn), r in zip(flat_meta, pres):
                    pboxes_list[bi][vn] = r.boxes.xyxy.cpu().numpy().tolist() if r.boxes is not None else []
            if flat_imgs and robot_model is not None:
                rres = robot_model.predict(flat_imgs, classes=[1], conf=0.30, imgsz=1280, verbose=False)
                for (bi, vn), r in zip(flat_meta, rres):
                    rboxes_list[bi][vn] = r.boxes.xyxy.cpu().numpy().tolist() if r.boxes is not None else []

        for bi, item in enumerate(items):
            snap = gp_tracker.update(
                item["t_s"],
                item["vf"],
                robot_positions_m=item["robs"],
                reef_algae_present=item["ra_pres"],
                robot_boxes=rboxes_list[bi],
                person_boxes=pboxes_list[bi],
            )
            snap["frame"] = item["frame"]
            gp_timeline.append(snap)

    for f in range(f_start, f_end):
        ok, fr = cap.read()
        if not ok:
            break
        si = target_frames.get(f)
        if si is None:
            continue
        _, t_s, lay = cached_10hz_meta[si]
        vf = {"main": vmain.crop(fr)}
        if lay == "standard":
            vf["corner_left"] = views["corner_left"].crop(fr)
            vf["corner_right"] = views["corner_right"].crop(fr)
        batch_items.append({
            "frame": f,
            "t_s": t_s,
            "vf": vf,
            "robs": _nearest_robots(rob_ts, rob_pos_list, t_s),
            "ra_pres": reef_algae_present[si] if si < len(reef_algae_present) else None,
        })
        if len(batch_items) >= 8:
            _flush_batch(batch_items)
            batch_items.clear()
    _flush_batch(batch_items)
    cap.release()

    # Build summary stats
    summary = {
        "reef_algae_removed": {
            al: sum(1 for e in reef_algae_events if e.alliance == al and e.removed)
            for al in ("blue", "red")
        },
        "processor_scored": {
            al: sum(1 for e in proc_events[al] if e.counted)
            for al in ("blue", "red")
        },
        "net_scored": {
            al: {
                "total": sum(1 for e in net_events[al] if e.counted),
                "robot": sum(1 for e in net_events[al] if e.counted and e.scorer_type == "robot"),
                "human_player": sum(1 for e in net_events[al] if e.counted and e.scorer_type == "human_player"),
            }
            for al in ("blue", "red")
        },
        "tba": {"processor": tba_proc, "net": tba_net},
        "floor_pieces_mean": {
            "algae": round(float(np.mean([len(s["algae_tracks"]) for s in gp_timeline])) if gp_timeline else 0.0, 2),
            "coral": round(float(np.mean([len(s["coral_tracks"]) for s in gp_timeline])) if gp_timeline else 0.0, 2),
        },
        "floor_pieces_max": {
            "algae": max((len(s["algae_tracks"]) for s in gp_timeline), default=0),
            "coral": max((len(s["coral_tracks"]) for s in gp_timeline), default=0),
        },
    }

    doc = {
        "match": match,
        "video": str(vid_path),
        "fps": fps,
        "periods": period_info,
        "summary": summary,
        "reef_algae": [e.to_dict() for e in reef_algae_events],
        "processor_events": {al: [e.to_dict() for e in proc_events[al]] for al in ("blue", "red")},
        "net_events": {al: [e.to_dict() for e in net_events[al]] for al in ("blue", "red")},
        "ground_timeline": gp_timeline,
        "runtime_s": round(time.time() - t_wall0, 2),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{match}.json"
    out_path.write_text(json.dumps(doc, indent=2))
    return doc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("matches", nargs="*", help="Match keys (e.g. 2025hop_qm2)")
    ap.add_argument("--all", action="store_true", help="Run all 4 core 2025hop matches (qm1..qm4)")
    ap.add_argument("--video", default=None, help="Override video path (single match only)")
    ap.add_argument("--no-yolo", action="store_true", help="Disable YOLO person/robot occluder masking")
    ap.add_argument("--no-tba", action="store_true", help="Run unconstrained without TBA algae totals")
    args = ap.parse_args()

    matches = list(E.MATCHES.keys()) if args.all else args.matches
    if not matches:
        ap.error("Specify one or more match keys or --all")

    for m in matches:
        doc = run_match(
            m,
            video_override=args.video if len(matches) == 1 else None,
            use_yolo=not args.no_yolo,
            use_tba=not args.no_tba,
        )
        s = doc["summary"]
        print(f"\n=== {m} ({doc['runtime_s']}s) ===")
        print(f"  REEF ALGAE removed: {s['reef_algae_removed']}")
        print(f"  PROCESSOR: {s['processor_scored']}  (TBA={s['tba']['processor']})")
        print(f"  BARGE NET: {s['net_scored']}  (TBA={s['tba']['net']})")
        print(f"  FLOOR mean/max: algae={s['floor_pieces_mean']['algae']}/{s['floor_pieces_max']['algae']}, "
              f"coral={s['floor_pieces_mean']['coral']}/{s['floor_pieces_max']['coral']}")
        for al in ("blue", "red"):
            for e in doc["processor_events"][al]:
                if e["counted"]:
                    print(f"    [PROC {al:4s}] t={e['t']:6.2f} ({e['clock']}) team={str(e['team']):6s} conf={e['conf']:.2f} attr={e['attr_conf']:.2f}")
            for e in doc["net_events"][al]:
                if e["counted"]:
                    print(f"    [NET  {al:4s}] t={e['t']:6.2f} ({e['clock']}) {e['scorer_type']:12s} team={str(e['team']):7s} conf={e['conf']:.2f} attr={e['attr_conf']:.2f} {e['note']}")


if __name__ == "__main__":
    main()
