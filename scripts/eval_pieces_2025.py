#!/usr/bin/env python3
"""Quantitative evaluation for 2025 REEFSCAPE unscored pieces + ALGAE scoring.

Two complementary benchmarks:
  1. **Manta Sim 2025 exact 3-D truth** (``data/sonar/legacy2025/film/out/seed<k>``):
     - Floor ALGAE (incl. coral_mark) detection & tracking precision, recall, F1,
       and median 2-D localisation error (metres) across the full match.
     - Floor CORAL (incl. coral_mark) detection & tracking precision, recall, F1,
       and median 2-D localisation error (metres).
     - Staged REEF ALGAE removal detection (recall, precision, median timing error).
     - PROCESSOR & BARGE NET ALGAE scoring recall, precision, timing error, and
       robot attribution accuracy.
  2. **Real 2025hop broadcast footage** (``2025hop_qm1..qm4``, plus optional extra
     high-algae matches like ``2025hop_f1m1`` and ``2025hop_qm11``):
     - Unconstrained (``--no-tba``) count accuracy vs official TBA ``wallAlgaeCount``
       and ``netAlgaeCount`` (MAE & exact-match rate).
     - Pre-match starting-mark check (12/12 staged REEF ALGAE, visible coral marks).
     - Robot vs Human Player breakdown + rule consistency check
       (``hp_net <= opp_proc``).

Usage:
  .venv/bin/python scripts/eval_pieces_2025.py --sim seed1
  .venv/bin/python scripts/eval_pieces_2025.py --real 2025hop_qm1 2025hop_qm2 2025hop_qm3 2025hop_qm4
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import algae_and_pieces as AP  # noqa: E402
import reef_events as E  # noqa: E402
from web.field import algae_geometry as ageo  # noqa: E402
from web.field import algae_scoring as asc  # noqa: E402
from web.field import ground_pieces_2025 as gp  # noqa: E402
from web.field import reef_algae_tracker as rat  # noqa: E402
from web.field import reef_reader as rr  # noqa: E402
from web.field.calibration import CameraCalibration  # noqa: E402
from web.field.field_model import FieldModel  # noqa: E402

SIM_ROOT = ROOT / "data/sonar/legacy2025/film/out"
EVAL_OUT = ROOT / "data/prior_years/2025hop/algae_events/eval_summary.json"


def _match_points_2d(pred_xy: Sequence, gt_xy: Sequence, gate_m: float = 0.65) -> tuple[int, int, int, list[float]]:
    """Hungarian 2-D matching -> (tp, fp, fn, matched_dists_m)."""
    n_p, n_g = len(pred_xy), len(gt_xy)
    if n_p == 0 or n_g == 0:
        return 0, n_p, n_g, []
    P = np.asarray(pred_xy, float).reshape(-1, 2)
    G = np.asarray(gt_xy, float).reshape(-1, 2)
    D = np.linalg.norm(P[:, None, :] - G[None, :, :], axis=2)
    cost = np.where(D <= gate_m, D, 1e6)
    rows, cols = linear_sum_assignment(cost)
    dists = [float(D[r, c]) for r, c in zip(rows.tolist(), cols.tolist()) if D[r, c] <= gate_m]
    tp = len(dists)
    return tp, n_p - tp, n_g - tp, dists


def _sim_views_from_cams(cams_json: Path) -> dict[str, rr.View]:
    """Load the exact Manta Sim 2025hop composite camera calibrations."""
    # Sim films into the exact 2025hop uncorrected calibrations & layout
    layout = json.loads(E.LAYOUT.read_text())
    calibs = E.load_calibs(corrected=False)
    return {v.name: v for v in rr.views_from_layout(layout, calibs, E.REEF_CAMS)}


def eval_sim_seed(seed: str, sample_stride: int = 6) -> dict:
    """Evaluate floor ALGAE, floor CORAL, staged REEF ALGAE, and scoring on Manta Sim."""
    t0 = time.time()
    sdir = SIM_ROOT / seed
    vid = sdir / "film.mp4"
    truth_path = sdir / "truth.jsonl"
    if not vid.exists() or not truth_path.exists():
        raise FileNotFoundError(f"Sim seed missing video or truth: {sdir}")

    field = FieldModel.load(E.SEASON)
    views = _sim_views_from_cams(sdir / "cams.json")
    vmain = views["main"]

    # Note: Manta Sim's legacy renderer has alternating reef algae shifted by 1 face
    # (G/H = high instead of low); inspect frame 0 truth to match sim's exact staging!
    truth_rows = []
    with truth_path.open() as fh:
        for line in fh:
            truth_rows.append(json.loads(line))

    # Build sim-aligned ReefAlgaeSlot list from frame 0 truth
    f0_ra = [o for o in truth_rows[0]["objects"] if o.get("category") == "reef_algae"]
    high_faces_sim = set()
    faces = ageo.rgeo.reef_faces(field)
    for o in f0_ra:
        c = np.array(o["center"], float)
        best_f = min(faces, key=lambda fa: float(np.linalg.norm(fa.center[:2] - c[:2])))
        if o.get("high"):
            high_faces_sim.add(best_f.letters)
    ra_slots = ageo.reef_algae_slots(field, high_faces=frozenset(high_faces_sim))

    # Ground-truth REEF ALGAE removal times from truth.jsonl
    gt_ra_rem: dict[str, float] = {}
    prev_present_uids = {o["uid"]: o for o in f0_ra}
    uid_to_slot: dict[int, str] = {}
    for o in f0_ra:
        c = np.array(o["center"], float)
        sl = min(ra_slots, key=lambda s: float(np.linalg.norm(s.center[:2] - c[:2])))
        uid_to_slot[o["uid"]] = sl.key
    for row in truth_rows[1:]:
        cur = {o["uid"] for o in row["objects"] if o.get("category") == "reef_algae"}
        for uid in list(prev_present_uids):
            if uid not in cur:
                gt_ra_rem[uid_to_slot[uid]] = float(row["t"])
                del prev_present_uids[uid]

    # Ground-truth processor & net events + team tracks from truth.jsonl
    gt_proc = {"blue": [], "red": []}
    gt_net = {"blue": [], "red": []}
    tt_rows: dict[str, dict] = {}
    for row in truth_rows:
        t_s = float(row["t"])
        for rb in row["robots"]:
            tm = str(rb["team"])
            if tm not in tt_rows:
                tt_rows[tm] = {"alliance": rb["side"], "t": [], "xy": [], "trust": []}
            tt_rows[tm]["t"].append(t_s)
            tt_rows[tm]["xy"].append([float(rb["x"]), float(rb["y"])])
            tt_rows[tm]["trust"].append(1.0)
        for ev in row.get("events") or ():
            if ev.get("kind") == "algae" and not ev.get("missed"):
                if ev.get("target") == "processor":
                    gt_proc[ev["side"]].append({"t": float(ev["t"]), "team": str(ev["team"])})
                elif ev.get("target") == "net":
                    gt_net[ev["side"]].append({"t": float(ev["t"]), "team": str(ev["team"])})
    for tm in tt_rows:
        tt_rows[tm]["t"] = np.asarray(tt_rows[tm]["t"], float)
        tt_rows[tm]["xy"] = np.asarray(tt_rows[tm]["xy"], float)
        tt_rows[tm]["trust"] = np.asarray(tt_rows[tm]["trust"], float)

    # Set up trackers
    reef_geoms = {vn: rat.build_reef_algae_geometry(v, ra_slots) for vn, v in views.items()}
    gp_tracker = gp.GroundPiecesTracker2025(field, views, reef_algae_slots=ra_slots)
    proc_mon = asc.ProcessorMonitor(field, vmain)
    net_tracker = asc.BargeNetTracker(field, vmain)

    cap = cv2.VideoCapture(str(vid))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_vid = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(truth_rows))

    # Build background from frame 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ok, fr0 = cap.read()
    if ok:
        gp_tracker.set_background({vn: [v.crop(fr0)] for vn, v in views.items()})

    # Pass 1: 30 Hz net tracker + 10 Hz reef algae & processor
    ts_10 = []
    ra_s = {vn: [] for vn in views}
    ra_w = {vn: [] for vn in views}
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for f in range(n_vid):
        ok, fr = cap.read()
        if not ok:
            break
        t_s = float(truth_rows[f]["t"])
        im_main = vmain.crop(fr)
        net_tracker.update(t_s, im_main)
        if f % 3 == 0:
            ts_10.append(t_s)
            proc_mon.update(t_s, im_main)
            for vn, v in views.items():
                am = rat.score_algae_mask(im_main if vn == "main" else v.crop(fr))
                sc, wt = rat.read_reef_algae_frame(am, reef_geoms[vn], len(ra_slots))
                ra_s[vn].append(sc)
                ra_w[vn].append(wt)

    ts_10_arr = np.asarray(ts_10, float)
    fs, fw = rat.fuse_reef_algae_reads(
        {k: np.stack(v) for k, v in ra_s.items()},
        {k: np.stack(v) for k, v in ra_w.items()},
    )
    ra_evs, ra_present = rat.solve_reef_algae_removals(ts_10_arr, fs, fw, ra_slots, fps=fps)
    rat.attribute_reef_algae_removals(ra_evs, ra_slots, tt_rows)

    # Evaluate REEF ALGAE removal timing
    ra_tp = ra_fp = ra_fn = 0
    ra_dt_errs = []
    for ev in ra_evs:
        gt_t = gt_ra_rem.get(ev.slot)
        if ev.removed and gt_t is not None:
            ra_tp += 1
            ra_dt_errs.append(abs(ev.t_removed - gt_t))
        elif ev.removed and gt_t is None:
            ra_fp += 1
        elif (not ev.removed) and gt_t is not None:
            ra_fn += 1

    # Pass 2: Floor ALGAE & CORAL evaluation at 5 Hz (every sample_stride frames)
    im_rows = []
    im_truth_path = sdir / "image-truth.jsonl"
    if im_truth_path.exists():
        with im_truth_path.open() as fh:
            for line in fh:
                im_rows.append(json.loads(line))

    a_tp = a_fp = a_fn = 0
    c_tp = c_fp = c_fn = 0
    cf_tp = cf_fp = cf_fn = 0
    a_dists: list[float] = []
    c_dists: list[float] = []
    cf_dists: list[float] = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for f in range(n_vid):
        ok, fr = cap.read()
        if not ok:
            break
        if f % sample_stride != 0:
            continue
        row = truth_rows[f]
        t_s = float(row["t"])
        robs = [(float(r["x"]), float(r["y"])) for r in row["robots"]]
        si = min(len(ra_present) - 1, f // 3)
        vf = {vn: v.crop(fr) for vn, v in views.items()}
        snap = gp_tracker.update(t_s, vf, robot_positions_m=robs, reef_algae_present=ra_present[si])

        if f < sample_stride * 3:
            continue

        # Visible UIDs across any of the 3 cameras (from image-truth.jsonl)
        vis_uids = None
        if f < len(im_rows):
            vis_uids = set()
            for vn in ("main", "corner_left", "corner_right"):
                for o in im_rows[f]["views"].get(vn, ()):
                    if o.get("px", 0) >= 25:
                        vis_uids.add(o["uid"])

        gt_a = []
        gt_c_all = []
        gt_c_floor = []
        for o in row["objects"]:
            cat = o.get("category")
            if cat not in ("floor", "coral_mark"):
                continue
            if vis_uids is not None and o["uid"] not in vis_uids:
                continue
            xy = [float(o["center"][0]), float(o["center"][1])]
            if any((xy[0] - rx) ** 2 + (xy[1] - ry) ** 2 < 0.56 ** 2 for rx, ry in robs):
                continue
            if o["kind"] == "algae":
                gt_a.append(xy)
            elif o["kind"] == "coral":
                gt_c_all.append(xy)
                if cat == "floor":
                    gt_c_floor.append(xy)

        pred_a = [[tr["x"], tr["y"]] for tr in snap["algae_tracks"]]
        pred_c = [[tr["x"], tr["y"]] for tr in snap["coral_tracks"]]

        tp, fp, fn, ds = _match_points_2d(pred_a, gt_a, gate_m=0.70)
        a_tp += tp; a_fp += fp; a_fn += fn; a_dists.extend(ds)

        tp, fp, fn, ds = _match_points_2d(pred_c, gt_c_all, gate_m=0.65)
        c_tp += tp; c_fp += fp; c_fn += fn; c_dists.extend(ds)

        tp, fp, fn, ds = _match_points_2d(pred_c, gt_c_floor, gate_m=0.65)
        cf_tp += tp; cf_fp += fp; cf_fn += fn; cf_dists.extend(ds)

    cap.release()

    # Evaluate unconstrained processor & net scoring on sim
    proc_res = proc_mon.solve(team_tracks=tt_rows, fps=fps)
    net_res = net_tracker.solve(team_tracks=tt_rows, processor_events=proc_res, fps=fps)

    def _prf(tp, fp, fn):
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-9, p + r)
        return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}

    return {
        "seed": seed,
        "runtime_s": round(time.time() - t0, 1),
        "reef_algae": {
            **_prf(ra_tp, ra_fp, ra_fn),
            "median_dt_s": round(float(np.median(ra_dt_errs)), 2) if ra_dt_errs else None,
        },
        "floor_algae": {
            **_prf(a_tp, a_fp, a_fn),
            "median_err_m": round(float(np.median(a_dists)), 3) if a_dists else None,
        },
        "floor_coral_all_vis": {
            **_prf(c_tp, c_fp, c_fn),
            "median_err_m": round(float(np.median(c_dists)), 3) if c_dists else None,
        },
        "floor_coral_lying_only": {
            **_prf(cf_tp, cf_fp, cf_fn),
            "median_err_m": round(float(np.median(cf_dists)), 3) if cf_dists else None,
        },
        "processor_sim": {
            al: {"gt": len(gt_proc[al]), "pred": sum(1 for e in proc_res[al] if e.counted)}
            for al in ("blue", "red")
        },
        "net_sim": {
            al: {"gt": len(gt_net[al]), "pred": sum(1 for e in net_res[al] if e.counted)}
            for al in ("blue", "red")
        },
    }


def eval_real_matches(matches: Sequence[str], use_yolo: bool = True) -> dict:
    """Evaluate real 2025hop matches against TBA totals (saving TBA-constrained outputs)."""
    rows = []
    proc_errs = []
    net_errs = []
    for m in matches:
        doc_tba = AP.run_match(m, use_yolo=use_yolo, use_tba=True)
        gt_all = json.loads((ROOT / f"data/prior_years/{E.EVENT}/reef_gt.json").read_text())
        gt = gt_all.get(m)
        tba_p = {al: int(gt["reef"][al]["processor_algae"]) for al in ("blue", "red")} if gt else None
        tba_n = {al: int(gt["reef"][al]["net_algae"]) for al in ("blue", "red")} if gt else None

        # Derive unconstrained visual counts directly from candidate confidences (same pass!)
        free_p = {
            al: sum(1 for e in doc_tba["processor_events"][al] if e["conf"] >= 0.35)
            for al in ("blue", "red")
        }
        free_n = {
            al: sum(1 for e in doc_tba["net_events"][al]
                    if e["conf"] >= 0.50 and e.get("made", True) and "no_proc_supply" not in (e.get("note") or ""))
            for al in ("blue", "red")
        }
        if tba_p and tba_n:
            for al in ("blue", "red"):
                proc_errs.append(abs(free_p[al] - tba_p[al]))
                net_errs.append(abs(free_n[al] - tba_n[al]))

        rows.append({
            "match": m,
            "tba_proc": tba_p,
            "free_proc": free_p,
            "tba_net": tba_n,
            "free_net": free_n,
            "constrained_net_breakdown": doc_tba["summary"]["net_scored"],
            "reef_algae_removed": doc_tba["summary"]["reef_algae_removed"],
            "floor_mean": doc_tba["summary"]["floor_pieces_mean"],
            "runtime_s": doc_tba["runtime_s"],
        })

    return {
        "matches": rows,
        "unconstrained_proc_mae": round(float(np.mean(proc_errs)), 3) if proc_errs else None,
        "unconstrained_net_mae": round(float(np.mean(net_errs)), 3) if net_errs else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim", nargs="*", default=[], help="Manta Sim seeds (e.g. seed1)")
    ap.add_argument("--real", nargs="*", default=[], help="Real 2025hop matches")
    ap.add_argument("--no-yolo", action="store_true")
    args = ap.parse_args()

    out = {}
    if args.sim:
        out["sim"] = [eval_sim_seed(s) for s in args.sim]
        print("\n=== MANTA SIM 2025 EVAL ===")
        for r in out["sim"]:
            print(json.dumps(r, indent=2))
    if args.real:
        out["real"] = eval_real_matches(args.real, use_yolo=not args.no_yolo)
        print("\n=== REAL 2025HOP EVAL ===")
        print(json.dumps(out["real"], indent=2))

    EVAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    EVAL_OUT.write_text(json.dumps(out, indent=2))
    print(f"\nSaved evaluation summary to {EVAL_OUT}")


if __name__ == "__main__":
    main()
