#!/usr/bin/env python3
"""Test instance tracks on the same teleop L1 visits as the relative motion pass."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

if __package__:
    from . import l1_trajectory_crops as clips
    from .train_l1_possession_2025 import ASSETS, CACHE, E, STRESS, TRAINING, training_dir, visit_key
else:
    import l1_trajectory_crops as clips
    from train_l1_possession_2025 import ASSETS, CACHE, E, STRESS, TRAINING, training_dir, visit_key

from web.field import reef_possession, reef_trajectories


def camera_points(xy, boxes):
    """Undo mirroring and resizing of detector patches in main-camera pixels."""
    sign = np.column_stack((1-2*boxes[:, 3], np.ones(len(boxes))))
    return boxes[:, :2] + ((xy+.5)*192/14-96)*boxes[:, 2:3]/96*sign


def inspect(job):
    row, training = job
    match = row["match"]
    cv2.setNumThreads(1)
    with np.load(CACHE / f"{match}.npz") as data:
        keys, frames, l2 = data["keys"], data["frames"], data["l2"]
    with np.load(CACHE / "motion" / f"{match}.npz") as data:
        if not np.array_equal(keys, data["keys"]) or not np.array_equal(frames, data["frames"]):
            raise ValueError(f"Stale motion boxes in {match}")
        boxes = data["centers"]
    with np.load(training_dir(training) / f"{match}_heldout.npz") as pred:
        xy, scores = camera_points(pred["xy"], boxes), pred["logits"]
    diagnostics = []
    for visit in row["delivery"]["visits"]:
        if not clips.eligible(visit):
            continue
        key = visit_key(match, visit)
        sel = np.flatnonzero(keys == key)
        if not len(sel):
            continue
        with np.load(clips.clip_path(match, visit)) as data:
            images, times, origin, front, distance, scale = (
                data[k] for k in ("images", "frames", "origin", "front", "distance", "scale"))
        f0 = int(times[0])
        peaks = {int(frames[i])-f0: (xy[i]-origin, scores[i]) for i in sel}
        result = reef_trajectories.follow(
            images, peaks, front, distance, float(scale), clips.CENTER,
            round(visit["start"]*E.FPS)-f0, round(visit["end"]*E.FPS)-f0)
        for mode in ("brief", "strict"):
            if mode in result:
                hit = result[mode]
                hit.update(t=round((f0+hit["separation"])/E.FPS, 3), status=visit["status"],
                           face=visit["face"], track=visit["track"], visit_s=visit["t"])
        diagnostics.append(dict(key=key, first_frame=f0, origin=origin.tolist(), visit=visit,
                                l2_before=float(l2[sel[0]]), **result))
    return diagnostics


def combine(row, releases, previous, visits, periods, mode):
    """Only supplement the fixed motion baseline. Keep rejected proposals visible."""
    prior = [s["t"] for s in row["timed"] if s["period"] == "teleop"]
    if len(prior) != releases["baseline"]:
        raise ValueError("Release baseline changed")
    prior += releases["extra_times"]
    if len(prior) != previous["baseline"] or row["tba_teleop"] != previous["official"]:
        raise ValueError("Motion baseline changed")
    prior += previous["extra_times"]
    candidates = []
    for record in visits:
        if record["l2_before"] < .38 or mode not in record:
            continue
        hit = record[mode]
        if not periods.teleop_start <= hit["t"] <= periods.match_end:
            continue
        # Separation can precede the earlier closest-approach timestamp.
        # A second timestamp for the same visit is still just one delivery.
        same = any(h["face"] == hit["face"] and h["track"] == hit["track"]
                   and h["visit_s"] == hit["visit_s"] and h["t"] in previous["extra_times"]
                   for h in previous["proposals"])
        candidates.append(dict(key=record["key"], t=hit["t"], same_visit=same,
                               status="already_timed" if same else hit["status"]))
    extras = reef_possession.reconcile(candidates, prior, row["tba_teleop"])
    return dict(match=row["match"], alliance=row["alliance"], official=row["tba_teleop"],
                baseline=len(prior), baseline_late=previous["final_30s"], proposals=candidates,
                extra_times=extras, final_30s=sum(t >= periods.match_end-30 for t in prior+extras))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", choices=TRAINING, default="expanded")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--review", action="store_true", help="export annotated trajectories")
    args = parser.parse_args()
    clips.prepare(args.jobs, args.refresh)
    index = json.loads((ASSETS / "index.json").read_text())
    rows = json.loads((STRESS / "delivery_summary.json").read_text())
    def by_alliance(path):
        return {(r["match"], r["alliance"]): r for r in json.loads(path.read_text())}
    releases = by_alliance(STRESS / "release_summary.json")
    previous = by_alliance(CACHE / "motion" / args.training / "relative.json")
    output = clips.OUTPUT / args.training
    output.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        records = list(pool.map(inspect, ((row, args.training) for row in rows)))
    all_visits = [v for group in records for v in group]
    (output / "tracks.json").write_text(json.dumps(all_visits, indent=2))
    for mode in ("brief", "strict"):
        summary = []
        for row, visits in zip(rows, records, strict=True):
            key = row["match"], row["alliance"]
            periods, _ = E.match_periods(key[0], {"summary": index[key[0]]})
            result = combine(row, releases[key], previous[key], visits, periods, mode)
            summary.append(result)
        (output / f"{mode}.json").write_text(json.dumps(summary, indent=2))
        print(args.training, mode, "visits", len(all_visits), "before L2", sum(mode in v for v in all_visits),
              "proposals", sum(len(r["proposals"]) for r in summary),
              "baseline", sum(r["baseline"] for r in summary),
              "extras", sum(len(r["extra_times"]) for r in summary),
              "final 30s", sum(r["final_30s"] for r in summary),
              "raw controls", sum(len(r["proposals"]) for r in summary if not r["official"]), flush=True)


    if args.review:
        if __package__:
            from .l1_trajectory_review import review
        else:
            from l1_trajectory_review import review
        review(output, all_visits, previous)


if __name__ == "__main__":
    main()
