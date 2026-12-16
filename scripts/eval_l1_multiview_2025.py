#!/usr/bin/env python3
"""Score synchronized main and corner evidence against the expanded motion run."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import cv2
import numpy as np

if __package__:
    from . import l1_corner_crops as clips
    from .eval_l1_trajectories_2025 import camera_points
    from .train_l1_possession_2025 import ASSETS, CACHE, E, STRESS, detector, visit_key
else:
    import l1_corner_crops as clips
    from eval_l1_trajectories_2025 import camera_points
    from train_l1_possession_2025 import ASSETS, CACHE, E, STRESS, detector, visit_key

from web.field import reef_multiview, reef_possession


def inspect(match):
    cv2.setNumThreads(1)
    std, late = clips.views_for(match)
    main = std["main"].calib
    tracks = detector.bumper_tracks(np.load(STRESS / f"{match}_detections.npy"), main, E.FPS)
    slots, faces, zones = E.slots_and_faces()
    faces = {f"{f.alliance}_{f.letters}": f for f in faces}
    zones = {z.tag_id: z for z in zones}
    with np.load(CACHE / f"{match}.npz") as data:
        keys, times, l2 = data["keys"], data["frames"], data["l2"]
    with np.load(CACHE / "motion" / f"{match}.npz") as data:
        if not np.array_equal(keys, data["keys"]) or not np.array_equal(times, data["frames"]):
            raise ValueError(f"Stale motion boxes in {match}")
        boxes = data["centers"]
    with np.load(CACHE / "expanded" / f"{match}_heldout.npz") as data:
        xy, scores = camera_points(data["xy"], boxes), data["logits"]
    records = json.loads((clips.OUTPUT / f"{match}.json").read_text())
    for r in records:
        v, first = r["visit"], r["first"]
        key = visit_key(match, v)
        face = faces[v["face"]]
        view = (std if r["layout"] == "standard" else late)[r["cam"]]
        images = np.load(clips.OUTPUT / r["file"], mmap_mode="r")
        # The animated wipe can enter a panel before its seam moves.
        # Keep six frames clear on each side of an interrupted clip.
        lo = 6 if first > round((v["start"]-1.65)*E.FPS) else 0
        hi = len(images) - (6 if first+len(images) < round((v["end"]+1.6)*E.FPS) else 0)
        images = images[lo:hi]
        first += lo
        r.update(first=first, offset=lo, count=len(images))
        frames = first + np.arange(len(images))
        origin, target, scale, hull, front, distance = clips.geometry(
            view, face, zones[face.tag_id], tracks.tracks[int(v["track"])], frames)
        sel = (keys == key) & (times >= first) & (times <= frames[-1])
        peaks = reef_multiview.project_peaks(main, view, origin, times[sel]-first, xy[sel], scores[sel])
        main_l2 = float(l2[keys == key].max(initial=0))
        corner_l2 = clips.branch_occupancy(images, frames, v, view, origin, face, slots)
        result = reef_multiview.follow(
            images, front, distance, peaks, scale, target, hull,
            round(v["start"]*E.FPS)-first, round(v["end"]*E.FPS)-first,
            face.letters in ("EF", "GH", "IJ"))
        for hit in result.values():
            hit["t"] = round((first+hit["frame"])/E.FPS, 3)
            if hit["anchor"] is not None:
                hit["main_xy"] = xy[sel & (times == first+hit["anchor"])][0].round(2).tolist()
        r.update(key=key, origin=origin.tolist(), hull=hull.reshape(-1, 2).tolist(),
                 main_l2=main_l2, corner_l2=corner_l2, **result)
    return records


def combine(row, release, motion, records, periods, modes):
    prior = [s["t"] for s in row["timed"] if s["period"] == "teleop"]
    if len(prior) != release["baseline"]:
        raise ValueError("Release baseline changed")
    prior += release["extra_times"]
    if len(prior) != motion["baseline"] or row["tba_teleop"] != motion["official"]:
        raise ValueError("Motion baseline changed")
    prior += motion["extra_times"]
    previous = {(p["face"], p["track"], p["visit_s"]) for source in (release, motion)
                for p in source["proposals"] if p["t"] in source["extra_times"]}
    proposals = {}
    for mode in modes:
        for r in records:
            v = r["visit"]
            if (r["key"] in proposals or mode not in r or not v["face"].startswith(row["alliance"]+"_")
                    or max(r["main_l2"], r["corner_l2"]) < .38):
                continue
            t = r[mode]["t"]
            if not periods.teleop_start <= t <= periods.match_end:
                continue
            same = (v["face"], v["track"], v["t"]) in previous
            proposals[r["key"]] = dict(
                key=r["key"], file=r["file"], mode=mode, t=t, same_visit=same,
                status="already_timed" if same else v["status"])
    candidates = list(proposals.values())
    extras = reef_possession.reconcile(candidates, prior, row["tba_teleop"])
    return dict(match=row["match"], alliance=row["alliance"], official=row["tba_teleop"],
                baseline=len(prior), baseline_late=motion["final_30s"], proposals=candidates,
                extra_times=extras, final_30s=sum(t >= periods.match_end-30 for t in prior+extras))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--review", action="store_true")
    args = parser.parse_args()
    clips.prepare(args.jobs, args.refresh)
    index = json.loads((ASSETS / "index.json").read_text())
    rows = json.loads((STRESS / "delivery_summary.json").read_text())

    def by_alliance(path):
        return {(r["match"], r["alliance"]): r for r in json.loads(path.read_text())}

    releases = by_alliance(STRESS / "release_summary.json")
    previous = by_alliance(CACHE / "motion/expanded/relative.json")
    matches = list(dict.fromkeys(r["match"] for r in rows))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        records = dict(zip(matches, pool.map(inspect, matches), strict=True))
    visits = [r for group in records.values() for r in group]
    (clips.OUTPUT / "tracks.json").write_text(json.dumps(visits, indent=2))
    print("visits", len({r["key"] for r in visits}), "clips", len(visits))
    for name, modes in (("visible", ("separated", "settled")),
                        ("exploratory", ("separated", "settled", "paired"))):
        summary = []
        for row in rows:
            match = row["match"]
            key = match, row["alliance"]
            periods, _ = E.match_periods(match, {"summary": index[match]})
            summary.append(combine(row, releases[key], previous[key], records[match], periods, modes))
        (clips.OUTPUT / f"{name}.json").write_text(json.dumps(summary, indent=2))
        print(name, "proposals", sum(len(r["proposals"]) for r in summary),
              "baseline", sum(r["baseline"] for r in summary),
              "extras", sum(len(r["extra_times"]) for r in summary),
              "final 30s", sum(r["final_30s"] for r in summary),
              "raw controls", sum(len(r["proposals"]) for r in summary if not r["official"]))
    if args.review:
        if __package__:
            from .l1_corner_review import review
        else:
            from l1_corner_review import review
        review(visits, summary)


if __name__ == "__main__":
    main()
