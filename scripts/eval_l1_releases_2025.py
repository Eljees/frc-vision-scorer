#!/usr/bin/env python3
"""Inspect Galileo manipulator motion after eval_l1_2025.py --deliveries.

Reads the same track IDs and timing baseline, never the scoreboard pixels.
Writes release_summary.json and a review sheet alongside delivery_summary.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

if __package__:
    from . import l1_delivery_tracks as detector, reef_events as E
else:
    import l1_delivery_tracks as detector
    import reef_events as E

from web.field import reef_releases as releases

FOLDER = E.ROOT / "data/prior_years/2025gal"
OUTPUT = FOLDER / "l1_stress"
ASSETS = E.ROOT / "data/runpod_pull/2025gal/assets"
CENTER = np.array([150, 90])


def trajectory(track, face, calibration, frames, origin):
    """Interpolate bumper observations to video rate only during the track."""
    chosen = (track["f"] >= frames[0]) & (track["f"] <= frames[-1])
    if not chosen.any():
        return None
    samples = track["f"][chosen]
    points = track["xy"][chosen]
    normal = face.normal[:2]
    front = np.array([calibration.field_to_image((*(p - .43 * normal), .55)) for p in points])
    front = np.column_stack([np.interp(frames, samples, col) for col in front.T]) - origin
    pose = face.center[:2] + normal * .65
    distance = np.interp(frames, samples, np.linalg.norm(points - pose, axis=1),
                         left=np.inf, right=np.inf)
    heights = [np.linalg.norm(np.subtract(calibration.field_to_image((*p, .05)),
                                          calibration.field_to_image((*p, 1.05)))) for p in points]
    return front, distance, np.median(heights)


def inspect(images, frames, visit, face, slots, view, track, center):
    origin = center - CENTER
    # The normal slot reader masks some back faces. Reproject both L2
    # cylinders here to specifically veto transfers to unoccupied branches.
    pre = images[:16:3].min(axis=3) > 155
    occupancy = []
    for slot in slots:
        if slot.tag_id != face.tag_id or slot.level != "L2":
            continue
        hull = E.rr.silhouette(view, slot)
        if hull is None:
            return None
        mask = np.zeros(images.shape[1:3], np.uint8)
        cv2.fillConvexPoly(mask, np.rint(hull - origin).astype(np.int32), 1)
        if not mask.any():
            return None
        occupancy.append(float(np.median(pre[:, mask > 0].mean(axis=1))))
    if len(occupancy) != 2 or min(occupancy) < .38:
        return None
    cal = view.calib
    path = trajectory(track, face, cal, frames, origin)
    if path is None:
        return None
    front, distance, scale = path
    pose = face.center[:2] + face.normal[:2] * .65
    outward = cal.field_to_image((*pose, .55))[0] - center[0]
    if abs(outward) < .23 * scale:
        return None
    blobs = releases.components(images, scale)
    hit = releases.motion(blobs, front, distance, scale, CENTER, -np.sign(outward))
    if hit is None:
        return None
    for key in ("start", "rim", "last"):
        hit[key + "_s"] = round(float(frames[hit[key + "_frame"]] / E.FPS), 3)
    hit.update(t=hit["rim_s"], face=visit["face"], track=visit["track"], visit_s=visit["t"],
               visit_status=visit["status"], l2_before=np.round(occupancy, 2).tolist(),
               crop_origin=(origin + view.origin).tolist())
    tiles = []
    for key in ("start", "rim", "last", "after"):
        idx = hit[key + "_frame"] if key != "after" else min(hit["last_frame"] + 16, len(images) - 1)
        im = images[idx].copy()
        if key != "after":
            cv2.circle(im, hit[key + "_xy"], 22, (0, 224, 255), 1, cv2.LINE_AA)
        cv2.putText(im, f"{key} {frames[idx]/E.FPS:.2f}s", (6, 20), 0, .5, (0, 224, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    return hit, np.hstack(tiles)


def evaluate(job):
    match, rows = job
    cv2.setNumThreads(1)
    meta = json.loads((ASSETS / "index.json").read_text())[match]
    periods, _ = E.match_periods(match, {"summary": meta})
    layout = json.loads((ASSETS / "web/uploads/composite_layout_2025gal.json").read_text())
    file = ASSETS / f"web/uploads/calibration_2025gal_main__{meta['version']}.json"
    cal = E.CameraCalibration.from_json(json.loads(file.read_text())["calibration"])
    view = E.rr.views_from_layout(layout, {"main": cal})[0]
    tracks = detector.bumper_tracks(np.load(OUTPUT / f"{match}_detections.npy"), cal, periods.fps)
    slots, faces, _ = E.slots_and_faces()
    faces = {f"{f.alliance}_{f.letters}": f for f in faces}
    pending = defaultdict(list)
    for row in rows:
        for visit in row["delivery"]["visits"]:
            if visit["status"] in ("upper_branch", "weak_track") or visit["branch_gain"] >= .15:
                continue
            face = faces[visit["face"]]
            target = face.center + face.normal * .15
            target[2] = .55
            center = np.rint(cal.field_to_image(target)).astype(int)
            start = round((visit["start"] - 1.25) * E.FPS)
            end = round((min(visit["end"], visit["start"] + 7) + 1) * E.FPS)
            pending[start].append((end, center, visit))
    cap = cv2.VideoCapture(str(FOLDER / f"{match}.mp4"), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    active, results = [], defaultdict(list)
    try:
        stop = max((end for batch in pending.values() for end, _, _ in batch), default=0)
        for frame in range(stop):
            if not cap.grab():
                raise ValueError(f"Early EOF in {match} at frame {frame}")
            for end, center, visit in pending.get(frame, ()):
                active.append((frame, end, center, visit, []))
            if not active:
                continue
            ok, im = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode {match} at frame {frame}")
            for start, end, center, visit, images in active:
                x, y = center + view.origin
                images.append(im[y-90:y+90, x-150:x+150].copy())
                if frame + 1 != end:
                    continue
                hit = inspect(np.asarray(images), np.arange(start, end), visit, faces[visit["face"]],
                              slots, view, tracks.tracks[int(visit["track"])], center)
                if hit:
                    results[visit["face"].split("_")[0]].append(hit)
            active = [item for item in active if item[1] > frame + 1]
    finally:
        cap.release()
    output, sheets = [], []
    for row in rows:
        al = row["alliance"]
        hits = [hit for hit, _ in results[al] if periods.teleop_start <= hit["t"] <= periods.match_end]
        extras = releases.reconcile(row, hits)
        for hit, tile in results[al]:
            if "overlap" not in hit:
                continue
            label = "overlap" if hit["overlap"] else "candidate"
            cv2.putText(tile, f"{match}  {hit['face']}  {label}", (6, 169), 0, .52, (0, 224, 255), 1, cv2.LINE_AA)
            sheets.append(tile)
        output.append(dict(match=match, alliance=al, baseline=row["timed_teleop"], official=row["tba_teleop"],
                           final_30s=row["final_30s"] + sum(h["t"] >= periods.match_end-30 for h in extras),
                           proposals=hits, extra_times=[h["t"] for h in extras]))
    return output, sheets


def review_video(rows):
    """Replay each new candidate at one third speed with an unobstructed crop."""
    clips = [(r["match"], h) for r in rows for h in r["proposals"] if h["t"] in r["extra_times"]]
    if not clips:
        return
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "900x636", "-r", "10", "-i", "-", "-c:v", "libx264", "-crf", "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUTPUT / "release_review.mp4")]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for match, hit in clips:
            cap = cv2.VideoCapture(str(FOLDER / f"{match}.mp4"))
            try:
                start = round(hit["start_s"] * E.FPS) - 15
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                x, y = hit["crop_origin"]
                for f in range(start, round(hit["last_s"] * E.FPS) + 30):
                    ok, im = cap.read()
                    if not ok:
                        raise ValueError(f"Cannot decode {match} at {f}")
                    frame = np.full((636, 900, 3), (29, 22, 19), np.uint8)
                    frame[48:588] = cv2.resize(im[y:y+180, x:x+300], (900, 540))
                    cv2.putText(frame, f"{match}   /   {hit['face']}   /   {f/E.FPS:.2f} s   /   1/3 speed",
                                (16, 33), 0, .78, (230, 230, 230), 1, cv2.LINE_AA)
                    text = f"Possible L1 {hit['kind']}     Motion begins {hit['start_s']:.2f} s     Near rim {hit['rim_s']:.2f} s"
                    cv2.putText(frame, text, (16, 620), 0, .68, (115, 222, 253), 1, cv2.LINE_AA)
                    proc.stdin.write(frame.tobytes())
            finally:
                cap.release()
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--video", action="store_true", help="export new candidates in slow motion with ffmpeg")
    args = ap.parse_args()
    groups = defaultdict(list)
    for row in json.loads((OUTPUT / "delivery_summary.json").read_text()):
        groups[row["match"]].append(row)
    rows, sheets = [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for batch, tiles in pool.map(evaluate, groups.items()):
            rows.extend(batch)
            sheets.extend(tiles)
            for r in batch:
                print(r["match"], r["alliance"], len(r["proposals"]), r["extra_times"], flush=True)
    (OUTPUT / "release_summary.json").write_text(json.dumps(rows, indent=2))
    if sheets and not cv2.imwrite(str(OUTPUT / "releases.jpg"), np.vstack(sheets)):
        raise OSError("Failed to write release review")
    if args.video:
        review_video(rows)
    print("Baseline", sum(r["baseline"] for r in rows), "extras", sum(len(r["extra_times"]) for r in rows),
          "late total", sum(r["final_30s"] for r in rows), "raw controls",
          sum(len(r["proposals"]) for r in rows if not r["official"]))


if __name__ == "__main__":
    main()
