#!/usr/bin/env python3
"""Compare held-out possession predictions to the Galileo L1 release baseline."""
from __future__ import annotations

import argparse
import json
import subprocess

import cv2
import numpy as np

if __package__:
    from .train_l1_possession_2025 import ASSETS, CACHE, E, FOLDER, STRESS, TRAINING, training_dir, visit_key
else:
    from train_l1_possession_2025 import ASSETS, CACHE, E, FOLDER, STRESS, TRAINING, training_dir, visit_key

from web.field import reef_possession as possession


def score(row, release, periods, predictions=CACHE):
    match = row["match"]
    with np.load(CACHE / f"{match}.npz") as data:
        keys, frames, distance, occupancy, images = (
            data[k] for k in ("keys", "frames", "distance", "l2", "images"))
    with np.load(predictions / f"{match}_heldout.npz") as pred:
        logits, xy = pred["logits"], pred["xy"]
    white = possession.white_support(images, xy)
    return score_crops(row, release, periods, keys, frames, distance, occupancy, images, logits, xy, white)


def score_crops(row, release, periods, keys, frames, distance, occupancy, images, logits, xy, white,
                motion=None):
    """Run the same transition and count gates for each detector variant."""
    match = row["match"]
    baseline = [s["t"] for s in row["timed"] if s["period"] == "teleop"]
    if len(baseline) != release["baseline"]:
        raise ValueError("Refresh the release benchmark after changing the delivery baseline")
    baseline.extend(release["extra_times"])
    candidates, sheets = [], {}
    for visit in row["delivery"]["visits"]:
        sel = np.flatnonzero(keys == visit_key(match, visit))
        if not len(sel):
            continue
        t = frames[sel] / periods.fps
        hit = possession.transition(visit, t, distance[sel], logits[sel], xy[sel],
                                    white[sel], occupancy[sel[0]])
        if hit is None or not periods.teleop_start <= hit["t"] <= periods.match_end:
            continue
        if motion is not None:
            state, flow, raw = motion
            hit["motion"] = [
                dict(t=round(float(frames[i]/periods.fps), 3),
                     kind="carried" if state[i] > 0 else "stationary",
                     xy=xy[i].tolist(), coral=flow[i, :2].round(2).tolist(),
                     mechanism=flow[i, 2:].round(2).tolist(),
                     before=round(float(raw[i]), 3), after=round(float(logits[i]), 3))
                for i in sel if state[i] and logits[i] != raw[i]
            ]
        candidates.append(hit)
        tiles = []
        departure = t[-1]
        if motion is not None:
            # Prefer the peak actually suppressed in the departure window.
            fixed = (t >= visit["end"]-.01) & (t <= visit["end"]+.8) & (state[sel] < 0)
            if fixed.any():
                departure = t[fixed][raw[sel][fixed].argmax()]
        for j, ts in enumerate([*hit["loaded_s"], hit["t"], departure]):
            idx = sel[np.argmin(abs(t-ts))]
            tile = images[idx].copy()
            if j < 2:
                center = np.rint((xy[idx]+.5)*192/14).astype(int)
                cv2.circle(tile, center, 17, (0, 230, 255), 1, cv2.LINE_AA)
            if motion is not None and state[idx]:
                center = np.rint((xy[idx]+.5)*192/14).astype(int)
                # Short forward displacements from this fixed camera box.
                for dy, vector, color in ((-8, flow[idx, :2], (0, 225, 255)),
                                          (8, flow[idx, 2:], (255, 216, 66))):
                    start = center + [0, dy]
                    end = start + np.rint(vector * 2).astype(int)
                    cv2.arrowedLine(tile, start, end, color, 2, cv2.LINE_AA, tipLength=.3)
            tiles.append(tile)
        sheets[hit["t"]] = np.hstack(tiles)
    extras = possession.reconcile(candidates, baseline, row["tba_teleop"])
    result = dict(match=match, alliance=row["alliance"], baseline=len(baseline),
                  official=row["tba_teleop"], proposals=candidates, extra_times=extras,
                  final_30s=sum(ts >= periods.match_end-30 for ts in baseline+extras))
    return result, [sheets[ts] for ts in extras]


def review(rows, sheets, index, output=STRESS):
    """Show the detections and the original interaction, including departure."""
    faces = {f.alliance + "_" + f.letters: f for f in E.slots_and_faces()[1]}
    clips = [(r["match"], h) for r in rows for h in sorted(r["proposals"], key=lambda h: h["t"])
             if not h["overlap"] and h["t"] in r["extra_times"]]
    if not clips:
        return
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "768x684", "-r", "15", "-i", "-", "-c:v", "libx264", "-crf", "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output / "possession_review.mp4")]
    cards = []
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for (match, hit), sheet in zip(clips, sheets, strict=True):
            file = ASSETS / f"web/uploads/calibration_2025gal_main__{index[match]['version']}.json"
            cal = E.CameraCalibration.from_json(json.loads(file.read_text())["calibration"])
            face = faces[hit["face"]]
            center = face.center + face.normal * .65
            center[2] = .65
            x, y = np.rint(cal.field_to_image(center)).astype(int)
            canvas = np.full((684, 768, 3), (29, 22, 19), np.uint8)
            canvas[72:264] = sheet
            title = f"{match}    /    {hit['face'].upper()}    /    Visit estimate {hit['t']:.2f} s"
            if "motion" in hit:
                title = f"{match}   /   {hit['face'].upper()}   /   Visit {hit['t']:.2f} s"
            cv2.putText(canvas, title, (12, 29), 0, .72, (240, 240, 240), 1, cv2.LINE_AA)
            loaded = "Loaded?" if "motion" in hit else "Loaded"
            for j, label in enumerate((loaded, loaded, "Near reef", "Departure")):
                cv2.putText(canvas, label, (j*192+12, 61), 0, .58, (115, 222, 253), 1, cv2.LINE_AA)
            if "motion" in hit:
                cv2.putText(canvas, "CORAL", (567, 29), 0, .46, (0, 225, 255), 1, cv2.LINE_AA)
                cv2.putText(canvas, "Mechanism", (641, 29), 0, .46, (255, 216, 66), 1, cv2.LINE_AA)
            cards.append(canvas[:264].copy())
            cap = cv2.VideoCapture(str(FOLDER / f"{match}.mp4"))
            try:
                start = round((hit["loaded_s"][0] - .65) * E.FPS)
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                for f in range(start, round((hit["departure_s"] + 1.1)*E.FPS)):
                    ok, im = cap.read()
                    if not ok:
                        raise ValueError(f"Cannot decode {match} at frame {f}")
                    canvas[264:304] = (29, 22, 19)
                    cv2.putText(canvas, f"Original view    /    {f/E.FPS:.2f} s    /    Half speed",
                                (12, 292), 0, .6, (230, 230, 230), 1, cv2.LINE_AA)
                    canvas[304:] = cv2.resize(im[y-95:y+95, x-192:x+192], (768, 380))
                    proc.stdin.write(canvas.tobytes())
            finally:
                cap.release()
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command)
    if not cv2.imwrite(str(output / "possession.jpg"), np.vstack(cards)):
        raise OSError("Cannot write possession sheet")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--training", choices=TRAINING, default="galileo")
    args = ap.parse_args()
    predictions = training_dir(args.training)
    output = STRESS if args.training == "galileo" else predictions
    index = json.loads((ASSETS / "index.json").read_text())
    releases = {(r["match"], r["alliance"]): r for r in json.loads((STRESS / "release_summary.json").read_text())}
    rows, sheets = [], []
    for row in json.loads((STRESS / "delivery_summary.json").read_text()):
        m, al = row["match"], row["alliance"]
        periods, _ = E.match_periods(m, {"summary": index[m]})
        result, tiles = score(row, releases[m, al], periods, predictions)
        print(m, al, len(result["proposals"]), result["extra_times"])
        rows.append(result)
        sheets.extend(tiles)
    (output / "possession_summary.json").write_text(json.dumps(rows, indent=2))
    print("Baseline", sum(r["baseline"] for r in rows), "extras", sum(len(r["extra_times"]) for r in rows),
          "late total", sum(r["final_30s"] for r in rows), "raw controls",
          sum(len(r["proposals"]) for r in rows if not r["official"]))
    review(rows, sheets, index, output)


if __name__ == "__main__":
    main()
