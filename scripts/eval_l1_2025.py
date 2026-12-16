#!/usr/bin/env python3
"""Stress-test L1 on full reefs with double-digit or zero teleop trough counts.

Uses the local event export (per-match calibration and clock periods) and
the same video reader as reef_events. The baseline runs on CPU. Optional delivery tracks and
scoreboard OCR use cached detections or local GPU models.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import l1_delivery_tracks as detector, reef_events as E
else:
    import l1_delivery_tracks as detector
    import reef_events as E

from web.field import reef_deliveries as delivery


def stress_cases(gt):
    return [(match, al) for match, doc in gt.items() for al, r in doc["reef"].items()
            if sum(map(len, r["final"]["branches"].values())) == 36
            and (r["final"]["trough"] >= 10 or r["final"]["trough"] == 0)]


def evaluate(job):
    match, meta, assets, folder, output, reread = job
    uploads = assets / "web/uploads"
    event = match.split("_")[0]
    video = folder / f"{match}.mp4"
    path = output / f"{match}.npz"
    if not video.is_file():
        raise FileNotFoundError(video)
    if path.exists() and not reread:
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) == E.READS_VERSION and str(data["calib_version"]) == meta["version"]:
                return
    layout = json.loads((uploads / f"composite_layout_{event}.json").read_text())
    calibs = {}
    for cam in E.CAMERAS:
        file = uploads / f"calibration_{event}_{cam}__{meta['version']}.json"
        calibs[cam] = E.CameraCalibration.from_json(json.loads(file.read_text())["calibration"])
    views = {v.name: v for v in E.rr.views_from_layout(layout, calibs, E.REEF_CAMS)}
    reads = E.read_match(match, {}, views=views, video=video)
    np.savez_compressed(path, calib_version=meta["version"], **reads)


def review_sheet(video, layout, data, periods, times, path):
    """Show the same patch before and after each rise. Stay in its layout."""
    if not times:
        return
    cap = cv2.VideoCapture(str(video))
    canvas = np.full((64 + 132 * len(times), 1100, 3), (29, 22, 19), np.uint8)
    reg = json.loads(str(data["endgame_reg"]))

    def label(text, x, y, scale=0.52, color=(221, 221, 221)):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    label(f"{video.stem}   /   {times[0]['face'].split('_')[0].upper()}   /   L1 TELEOP", 14, 25, 0.64)
    label("VIDEO TIME", 14, 53)
    for j, title in enumerate(("BEFORE", "ESTIMATED TIME", "AFTER")):
        label(title, 200 + j * 300, 53)
    for i, step in enumerate(times):
        y = 64 + i * 132
        cam, view = step["cam"], step["view"]
        x0, y0, w, h = layout["cameras"][cam]["crop"]
        if "@" in view:
            panel = reg[cam]
            x0, x1 = panel["panel"]
            w, y0, h = x1 - x0, panel["y"], panel["h"]
        x, v = step["xy"]
        left, top = np.clip(x - 72, 0, w - 144), np.clip(v - 33, 0, h - 62)
        label(f"{step['face'][-2:]}   {step['t']:.1f} s", 14, y + 32, 0.7, (115, 222, 253))
        label(periods.clock(step["t"]), 14, y + 60)
        label(view.replace("corner_", ""), 14, y + 90)
        frames = data["frames"][data[f"l1/{view}/valid"]]
        for j, offset in enumerate((-2, 0, 2)):
            fi = frames[np.argmin(abs(frames - (step["t"] + offset) * periods.fps))]
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {fi} in {video}")
            crop = frame[y0 + top:y0 + top + 62, x0 + left:x0 + left + 144]
            tile = cv2.resize(crop, (288, 124))
            if j == 1:
                cv2.circle(tile, (2 * (x - left), 2 * (v - top)), 36, (115, 222, 253), 2, cv2.LINE_AA)
            col = 200 + j * 300
            canvas[y:y + 124, col:col + 288] = tile
    cap.release()
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Cannot write {path}")


def visit_tiles(video, calibration, crop, faces, periods, steps):
    """Wide shots around closest approach, including faces without a trough view."""
    if not steps:
        return []
    x0, y0, w, h = crop
    cap = cv2.VideoCapture(str(video))
    rows = []
    try:
        for s in sorted(steps, key=lambda s: s["t"]):
            al, letters = s["face"].split("_")
            face = next(f for f in faces if f.alliance == al and f.letters == letters)
            center = face.center + face.normal * 0.35 + [0, 0, 0.33]
            u, v = np.rint(calibration.field_to_image(center)).astype(int)
            left = x0 + np.clip(u - 158, 0, w - 316)
            top = y0 + np.clip(v - 106, 0, h - 172)
            t = s["attempt"]["t"]
            info = np.full((172, 212, 3), (29, 22, 19), np.uint8)
            evidence = f"+2 at {s['update_s']:.1f} s" if "update_s" in s else f"patch at {s['t']:.1f} s"
            for i, line in enumerate((video.stem, f"{al.upper()}   {letters}", f"visit at {t:.1f} s",
                                      periods.clock(t), evidence)):
                cv2.putText(info, line, (10, 26 + i * 31), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (115, 222, 253) if i == 4 else (230, 230, 230), 1, cv2.LINE_AA)
            tiles = [info]
            for dt in (-1.3, 0, 1.3):
                cap.set(cv2.CAP_PROP_POS_FRAMES, round((t + dt) * periods.fps))
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode visit at {t} s in {video}")
                tiles.append(frame[top:top+172, left:left+316])
            rows.append(np.hstack(tiles))
    finally:
        cap.release()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--event", default="2025gal")
    ap.add_argument("--assets", type=Path, help="directory containing index.json and web/uploads")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--reread", action="store_true")
    ap.add_argument("--sheets", action="store_true", help="generate before/after review sheets")
    ap.add_argument("--deliveries", action="store_true", help="compare robot visits with trough changes")
    ap.add_argument("--score-hints", action="store_true", help="also test +2 OCR hints on Galileo")
    args = ap.parse_args()
    if args.score_hints:
        if args.event != "2025gal":
            ap.error("--score-hints uses the Galileo scoreboard layout")
        args.deliveries = True
    assets = args.assets or E.ROOT / "data/runpod_pull" / args.event / "assets"
    folder = E.ROOT / "data/prior_years" / args.event
    output = folder / "l1_stress"
    output.mkdir(exist_ok=True)
    gt = json.loads((folder / "reef_gt.json").read_text())
    index = json.loads((assets / "index.json").read_text())
    cases = stress_cases(gt)
    jobs = [(m, index[m], assets, folder, output, args.reread) for m in sorted({m for m, _ in cases})]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(evaluate, jobs))
    if args.deliveries:
        matches = sorted({m for m, _ in cases})
        detector.prepare(matches, assets, folder, output, args.reread)
        if args.score_hints:
            detector.prepare_scores(matches, folder, output, E.FPS, args.reread)
        faces = E.slots_and_faces()[1]
    rows = []
    sheets = {"visual": [], "inferred": []}
    for match, al in cases:
        meta = index[match]
        periods, _ = E.match_periods(match, {"summary": meta})
        if abs(meta["fps"] - E.FPS) > 0.01:
            raise ValueError(f"{match}: expected a {E.FPS:.2f} fps broadcast")
        with np.load(output / f"{match}.npz", allow_pickle=False) as data:
            reads = {k: data[k] for k in data if k.startswith("l1/") or k == "frames"
                     or (args.deliveries and (k == "slot_keys" or k.endswith(("__f_in", "__valid"))))}
        result = E.trough_events(reads, periods, gt[match])["by_alliance"][al]
        times = [s for s in result["timed"] if s["period"] == "teleop"]
        suffix = ""
        if args.deliveries:
            file = assets / f"web/uploads/calibration_{args.event}_main__{meta['version']}.json"
            calibration = E.CameraCalibration.from_json(json.loads(file.read_text())["calibration"])
            tracks = detector.bumper_tracks(np.load(output / f"{match}_detections.npy"), calibration, periods.fps)
            updates = []
            if args.score_hints:
                scores = np.load(output / f"{match}_scores.npy")[:, int(al == "red")]
                seconds = np.arange(len(scores)) * detector.SCORE_STEP / periods.fps
                updates = delivery.two_point_updates(scores, seconds, periods)
            extra = delivery.compare(result, reads, periods, tracks, faces, al, updates)
            result["delivery"] = extra
            extra["baseline_final_30s"] = sum(s["t"] >= periods.match_end - 30 for s in times)
            extra["inferred_final_30s"] = sum(s["t"] >= periods.match_end - 30 for s in extra["inferred"])
            result["timed"] = sorted(result["timed"] + extra["visual"], key=lambda s: s["t"])
            result["untimed_teleop"] -= len(extra["visual"])
            times += extra["visual"]
            suffix = (f", baseline {extra['baseline_teleop']}, +{len(extra['visual'])} visual, "
                      f"+{len(extra['inferred'])} inferred, {len(extra['proposals'])} raw extras")
        late = sum(s["t"] >= periods.match_end - 30 for s in times)
        print(f"{match} {al}: {len(times)}/{result['tba_teleop']} timed, {late} in final 30 s{suffix}")
        rows.append(dict(match=match, alliance=al, timed_teleop=len(times), final_30s=late, **result))
        if args.sheets:
            layout = json.loads((assets / f"web/uploads/composite_layout_{args.event}.json").read_text())
            with np.load(output / f"{match}.npz", allow_pickle=False) as data:
                if args.deliveries:
                    for source, tiles in sheets.items():
                        tiles.extend(visit_tiles(folder / f"{match}.mp4", calibration, layout["cameras"]["main"]["crop"],
                                                 faces, periods, extra[source]))
                    review_sheet(folder / f"{match}.mp4", layout, data, periods, extra["visual"],
                                 output / f"{match}_{al}_delivery.jpg")
                else:
                    review_sheet(folder / f"{match}.mp4", layout, data, periods, times, output / f"{match}_{al}.jpg")
    for source, tiles in sheets.items():
        if tiles and not cv2.imwrite(str(output / f"visits_{source}.jpg"), np.vstack(tiles)):
            raise OSError(f"Cannot write {source} visits")
    name = "delivery_summary.json" if args.deliveries else "summary.json"
    (output / name).write_text(json.dumps(rows, indent=2))
    total = sum(r["tba_teleop"] for r in rows)
    visual = sum(r["timed_teleop"] for r in rows)
    print(f"Teleop coverage: {visual}/{total}")
    if args.deliveries:
        high = [r["delivery"] for r in rows if r["tba_teleop"]]
        controls = [r["delivery"] for r in rows if not r["tba_teleop"]]
        print(f"Baseline {sum(d['baseline_teleop'] for d in high)}, "
              f"{sum(d['baseline_with_visit'] for d in high)} with a same-face visit. "
              f"Raw extras on {len(controls)} controls: {sum(len(d['proposals']) for d in controls)}")
        print(f"Relaxed threshold alone before caps: {sum(d['relaxed_candidates_teleop'] for d in high)}, "
              f"plus {sum(d['relaxed_candidates_teleop'] for d in controls)} on controls")
        print(f"Final 30s: {sum(d['baseline_final_30s'] for d in high)} baseline, "
              f"{sum(r['final_30s'] for r in rows)} visual, "
              f"+{sum(d['inferred_final_30s'] for d in high)} inferred")
        if args.score_hints:
            print(f"Including unverified score hints: {visual + sum(len(d['inferred']) for d in high)}/{total}")


if __name__ == "__main__":
    main()
