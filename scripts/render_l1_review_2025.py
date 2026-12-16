#!/usr/bin/env python3
"""Rebuild the Galileo L1 spot checks after the expanded motion experiment.

Run one match per process. The existing analysis scripts use process-wide
event and camera settings. Keep the HUD inputs separate from normal runs.
"""

import argparse
import collections
import csv
import functools
import json
import subprocess
from pathlib import Path

import algae_and_pieces as algae
import cv2
import endgame_climb_2025 as ec
import l1_delivery_tracks as det
import numpy as np
import reef_events as E
import unified_overlay_2025 as unified
from PIL import Image, ImageDraw

from web.field import overlay_theme as theme
from web.field import reef_deliveries
from web.field.calibration import push_from_camera

folder = E.ROOT / "data/prior_years/2025gal"
stress = folder / "l1_stress"
out = stress / "hud"
final = folder / "unified_overlay"
MATCHES = {"2025gal_sf11m1": "SF11M1", "2025gal_f1m1": "Final 1"}


def configure(m):
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    assets = E.ROOT / "data/runpod_pull/2025gal/assets"
    meta = json.loads((assets / "index.json").read_text())[m]
    E.EVENT = "2025gal"
    E.OUT = out / "reef_events"
    E.CACHE = stress
    E.OFFSETS = E.OUT / "offsets.json"
    E.EMP_MASKS_LOO = E.OUT / "empirical_masks_loo.npz"
    E.EMP_MASKS_ALL = E.OUT / "empirical_masks_all.npz"
    E.CAMERA_CORRECTIONS = {}
    uploads = assets / "web/uploads"
    E.LAYOUT = uploads / "composite_layout_2025gal.json"

    def calib(name):
        return uploads / f"calibration_2025gal_{name}__{meta['version']}.json"

    E.CALIBS = {name: calib(name) for name in E.CAMERAS}
    ec.load_barge_view = functools.partial(ec.load_barge_view, calib("barge"))
    path = out / f"{m}_bumper.json"
    if not path.exists():
        path.write_text(json.dumps(replay(m, meta)))
    rep = json.loads(path.read_text())
    E.load_replay = lambda match: rep


def replay(m, meta):
    from web.students.digit_reader import DigitReader

    rows = np.load(stress / f"{m}_detections.npy")
    c = E.load_calibs()["main"]
    tracks = det.bumper_tracks(rows, c, E.FPS)
    roster = {k: [x[3:] for x in v] for k, v in E.load_gt(m)["teams"].items()}
    boxes = {}
    for f, cls, conf, x0, y0, x1, y1 in rows:
        if cls == 1 or conf < 0.28:
            continue
        p = c.image_to_field(((x0 + x1) / 2, y1), z=0.04)
        if p is not None:
            boxes[int(f), tuple(push_from_camera(c, p, 0.47))] = tuple(np.rint([x0, y0, x1, y1]).astype(int))
    by = collections.defaultdict(list)
    for tid, tr in tracks.tracks.items():
        for f, p in zip(tr["f"], tr["xy"]):
            by[int(f)].append(
                {"slot": tid, "alliance": tr["alliance"], "field_pos": p.tolist(), "state": "visible"}
            )
    cap = cv2.VideoCapture(str(E.video_path(m)))
    robots = []
    crops = []
    for f in range(max(by) + 1):
        if not cap.grab():
            raise ValueError(f"Video ended before {m} frame {f}")
        if f not in by:
            continue
        ok, im = cap.retrieve()
        if not ok:
            raise ValueError(f"Cannot decode {m} frame {f}")
        for r in by[f]:
            x0, y0, x1, y1 = boxes[f, tuple(r["field_pos"])]
            crop = im[max(0, y0 - 2) : y1 + 2, max(0, x0 - 2) : x1 + 2]
            if min(crop.shape[:2]) > 7:
                crops.append(crop.copy())
                robots.append(r)
    cap.release()
    reader = DigitReader()
    predictions = reader.read(crops, [roster] * len(robots), [r["alliance"] for r in robots])
    for r, p in zip(robots, predictions):
        if p["team"] in roster[r["alliance"]] and p["p"] >= 0.85:
            r["team_number"] = p["team"]
            r["confirmed"] = p["read"] == p["team"] and p["p"] >= 0.98
    print(m, len(robots), collections.Counter(r.get("team_number") for r in robots), flush=True)
    return {
        "summary": meta,
        "frames": [{"frame_num": f, "t": f / E.FPS, "robots": by[f]} for f in sorted(by)],
    }


def mm(t):
    ds = round(t * 10)
    return f"{ds // 600:02d}:{ds // 10 % 60:02d}.{ds % 10}"


def candidates(st):
    m = st.match

    def even(path):
        return {r["alliance"]: r for r in json.loads((stress / path).read_text()) if r["match"] == m}

    rows = even("delivery_summary.json")
    releases = even("release_summary.json")
    motion = even("possession/motion/expanded/relative.json")
    # The stress test sampled only red for Finals 1. Its separate blue
    # release and motion passes added zero. Reconstruct the visual baseline.
    for al in st.gt["teams"].keys() - rows.keys():
        row = E.trough_events(st.reads, st.periods, st.gt)["by_alliance"][al]
        tracks = det.bumper_tracks(np.load(stress / f"{m}_detections.npy"), st.views["main"].calib, E.FPS)
        extra = reef_deliveries.compare(row, st.reads, st.periods, tracks, st.faces, al)
        rows[al] = {"timed": row["timed"] + extra["visual"]}
    answer = []
    for al, row in rows.items():
        steps = [
            dict(r, method="PATCH + VISIT" if r.get("source") == "weak_patch" else "TROUGH")
            for r in row["timed"]
        ]
        for source, method in [(releases, "RELEASE"), (motion, "MOTION")]:
            if al not in source:
                continue
            src = source[al]
            if sum(s["period"] == "teleop" for s in steps) != src["baseline"]:
                raise ValueError(f"Stale {method} inputs for {m} {al}")
            steps.extend(
                dict(p, method=method, period="teleop")
                for p in src["proposals"]
                if p["t"] in src["extra_times"]
            )
        for i, s in enumerate(sorted(steps, key=lambda v: v["t"]), 1):
            s.update(
                level="L1",
                alliance=al,
                branch=s["face"][-2:],
                slot=f"{al}_L1_{i}",
                points=3 if s["period"] == "auto" else 2,
            )
            answer.append(s)
    return sorted(answer, key=lambda s: s["t"])


def attach(st, dest):
    """Replace the reconciled L1 totals with vision-only running counts."""
    m = st.match
    st.totals = {al: r["auto"]["trough"] + r["final"]["trough"] for al, r in st.gt["reef"].items()}
    steps = st.steps = candidates(st)
    st.timed = sorted([e for e in st.timed if e["level"] != "L1"] + steps, key=lambda e: e["t"])
    st.l1_count = lambda al, t: sum(s["alliance"] == al and s["t"] <= t for s in steps)
    st.points_at = lambda al, t: sum(e["points"] for e in st.timed if e["alliance"] == al and e["t"] <= t)
    with (dest / f"{m}_L1.csv").open("w") as fp:
        w = csv.writer(fp)
        w.writerow(["Video time", "Seconds", "Period", "Alliance", "Face", "Evidence", "View"])
        for s in steps:
            w.writerow(
                [
                    mm(s["t"]),
                    round(s["t"], 3),
                    s["period"],
                    s["alliance"],
                    s["branch"],
                    s["method"],
                    s.get("view", "main"),
                ]
            )
    st.centers = {}
    for f in st.faces:
        target = f.center + 0.09 * f.normal
        target[2] = 0.51
        st.centers[f"{f.alliance}_{f.letters}"] = np.rint(st.views["main"].project([target])[0][0]).astype(
            int
        )


WHITE = (247, 249, 255)
GOLD = (255, 217, 55)


@functools.lru_cache(None)
def counter(al, n, total, last, detail, active):
    col = (85, 194, 255) if al == "blue" else (255, 108, 123)
    img = Image.new("RGB", (374, 76), (11, 16, 29))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 373, 3), fill=GOLD if active else col)
    d.rectangle((0, 4, 1, 75), fill=(48, 59, 81))

    def txt(x, y, string, size, color=WHITE, font="cond_bold"):
        d.text((x, y), string, font=theme.font(font, size), fill=color, anchor="lm")

    txt(14, 23, al.upper() + " L1", 15, col)
    txt(14, 49, f"{n}", 26, GOLD if active else WHITE, "cond_heavy")
    txt(58, 49, "SEEN", 13)
    txt(116, 49, f"{total} FINAL", 13, (182, 196, 219))
    d.line((198, 13, 198, 59), fill=(58, 71, 96))
    txt(212, 23, last, 15, GOLD if active else WHITE)
    txt(212, 48, detail, 14, GOLD if active else (182, 196, 219), "cond_med")
    for k in range(total):
        d.rectangle(
            (15 + k * 344 // total, 65, 15 + (k + 1) * 344 // total - 4, 68),
            fill=GOLD if active and k == n - 1 else col if k < n else (55, 70, 94),
        )
    return np.asarray(img)[:, :, ::-1].copy()


def stamp(fr, st, t, layout):
    for al, x in [("blue", 586), ("red", 960)]:
        done = [e for e in st.steps if e["alliance"] == al and e["t"] <= t]
        for s in done:
            dt = t - s["t"]
            if dt > 1.9:
                continue
            cam = s.get("view", "main").split("@")[0]
            origin = (st.egv if layout == 1 and cam != "main" else st.views).get(cam)
            if (
                "xy" in s
                and origin is not None
                and (cam == "main" or (layout != 2 and (layout == 1) == ("@" in s["view"])))
            ):
                xy = np.array(s["xy"]) + origin.origin
            else:
                xy = st.centers[s["face"]]
            x0, y0 = map(int, xy)
            radius = 33 + round(13 * max(0, 1 - dt * 3))
            for angle in [0, 90, 180, 270]:
                for color, w in [((9, 15, 25), 6), ((38, 222, 255), 3)]:
                    cv2.ellipse(
                        fr, (x0, y0), (radius, radius), 0, angle + 18, angle + 72, color, w, cv2.LINE_AA
                    )
        active = bool(done and t - done[-1]["t"] <= 2.4)
        if done:
            e = done[-1]
            last = f"{e['branch']}   {mm(e['t'])}"
            detail = e["method"]
        else:
            last = "L1 REVIEW"
            detail = "NO EVENTS YET"
        fr[990:1066, x : x + 374] = counter(al, len(done), st.totals[al], last, detail, active)


class Review:
    CACHE = out
    stamp = staticmethod(stamp)
    attach = staticmethod(attach)


def chapters(m, video):
    title = MATCHES[m]
    doc = json.loads((out / "reef_events" / f"{m}.json").read_text())
    p = doc["periods"]
    steps = list(csv.DictReader((final / f"{m}_L1.csv").open()))
    length = round(
        1000
        * float(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=duration",
                    "-of",
                    "csv=p=0",
                    str(video),
                ]
            )
        )
    )
    cuts = [
        (0, "Galileo | " + title),
        (round((p["auto_start_s"] - 0.5) * 1000), "Autonomous"),
        (round((p["teleop_start_s"] - 0.5) * 1000), "Teleop"),
    ]
    groups = []
    for s in steps:
        t = float(s["Seconds"])
        if not groups or t - groups[-1][0] >= 3:
            groups.append((t, []))
        groups[-1][1].append(
            s["Alliance"].capitalize() + " " + s["Face"] + (" motion" if s["Evidence"] == "MOTION" else "")
        )
    for t, items in groups:
        cuts.append((round((t - 2.5) * 1000), "L1 | " + " + ".join(items)))
    cuts.append((round(p["match_end_s"] * 1000), "Final L1 comparison"))
    cuts.sort()
    meta = out / (m + ".ffmeta")
    lines = [";FFMETADATA1", "title=Galileo 2025 | " + title + " | L1 vision review"]
    for (start, name), end in zip(cuts, [c[0] for c in cuts[1:]] + [length]):
        lines.extend(["[CHAPTER]", "TIMEBASE=1/1000", f"START={start}", f"END={end}", f"title={name}"])
    meta.write_text("\n".join(lines) + "\n")
    dst = final / f"{m}_L1_HUD.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(video),
            "-i",
            str(meta),
            "-map",
            "0:v",
            "-map",
            "0:a?",
            "-map_metadata",
            "1",
            "-map_chapters",
            "1",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(dst),
        ],
        check=True,
    )
    return dst


def write_player():
    data = []
    for match, label in MATCHES.items():
        if not (final / (match + "_L1_HUD.mp4")).is_file():
            continue
        rows = list(csv.DictReader((final / (match + "_L1.csv")).open()))
        gt = json.loads((folder / "reef_gt.json").read_text())[match]["reef"]
        total = sum(a["auto"]["trough"] + a["final"]["trough"] for a in gt.values())
        data.append({"file": match + "_L1_HUD.mp4", "label": label, "rows": rows, "total": total})
    page = Path(__file__).with_name("l1_review_player.html").read_text()
    (final / "L1_review.html").write_text(page.replace("DATASET", json.dumps(data)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", choices=MATCHES)
    m = parser.parse_args().match
    configure(m)
    for key, fn in [("endgame", ec.run_match), ("algae_events", algae.run_match)]:
        if not (out / key / f"{m}.json").exists():
            fn(m, out_dir=out / key)
    if not (E.OUT / f"{m}.json").exists():
        E.run_match(m, offsets_mode="none", masks_mode="none")
    video, _ = unified.render_unified(m, final, out_name=m + "_render.mp4", review=Review)
    dst = chapters(m, video)
    video.unlink()
    write_player()
    print(dst)


if __name__ == "__main__":
    main()
