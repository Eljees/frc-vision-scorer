"""Decode consecutive fixed-camera frames for candidate L1 robot visits."""
from concurrent.futures import ProcessPoolExecutor
import json

import cv2
import numpy as np

if __package__:
    from . import eval_l1_releases_2025 as release
    from .train_l1_possession_2025 import ASSETS, CACHE, E, FOLDER, STRESS, groups, visit_key
else:
    import eval_l1_releases_2025 as release
    from train_l1_possession_2025 import ASSETS, CACHE, E, FOLDER, STRESS, groups, visit_key

OUTPUT = STRESS / "trajectories"
CENTER = np.array([200, 112])


def eligible(v):
    return (v["status"] not in ("upper_branch", "weak_track") and v["branch_gain"] < .15
            and min(v["approach"], v["leave"]) >= .5)


def clip_path(match, visit):
    return OUTPUT / (visit_key(match, visit).replace("/", "_") + ".npz")


def extract(job):
    match, visits, refresh = job
    cv2.setNumThreads(1)
    visits = [v for v in visits if eligible(v) and (refresh or not clip_path(match, v).exists())]
    if not visits:
        return
    meta = json.loads((ASSETS / "index.json").read_text())[match]
    layout = json.loads((ASSETS / "web/uploads/composite_layout_2025gal.json").read_text())
    file = ASSETS / f"web/uploads/calibration_2025gal_main__{meta['version']}.json"
    cal = E.CameraCalibration.from_json(json.loads(file.read_text())["calibration"])
    view = E.rr.views_from_layout(layout, {"main": cal})[0]
    tracks = release.detector.bumper_tracks(np.load(STRESS / f"{match}_detections.npy"), cal, E.FPS)
    faces = {f"{f.alliance}_{f.letters}": f for f in E.slots_and_faces()[1]}
    cap = cv2.VideoCapture(str(FOLDER / f"{match}.mp4"), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    current = 0
    try:
        for visit in sorted(visits, key=lambda v: v["start"]):
            face = faces[visit["face"]]
            target = face.center + face.normal * .15
            target[2] = .55
            center = np.rint(cal.field_to_image(target)).astype(int)
            origin = center - CENTER
            x, y = origin + view.origin
            f0 = round((visit["start"]-1.6)*E.FPS)
            end = round((visit["end"]+1.35)*E.FPS)
            frames = np.arange(f0, end)
            front, distance, scale = release.trajectory(
                tracks.tracks[int(visit["track"])], face, cal, frames, origin)
            if current > f0 or f0-current > 150:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
                current = f0
            images = []
            while current < end:
                if not cap.grab():
                    raise ValueError(f"Early EOF in {match} at {current}")
                if current >= f0:
                    ok, im = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Decode failed in {match} at {current}")
                    images.append(im[y:y+2*CENTER[1], x:x+2*CENTER[0]].copy())
                current += 1
            if images[0].shape[:2] != tuple(2*CENTER[::-1]):
                raise ValueError(f"Invalid visit box {match} {visit}")
            np.savez(clip_path(match, visit), images=images, frames=frames, origin=origin,
                     front=front, distance=distance, scale=scale)
    finally:
        cap.release()
    print(match, len(visits), flush=True)


def prepare(workers=3, refresh=False):
    OUTPUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(extract, ((m, vs, refresh) for m, vs in groups().items())))


if __name__ == "__main__":
    prepare()
