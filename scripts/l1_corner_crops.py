"""Fixed corner views for main-camera visits, split at broadcast layout changes."""
from concurrent.futures import ProcessPoolExecutor
import json

import cv2
import numpy as np

if __package__:
    from .train_l1_possession_2025 import ASSETS, E, FOLDER, STRESS, groups, visit_key
else:
    from train_l1_possession_2025 import ASSETS, E, FOLDER, STRESS, groups, visit_key

OUTPUT = STRESS / "multiview"
SIZE = (384, 220)
CAMERA = {al: cam for cam, al in E.REEF_CAMS.items()}


def views_for(match):
    meta = json.loads((ASSETS / "index.json").read_text())[match]
    uploads = ASSETS / "web/uploads"
    layout = json.loads((uploads / "composite_layout_2025gal.json").read_text())
    calibs = {}
    for cam in E.CAMERAS:
        file = uploads / f"calibration_2025gal_{cam}__{meta['version']}.json"
        calibs[cam] = E.CameraCalibration.from_json(json.loads(file.read_text())["calibration"])
    views = {v.name: v for v in E.rr.views_from_layout(layout, calibs, E.REEF_CAMS)}
    with np.load(STRESS / f"{match}.npz") as readings:
        if str(readings["calib_version"]) != meta["version"]:
            raise ValueError(f"Stale view registration for {match}")
        reg = json.loads(str(readings["endgame_reg"]))
    return views, E.endgame_views(views, reg)


def eligible(visit):
    return (visit["face"][-2:] in ("CD", "EF", "GH", "IJ", "KL") and visit["branch_gain"] < .15
            and visit["status"] not in ("weak_track", "upper_branch"))


def target_point(face):
    target = face.center + .09*face.normal
    target[2] = .51
    return target


def corner_box(view, face):
    target = view.project([target_point(face)])[0][0]
    # Leave room on the approach side. The GH rim can sit at the bottom edge.
    x = {"CD": 252, "EF": 252, "GH": 192, "IJ": 132, "KL": 132}[face.letters]
    return np.clip(np.rint(target-[x, 168]).astype(int), 0, np.array(view.size)-SIZE)


def prefix(match, visit):
    return visit_key(match, visit).replace("/", "_")


def extract(job):
    match, visits, refresh = job
    cv2.setNumThreads(1)
    path = OUTPUT / f"{match}.json"
    if path.exists() and not refresh:
        return
    views, late = views_for(match)
    seam = E.standard_seam_x(views)
    faces = {f"{f.alliance}_{f.letters}": f for f in E.slots_and_faces()[1]}
    cap = cv2.VideoCapture(str(FOLDER / f"{match}.mp4"), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    current = 0
    result = []
    try:
        for v in sorted(filter(eligible, visits), key=lambda v: v["start"]):
            face = faces[v["face"]]
            cam = CAMERA[face.alliance]
            windows = {}
            for kind, panels in (("standard", views), ("endgame", late)):
                if cam not in panels:
                    continue
                view = panels[cam]
                x, y = corner_box(view, face)
                mask = view.mask_image()[y:y+SIZE[1], x:x+SIZE[0]]
                windows[kind] = (view.origin[0]+x, view.origin[1]+y, mask)
            start = round((v["start"]-1.65)*E.FPS)
            end = round((v["end"]+1.6)*E.FPS)
            if current > start or start-current > 150:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                current = start
            chunks = []
            while current < end:
                if not cap.grab():
                    raise ValueError(f"Early EOF in {match} at {current}")
                if current >= start:
                    ok, im = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Decode failed in {match} at {current}")
                    kind = E.rr.detect_layout(im, seam)["layout"]
                    if kind in windows:
                        x, y, mask = windows[kind]
                        image = im[y:y+SIZE[1], x:x+SIZE[0]].copy()
                        image[mask] = 0
                        if not chunks or chunks[-1][0] != kind or chunks[-1][1]+len(chunks[-1][2]) != current:
                            chunks.append((kind, current, []))
                        chunks[-1][2].append(image)
                current += 1
            for j, (kind, first, images) in enumerate(chunks):
                if len(images) < 25:
                    continue
                file = f"{prefix(match, v)}_{j}.npy"
                np.save(OUTPUT / file, images)
                result.append(dict(visit=v, cam=cam, layout=kind, first=first, count=len(images), file=file))
    finally:
        cap.release()
    path.write_text(json.dumps(result, indent=2))
    print(match, len(result), flush=True)


def prepare(workers=3, refresh=False):
    OUTPUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(extract, ((m, vs, refresh) for m, vs in groups().items())))


def geometry(view, face, zone, track, frames):
    """Project the scoring region and the main-camera bumper track into this crop."""
    origin = corner_box(view, face)
    point = target_point(face)
    pair = view.project([point, point + [0, 0, .5]])[0] - origin
    scale = float(np.linalg.norm(pair[1]-pair[0])*2)
    hull = cv2.convexHull(np.rint(view.project(zone.corners)[0]-origin).astype(np.int32))
    p = np.column_stack([np.interp(frames, track["f"], col) for col in track["xy"].T])
    normal = face.normal[:2]
    front = view.project(np.c_[p-.43*normal, np.full(len(p), .55)])[0] - origin
    distance = np.linalg.norm(p - (face.center[:2] + .65*normal), axis=1)
    distance[(frames < track["f"][0]) | (frames > track["f"][-1])] = np.inf
    return origin, pair[0], scale, hull, front, distance


def branch_occupancy(images, frames, visit, view, origin, face, slots):
    """Independent L2 precheck. Both slots must be visible in this panel."""
    pre = images[(frames/E.FPS >= visit["start"]-1.25) & (frames/E.FPS < visit["start"]-.65)]
    if len(pre) < 6:
        return 0.
    scores = []
    for slot in slots:
        if slot.tag_id != face.tag_id or slot.level != "L2":
            continue
        hull = E.rr.silhouette(view, slot)
        if hull is None:
            continue
        mask = np.zeros(images.shape[1:3], np.uint8)
        cv2.fillConvexPoly(mask, np.rint(hull-origin).astype(np.int32), 1)
        if mask.sum() >= 300:
            scores.append(np.median((pre[:, mask > 0].min(axis=-1) > 155).mean(axis=1)))
    return float(min(scores)) if len(scores) == 2 else 0.


if __name__ == "__main__":
    prepare()
