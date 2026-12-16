#!/usr/bin/env python3
"""Train a robot CORAL possession classifier on 2025 broadcast crops."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import l1_delivery_tracks as detector, reef_events as E
else:
    import l1_delivery_tracks as detector
    import reef_events as E

FOLDER = E.ROOT / "data/prior_years/2025gal"
STRESS = FOLDER / "l1_stress"
CACHE = STRESS / "possession"
ASSETS = E.ROOT / "data/runpod_pull/2025gal/assets"


def visit_key(match, visit):
    return f"{match}/{visit['face']}/{visit['track']}/{visit['start']:.2f}"


def crop_match(job):
    match, visits, reread = job
    path = CACHE / f"{match}.npz"
    if path.exists() and not reread:
        return
    cv2.setNumThreads(1)
    view, requests, pre, masks = crop_requests(match, visits)
    cap = cv2.VideoCapture(str(FOLDER / f"{match}.mp4"), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    records, crops, before = [], [], defaultdict(list)
    try:
        for f in range(max(requests.keys() | pre.keys()) + 1):
            if not cap.grab():
                raise ValueError(f"Early EOF in {match} at frame {f}")
            if f not in requests and f not in pre:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot read frame {f} in {match}")
            left, top = view.origin
            image = image[top:top+view.size[1], left:left+view.size[0]]
            for key, face in pre.get(f, []):
                masks_here = masks[face]
                if len(masks_here) == 2 and all(len(idx[0]) for idx in masks_here):
                    before[key].append([(image[idx].min(axis=1) > 155).mean() for idx in masks_here])
            for key, x, y, r, flip, dist in requests.get(f, []):
                im = image[y-r:y+r, x-r:x+r]
                crops.append(cv2.resize(im[:, ::-1] if flip else im, (192, 192)))
                records.append((key, f, dist))
    finally:
        cap.release()
    occupancy = {key: np.median(vals, axis=0).min() for key, vals in before.items()}
    np.savez(path, images=np.asarray(crops), keys=[r[0] for r in records], frames=[r[1] for r in records],
             distance=[r[2] for r in records], l2=[occupancy.get(r[0], 0.) for r in records])
    print(match, len(records), flush=True)


def crop_requests(match, visits):
    """Reconstruct the same camera boxes for classification and motion."""
    meta = json.loads((ASSETS / "index.json").read_text())[match]
    file = ASSETS / f"web/uploads/calibration_2025gal_main__{meta['version']}.json"
    cal = E.CameraCalibration.from_json(json.loads(file.read_text())["calibration"])
    layout = json.loads((ASSETS / "web/uploads/composite_layout_2025gal.json").read_text())
    view = E.rr.views_from_layout(layout, {"main": cal})[0]
    tracks = detector.bumper_tracks(np.load(STRESS / f"{match}_detections.npy"), cal, E.FPS)
    slots, faces, _ = E.slots_and_faces()
    faces = {f"{f.alliance}_{f.letters}": f for f in faces}
    masks = {}
    for key, face in faces.items():
        masks[key] = []
        for slot in slots:
            if slot.tag_id == face.tag_id and slot.level == "L2":
                hull = E.rr.silhouette(view, slot)
                if hull is None:
                    continue
                mask = np.zeros(view.size[::-1], np.uint8)
                cv2.fillConvexPoly(mask, np.rint(hull).astype(np.int32), 1)
                masks[key].append(np.nonzero(mask))

    requests = defaultdict(list)
    pre = defaultdict(list)
    for visit in visits:
        key = visit_key(match, visit)
        face = faces[visit["face"]]
        track = tracks.tracks[int(visit["track"])]
        for f in range(round((visit["start"] - 1.25) * E.FPS), round((visit["start"] - .65) * E.FPS), 4):
            pre[f].append((key, visit["face"]))
        for f, p in zip(track["f"], track["xy"]):
            if not visit["start"] - 1.8 <= f/E.FPS <= visit["end"] + 1.8:
                continue
            # Normalize scale and mirror left-facing approaches. Centre just
            # ahead of the chassis, leaving room for the elevator and bumper.
            normal = face.normal[:2]
            center = np.array(cal.field_to_image((*(p - normal * .19), .75)))
            scale = np.linalg.norm(np.subtract(cal.field_to_image((*p, .05)), cal.field_to_image((*p, 1.05))))
            radius = round(scale * .80)
            x, y = np.rint(center).astype(int)
            if not (radius <= x <= view.size[0]-radius and radius <= y <= view.size[1]-radius and radius > 0):
                continue
            flip = center[0] < cal.field_to_image((*p, .75))[0]
            dist = np.linalg.norm(p - (face.center[:2] + normal * .65))
            requests[int(f)].append((key, x, y, radius, flip, dist))
    return view, requests, pre, masks


def groups():
    rows = json.loads((STRESS / "delivery_summary.json").read_text())
    jobs = defaultdict(list)
    for row in rows:
        jobs[row["match"]].extend(row["delivery"]["visits"])
    return jobs


def extract(jobs, workers=4, reread=False):
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(crop_match, ((m, v, reread) for m, v in jobs.items())))


def descriptors(bb, images):
    """Robot-centred BGR crops, oriented toward the right as in crop_match."""
    from scripts.teacher.students.features import preprocess

    torch = bb.torch
    with torch.inference_mode():
        x = np.stack([preprocess(im, size=224) for im in images])
        tokens = bb.model.forward_features(torch.from_numpy(x).to(next(bb.model.parameters()))).float()
        patches = tokens[:, bb.model.num_prefix_tokens:].reshape(len(x), 14, 14, -1)
        return torch.nn.functional.normalize(patches, dim=-1).half().cpu().numpy()


def embed(jobs, reread=False):
    """Extract a 14 by 14 grid of frozen DINOv3-S patch descriptors per crop."""
    from scripts.teacher.students.features import Backbone

    bb = None
    for match in jobs:
        path = CACHE / f"{match}_tokens.npy"
        source = CACHE / f"{match}.npz"
        if not reread and path.exists() and path.stat().st_mtime >= source.stat().st_mtime:
            continue
        if bb is None:
            bb = Backbone()
        with np.load(source) as data:
            images = data["images"]
        features = [descriptors(bb, images[j:j+128]) for j in range(0, len(images), 128)]
        np.save(path, np.concatenate(features))
        print("Embedded", match, flush=True)


def fit(x, y):
    """Class-balanced L2-regularized logistic head. Last parameter is bias."""
    from scipy.optimize import minimize
    from scipy.special import expit

    x = x.astype(float)
    counts = np.bincount(y, minlength=2)
    if min(counts) == 0:
        raise ValueError("Need both loaded and empty examples")
    weights = len(y) / (2 * counts[y])

    def loss(params):
        w, bias = params[:-1], params[-1]
        z = x @ w + bias
        residual = weights * (expit(z) - y)
        value = weights @ (np.logaddexp(0, z) - y*z) + .05 * (w @ w)
        return value, np.r_[x.T @ residual + .1 * w, residual.sum()]

    result = minimize(loss, np.zeros(x.shape[1]+1), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def fit_detector(x, points):
    """Positive patches are point annotations. Sample background from empty
    manipulators, including nearby scored tubes and pieces on the carpet."""
    loaded = points[:, 0] >= 0
    row, col = points[loaded].T
    positive = x[loaded, row, col]
    negative = x[~loaded].reshape(-1, x.shape[-1])[::3]
    targets = np.r_[np.ones(len(positive), int), np.zeros(len(negative), int)]
    return fit(np.vstack([positive, negative]), targets)


def predict(tokens, params):
    """Return patch logits and location for the strongest interior response."""
    # Exclude the edges, where stationary pipes or neighbouring robots dominate.
    region = tokens[:, 1:12, 3:12].astype(np.float32)
    logits = region @ params[:-1].astype(np.float32) + params[-1]
    best = logits.reshape(len(tokens), -1).argmax(axis=1)
    return logits.max(axis=(1, 2)), np.column_stack((best % 9 + 3, best // 9 + 1))


def classify(bb, images, model_path=CACHE / "classifier.npz"):
    """Apply the all-data detector to new normalized robot crops."""
    with np.load(model_path) as model:
        params = np.r_[model["weights"], model["bias"]]
        scores, xy = predict(descriptors(bb, images), params)
        return scores >= model["threshold"], scores, xy


def load_labels(path):
    labels, partial = {}, set()
    with path.open() as file:
        for r in csv.DictReader(file):
            key = (r["visit"], int(r["frame"]))
            if key in labels:
                raise ValueError(f"Duplicate annotation {key}")
            if r["state"] in ("loaded", "partial"):
                if r["state"] == "partial":
                    partial.add(key)
                labels[key] = tuple(int(r[axis]) * 14 // 192 for axis in ("y", "x"))
            elif r["state"] == "empty":
                labels[key] = (-1, -1)
            else:
                raise ValueError(f"Unexpected label {r}")
    return labels, partial


EXTERNAL = Path(__file__).with_name("l1_possession_external.csv")
TRAINING = ("galileo", "clear", "expanded")


def external_labels(path=EXTERNAL):
    """Read square boxes in original video pixels and points in oriented crops."""
    by_match = defaultdict(list)
    seen = set()
    with path.open() as file:
        for row in csv.DictReader(file):
            match, state = row["match"], row["state"]
            frame, left, top, size, flip = (int(row[k]) for k in ("frame", "left", "top", "size", "flip"))
            key = match, frame, left, top, size
            if not re.fullmatch(r"2025[a-z0-9]+_[a-z0-9]+", match) or match.startswith("2025gal_"):
                raise ValueError(f"Invalid external match {match}")
            if key in seen or min(frame, left, top) < 0 or size <= 0 or flip not in (0, 1):
                raise ValueError(f"Invalid or duplicate crop {key}")
            seen.add(key)
            if state == "empty" and not row["x"] and not row["y"]:
                point = (-1, -1)
            elif state in ("partial", "clear"):
                point = int(row["x"]), int(row["y"])
                if not all(0 <= n < 192 for n in point):
                    raise ValueError(f"Point outside crop {key}")
            else:
                raise ValueError(f"Invalid state or point {row}")
            by_match[match].append((frame, left, top, size, flip, state, point))
    return {m: sorted(rows) for m, rows in sorted(by_match.items())}


def external_crops(job):
    match, rows = job
    video = FOLDER.parent / match.split("_")[0] / f"{match}.mp4"
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    crops = []
    current = -1
    try:
        for frame, left, top, size, flip, _, _ in rows:
            if frame != current:
                while current < frame:
                    if not cap.grab():
                        raise ValueError(f"Cannot read frame {frame} in {video}")
                    current += 1
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {frame} in {video}")
            crop = image[top:top+size, left:left+size]
            if crop.shape[:2] != (size, size):
                raise ValueError(f"Invalid box in {video} at frame {frame}")
            crops.append(cv2.resize(crop[:, ::-1] if flip else crop, (192, 192)))
    finally:
        cap.release()
    return crops


def embed_external(workers, reread=False):
    """Cache features once for both cross-event experiments."""
    path = CACHE / "external.npz"
    digest = hashlib.sha256(EXTERNAL.read_bytes()).hexdigest()
    if not reread and path.exists():
        with np.load(path) as cache:
            if "digest" in cache and cache["digest"].item() == digest:
                return
    jobs = external_labels()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        images = [im for batch in pool.map(external_crops, jobs.items()) for im in batch]
    from scripts.teacher.students.features import Backbone

    bb = Backbone()
    tokens = np.concatenate([descriptors(bb, images[j:j+128]) for j in range(0, len(images), 128)])
    rows = [row for group in jobs.values() for row in group]
    points = [(y*14//192, x*14//192) for *_, (x, y) in rows]
    matches = [m for m, group in jobs.items() for _ in group]
    states = [r[5] for r in rows]
    np.savez(path, digest=digest, tokens=tokens, points=points, state=states, matches=matches)
    print("Embedded", len(images), "external crops from", len(jobs), "matches", flush=True)


def training_dir(training):
    # Keep each experiment's full model and held-out predictions separate.
    return CACHE if training == "galileo" else CACHE / training


def train(jobs, training="galileo"):

    from scipy.stats import rankdata

    output = training_dir(training)
    output.mkdir(exist_ok=True)
    labels, partial_keys = load_labels(Path(__file__).with_name("l1_possession_labels.csv"))
    annotated, points, matches, indices = [], [], [], []
    partial = []
    for match in jobs:
        with np.load(CACHE / f"{match}.npz") as data:
            keys, frames = data["keys"], data["frames"]
        tokens = np.load(CACHE / f"{match}_tokens.npy", mmap_mode="r")
        for i, key in enumerate(zip(keys, frames)):
            if key in labels:
                annotated.append(tokens[i].copy())
                partial.append(key in partial_keys)
                points.append(labels.pop(key))
                matches.append(match)
                indices.append(i)
    if labels:
        raise ValueError(f"Missing {len(labels)} labelled crops. Check detection and crop caches.")
    x, points, matches, indices = map(np.asarray, (annotated, points, matches, indices))
    partial = np.asarray(partial)
    truth = points[:, 0] >= 0
    train_ids = matches
    if training != "galileo":
        with np.load(CACHE / "external.npz") as extra:
            select = extra["state"] != "partial" if training == "clear" else slice(None)
            train_ids = np.concatenate([matches, extra["matches"][select]])
            x = np.concatenate([x, extra["tokens"][select]])
            points = np.concatenate([points, extra["points"][select]])
    # External crops always train. Neither alliance in a held-out Galileo
    # video contributes a labelled patch to that video's classifier.
    scores = np.zeros(len(matches))
    localized = np.zeros(len(matches), dtype=bool)
    crops = 0
    for match in jobs:
        test = matches == match
        params = fit_detector(x[train_ids != match], points[train_ids != match])
        tokens = np.load(CACHE / f"{match}_tokens.npy", mmap_mode="r")
        logits, xy = predict(tokens, params)
        crops += len(tokens)
        scores[test] = logits[indices[test]]
        # Clicks are row, column. Predictions are column, row.
        delta = xy[indices[test]] - points[:len(matches)][test, ::-1]
        localized[test] = np.linalg.norm(delta, axis=1) <= 2
        np.savez(output / f"{match}_heldout.npz", logits=logits, xy=xy)
    # The all-data model is for new videos only.
    params = fit_detector(x, points)
    np.savez(output / "classifier.npz", weights=params[:-1], bias=params[-1], threshold=3.)
    tp = int(((scores >= 3) & truth).sum())
    tn = int(((scores < 3) & ~truth).sum())
    n, m = int(truth.sum()), int((~truth).sum())
    auc = (rankdata(scores)[truth].sum() - n*(n+1)/2) / (n*m)
    metrics = dict(training=training, training_examples=len(x), crops=crops, loaded=n, empty=m, tp=tp, tn=tn, fp=m-tn, fn=n-tp,
                   accuracy=(tp+tn)/(m+n), roc_auc=float(auc), partial=int(partial.sum()),
                   partial_tp=int((partial & (scores >= 3)).sum()),
                   partial_localized=int((partial & (scores >= 3) & localized).sum()))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--reread", action="store_true")
    ap.add_argument("--training", choices=TRAINING, default="galileo")
    args = ap.parse_args()
    jobs = groups()
    extract(jobs, args.jobs, args.reread)
    if args.training != "galileo":
        embed_external(args.jobs, args.reread)
    embed(jobs, args.reread)
    train(jobs, args.training)


if __name__ == "__main__":
    main()
