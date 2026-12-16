"""Image-plane CORAL tracks in fixed 30 Hz REEF views, measured in pixels."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def observations(images, scale):
    """Detect partial tubes as well as whole pieces, masking pre-existing white."""
    low = np.minimum(np.minimum(images[..., 0], images[..., 1]), images[..., 2])
    high = np.maximum(np.maximum(images[..., 0], images[..., 1]), images[..., 2])
    white = (low >= 155) & (high - low < 65)
    background = white[:15:2].sum(axis=0) >= 5
    kernel = np.ones((3, 3), np.uint8)
    for mask in white:
        clean = cv2.morphologyEx((mask & ~background).astype(np.uint8), cv2.MORPH_OPEN, kernel)
        _, _, stats, centers = cv2.connectedComponentsWithStats(clean)
        w, h, area = stats[1:, 2:].T
        keep = ((area > .0025*scale**2) & (area < .07*scale**2)
                & (np.minimum(w, h) > .032*scale) & (np.maximum(w, h) < .55*scale)
                & (area > .20*w*h))
        yield np.column_stack((centers[1:][keep], area[keep]))


def associate(detections, scale):
    """One-to-one assignments to predicted tube centres with up to two missing frames.

    Each returned row contains frame, x, y and visible area. No synthetic
    measurements are inserted into the path when a piece is occluded.
    """
    tracks = []
    active = []
    for f, detections_here in enumerate(detections):
        active = [p for p in active if f - p[-1][0] <= 3]
        if not len(detections_here):
            continue
        used = set()
        if active:
            last = np.array([p[-1] for p in active])
            prev = np.array([p[max(0, len(p)-4)] for p in active])
            dt = f - last[:, 0]
            velocity = (last[:, 1:3] - prev[:, 1:3]) / np.maximum(1, last[:, :1] - prev[:, :1])
            expected = last[:, 1:3] + velocity*dt[:, None]
            delta = np.linalg.norm(expected[:, None] - detections_here[None, :, :2], axis=2) / scale
            size = abs(np.log(detections_here[:, 2] / last[:, 3:4]))
            cost = delta + .045*size + .025*(dt[:, None]-1)
            invalid = (delta > .105 + .035*dt[:, None]) | (size > np.log(4))
            cost[invalid] = 1e3
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if invalid[i, j]:
                    continue
                active[i].append((f, *detections_here[j]))
                used.add(j)
        for j, detection in enumerate(detections_here):
            if j not in used:
                path = [(f, *detection)]
                active.append(path)
                tracks.append(path)
    return [np.array(p) for p in tracks if len(p) >= 5]


def gripper(gray, path, scale):
    """Follow the *same* nearby corners from carry through the proposed release.

    Use four frames of shared motion to select points on the mechanism.
    Remove corners lost to occlusion instead of picking new ones on the reef.
    """
    frames = path[:, 0].astype(int)
    start = frames[0]
    tube = path[:, 1:3]
    im = gray[start]
    y, x = np.ogrid[:im.shape[0], :im.shape[1]]
    r = np.hypot(x-tube[0, 0], y-tube[0, 1])/scale
    mask = (r > .18) & (r < .48) & (im < 155)
    points = cv2.goodFeaturesToTrack(im, 72, .01, 4, mask=mask.astype(np.uint8), blockSize=5)
    if points is None or len(points) < 4:
        return None
    original = points.copy()
    carried = np.searchsorted(frames, start+4)
    if carried >= len(frames) or np.linalg.norm(tube[carried]-tube[0]) < .07*scale:
        return None
    positions = [tube[0]]
    args = dict(winSize=(13, 13), maxLevel=2)
    for f in range(start+1, frames[-1]+1):
        dst, ok, err = cv2.calcOpticalFlowPyrLK(gray[f-1], gray[f], points, None, **args)
        back, rev, _ = cv2.calcOpticalFlowPyrLK(gray[f], gray[f-1], dst, None, **args)
        valid = (ok & rev & (err < 28)).ravel().astype(bool)
        valid &= np.linalg.norm((back-points)[:, 0], axis=1) < 1.5
        disp = (dst-original)[:, 0]
        if f == frames[carried]:
            delta = tube[carried]-tube[0]
            valid &= np.linalg.norm(disp-delta, axis=1) < .045*scale + .28*np.linalg.norm(delta)
        if valid.sum() < 4:
            break
        shift = np.median(disp[valid], axis=0)
        if f > frames[carried]:
            valid &= np.linalg.norm(disp-shift, axis=1) < .10*scale
            if valid.sum() < 4:
                break
        positions.append(tube[0]+shift)
        original = original[valid]
        points = dst[valid]
    n = np.searchsorted(frames, start+len(positions))
    if n <= carried+2:
        return None
    return np.asarray(positions)[frames[:n]-start], carried


def hypotheses(tracks, peaks, front, distance, scale, target, start, end):
    """Seed from a held-out loaded peak. Never bridge separate tube tracks."""
    for track_id, p in enumerate(tracks):
        f = p[:, 0].astype(int)
        xy = p[:, 1:3]
        offset = (xy-target)/scale
        radius = np.linalg.norm(offset, axis=1)
        near = ((abs(offset[:, 0]) < .28) & (offset[:, 1] > -.16) & (offset[:, 1] < .26)
                & (distance[f] < .85) & (f >= start-6) & (f <= end+6))
        if not near.any():
            continue
        for j in np.flatnonzero((f >= start-24) & (f <= end) & (radius > .21)
                               & (distance[f] < 1.4)):
            if f[j] not in peaks:
                continue
            point, score = peaks[f[j]]
            if score < 2 or np.linalg.norm(point-xy[j]) > .17*scale:
                continue
            if np.linalg.norm(xy[j]-front[f[j]]) > .62*scale:
                continue
            for i in (j, max(0, j-3)):
                late = np.flatnonzero(near & (f >= f[i]+8) & (f <= f[i]+50)
                                      & (radius < radius[i]-.15))
                if not len(late):
                    continue
                part = p[i:np.searchsorted(f, f[late[-1]]+13)]
                if np.median(part[:, 3]) < .006*scale**2 or len(part) < .8*(part[-1, 0]-part[0, 0]+1):
                    continue
                yield track_id, part, j-i, float(score), near[i:i+len(part)]


def separation(path, arm, carried, near, scale, target, strict=True):
    """First sustained separation toward the rim after shared motion.

    The arm trace is where the tube centre would be if it continued to
    move with the tracked corners. Suppress simple rotation/drift during
    initial carry and require a net displacement toward this face.
    """
    xy = path[:, 1:3]
    n = len(arm)
    residual = (xy[:n]-arm)/scale
    residual -= np.median(residual[:carried+1], axis=0)
    radius = np.linalg.norm(xy-target, axis=1)/scale
    if radius[0] < .15:
        return None
    direction = (target-xy[0])/(radius[0]*scale)
    separated = ((residual @ direction >= .07) & (np.linalg.norm(residual, axis=1) >= .10)
                 & near[:n] & (radius[:n] < radius[0]-.15))
    for j in range(carried+1, n-2):
        if not separated[j:j+3].all() or path[j+2, 0]-path[j, 0] != 2:
            continue
        # A lift, a fall below the trough or a return toward the robot.
        if (radius[j:].max() > .36 or abs(xy[j:, 1]-target[1]).max() > .30*scale
                or radius[-1] > radius[j]+.12):
            continue
        if strict:
            # Require five further detections with a visible tube-sized
            # footprint. A small flash behind an occluder is inconclusive.
            tail = path[j+1:j+6]
            if (len(tail) < 5 or tail[-1, 0]-path[j, 0] > 6
                    or np.median(tail[:, 3]) < .006*scale**2):
                continue
        return j
    return None


def follow(images, peaks, front, distance, scale, target, start, end):
    """Return one best track per visit plus diagnostics for incomplete paths."""
    tracks = associate(observations(images, scale), scale)
    gray = None
    best = {}
    seeded, carried = set(), set()
    for tid, path, anchor, score, near in hypotheses(tracks, peaks, front, distance, scale,
                                                   target, start, end):
        seeded.add(tid)
        if gray is None:
            gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]
        result = gripper(gray, path, scale)
        if result is None:
            continue
        arm, c = result
        carried.add(tid)
        for mode in ("approach", "brief", "strict"):
            j = c if mode == "approach" else separation(
                path, arm, c, near, scale, target, strict=mode == "strict")
            if j is None:
                continue
            # Prefer stronger detector anchors with visible follow-through.
            quality = (min(10, len(path)-j-1), score, len(arm))
            if mode in best and best[mode][0] >= quality:
                continue
            best[mode] = quality, dict(
                tube_id=tid, anchor=int(path[anchor, 0]), logit=round(score, 3),
                carry=int(path[c, 0]), separation=None if mode == "approach" else int(path[j, 0]),
                # Fields are frame offset, x, y and mask area, then the
                # corresponding estimated mechanism path where available.
                tube=path.round(2).tolist(), arm=arm.round(2).tolist())
    if "brief" in best or "strict" in best:
        best.pop("approach", None)
    return dict(tracks=len(tracks), seeded=len(seeded), carried=len(carried),
                **{mode: hit for mode, (_, hit) in best.items()})
