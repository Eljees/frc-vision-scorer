"""Experimental side-view CORAL transfer evidence at 30 fps, independent of OCR.

A moving white tube must travel from a robot's projected scoring side toward
the trough, gaining on the chassis. A disappearance alone is insufficient.
All distances in the image are scaled by the projected height of one metre.
This is a 2-D motion test, not an estimate of the tube's 3-D velocity.
"""
from __future__ import annotations

import cv2
import numpy as np


def components(images, scale):
    """Frame, centre x/y and area of moving tube-sized patches."""
    # Suppress stationary pipes and pieces that were there before the visit.
    background = (images[:15:3].min(axis=3) > 155).sum(axis=0) >= 3
    kernel = np.ones((3, 3), np.uint8)
    rows = []
    for f, image in enumerate(images):
        low = image.min(axis=2)
        bright = (low >= 164) & (image.max(axis=2) - low < 58) & ~background
        mask = cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        for (_, _, w, h, area), (x, y) in zip(stats[1:], centers[1:]):
            if (.004 * scale**2 < area < .055 * scale**2 and
                    .043 * scale < min(w, h) and max(w, h) < .47 * scale and area > .27 * w * h):
                rows.append((f, x, y, area))
    return np.asarray(rows, float).reshape(-1, 4)


def motion(blobs, front, distance, scale, target, side):
    """Find a short supported path from the manipulator region to the rim.

    front is the estimated robot front in each frame. side is +1 for
    left-to-right travel and -1 for right-to-left. Input is frame sorted.
    """
    f = blobs[:, 0].astype(int)
    x = side * (blobs[:, 1] - target[0]) / scale
    y = (blobs[:, 2] - target[1]) / scale
    relative = side * (blobs[:, 1] - front[f, 0]) / scale
    height = (front[f, 1] - blobs[:, 2]) / scale
    # The first 1.25 s of the crop is approach footage.
    ends = ((f >= 35) & (x > -.12) & (x < .28) & (y > -.10) & (y < .19)
            & (distance[f] < .64) & (relative > -.05))
    starts = ((x < -.09) & (abs(relative) < .32) & (height < .67)
              & (height > -.18) & (distance[f] < .70))
    best, quality = None, -np.inf
    for k in np.flatnonzero(ends):
        for j in np.flatnonzero(starts & (f >= f[k] - 12) & (f <= f[k] - 4)):
            dx, dy, dt = x[k] - x[j], y[k] - y[j], f[k] - f[j]
            gain = relative[k] - relative[j]
            if dx < .19 or gain < .15 or gain > dx + .13 or dy < -.05 or dx/dt > .15 or dy/dt > .14:
                continue
            # Score continuity across distinct frames, never by blob count.
            seq = np.arange(j, k + 1)
            alpha = (f[seq] - f[j]) / dt
            error = np.hypot(x[seq] - x[j] - alpha * dx, y[seq] - y[j] - alpha * dy)
            path = seq[error < .083]
            support = len(np.unique(f[path]))
            if support < max(5, .80 * (dt + 1)) or np.median(blobs[path, 3]) < .009 * scale**2:
                continue
            score = gain + .5*dx + .5*dy - .25*abs(x[k]) - .4*abs(y[k]) + .01*support
            if score > quality:
                best = (j, k, support)
                quality = score
    if best is None:
        return None

    j, k, support = best
    # Follow the patch past arrival. A lift, pullback or fall to the carpet
    # can look like a delivery over the first few frames.
    last = k
    follow_frames = 0
    peak = x[k]
    for frame in range(f[k] + 1, min(len(front), f[k] + 46)):
        options = np.flatnonzero((f == frame) & (blobs[:, 3] > .006 * scale**2))
        if len(options):
            d = np.hypot(x[options] - x[last], y[options] - y[last])
            if d.min() < .11:
                last = options[d.argmin()]
                follow_frames += 1
                peak = max(peak, x[last])
                if peak - x[last] > .12 or y[last] < y[k] - .18 or y[last] > .32:
                    return None
        if frame - f[last] >= 3:
            break
    # Losing the tube exactly at contact is ambiguous with occlusion.
    if follow_frames < 3:
        return None
    # A stationary white object at the endpoint can steal the track.
    pre = (f >= f[j] - 8) & (f <= f[j])
    if len(np.unique(f[pre & (np.hypot(x - x[k], y - y[k]) < .05)])) >= 4:
        return None
    return dict(start_frame=int(f[j]), rim_frame=int(f[k]), last_frame=int(f[last]),
                start_xy=blobs[j, 1:3].round().astype(int).tolist(),
                rim_xy=blobs[k, 1:3].round().astype(int).tolist(),
                last_xy=blobs[last, 1:3].round().astype(int).tolist(),
                support=support, gain_px=round(float((relative[k] - relative[j]) * scale), 1),
                kind="drop" if y[k] - y[j] >= .15 else "transfer")


def reconcile(row, candidates):
    """Never count a transfer twice, even across adjacent faces or cameras."""
    timed = [s for s in row["timed"] if s["period"] == "teleop"]
    extras = []
    for c in sorted(candidates, key=lambda c: c["t"]):
        # A trough change can lag a release as the robot backs away.
        covered = c["visit_status"] in ("already_timed", "weak_patch") or any(
            c["start_s"] - .8 <= s["t"] <= c["last_s"] + 1.5
            for s in timed + extras)
        c["overlap"] = covered
        if not covered:
            extras.append(c)
    return extras if len(extras) <= row["untimed_teleop"] else []
