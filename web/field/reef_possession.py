"""Experimental L1 loaded-to-empty transitions on a single bumper track.

The patch model sees a mirrored 192 px square with the REEF to the right.
Scores are logits from a balanced patch classifier, not probabilities that a
robot scored. All times are video seconds.
"""
from __future__ import annotations

import numpy as np


def white_support(images, xy):
    """Reject high model responses on dark rollers and small metal highlights."""
    centers = np.rint((xy + .5) * 192 / 14).astype(int)
    counts = []
    for image, (x, y) in zip(images, centers):
        patch = image[y-13:y+13, x-13:x+13]
        counts.append(np.sum((patch.min(axis=2) > 155) & (np.ptp(patch, axis=2) < 60)))
    return np.asarray(counts)


def transition(visit, t, distance, scores, xy, white, l2_before):
    """Return at most one proposal per visit, before using official counts."""
    if (visit["status"] in ("weak_track", "upper_branch") or visit["branch_gain"] >= .15
            or not l2_before >= .38 or min(visit["approach"], visit["leave"]) < .5):
        return None
    # Require an empty reading as the robot leaves. A tube that merely
    # disappears behind scored pieces during the stop is inconclusive.
    leaving = (t >= visit["end"] - .01) & (t <= visit["end"] + .8)
    if not leaving.any() or np.median(scores[leaving]) >= 2.5:
        return None
    x, y = xy.T
    loaded = (white >= 80) & (scores >= 3) & (x >= 6) & (y >= 5) & (y <= 10)
    near = (distance < .95) & (t > visit["start"] - .5) & (t <= visit["end"])
    options = []
    for k in np.flatnonzero(loaded & near):
        # Two detections in roughly the same place relative to the chassis.
        prior = np.flatnonzero(loaded & (t >= t[k] - .53) & (t < t[k])
                               & (np.linalg.norm(xy - xy[k], axis=1) <= 2.5))
        if not len(prior):
            continue
        j = prior[scores[prior].argmax()]
        if max(scores[k], scores[j]) < 3.8:
            continue
        for i in np.flatnonzero((t > t[k]) & (t <= min(t[k]+1, visit["end"]+.5)) & (scores < 2.4)):
            post = (t >= t[i]) & (t <= t[i] + .85)
            if post.sum() < 3 or np.median(scores[post]) > 2.1 or np.mean(scores[post] >= 3) > .34:
                continue
            if np.mean(scores[t >= t[i]] >= 3) > .4 or loaded[k+1:i].any():
                continue
            contrast = (scores[k]+scores[j])/2 - np.median(scores[post])
            options.append((contrast, j, k, i))
            break
    if not options:
        return None
    _, j, k, i = max(options)
    # The classifier may lose the tube early. Use closest approach or the
    # last loaded observation, whichever comes later, to time the attempt.
    return dict(t=round(max(visit["t"], float(t[k])), 3), face=visit["face"], track=visit["track"],
                status=visit["status"], loaded_s=[round(float(t[z]), 3) for z in (j, k)],
                empty_s=round(float(t[i]), 3), departure_s=visit["end"], visit_s=visit["t"],
                l2_before=round(float(l2_before), 3), loaded_xy=xy[[j, k]].tolist())


def reconcile(candidates, baseline, total):
    """Use the same conservative 1.8 s exclusion across cameras and faces."""
    extras = []
    for hit in sorted(candidates, key=lambda a: a["t"]):
        covered = hit["status"] in ("already_timed", "weak_patch") or any(
            abs(hit["t"] - ts) < 1.8 for ts in baseline + extras)
        hit["overlap"] = covered
        if not covered:
            extras.append(hit["t"])
    return extras if len(baseline) + len(extras) <= total else []
