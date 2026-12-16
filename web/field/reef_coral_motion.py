"""Compare CORAL and nearby mechanism motion in a fixed main-camera box.

Displacements are pixels per two video frames on a 192 px crop. The
mechanism proxy uses textured points around the detector response, excluding
the tube itself and bright field clutter. No team IDs or score data enter.
"""
from __future__ import annotations

import cv2
import numpy as np


def _features(gray, white, center):
    """Two disjoint groups of corners, one on the tube and one near it."""
    cx, cy = center
    y, x = np.ogrid[:gray.shape[0], :gray.shape[1]]
    radius2 = (x-cx)**2 + (y-cy)**2
    # Select the white component with greatest support near the DINO patch.
    _, labels = cv2.connectedComponents(white.astype(np.uint8))
    counts = np.bincount(labels[radius2 <= 14**2])
    if len(counts) < 2 or counts[1:].max() < 40:
        return None
    tube = (labels == 1 + counts[1:].argmax()) & (radius2 <= 26**2)
    edge = cv2.dilate(tube.astype(np.uint8), np.ones((5, 5), np.uint8))
    # Keep the LK windows separate. Avoid points on other white pipes.
    near = (radius2 <= 48**2) & (radius2 >= 18**2) & (gray < 155)
    near &= cv2.dilate(edge, np.ones((23, 23), np.uint8)) == 0
    def corners(mask, n):
        return cv2.goodFeaturesToTrack(gray, n, .015, 4, mask=mask.astype(np.uint8), blockSize=5)
    part = corners(edge, 16)
    local = corners(near, 48)
    if part is None or local is None or len(part) < 2 or len(local) < 5:
        return None
    return np.vstack((part, local)), len(part)


def _flow(gray, other, points, split):
    """Reject points that fail the reverse track or have a large image error."""
    args = dict(winSize=(13, 13), maxLevel=2)
    dst, ok, err = cv2.calcOpticalFlowPyrLK(gray, other, points, None, **args)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(other, gray, dst, None, **args)
    valid = (ok & rev & (err < 30)).ravel().astype(bool)
    valid &= np.linalg.norm((points-back)[:, 0], axis=1) < 1.5
    delta = (dst-points)[:, 0]
    part = delta[:split][valid[:split]]
    local = delta[split:][valid[split:]]
    if len(part) < 2 or len(local) < 5:
        return None
    # The robot can occupy only part of the surrounding area. Require
    # a coherent moving group with support among all the local points.
    moving = local[np.linalg.norm(local, axis=1) >= 2]
    if len(moving) < 4:
        return None
    mechanism = np.median(moving, axis=0)
    speed = np.linalg.norm(mechanism)
    agree = np.linalg.norm(local-mechanism, axis=1) <= 1 + .3*speed
    if speed < 3 or agree.sum() < max(4, .25*len(local)):
        return None
    coral = np.median(part, axis=0)
    if np.median(np.linalg.norm(part-coral, axis=1)) > 1 + .25*speed:
        return None
    return np.r_[coral, np.median(local[agree], axis=0)]


def measure(image, neighbors, xy):
    """Signed forward flow. Unknown if the two directions disagree strongly."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    low = image.min(axis=2)
    white = (low > 155) & (image.max(axis=2)-low < 60)
    features = _features(gray, white, np.rint((xy+.5)*192/14).astype(int))
    if features is None:
        return None
    support = []
    for direction, other in zip((-1, 1), neighbors, strict=True):
        flow = _flow(gray, other, *features)
        if flow is not None:
            support.append(direction*flow)
    if not support:
        return None
    if len(support) == 2:
        change = (support[1] - support[0]).reshape(2, 2)
        if np.linalg.norm(change, axis=1).max() > 3 + .6*np.linalg.norm(support[0][2:]):
            return None
    return np.mean(support, axis=0)


def evidence(flow):
    """+1 for carried, -1 for field-stationary, 0 when unresolved."""
    coral, mechanism = flow[:, :2], flow[:, 2:]
    speed = np.linalg.norm(mechanism, axis=1)
    travel = np.linalg.norm(coral, axis=1)
    residual = np.linalg.norm(coral-mechanism, axis=1)
    state = np.zeros(len(flow), np.int8)
    state[(speed >= 3) & (travel >= 2.5) & (residual < .45*speed)] = 1
    state[(speed >= 3) & (travel <= 1.5) & (residual > .65*speed)] = -1
    return state


def track(images, neighbors, xy, scores, white):
    """One short track per plausible detector peak, aligned with the 6 Hz inputs."""
    flow = np.full((len(images), 4), np.nan)
    for i in np.flatnonzero((scores >= 1) & (white >= 40)):
        obs = measure(images[i], neighbors[i], xy[i])
        if obs is not None:
            flow[i] = obs
    return flow


def adjust(scores, state, stationary_only=False):
    """Modify detector logits without changing the release or counting rules.

    A field-locked peak gives weak empty evidence. A matching flow can
    support a borderline detection but never substitute for a visible tube.
    """
    corrected = scores.copy()
    fixed = state == -1
    corrected[fixed] = np.minimum(scores[fixed], 1.5)
    if not stationary_only:
        corrected[state == 1] += 1.
    return corrected
