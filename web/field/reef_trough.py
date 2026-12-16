"""L1 evidence on a REEF face. One coral can cover many pixels or just a
sliver of a pile. Look for *when* patches appear, never divide the white
area by a nominal piece size. All positions here are camera-panel pixels.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import reef_geometry as rg
from . import reef_reader as rr

STRIDE = 2


class TroughReader:
    """Cache sparse binary histories. Keep each panel geometry separate so
    the endgame re-crop cannot itself create a placement."""

    def __init__(self, view, zones, faces, slots, offsets, length):
        self.prefix = f"l1/{view.name}/"
        self.valid = np.zeros(length, bool)
        self.regions = {}
        w, h = view.size
        blocked = np.zeros((h, w), np.uint8)
        for s in slots:
            p = rr.silhouette(view, s, offsets=offsets)
            if p is not None:
                cv2.fillPoly(blocked, [np.rint(p).astype(np.int32)], 1)
        blocked = cv2.dilate(blocked, np.ones((7, 7), np.uint8)).astype(bool) | view.mask_image()
        by_tag = {f.tag_id: f for f in faces}
        for zone in zones:
            if view.reef_cam_for and view.reef_cam_for != zone.alliance:
                continue
            if rg.facing(by_tag[zone.tag_id], view.cam_pos) < 0.15:
                continue
            offset = (offsets or {}).get(f"{view.camera}/{zone.alliance}/L2")
            uv, ok = view.project(zone.corners, offset)
            if not ok.all():
                continue
            # Rasterization clips the hull. The close-ups often lose part
            # of the front wall off the bottom while the trough is visible.
            mask = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(uv).astype(np.int32)), 1)
            mask[blocked] = 0
            y, x = np.nonzero(mask[::STRIDE, ::STRIDE])
            if len(x) < 30:
                continue
            xy = np.column_stack((x, y)).astype(np.int32) * STRIDE
            bits = np.zeros((length, (len(x) + 7) // 8), np.uint8)
            self.regions[f"{zone.alliance}_{zone.letters}"] = xy, bits

    def push(self, n, strict_white):
        self.valid[n] = True
        for xy, bits in self.regions.values():
            bits[n] = np.packbits(strict_white[xy[:, 1], xy[:, 0]])

    def arrays(self, n):
        yield self.prefix + "valid", self.valid[:n]
        for face, (xy, bits) in self.regions.items():
            yield self.prefix + face + "/xy", xy
            yield self.prefix + face + "/bits", bits[:n]


def additions(t, white, xy, min_pixels):
    """Find groups of pixels with the same onset. Each sampled pixel votes
    once, so a robot hiding and revealing a piece doesn't re-score it."""
    n = len(t)
    if n < 2:
        return []
    # Best dark -> white split per pixel minimizes white before + dark
    # after, i.e. 2 * prefix_white - prefix_length up to a constant.
    counts = np.zeros((n + 1, len(xy)), np.int32)
    np.cumsum(white, axis=0, out=counts[1:])
    split = np.argmin(2 * counts - np.arange(n + 1, dtype=np.int32)[:, None], axis=0)
    pixel = np.arange(len(xy))
    before = counts[split, pixel]
    onset = t[split.clip(max=n - 1)]
    right = np.searchsorted(t, onset + 4)
    # Require a baseline, a prompt rise, and support through the remaining
    # footage. Avoid assigning a transition to the far side of a video cut.
    good = ((onset - t[0] >= 0.8) & (onset - t[split - 1] < 0.6)
            & (t[right - 1] - onset >= 1.2)
            & (before <= 0.20 * split)
            & (counts[right, pixel] - before >= 0.67 * (right - split))
            & (counts[-1] - before >= 0.57 * (n - split)))
    indices = np.flatnonzero(good)
    area = white.sum(axis=1, dtype=np.int32)
    out = []
    while len(indices) >= min_pixels:
        # Densest 1.2 seconds first. Allow the patch to finish settling.
        votes = np.bincount(split[indices], minlength=n)
        acc = np.r_[0, votes.cumsum()]
        peak = np.argmax(acc[np.searchsorted(t, t + 0.6)] - acc[np.searchsorted(t, t - 0.6)])
        group = indices[np.abs(onset[indices] - t[peak]) <= 1.0]
        ts = float(np.median(onset[group]))
        indices = indices[np.abs(onset[indices] - ts) > 2.0]
        if len(group) < min_pixels:
            continue
        # A tube rolling sideways can expose a fresh patch of equal size.
        # Require some net growth, allowing overlap with the existing pile.
        prior = area[(t >= ts - 4) & (t < ts - 0.3)]
        after = area[(t > ts + 0.3) & (t <= ts + 4)]
        if len(prior) and len(after) and np.median(after) - np.median(prior) >= 0.20 * len(group):
            out.append((ts, xy[group]))
    return out


def candidates(reads, periods, *, weak=False):
    """Generate face-level observations without access to official counts."""
    t = reads["frames"] / periods.fps
    window = (t >= periods.auto_start - 3) & (t <= periods.match_end + 3)
    found = []
    for name in reads:
        if not name.startswith("l1/") or not name.endswith("/bits"):
            continue
        _, view, face, _ = name.split("/")
        cam = view.split("@")[0]
        sel = window & reads[f"l1/{view}/valid"]
        xy = reads[f"l1/{view}/{face}/xy"]
        white = np.unpackbits(reads[name][sel], axis=1, count=len(xy))
        # A fully visible tube typically covers ~400 / ~1000 px in the
        # wide / close view at 1080p. Keep partially visible additions.
        minimum = 26 if cam == "main" else 75
        if weak:  # Only eligible with a separate delivery track at this face.
            minimum = 7 if cam == "main" else 18
        for ts, patch in additions(t[sel], white, xy, minimum):
            period = periods.period_of(ts)
            if period not in ("auto", "teleop"):
                continue
            # L2 silhouettes can drift into a close-up. If the wide view
            # also covers this face, require independent evidence there.
            needs_main = cam != "main" and f"l1/main/{face}/bits" in reads
            found.append(dict(t=ts, period=period, face=face, cam=cam, view=view,
                              needs_main=needs_main,
                              xy=np.rint(patch.mean(0)).astype(int).tolist(),
                              pixels=len(patch) * STRIDE**2, step=len(patch) / len(xy)))
    return found


def _same_addition(a, b):
    dt = abs(a["t"] - b["t"])
    if a["face"] == b["face"]:
        return dt <= 2.0
    # A piece at a vertex can appear in both face masks. Require spatial
    # proximity within a panel, or nearly simultaneous adjacent-face reads
    # across cameras. Never merge opposite ends of the REEF.
    if dt > 0.8:
        return False
    ring = rg.BRANCH_LETTERS
    if abs(ring.index(a["face"][-2]) - ring.index(b["face"][-2])) not in (2, 10):
        return False
    return a["view"] != b["view"] or np.linalg.norm(np.subtract(a["xy"], b["xy"])) <= 70


def merge(observations):
    """One alliance. Prefer the face with the largest patch after accounting
    for magnification. Use the earliest camera time for a partially hidden score."""
    steps = []
    for obs in sorted(observations, key=lambda x: -x["pixels"] / (1 if x["cam"] == "main" else 2.5)):
        step = next((s for s in steps if _same_addition(s, obs)), None)
        if step is None:
            steps.append(dict(obs, cams=[obs["cam"]]))
            continue
        if obs["cam"] not in step["cams"]:
            step["cams"].append(obs["cam"])
        if obs["t"] < step["t"]:
            step.update(t=obs["t"], period=obs["period"])
    return sorted(steps, key=lambda s: s["t"])


def reconcile(observations, reef):
    """Keep visible placements even if others are hidden. TBA gives separate
    AUTO and TELEOP counts. When over budget, retain only corroborated times
    if unambiguous. Never make up times to reach a total."""
    out = {"by_alliance": {}, "faces": {}}
    for obs in observations:
        out["faces"].setdefault(obs["face"], []).append(
            (round(obs["t"], 2), round(obs["step"], 3), obs["cam"]))
    for al in ("blue", "red"):
        steps = merge([o for o in observations if o["face"].startswith(al + "_")])
        row = {"steps": steps, "timed": []}
        for period, stage in (("auto", "auto"), ("teleop", "final")):
            total = reef[al][stage]["trough"]
            hits = [s for s in steps if s["period"] == period]
            row["tba_" + period] = total
            row["steps_" + period] = len(hits)
            hits = [s for s in hits if not s.get("needs_main") or "main" in s["cams"]]
            row["candidates_" + period] = len(hits)
            if len(hits) > total:
                hits = [s for s in hits if len(s["cams"]) > 1]
            if len(hits) > total:
                hits = []
            row["timed"].extend(hits)
            row["untimed_" + period] = total - len(hits)
        row["clean"] = all(row["untimed_" + p] == 0 and row["steps_" + p] == row["tba_" + p]
                           for p in ("auto", "teleop"))
        out["by_alliance"][al] = row
    return out
