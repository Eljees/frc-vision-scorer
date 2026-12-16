"""Link corner-camera tube motion to a time-aligned main-camera robot visit."""
import cv2
import numpy as np

from . import reef_trajectories as tubes


def project_peaks(main, corner, origin, frames, xy, scores):
    """A main detection defines a ray, not a point of known depth.

    Sample plausible delivery heights on the ray, retaining only projections
    valid in the corner camera. Keys are frame offsets within this layout.
    """
    peaks = {}
    for frame, uv, score in zip(frames, xy, scores, strict=True):
        if score < 3:
            continue
        points = []
        for z in np.linspace(.35, 1., 14):
            p = main.image_to_field(uv, z)
            if p is not None:
                points.append((*p, z))
        if points:
            projected, valid = corner.project(points)
            if valid.any():
                peaks[int(frame)] = (float(score), projected[valid]-origin)
    return peaks


def settled(path, near, scale, end):
    """Require a new tube-sized footprint through departure, in this layout."""
    f, xy = path[:, 0], path[:, 1:3]
    if f[-1] < end+15:
        return None
    tail = f >= f[-1]-15
    if (tail.sum() < 13 or not near[tail].all()
            or np.median(path[tail, 3]) < .006*scale**2):
        return None
    center = np.median(xy[tail], axis=0)
    stable = near & (np.linalg.norm(xy-center, axis=1) < .08*scale)
    if not stable[tail].all():
        return None
    return int(len(path) - np.cumprod(stable[::-1]).sum())


def follow(images, front, distance, peaks, scale, target, hull, start, end, rim_visible):
    """Evaluate each corner track once per visit, before L2 or count checks.

    front and distance are main-camera bumper estimates at video rate.
    The facing panels can show a tube settling. On the far side of the
    reef only a cross-view approach is observable, never a known landing.
    """
    tracks = tubes.associate(tubes.observations(images, scale), scale)
    gray = None
    best = {}
    for tid, path in enumerate(tracks):
        f = path[:, 0].astype(int)
        xy = path[:, 1:3]
        radius = np.linalg.norm(xy-target, axis=1)/scale
        if radius.min() > .42:
            continue
        depth = np.array([cv2.pointPolygonTest(hull, tuple(p), True) for p in xy])/scale
        near = (depth >= -.045) & (radius <= .42)
        arrival = near & (distance[f] < .85) & (f >= start-8) & (f <= end+8)
        if not arrival.any():
            continue
        anchors = {}
        for i, frame in enumerate(f):
            if frame in peaks:
                score, ray = peaks[frame]
                if np.linalg.norm(ray-xy[i], axis=1).min() < .16*scale:
                    anchors[i] = score
        starts = ((f >= start-30) & (f <= end) & (distance[f] < 1.4)
                  & (np.linalg.norm(xy-front[f], axis=1) < .62*scale))
        for i in np.flatnonzero(starts):
            late = np.flatnonzero(arrival & (f >= f[i]+7) & (f <= f[i]+50)
                                  & (radius < radius[i]-.15))
            if not len(late):
                continue
            j = late[0]
            part = path[i:j+1]
            if len(part) < .8*(f[j]-f[i]+1) or np.median(part[:, 3]) < .006*scale**2:
                continue
            anchor = max((a for a in anchors if i <= a <= j), key=anchors.get, default=None)
            evidence = {}
            if anchor is not None:
                evidence["paired"] = j
            arm = []
            if rim_visible:
                k = settled(path, near, scale, end) if f[-1] >= len(images)-3 else None
                if k is not None and j <= k+3 and f[k] <= end+10 and k > i:
                    evidence["settled"] = k
                if gray is None:
                    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
                motion = tubes.gripper(gray, path[i:], scale)
                if motion is not None:
                    arm, carried = motion
                    split = tubes.separation(path[i:], arm, carried, arrival[i:], scale, target)
                    if split is not None:
                        evidence["separated"] = i+split
            for mode, k in evidence.items():
                quality = (anchors.get(anchor, 0), min(15, len(path)-k), f[j]-f[i])
                if mode in best and best[mode][0] >= quality:
                    continue
                best[mode] = quality, dict(
                    tube_id=tid, frame=int(f[k]), tube=path[i:].round(2).tolist(),
                    arm=np.asarray(arm).round(2).tolist() if mode == "separated" else [],
                    anchor=int(f[anchor]) if anchor is not None else None,
                    logit=round(anchors.get(anchor, 0), 3))
    return {mode: hit for mode, (_, hit) in best.items()}
