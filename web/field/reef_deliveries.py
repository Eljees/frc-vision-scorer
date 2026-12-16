"""Robot visits to the REEF. Attempts are distinct from confirmed scores."""
from __future__ import annotations

import numpy as np

from .reef_attribution import Reef


def attempts(tracks, faces, periods, alliance):
    """Locate individual approaches, stops and retreats at a scoring pose."""
    reef = Reef.from_faces(faces, alliance)
    labels = list(reef.faces)
    out = []
    for tid, tr in tracks.tracks.items():
        if tr["alliance"] != alliance:
            continue
        visible = np.array([state in (None, "visible") for state in tr["state"]])
        t = tr["f"][visible] / tracks.fps
        xy = tr["xy"][visible]
        fit = np.stack([reef.pose_fit(xy, key) for key in labels], axis=1)
        near = np.flatnonzero((fit.max(1) > 0.36) & (t >= periods.teleop_start) & (t <= periods.match_end))
        if not len(near):
            continue
        for idx in np.split(near, np.flatnonzero(np.diff(t[near]) > 0.65) + 1):
            if len(idx) < 2:
                continue
            j = fit[idx].sum(0).argmax()
            pose = reef.pose(labels[j])
            d = np.linalg.norm(xy - pose, axis=1)
            best = idx[np.argmin(d[idx])]
            ts = t[best]
            first, last = t[idx[0]], t[idx[-1]]
            before = d[(t >= first - 1.5) & (t < first)]
            after = d[(t > last) & (t <= last + 1.5)]
            approach = before.max(initial=d[best]) - d[best]
            leave = after.max(initial=d[best]) - d[best]
            out.append(dict(t=round(float(ts), 2), start=round(float(first), 2), end=round(float(last), 2),
                            face=f"{alliance}_{labels[j]}", track=str(tid), dist=round(float(d[best]), 2),
                            approach=round(float(approach), 2), leave=round(float(leave), 2)))
    return sorted(out, key=lambda x: x["t"])


def branch_gain(reads, periods, face, ts):
    """Veto visits that appear to fill L2-L4. Use each camera independently."""
    t = reads["frames"] / periods.fps
    alliance, letters = face.split("_")
    slots = [i for i, key in enumerate(reads["slot_keys"])
             if key.startswith(alliance + "_") and key[-3] in letters]
    gain = 0.0
    for key, white in reads.items():
        if not key.endswith("__f_in"):
            continue
        valid = reads[key.removesuffix("f_in") + "valid"]
        for j in slots:
            ok = (valid[:, j] > 0.1) & np.isfinite(white[:, j])
            before = white[ok & (t > ts - 4) & (t < ts - 1), j]
            after = white[ok & (t > ts + 1) & (t < ts + 5), j]
            if min(len(before), len(after)) >= 7:
                gain = max(gain, float(np.median(after) - np.median(before)))
    return round(gain, 3)


def two_point_updates(scores, seconds, periods):
    """Isolated +2 updates only. Ignore retractions, missed reads and bursts
    of rapid corrections. The scoreboard can lag a delivery by seconds."""
    out = []
    for i in np.flatnonzero(np.diff(scores) == 2) + 1:
        if not periods.teleop_start <= seconds[i] <= periods.match_end + 2:
            continue
        if i < 2 or i + 2 >= len(scores) or scores[i-1] < 0:
            continue
        if scores[i-2] != scores[i-1] or scores[i] != scores[i+1]:
            continue
        if np.min(scores[i:i+6]) >= scores[i]:
            out.append(float(seconds[i]))
    return out


def _covered(visit, events):
    return any(s["face"] == visit["face"] and visit["start"] - 0.8 <= s["t"] <= visit["end"] + 1.5
               for s in events)


def supplement(row, visits, weak, updates):
    """Keep the original visual estimates fixed. Report matches before the
    count cap, including on zero-score controls. One vote per visit and update."""
    direct = [s for s in row["timed"] if s["period"] == "teleop"]
    matched = []
    free = []
    for a in visits:
        if _covered(a, direct):
            a["status"] = "already_timed"
        elif a["branch_gain"] >= 0.15:
            a["status"] = "upper_branch"
        elif a["dist"] > 0.5 or a["end"] - a["start"] < 0.3 or max(a["approach"], a["leave"]) < 0.5:
            a["status"] = "weak_track"
        else:
            a["status"] = "attempt"
            free.append(a)
    # A previously missed step must be at the same face, close to contact,
    # and distinct from both direct detections and other recovered steps.
    for w in sorted(weak, key=lambda s: -s["pixels"]):
        if w["period"] != "teleop" or any(abs(w["t"] - s["t"]) < 1.1 for s in direct + matched):
            continue
        options = [a for a in free if a["face"] == w["face"] and a["status"] == "attempt"
                   and a["start"] - 0.4 <= w["t"] <= a["end"] + 1.2 and abs(w["t"] - a["t"]) <= 2.2]
        if not options:
            continue
        a = min(options, key=lambda a: abs(a["t"] - w["t"]))
        a["status"] = "weak_patch"
        matched.append(dict(w, source="weak_patch", attempt=a, cams=[w["cam"]]))

    # Reserve scorekeeper updates for visible additions first. Never turn
    # an unmatched visit or a scoreboard tick alone into a placement.
    remaining = list(updates)
    for s in sorted(direct + matched, key=lambda s: s["t"]):
        options = [u for u in remaining if -1.0 <= u - s["t"] <= 3.5]
        if options:
            remaining.remove(min(options, key=lambda u: abs(u - s["t"] - 0.9)))

    inferred = []
    for u in remaining:
        options = [a for a in free if a["status"] == "attempt" and -0.4 <= u - a["t"] <= 3.0
                   and 0.6 <= a["end"] - a["start"] <= 4.5
                   and min(a["approach"], a["leave"]) >= 0.5
                   and not any(abs(a["t"] - s["t"]) < 1.8 for s in direct + matched + inferred)
                   and not _covered(a, matched + inferred)]
        if not options:
            continue
        a = min(options, key=lambda a: abs(u - a["t"] - 1.0) + a["dist"])
        a["status"] = "score_hint"
        inferred.append(dict(t=a["t"], face=a["face"], source="score_hint", period="teleop",
                             attempt=a, update_s=round(u, 2), cams=["main"]))

    room = row["untimed_teleop"]
    # If a tier overflows the official total we cannot tell which of its
    # proposals to keep. Preserve every proposal for review, even on controls.
    return dict(visits=visits, baseline_teleop=len(direct),
                baseline_with_visit=sum(any(_covered(a, [s]) for a in visits) for s in direct),
                proposals=matched + inferred,
                visual=matched if len(matched) <= room else [],
                inferred=inferred if len(matched) + len(inferred) <= room else [])


def compare(row, reads, periods, tracks, faces, alliance, updates=()):
    """Run a teleop ablation without changing the original trough detections."""
    from . import reef_trough

    visits = attempts(tracks, faces, periods, alliance)
    for visit in visits:
        visit["branch_gain"] = branch_gain(reads, periods, visit["face"], visit["t"])
    weak = reef_trough.candidates(reads, periods, weak=True)
    result = supplement(row, visits, weak, updates)
    # Measure what relaxing the patch threshold alone would do, including
    # false positives that official counts would suppress on the controls.
    steps = reef_trough.merge([s for s in weak if s["face"].startswith(alliance + "_")])
    result["relaxed_candidates_teleop"] = sum(
        s["period"] == "teleop" and (not s["needs_main"] or "main" in s["cams"]) for s in steps)
    result["unobserved_faces"] = sorted(
        f.letters for f in faces if f.alliance == alliance and
        not any(k.endswith(f"/{alliance}_{f.letters}/bits") for k in reads))
    return result
