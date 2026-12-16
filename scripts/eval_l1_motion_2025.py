#!/usr/bin/env python3
"""Compare held-out possession scores with and without relative optical flow."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import eval_l1_possession_2025 as base, l1_motion_crops as crops
    from .train_l1_possession_2025 import load_labels
else:
    import eval_l1_possession_2025 as base
    import l1_motion_crops as crops
    from train_l1_possession_2025 import load_labels

from web.field import reef_coral_motion as motion, reef_possession


def evaluate(job):
    training, match, rows, meta = job
    cv2.setNumThreads(1)
    periods, _ = base.E.match_periods(match, {"summary": meta})
    with np.load(base.CACHE / f"{match}.npz") as data:
        keys, frames, distance, occupancy, images = (
            data[k] for k in ("keys", "frames", "distance", "l2", "images"))
    with np.load(crops.MOTION / f"{match}.npz") as data:
        if (data["offset"] != crops.OFFSET or not np.array_equal(keys, data["keys"])
                or not np.array_equal(frames, data["frames"])):
            raise ValueError(f"Motion crops misaligned for {match}")
        neighbors = data["neighbors"]
    with np.load(base.training_dir(training) / f"{match}_heldout.npz") as pred:
        scores, xy = pred["logits"], pred["xy"]
    white = reef_possession.white_support(images, xy)
    flow = motion.track(images, neighbors, xy, scores, white)
    state = motion.evidence(flow)
    labels, partial = load_labels(Path(__file__).with_name("l1_possession_labels.csv"))
    ids = list(zip(keys, frames))
    loaded = np.array([labels.get(key, (-1, -1))[0] >= 0 for key in ids])
    empty = np.array([key in labels for key in ids]) & ~loaded
    obscured = np.array([key in partial for key in ids])
    results = {}
    for mode, logits in (("original", scores), ("stationary", motion.adjust(scores, state, True)),
                         ("relative", motion.adjust(scores, state))):
        metrics = Counter(crops=len(keys), loaded=int(loaded.sum()), empty=int(empty.sum()),
                          partial=int(obscured.sum()), tp=int((loaded & (logits >= 3)).sum()),
                          tn=int((empty & (logits < 3)).sum()),
                          partial_tp=int((obscured & (logits >= 3)).sum()))
        summaries, tiles = [], []
        for row, release in rows:
            result, sheets = base.score_crops(
                row, release, periods, keys, frames, distance, occupancy, images, logits, xy, white,
                motion=(state, flow, scores) if mode == "relative" else None)
            summaries.append(result)
            if mode == "relative":
                tiles.extend(sheets)
        results[mode] = summaries, metrics, tiles
    return results


def summarize(rows):
    return dict(official=sum(r["official"] for r in rows),
                candidates=sum(r["baseline"] + len(r["extra_times"]) for r in rows),
                late=sum(r["final_30s"] for r in rows),
                raw=sum(len(r["proposals"]) for r in rows),
                raw_controls=sum(len(r["proposals"]) for r in rows if not r["official"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", choices=base.TRAINING, default="galileo")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--review", action="store_true")
    args = parser.parse_args()
    crops.prepare(args.jobs)
    index = json.loads((base.ASSETS / "index.json").read_text())
    releases = {(r["match"], r["alliance"]): r for r in
                json.loads((base.STRESS / "release_summary.json").read_text())}
    groups = defaultdict(list)
    for row in json.loads((base.STRESS / "delivery_summary.json").read_text()):
        match = row["match"]
        groups[match].append((row, releases[match, row["alliance"]]))
    jobs = [(args.training, m, group, index[m]) for m, group in groups.items()]
    output = crops.MOTION / args.training
    output.mkdir(exist_ok=True)
    rows, totals, sheets = defaultdict(list), defaultdict(Counter), []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for match_results in pool.map(evaluate, jobs):
            for mode, (summaries, metrics, tiles) in match_results.items():
                rows[mode].extend(summaries)
                totals[mode].update(metrics)
                sheets.extend(tiles)
    for mode, results in rows.items():
        totals[mode].update(summarize(results))
        print(args.training, mode, dict(totals[mode]), flush=True)
        (output / f"{mode}.json").write_text(json.dumps(results, indent=2))
    (output / "metrics.json").write_text(json.dumps(totals, indent=2))
    if args.review:
        base.review(rows["relative"], sheets, index, output)


if __name__ == "__main__":
    main()
