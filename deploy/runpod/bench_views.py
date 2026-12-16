"""Benchmark one calibrated match through SAM3, without identity or scoring.

Run each mode in a fresh interpreter with the GPU idle. The comparison checks
the actual frames, IDs, colors, boxes, evidence and mask bytes for every view.
See deploy/runpod/README.md for usage.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def summarize_view(frames, colors):
    digest = hashlib.sha256()
    digest.update(str(sorted(colors.items())).encode())
    boxes = masks = 0
    for index, row in sorted(frames.items()):
        digest.update(str(index).encode())
        for oid, obs in sorted(row.items()):
            boxes += 1
            digest.update(str(oid).encode())
            digest.update(str({k: v for k, v in obs.items() if k != "mask"}).encode())
            if obs.get("mask") is not None:
                masks += 1
                digest.update(obs["mask"].tobytes())
    return dict(frames=len(frames), boxes=boxes, masks=masks, digest=digest.hexdigest())


async def run(args):
    from web import app
    from web.cpu_budget import configure_torch_threads

    print(configure_torch_threads())

    class TrackingRun(app.InferenceJob):
        finished = None

        def _start_analysis_prefetch(self, *a):
            self.tracking_start = time.perf_counter()
            return super()._start_analysis_prefetch(*a)

        def _record_selective_view(self, tracker, view):
            self.stats[view.name] = tracker.selective_stats
            super()._record_selective_view(tracker, view)

        def _build_fused_registry(self):
            # The registry is built once all views are merged. Use the app's
            # normal early-stop cleanup before any scorer or relabeler runs.
            self.finished = time.perf_counter()
            raise app.JobStopped()

    config = app.JobConfig(dict(
        tracking_backend="sam3", selective_mask_prop=True, sam3_parallel_views=False,
        sam3_view_processes=args.mode == "procs", sam3_track_fps=args.fps,
        auto_period_only=args.auto, corner_per_match_calib=False,
        camera_segments=False, calib_auto_on_move=False, gallery_enabled=False,
        judge_phase_exclusive=False, vllm_phase_exclusive=False,
    ))
    job = TrackingRun(f"bench-{uuid.uuid4()}", args.video, match_key=args.match_key,
                      config=config)
    job.event_key = args.match_key.split("_", 1)[0]
    job.stats = {}
    start = time.perf_counter()
    try:
        await job.process_video()
        if job.finished is None:
            raise RuntimeError(job.error or "did not reach fusion")
        expected = {v.name for v in job.views}
        if (len(expected) < 2 or expected != set(job.stats)
                or expected != set(job.tracker_raw) or job.timings.get("sam_view_retries")
                or not all(job.tracker_raw.values()) or getattr(job, "view_error", None)):
            raise RuntimeError("missing camera, worker retry or selective fallback")
        if args.mode == "procs" and not job.timings.get("sam_view_processes"):
            raise RuntimeError("process mode fell back to serial, check resource budget")
        return {
            "match": args.match_key, "mode": args.mode, "fps": args.fps,
            "period": "auto" if args.auto else "full",
            "wall_s": round(job.finished - start, 3),
            "tracking_s": round(job.finished - job.tracking_start, 3),
            "timings": job.timings, "stats": job.stats,
            "views": {k: summarize_view(v, job.tracker_obj_color[k])
                      for k, v in job.tracker_raw.items()},
        }
    finally:
        job._release_sam_phase()
        job._release_gpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("serial", "procs"))
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--match-key", default="2026cur_qm8")
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare", type=Path, help="previous serial result")
    args = parser.parse_args()
    if args.compare and args.out.resolve() == args.compare.resolve():
        parser.error("choose an output path separate from the serial report")
    baseline = json.loads(args.compare.read_text()) if args.compare else None
    if baseline is not None:
        expected = dict(mode="serial", match=args.match_key, fps=args.fps,
                        period="auto" if args.auto else "full")
        for key, value in expected.items():
            if baseline.get(key) != value:
                parser.error(f"expected {key}={value} in {args.compare}")
    result = asyncio.run(run(args))
    args.out.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"Tracking {result['tracking_s']}s, through tracking {result['wall_s']}s")
    if baseline is not None:
        if baseline["views"] != result["views"]:
            raise SystemExit(f"View mismatch. Compare {args.compare} and {args.out}")
        print(f"All views match. Tracking speedup {baseline['tracking_s'] / result['tracking_s']:.2f}x")


if __name__ == "__main__":
    main()
