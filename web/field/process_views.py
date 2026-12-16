"""Independent Python/CUDA workers for selective tracking on many-core hosts.

Only exported JPEG paths, camera geometry and resolved settings cross into a
worker. No inherited CUDA contexts, model pickling or per-frame RPC. The parent
owns the archive and all job state. One worker can serve successive slices.
"""
from __future__ import annotations

import multiprocessing as mp
import traceback
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from web.field.mask_tracker import TrackStopped

if TYPE_CHECKING:
    from web.field.camera_view import CameraView
    from web.field.selective_prop import SelectiveConfig
    from web.field.view_stride import ViewFramePlan


# In addition to the normal SAM3 session budget, allow a CUDA context,
# private detectors and embedder per extra process.
EXTRA_GPU_GIB = 2.5


def process_limit(max_views: int, cpus: int, available_bytes: int | None) -> int:
    # Each process has Python, a frame loader and native library threads.
    # A worker peaked near 7 GiB RSS during weight load on the L40S. Leave
    # headroom for the parent, its prefetch models and returned CPU masks.
    limit = min(max_views, cpus // 3)
    if available_bytes is not None:
        spare_gib = available_bytes // 2**30 - 6
        limit = min(limit, 1 + spare_gib // 8)
    return max(1, limit)


@dataclass
class ViewRequest:
    view: CameraView
    plan: ViewFramePlan
    scale: float
    y_off: int
    frames_dir: str
    cfg: SelectiveConfig


def _pack_masks(tracks):
    # A long view can have hundreds of MB of bool masks. Pack in place since
    # the child discards its copy immediately after sending.
    for row in tracks.values():
        for obs in row.values():
            mask = obs.get("mask")
            if mask is not None:
                obs["mask"] = (mask.shape, np.packbits(mask))


def _unpack_masks(tracks):
    for row in tracks.values():
        for obs in row.values():
            if obs.get("mask") is not None:
                shape, bits = obs["mask"]
                obs["mask"] = np.unpackbits(bits, count=int(np.prod(shape))).view(bool).reshape(shape)


class _Archive:
    def __init__(self):
        self.rows = []

    def record(self, *args):
        self.rows.append(args)


def _build_models(tracker_kwargs, config, field_model, embed_backend, threads):
    import cv2
    import torch
    from web.app import InferenceJob
    from web.embedder import make_robot_embedder
    from web.field.sam3_tracker import Sam3FieldTracker

    torch.set_num_threads(min(threads, torch.get_num_threads()))
    cv2.setNumThreads(1)
    detector = InferenceJob.view_detector(config, field_model)
    detector.robot_embedder = (make_robot_embedder(embed_backend)
                               if config.selective_app_weight > 0 else None)
    return detector, Sam3FieldTracker(**tracker_kwargs)


def _worker(conn, build, args):
    try:
        detector, tracker = build(*args)
        while True:
            request = conn.recv()
            if request is None:
                return
            archive = detector.detection_archive = _Archive()
            detect = detector.make_frame_detect_fn(
                request.view, request.plan, request.scale, request.y_off)

            def report(i, n):
                if i == n or i % 10 == 0:
                    conn.send(("progress", (i, n)))

            # Phase A normally degrades a failed detector call to an empty
            # frame. A worker-specific failure (e.g. OOM) should instead
            # retry the whole view on the primary.
            detector.view_error = None
            tracks = tracker.track_selective(
                frames_dir=request.frames_dir, detect_frame_fn=detect,
                cfg=request.cfg, progress_cb=report,
                embed_frame_fn=detector.make_embed_frame_fn())
            if detector.view_error:
                raise RuntimeError(detector.view_error)
            _pack_masks(tracks)
            conn.send(("result", (tracks, tracker.selective_stats,
                                  tracker.selective_obj_colors, archive.rows)))
            del tracks, archive
    except EOFError:
        pass
    except Exception:
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


class ViewProcess:
    """A private worker for one slot. Use spawn even on Linux (CUDA)."""

    def __init__(self, *args, build=_build_models):
        self.build = build
        self.args = args
        self.conn = None

    def start(self):
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.process = ctx.Process(target=_worker, args=(child, self.build, self.args), daemon=True)
        try:
            self.process.start()
        except BaseException:
            self.conn.close()
            raise
        finally:
            child.close()

    def run(self, request, progress, should_stop):
        if self.conn is None or self.conn.closed:
            raise RuntimeError("view worker unavailable")
        self.conn.send(request)
        while True:
            if should_stop():
                self.close(abort=True)
                raise TrackStopped()
            if not self.conn.poll(0.25):
                if not self.process.is_alive():
                    raise RuntimeError(f"view worker exited ({self.process.exitcode})")
                continue
            kind, payload = self.conn.recv()
            if kind == "progress":
                if progress:
                    progress(*payload)
            elif kind == "error":
                raise RuntimeError(payload)
            else:
                tracks, self.selective_stats, self.selective_obj_colors, rows = payload
                _unpack_masks(tracks)
                return tracks, rows

    def close(self, abort=False):
        if self.conn is None or self.conn.closed:
            return
        try:
            if not abort and self.process.is_alive():
                self.conn.send(None)
                self.process.join(timeout=3)
        except OSError:
            pass
        finally:
            self.conn.close()
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.kill()
            self.process.join()
            self.process.close()
