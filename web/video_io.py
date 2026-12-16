"""Bounded video I/O for jobs with spare CPU cores.

The caller extracts private camera crops. Workers only resize and
encode them. Prompt processing stays in source order on the caller.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2


def worker_count(enabled: bool) -> int:
    """Zero keeps the synchronous path. Leave CPUs for FFmpeg and inference."""
    if not enabled:
        return 0
    from web.cpu_budget import effective_cpu_count
    cpus = effective_cpu_count()
    return min(4, cpus // 3) if cpus >= 6 else 0


def write_jpeg(path, crop, scale):
    size = (int(crop.shape[1] * scale), int(crop.shape[0] * scale))
    small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(path, small, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"failed to write tracking frame {path}")


class FrameWriter:
    """Resize and encode independent camera crops. Join before SAM opens files."""

    def __init__(self, workers: int):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sam-export")
        self._limit = 2 * workers
        self._pending = deque()

    def submit(self, path, crop, scale):
        # CameraView.extract returns a private array. The caller must not
        # modify it after submission. Prompt crops stay on the caller thread.
        if len(self._pending) >= self._limit:
            self._pending[0].result()
            self._pending.popleft()
        self._pending.append(self._pool.submit(write_jpeg, path, crop, scale))

    def close(self, *, cancel=False):
        self._pool.shutdown(wait=True, cancel_futures=cancel)
        if not cancel:
            while self._pending:
                self._pending.popleft().result()
