"""Parallel export must preserve exact JPEGs and await outstanding work."""
import asyncio
from threading import get_ident

import cv2
import numpy as np
import pytest

from web import video_io as io
from web.job_config import JobConfig


def test_budget_and_opt_in(monkeypatch):
    monkeypatch.delenv("PARALLEL_VIDEO_IO", raising=False)
    assert not JobConfig().parallel_video_io
    monkeypatch.setenv("PARALLEL_VIDEO_IO", "1")
    assert JobConfig().parallel_video_io
    assert not JobConfig({"parallel_video_io": False}).parallel_video_io
    for cores, expected in [(2, 0), (6, 2), (8, 2), (32, 4)]:
        monkeypatch.setattr("web.cpu_budget.effective_cpu_count", lambda: cores)
        assert io.worker_count(False) == 0
        assert io.worker_count(True) == expected


def test_exact_exports_after_drain(tmp_path):
    rng = np.random.default_rng(55)
    writer = io.FrameWriter(3)
    for idx in range(20):
        crop = rng.integers(0, 256, (115, 237, 3), dtype=np.uint8)[:, 6:209]
        expected = cv2.resize(crop, (101, 57), interpolation=cv2.INTER_AREA)
        assert cv2.imwrite(str(tmp_path / f"s{idx}.jpg"), expected, [cv2.IMWRITE_JPEG_QUALITY, 95])
        writer.submit(str(tmp_path / f"p{idx}.jpg"), crop, .5)
    writer.close()
    for idx in range(20):
        assert (tmp_path / f"s{idx}.jpg").read_bytes() == (tmp_path / f"p{idx}.jpg").read_bytes()


def test_write_error_visible_at_barrier(tmp_path):
    writer = io.FrameWriter(1)
    writer.submit(str(tmp_path / "missing" / "1.jpg"), np.zeros((10, 10, 3), np.uint8), .5)
    with pytest.raises(OSError):
        writer.close()


def test_background_applied_once_at_barrier(monkeypatch):
    from tests.test_bumper_colour import _job
    job = _job("override")
    mask = np.array([[True, False]])
    calls = []

    def build():
        calls.append(get_ident())
        return mask, 40, 3.1

    monkeypatch.setattr(job, "_build_bumper_colour_background", build)

    async def run():
        task = job._prefetch_bumper_background()
        await task
        assert not getattr(job, "_bc_ready", False)
        await job._setup_bumper_colour_read(task)
        assert job._bc_bg is mask and job._bc_ready
        assert len(calls) == 1 and get_ident() not in calls
        job._main_sliced = True
        assert job._prefetch_bumper_background() is None
        assert _job("off")._prefetch_bumper_background() is None

    asyncio.run(run())
