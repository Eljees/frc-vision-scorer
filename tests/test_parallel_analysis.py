"""Within-frame analysis must preserve ordering, warnings and HUD pixels."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tests.test_hud_golden import scene
from web import hud_draw
from web.app import InferenceJob
from web.field.radar import Radar
from web.job_config import JobConfig


def _job(pool, track, launch):
    job = InferenceJob.__new__(InferenceJob)
    job._analysis_pool = pool
    job._floor_fuel_tracker = SimpleNamespace(view_maps={"main": None}, update=track)
    job._fuel_launch_detector = SimpleNamespace(
        update=launch, active_radar_actions=lambda: ["shot"])
    job.views = [SimpleNamespace(name="main", extract=lambda frame: frame)]
    job.video_fps = 60
    job._floor_fuel_persons = {}
    job._floor_fuel_frames = []
    job._fuel_launch_timeline = []
    job._fuel_launch_video_timeline = []
    job._fuel_score_timeline = []
    job.alliance_scores = {}
    return job


def test_opt_in(monkeypatch):
    monkeypatch.delenv("PARALLEL_ANALYSIS", raising=False)
    assert not JobConfig().parallel_analysis
    monkeypatch.setenv("PARALLEL_ANALYSIS", "1")
    assert JobConfig().parallel_analysis
    assert not JobConfig({"parallel_analysis": False}).parallel_analysis


@pytest.mark.parametrize("cpus,active", [(3, False), (4, True)])
def test_analysis_respects_cpu_budget_and_releases_worker(monkeypatch, cpus, active):
    monkeypatch.setattr("web.cpu_budget.effective_cpu_count", lambda: cpus)
    job, _ = scene()
    job.timings = {}
    job.config.parallel_analysis = True
    job._analysis_pool = None
    job._start_parallel_analysis()
    pool = job._analysis_pool
    try:
        assert (pool is not None) == active
        assert job.timings.get("analysis_workers", 1) == (2 if active else 1)
        if active:
            job.radar.render([], floor_fuel={"density": np.zeros((6, 12))})
            assert job.radar._density_cache is not None
    finally:
        job._stop_parallel_analysis()
    job._stop_parallel_analysis()
    assert job._analysis_pool is None
    assert job.radar._density_cache is None
    if active:
        with pytest.raises(RuntimeError):
            pool.submit(lambda: None)


def test_floor_and_launch_overlap_but_frames_remain_ordered():
    barrier = Barrier(2, timeout=5)
    observed = []

    def track(frame_num, view_frames, **kwargs):
        barrier.wait()
        observed.append(view_frames["main"].item())
        return {"frame": frame_num}

    def launch(*args, **kwargs):
        barrier.wait()
        return {}

    with ThreadPoolExecutor(max_workers=1) as pool:
        job = _job(pool, track, launch)
        for n in [6, 12]:
            job._step_floor_fuel(n, np.array([n]), [], {}, [])
            assert job._floor_fuel_frames[-1] == {"frame": n, "launches": ["shot"]}
            assert observed[-1] == n
    assert observed == [6, 12]
    assert not getattr(job, "_floor_fuel_err_pending", None)


@pytest.mark.parametrize("failure", ["launch", "floor"])
def test_failed_step_drains_worker_and_records_warning(failure):
    started, release, finished = Event(), Event(), Event()

    def track(**kwargs):
        started.set()
        assert release.wait(5)
        finished.set()
        if failure == "floor":
            raise RuntimeError("floor")

    def launch(*args, **kwargs):
        assert started.wait(5)
        release.set()
        if failure == "launch":
            raise RuntimeError("launch")
        return {}

    with ThreadPoolExecutor(max_workers=1) as pool:
        job = _job(pool, track, launch)
        job._step_floor_fuel(1, np.zeros(1), [], {}, [])
        assert finished.is_set()
        assert not job._floor_fuel_frames
        assert job._floor_fuel_err_pending == [(1, f"RuntimeError: {failure}")]


def test_radar_overlaps_main_view_and_matches_serial_draw_list(monkeypatch):
    serial, args = scene()
    before, after = {}, {}
    expected = serial._live_hud(**args, draw_line=before)
    job, args = scene()
    barrier = Barrier(2, timeout=5)

    def synchronize(fn):
        def draw(*args, **kwargs):
            barrier.wait()
            return fn(*args, **kwargs)
        return draw

    monkeypatch.setattr(job.radar, "render", synchronize(job.radar.render))
    monkeypatch.setattr(job, "_maybe_draw_field_wireframe", synchronize(job._maybe_draw_field_wireframe))
    with ThreadPoolExecutor(max_workers=1) as pool:
        job._analysis_pool = pool
        actual = job._live_hud(**args, draw_line=after)
    assert np.array_equal(expected, actual)
    assert before == after


def test_density_cache_ignores_dynamic_layers_and_detects_in_place_changes():
    radar, reference = Radar(16, 8, 12), Radar(16, 8, 12)
    radar.set_density_cache(True)
    grid = np.zeros((16, 32), np.float32)
    fuel = {"density": grid}
    plain = radar.render([], floor_fuel=fuel)
    cache = radar._density_cache
    assert cache is not None
    fuel["clusters"] = [{"contour_m": [(1, 2), (3, 4), (2, 6)]}]
    contour = radar.render([], floor_fuel=fuel)
    assert radar._density_cache is cache
    assert not np.array_equal(contour, plain)
    assert np.array_equal(contour, reference.render([], floor_fuel=fuel))
    fuel["clusters"].clear()
    assert np.array_equal(plain, radar.render([], floor_fuel=fuel))
    grid[4:10, 4:10] = 1.0
    changed = radar.render([], floor_fuel=fuel)
    assert not np.array_equal(changed, plain)
    assert np.array_equal(changed, reference.render([], floor_fuel=fuel))


def test_robot_roi_blending_matches_full_frame_at_image_edges():
    img = np.random.default_rng(1).integers(0, 256, (85, 129, 3), np.uint8)
    mask = np.zeros(img.shape[:2], bool)
    mask[36:47, 20:124] = True   # extends outside the detection
    mask[-1, -1] = True
    box = (80, 15, 134, 90)
    flags = hud_draw.HudFlags(robot_label=False)
    expected = img.copy()
    color = hud_draw.alliance_color("blue")
    overlay = expected.copy()
    overlay[mask] = color
    cv2.addWeighted(overlay, .35, expected, .65, 0, expected)
    x1, y1, x2, y2 = hud_draw.bumper_band_box(expected, box)
    overlay = expected.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, .28, expected, .72, 0, expected)
    cv2.rectangle(expected, (x1, y1), (x2, y2), color, 2)
    cv2.line(expected, (x1, y2), (x2, y2), (255, 255, 255), 2)
    hud_draw.draw_robot(img, box, "blue", "", flags, mask=mask)
    assert np.array_equal(img, expected)
