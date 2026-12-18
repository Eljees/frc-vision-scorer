"""Offline microbenchmarks run in the scorer environment on generated inputs."""

import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median


def measure(fn, repeats=3):
    fn()  # warm caches and initialize kernels
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - start) * 1000)
    return round(median(samples), 3), result


def choose_workers(times):
    """Use the smallest pool within 5% of the best median."""
    return min(int(k) for k, v in times.items() if v <= 1.05 * min(times.values()))


def load_frames(directory, budget):
    from importlib import import_module

    import torch

    # Installs the Metal compatibility hook before SAM imports.
    from web.field.sam3_tracker import _make_threaded_loader

    serial = import_module("sam3.model.io_utils").load_video_frames_from_image_folder
    timings = {}
    reference = None
    for n in sorted({1, 2, 4, 8, 16, budget}):
        if n > budget:
            continue
        load = serial if n == 1 else _make_threaded_loader(serial, n)
        duration, (frames, _, _) = measure(
            lambda load=load: load(
                str(directory), 512, True, [0.5] * 3, [0.5] * 3, False
            )
        )
        if reference is None:
            reference = frames
        elif not torch.equal(reference, frames):
            raise RuntimeError("Threaded frame output differs from serial")
        timings[str(n)] = duration
    return timings


def draw_hud(image, eligible):
    """Exercise the same independent camera-panel and radar draws as the HUD."""
    import numpy as np

    from web.field.radar import Radar, RadarTrack
    from web.hud_draw import HudFlags, camera_panel

    flags = HudFlags()
    radar = Radar(16.54, 8.07)
    tracks = [
        RadarTrack((2 + i * 2, 2 + i % 2), "red" if i > 2 else "blue", str(2102 + i), i)
        for i in range(6)
    ]
    entries = [
        {
            "box": (60 + i * 145, 150, 170 + i * 145, 270),
            "label": t.team,
            "alliance": t.alliance,
            "slot_id": i,
        }
        for i, t in enumerate(tracks)
    ]

    def render(pool):
        for _ in range(12):
            if pool is None:
                field = radar.render(tracks)
            else:
                future = pool.submit(radar.render, tracks)
            panels = [
                camera_panel(name, image.copy(), entries, flags)
                for name in ("left", "right")
            ]
            if pool is not None:
                field = future.result()
        return [field, *panels]

    serial, reference = measure(lambda: render(None), 5)
    timings = {"serial": serial}
    if eligible:
        with ThreadPoolExecutor(max_workers=1) as pool:
            parallel, images = measure(lambda: render(pool), 5)
        if not all(np.array_equal(a, b) for a, b in zip(reference, images)):
            raise RuntimeError("Parallel HUD pixels differ from serial")
        timings["parallel"] = parallel
    return timings


def run(backend):
    from web.cpu_budget import (
        configure_torch_threads,
        effective_cpu_count,
        seed_omp_env,
    )

    seed_omp_env()
    import cv2
    import numpy as np
    from ultralytics import YOLO

    from launcher.diagnostics import accelerator, emit
    from web.device import best_device
    from web.field.window_student import DET_IMGSZ
    from web.students.paths import BUMPER_WEIGHTS

    print(configure_torch_threads())
    device = best_device()
    emit(name="Accelerator", status="pass", detail=accelerator(backend))
    cpus = effective_cpu_count()
    cameras = int(os.environ["SAM3_PARALLEL_MAX"])
    jobs = int(os.environ["MAX_CONCURRENT_JOBS"])
    image = np.random.default_rng(2102).integers(0, 256, (540, 960, 3), dtype=np.uint8)
    if not BUMPER_WEIGHTS.is_file():
        raise RuntimeError("Install the bumper detector weights first")
    detector = YOLO(str(BUMPER_WEIGHTS))
    ms, _ = measure(
        lambda: detector(image, device=device, imgsz=DET_IMGSZ, verbose=False)[
            0
        ].boxes.cpu(),
        5,
    )
    emit(name="Bumper detector", status="pass", detail=f"{ms:.1f} ms per frame")
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(16):
            cv2.imwrite(str(Path(tmp) / f"{i:04}.jpg"), np.roll(image, i, axis=1))
        frames = load_frames(tmp, max(1, min(16, cpus // cameras)))
    workers = choose_workers(frames)
    emit(
        name="SAM 3 frame loading",
        status="pass",
        detail=f"16 frames · serial {frames['1']:.1f} ms"
        + (
            f" · {workers} workers {frames[str(workers)]:.1f} ms" if workers > 1 else ""
        ),
    )
    hud = draw_hud(image, cpus >= 4 * jobs)
    parallel = "parallel" in hud and hud["parallel"] <= 0.95 * hud["serial"]
    emit(
        name="HUD drawing",
        status="pass",
        detail=" · ".join(f"{k} {v:.1f} ms" for k, v in hud.items()),
    )
    emit(
        benchmark={
            "frame_workers": workers,
            "parallel_analysis": parallel,
            "detector_ms": ms,
            "load_ms": frames,
            "hud_ms": hud,
            "cpus": cpus,
        }
    )
    if "parallel" not in hud:
        return "Parallel drawing needs at least four available CPUs per job for this comparison."
    if parallel:
        return "Parallel drawing saved at least 5% with matching pixels."
    return "Parallel drawing saved less than 5%. Keep analysis serial."


if __name__ == "__main__":
    import sys

    from launcher.diagnostics import check

    os.environ.update(YOLO_OFFLINE="true", HF_HUB_OFFLINE="1")
    if not check(
        "Benchmark",
        lambda: run(sys.argv[1]),
        "Run diagnostics and check the GPU and model files.",
    ):
        sys.exit(1)
