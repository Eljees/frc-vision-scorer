"""Single-view SAM 3 timing protocol. Never load a reader or event data."""

import math
import tempfile
import time
from pathlib import Path

from launcher.config import MODES
from launcher.diagnostics import emit

SECONDS = 20
REPEATS = 3
CHUNK = 200


def frames(directory, fps, count):
    """Sample the same three moving targets in continuous time at each rate."""
    import cv2
    import numpy as np

    for i in range(count):
        image = np.full((540, 960, 3), 32, dtype=np.uint8)
        boxes = []
        for j, color in enumerate(((255, 95, 65), (235, 235, 235), (60, 75, 250))):
            x = 104 + j * 310 + round(65 * math.sin(1.5 * i / fps + j))
            y = 200 + round(100 * math.cos(i / fps + j))
            boxes.append((x, y, x + 120, y + 100))
            cv2.rectangle(image, (x, y), (x + 120, y + 100), color, -1)
        if i == 0:
            prompts = boxes
        if not cv2.imwrite(str(directory / f"{i:05d}.jpg"), image):
            raise OSError("Could not write benchmark frame")
    return prompts


def run(backend):
    from web.cpu_budget import (
        configure_torch_threads,
        effective_cpu_count,
        seed_omp_env,
    )

    seed_omp_env()
    if backend == "ROCm":
        from web.rocm_attention import install

        install()
    import torch

    from launcher.diagnostics import accelerator
    from web.device import best_device
    from web.field.sam3_tracker import Sam3FieldTracker

    configure_torch_threads()
    emit(name="Accelerator", status="pass", detail=accelerator(backend))
    device = best_device()
    sync = torch.cuda.synchronize if device == "cuda" else torch.mps.synchronize
    loaders = min(16, effective_cpu_count())
    tracker = Sam3FieldTracker(
        device=device,
        multiplex=False,
        chunk_frames=CHUNK,
        skip_detector_heads=True,
        retire_culled=True,
        frame_load_workers=loaders,
    )
    samples = {name: [] for name in MODES}

    def measure(path, prompts, count):
        sync()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = tracker.track(str(path), prompt_idx=0, prompt_boxes=prompts)
        sync()
        seconds = round(time.perf_counter() - start, 3)
        # A fast run that dropped targets is not comparable.
        if any(len(result.get(i, {})) != len(prompts) for i in range(count)):
            raise RuntimeError("SAM 3 lost a benchmark target")
        return {
            "seconds": seconds,
            "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20)
            if device == "cuda"
            else None,
        }

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        measure(base, frames(base, 10, 8), 8)  # kernel warm-up
        inputs = {}
        for name, fps in MODES.items():
            path = base / name
            path.mkdir()
            inputs[name] = (path, frames(path, fps, SECONDS * fps), SECONDS * fps)
        names = list(MODES)
        for i in range(REPEATS):
            for name in names[i:] + names[:i]:
                sample = measure(*inputs[name])
                samples[name].append(sample)
                emit(
                    name=f"{name.title()} · run {i + 1}",
                    status="pass",
                    detail=f"{SECONDS * MODES[name]} frames in {sample['seconds']} s",
                )
    emit(
        benchmark={
            "samples": samples,
            "loaders": loaders,
            "torch": str(torch.__version__),
        }
    )
    return "All three targets present in every frame."


if __name__ == "__main__":
    import sys

    from launcher.diagnostics import check

    if not check(
        "SAM 3 presets",
        lambda: run(sys.argv[1]),
        "Check GPU memory, SAM 3 access and launcher log.",
    ):
        sys.exit(1)
