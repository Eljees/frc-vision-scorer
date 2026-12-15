"""Which GPU the models run on: NVIDIA/AMD ("cuda"), Apple ("mps"), or "cpu".

torch is imported inside the functions, so a caller can set allocator
environment variables before the first torch import.
"""
from __future__ import annotations


def best_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def autocast_device_type(device: str) -> str:
    """The ``torch.autocast`` device type for a torch device string."""
    kind = str(device).split(":")[0]
    return kind if kind in ("cuda", "mps") else "cpu"


def place_detector(model):
    """Send an Ultralytics model's inference to the Apple GPU; returns the model.

    Ultralytics picks CUDA by itself but never picks "mps", so on a Mac every
    detector ran on the CPU. No-op on every other host."""
    if best_device() == "mps":
        model.overrides["device"] = "mps"
    return model


def gpu_free_total_bytes(device: str) -> tuple[int, int]:
    """(free, total) GPU memory. A Mac shares one memory with the CPU: total is
    what Metal recommends one process to use, free is the part this process has
    not taken yet (other programs are not counted)."""
    import torch
    if autocast_device_type(device) == "mps":
        total = int(torch.mps.recommended_max_memory())
        return max(0, total - int(torch.mps.driver_allocated_memory())), total
    free, total = torch.cuda.mem_get_info(0)
    return int(free), int(total)


def gpu_memory_used_gib() -> tuple[float, float] | None:
    """(in live tensors, held by this process) in GiB; None without a GPU."""
    import torch
    device = best_device()
    if device == "cuda":
        used = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    elif device == "mps":
        used = torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory()
    else:
        return None
    return used[0] / 2**30, used[1] / 2**30


def keep_tracker_state_on_gpu(device: str, free_bytes: int, min_free_gib: float) -> bool:
    """Whether SAM's per-object state stays on the GPU. On a Mac it always does:
    the CPU and GPU share one memory, so an offload only adds copies."""
    return autocast_device_type(device) == "mps" or free_bytes >= min_free_gib * 1024 ** 3


def release_gpu_cache() -> None:
    """Give torch's cached, unused GPU blocks back to the OS."""
    import torch
    backend = {"cuda": torch.cuda, "mps": torch.mps}.get(best_device())
    if backend is not None:
        backend.synchronize()
        backend.empty_cache()
