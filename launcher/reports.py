"""Shareable measurements. Use an explicit allowlist, never serialize a launch plan."""

import json
import math
import re
from datetime import UTC, date, datetime
from statistics import median

from web.version import VERSION

from .benchmark import choose_workers
from .config import MODES, PROFILES, RUNTIMES, Hardware
from .presets import REPEATS
from .updates import number

PROVIDERS = ("local", "vast", "runpod", "colab", "other")
FIELDS = ("system", "arch", "gpu", "driver", "cpu", "cpus", "ram", "vram", "colab")


def report(plan, provider, micro, tracking=None):
    record = {
        "schema": 1,
        "date": datetime.now(UTC).date().isoformat(),
        "version": VERSION,
        "provider": provider,
        "hardware": {key: plan["hardware"][key] for key in FIELDS},
        "runtime": plan["runtime"],
        "profile": plan["recommended"],
        "cameras": int(plan["env"]["SAM3_PARALLEL_MAX"]),
        "jobs": int(plan["env"]["MAX_CONCURRENT_JOBS"]),
        "micro": micro,
        "tracking": tracking,
    }
    validate(record)
    return record


def require(condition, field):
    if not condition:
        raise ValueError(f"Invalid benchmark field: {field}")


def keys(obj, names):
    require(isinstance(obj, dict) and obj.keys() == set(names), ", ".join(names))


def integer(value, low=1, high=10_000_000):
    return type(value) is int and low <= value <= high


def timing(value):
    return type(value) in (int, float) and 0 < value <= 1e7 and math.isfinite(value)


def validate(row):
    keys(
        row,
        (
            "schema",
            "date",
            "version",
            "provider",
            "hardware",
            "runtime",
            "profile",
            "cameras",
            "jobs",
            "micro",
            "tracking",
        ),
    )
    require(integer(row["schema"], 1, 1), "schema")
    require(
        isinstance(row["date"], str)
        and date.fromisoformat(row["date"]).isoformat() == row["date"],
        "date",
    )
    number(row["version"])
    require(
        row["provider"] in PROVIDERS and row["runtime"] in RUNTIMES, "provider/runtime"
    )
    hw = row["hardware"]
    keys(hw, FIELDS)
    for key in ("cpu", "system", "arch", "gpu", "driver"):
        require(
            isinstance(hw[key], str)
            and re.fullmatch(r"[\w .()+,®™@:/-]{0,160}", hw[key]),
            key,
        )
    require(
        hw["gpu"]
        and integer(hw["vram"], 0)
        and integer(hw["ram"], 0)
        and integer(hw["cpus"])
        and type(hw["colab"]) is bool,
        "hardware",
    )
    profile = Hardware(**hw).recommended
    require(profile != "cpu" and profile == row["profile"], "profile")
    require(
        row["runtime"] != "docker" or PROFILES[profile].backend in ("CUDA", "ROCm"), "runtime"
    )
    require(integer(row["cameras"], 1, 3) and integer(row["jobs"], 1, 4), "concurrency")

    micro = row["micro"]
    keys(
        micro,
        (
            "detector_ms",
            "cpus",
            "load_ms",
            "frame_workers",
            "hud_ms",
            "parallel_analysis",
        ),
    )
    require(timing(micro["detector_ms"]) and integer(micro["cpus"]), "detector/cpus")
    loads, hud = micro["load_ms"], micro["hud_ms"]
    require(
        isinstance(loads, dict)
        and "1" in loads
        and all(
            k in {str(n) for n in range(1, 17)} and timing(v) for k, v in loads.items()
        ),
        "load_ms",
    )
    require(
        integer(micro["frame_workers"])
        and micro["frame_workers"] == choose_workers(loads),
        "frame_workers",
    )
    require(
        isinstance(hud, dict)
        and "serial" in hud
        and set(hud) <= {"serial", "parallel"}
        and all(map(timing, hud.values())),
        "hud_ms",
    )
    require(
        micro["parallel_analysis"]
        is ("parallel" in hud and hud["parallel"] <= 0.95 * hud["serial"]),
        "parallel_analysis",
    )
    tracking = row["tracking"]
    if tracking is None:
        return
    keys(tracking, ("loaders", "torch", "samples"))
    require(
        integer(tracking["loaders"], 1, 16)
        and isinstance(tracking["torch"], str)
        and re.fullmatch(r"[a-zA-Z0-9.+_-]{1,80}", tracking["torch"]),
        "tracking",
    )
    keys(tracking["samples"], MODES)
    for mode, samples in tracking["samples"].items():
        require(isinstance(samples, list) and len(samples) == REPEATS, mode)
        for sample in samples:
            keys(sample, ("seconds", "peak_mib"))
            require(
                timing(sample["seconds"])
                and (
                    integer(sample["peak_mib"])
                    or (sample["peak_mib"] is None and profile == "apple-silicon")
                ),
                mode,
            )


def records(root):
    seen = set()
    for path in sorted((root / "benchmarks/results").glob("*.json")):
        try:
            require(
                re.fullmatch(r"[a-z0-9-]+\.json", path.name)
                and not path.is_symlink()
                and path.stat().st_size <= 16384,
                "file",
            )
            row = json.loads(path.read_text())
            validate(row)
            key = json.dumps(row, sort_keys=True)
            require(key not in seen, "duplicate")
            seen.add(key)
        except (ValueError, TypeError, OSError) as exc:
            raise ValueError(f"{path.name}: {exc}") from None
        yield path.name, row


def medians(tracking):
    return {
        mode: median(s["seconds"] for s in values)
        for mode, values in tracking["samples"].items()
    }


def references(root):
    """Examples only. A bad local submission must never block launching."""
    try:
        return [
            {
                "gpu": r["hardware"]["gpu"],
                "profile": r["profile"],
                "runtime": r["runtime"],
                "seconds": medians(r["tracking"]),
            }
            for _, r in records(root)
            if r["tracking"] and r["version"] == VERSION
        ]
    except ValueError:
        return []
