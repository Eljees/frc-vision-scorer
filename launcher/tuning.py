"""Apply only measured, bounded settings from the same machine and launch plan."""

from web.version import VERSION

from .config import read_json, write_private
from .installer import APP, fingerprint


def context(root, plan):
    hw = plan["hardware"]
    return {
        "version": VERSION,
        "dependencies": fingerprint(root, APP, plan["backend"], hw["arch"]),
        "hardware": {
            key: hw[key]
            for key in ("arch", "system", "gpu", "driver", "cpu", "vram", "cpus", "ram")
        },
        "profile": plan["profile"],
        "runtime": plan["runtime"],
        "reader": plan["reader"],
        "jobs": int(plan["env"]["MAX_CONCURRENT_JOBS"]),
        "cameras": int(plan["env"]["SAM3_PARALLEL_MAX"]),
    }


def matches(record, target):
    if not record or record.get("context") != target:
        return False
    result = record.get("result")
    if not isinstance(result, dict):
        return False
    workers = result.get("frame_workers")
    analysis = result.get("parallel_analysis")
    cpus = target["hardware"]["cpus"]
    return (
        type(workers) is int
        and 1 <= workers <= max(1, min(16, cpus // target["cameras"]))
        and type(analysis) is bool
        and (not analysis or cpus >= 4 * target["jobs"])
    )


def resolve_tuning(store, plan, candidate):
    target = context(store.root, plan)
    try:
        saved = read_json(store.tuning)
    except (OSError, ValueError, TypeError):
        saved = {}
        plan["notes"].append(
            "Could not read the saved benchmark. Run it again to replace it."
        )
    active = matches(saved, target)
    plan["tuning"] = {
        "saved": bool(saved),
        "active": saved["result"] if active else None,
        "candidate": candidate["result"] if matches(candidate, target) else None,
    }
    if active:
        result = saved["result"]
        if not plan["settings"]["frame_workers"]:
            plan["env"]["SAM3_FRAME_LOAD_WORKERS"] = str(result["frame_workers"])
        plan["recommendations"]["parallel_analysis"] = result["parallel_analysis"]
        if plan["settings"]["parallel_analysis"] == "auto":
            plan["env"]["PARALLEL_ANALYSIS"] = str(int(result["parallel_analysis"]))


def apply_tuning(store, plan, candidate):
    if not matches(candidate, context(store.root, plan)):
        raise ValueError(
            "Run the benchmark for these hardware and launch settings first."
        )
    write_private(store.tuning, candidate)
