"""Offline launcher tool contracts, including hosts without the ML environment."""

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from launcher import __main__ as cli
from launcher import config, diagnostics, installer
from launcher.benchmark import choose_workers
from launcher.config import Hardware, Store, settings
from launcher.runtime import Runtime
from launcher.server import LauncherServer

GPU = Hardware("Linux", "x86_64", "NVIDIA RTX", 24576, 12, 32)
SAMPLE = {
    "frame_workers": 4,
    "parallel_analysis": True,
    "hud_ms": {"serial": 20.0, "parallel": 16.0},
    "load_ms": {"1": 30.0, "4": 10.0},
    "cpus": 12,
    "detector_ms": 7.0,
}


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    for key in config.KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(installer, "missing_weights", lambda *_: [])
    monkeypatch.setattr(installer.shutil, "which", lambda name: "/bin/" + name)
    store = Store(tmp_path, tmp_path / "prefs")
    return Runtime(store, GPU)


def test_detect_quota_and_memory(monkeypatch):
    monkeypatch.setattr(config.platform, "system", lambda: "Linux")
    monkeypatch.setattr(config.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    monkeypatch.setattr(
        config.os, "sysconf", lambda key: 2**26 if key == "SC_PHYS_PAGES" else 4096
    )
    monkeypatch.setattr(
        config,
        "_read",
        lambda path: {
            "/proc/cpuinfo": "model name : Test CPU",
            "/sys/fs/cgroup/memory/memory.limit_in_bytes": str(48 * 2**30),
        }.get(path, ""),
    )

    def probe(*args):
        assert args[2] == "1"
        return "NVIDIA L40S, 46080, 24000, 585.1"

    monkeypatch.setattr(config, "probe", probe)
    hw = config.detect()
    assert hw.recommended == "nvidia-48gb"
    assert (hw.vram, hw.free_vram, hw.driver, hw.cpu, hw.ram) == (
        46080,
        24000,
        "585.1",
        "Test CPU",
        48,
    )


def test_amd_card_memory_stays_with_selected_device(tmp_path, monkeypatch):
    for index, size in enumerate((16, 24)):
        path = tmp_path / str(index)
        path.mkdir()
        for name, value in {
            "vendor": "0x1002",
            "product_name": f"Radeon {index}",
            "mem_info_vram_total": str(size * 2**30),
            "mem_info_vram_used": str(2**30),
        }.items():
            (path / name).write_text(value)
    files = list(tmp_path.glob("*/vendor"))
    monkeypatch.setattr(Path, "glob", lambda *a: files)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    assert config._amd_device() == ("AMD Radeon 0", 16384, 15360)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1")
    assert config._amd_device() == ("AMD Radeon 1", 24576, 23552)


def test_rescan_refreshes_without_saving(runtime, monkeypatch):
    monkeypatch.setattr(
        "launcher.server.detect", lambda: replace(GPU, vram=81920, cpus=16, ram=64)
    )
    with LauncherServer(runtime) as server:
        server.api("rescan", {"settings": {}})
        server.worker.join(timeout=5)
        assert server.api("preview", {"settings": {}})["recommendations"]["jobs"] == 2
        assert not runtime.store.preferences.exists()


def test_install_preview_does_not_change_checkout(runtime, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Runtime", lambda: runtime)
    assert cli.main(["install", "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["environments"] == {".venv": "missing", ".venv-gemma4": "missing"}
    assert "cu128" in preview["source"]
    assert not list(runtime.store.root.iterdir())
    assert cli.main(["install", "--runtime", "docker", "--dry-run", "--repair"]) == 1
    assert "rebuild" in json.loads(capsys.readouterr().out)["blocked"]


def test_install_stamps_and_repairs_only_on_request(runtime, monkeypatch):
    root = runtime.store.root
    (root / "deploy").symlink_to(config.ROOT / "deploy")
    directory = root / ".venv"
    (directory / "bin").mkdir(parents=True)
    (directory / "bin/python").touch()
    (directory / "pyvenv.cfg").touch()
    calls = []

    def install(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", install)
    cfg = {"reader": "hosted"}
    runtime.install(cfg)
    assert not calls
    runtime.install(cfg, repair=True)
    assert runtime.plan(cfg)["installation"]["environments"] == {".venv": "current"}
    assert all(".venv-gemma4" not in " ".join(cmd) for cmd in calls)
    (directory / installer.STAMP).write_text("previous")
    assert runtime.plan(cfg)["installation"]["environments"][".venv"] == "outdated"
    assert not list(installer.install_steps(root, "CUDA", False))


def test_only_selected_weights_are_fetched(runtime, monkeypatch):
    def missing(root, local):
        return ["models/check.pt"] if not local else ["models/check.pt", "judge.tar"]

    monkeypatch.setattr(installer, "missing_weights", missing)
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("launcher.runtime.check_weights", lambda *_: None)
    monkeypatch.setenv("HOME", str(runtime.store.root))
    runtime.install({"runtime": "docker", "reader": "hosted"})
    assert calls[0] == ["git", "lfs", "pull", "--include=models/check.pt", "--exclude="]


@pytest.mark.parametrize(
    ("hw", "backend"),
    [
        (Hardware("Darwin", "arm64", "M5", 0, 12, 32), "MPS"),
        (Hardware("Linux", "x86_64", "AMD Radeon", 24576, 12, 48), "ROCm"),
    ],
)
def test_no_credentials_still_exercises_local_models(runtime, monkeypatch, hw, backend):
    runtime.hw = hw
    binary = runtime.store.root / installer.APP
    binary.parent.mkdir(parents=True)
    binary.touch()

    def probe(cmd, **kwargs):
        assert cmd[1:] == [
            "-m",
            "launcher.diagnostics",
            "--backend",
            backend,
            "--models",
        ]
        kwargs["stdout"].write(
            b'PARALLAX_RESULT {"name":"SAM 3","status":"pass","detail":"OK"}\n'
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", probe)
    with pytest.raises(ValueError, match="launch requirements"):
        runtime.check({}, models=True)
    assert runtime.report[-1]["name"] == "SAM 3"
    assert any(row["status"] == "fail" for row in runtime.report)


def test_doctor_reports_failures_without_child_secrets(runtime, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Runtime", lambda: runtime)

    def run(cmd, **kwargs):
        kwargs["stdout"].write(
            b'secret-in-log\nPARALLAX_RESULT {"name":"CUDA","status":"fail","detail":"Check GPU access"}\n'
        )
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(subprocess, "run", run)
    assert cli.main(["doctor", "--runtime", "docker", "--json"]) == 1
    data = capsys.readouterr().out
    assert "secret-in-log" not in data
    assert json.loads(data)["checks"][-1]["detail"] == "Check GPU access"
    assert "secret-in-log" in runtime.log.read_text()


def test_diagnostic_exceptions_stay_local(capsys):
    def fail():
        raise ValueError("signed-url")

    assert not diagnostics.check("SAM", fail, "Try again.")
    out = capsys.readouterr()
    assert "signed-url" not in out.out and "signed-url" in out.err


@pytest.fixture
def benchmark_ready(runtime):
    python = runtime.store.root / installer.APP
    python.parent.mkdir(parents=True)
    python.touch()


@pytest.mark.usefixtures("benchmark_ready")
def test_tuning_scope_overrides_and_clear(runtime, monkeypatch):
    monkeypatch.setattr(runtime, "_probe", lambda *_: SAMPLE)
    assert choose_workers({"1": 100.0, "2": 10.4, "4": 10.0}) == 2
    with LauncherServer(runtime) as server:
        data = {"settings": {}}
        runtime.benchmark({})
        assert not runtime.store.tuning.exists()
        assert server.api("preview", data)["tuning"]["candidate"] == SAMPLE
        with pytest.raises(ValueError, match="Run the benchmark"):
            server.api("apply", {"settings": {"runtime": "docker"}})
        plan = server.api("apply", data)
        assert plan["tuning"]["active"] == SAMPLE
        assert plan["env"]["SAM3_FRAME_LOAD_WORKERS"] == "4"
        assert plan["env"]["PARALLEL_ANALYSIS"] == "1"
        assert runtime.store.tuning.stat().st_mode & 0o777 == 0o600
        assert not runtime.store.preferences.exists()
        manual = runtime.plan({"parallel_analysis": "off", "frame_workers": 1})
        assert manual["env"]["PARALLEL_ANALYSIS"] == "0"
        assert manual["env"]["SAM3_FRAME_LOAD_WORKERS"] == "1"
        runtime.hw = replace(GPU, free_vram=14800)
        assert runtime.plan({})["tuning"]["active"]
        for other in [
            {"runtime": "docker"},
            {"jobs": 2},
            {"reader": "hosted"},
            {"profile": "nvidia-32gb"},
        ]:
            plan = runtime.plan(other)
            assert not plan["tuning"]["active"]
            assert "SAM3_FRAME_LOAD_WORKERS" not in plan["env"]
        runtime.hw = replace(GPU, cpus=2)
        assert not runtime.plan({})["tuning"]["active"]
        server.api("clear", data)
        assert not runtime.store.tuning.exists()


@pytest.mark.usefixtures("benchmark_ready")
def test_benchmark_cli_preview_and_apply(runtime, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Runtime", lambda: runtime)
    monkeypatch.setattr(runtime, "_probe", lambda *_: SAMPLE)
    assert cli.main(["benchmark", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["benchmark"] == SAMPLE
    assert not runtime.store.tuning.exists()
    assert cli.main(["benchmark", "--apply"]) == 0
    assert runtime.plan({})["tuning"]["active"]
    assert cli.main(["benchmark", "--clear"]) == 0
    assert not runtime.store.tuning.exists()


@pytest.mark.parametrize("value", [-1, 65, True, 1.5])
def test_frame_worker_limits(value):
    with pytest.raises(ValueError):
        settings({"frame_workers": value})


@pytest.mark.usefixtures("benchmark_ready")
def test_bad_tuning_never_enters_child_environment(runtime, monkeypatch):
    monkeypatch.setattr(runtime, "_probe", lambda *_: SAMPLE)
    runtime.benchmark({}, apply=True)
    path = runtime.store.tuning
    for bad in [
        {"frame_workers": 999},
        {"parallel_analysis": "1"},
        {"frame_workers": False},
    ]:
        record = json.loads(path.read_text())
        record["result"] = SAMPLE | bad
        path.write_text(json.dumps(record))
        assert "SAM3_FRAME_LOAD_WORKERS" not in runtime.plan({})["env"]
    path.write_text("{")
    assert not runtime.plan({})["tuning"]["active"]
