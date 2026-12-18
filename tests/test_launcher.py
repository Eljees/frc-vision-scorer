"""Launcher contracts, with no GPU, network service, model downloads or live DB."""

import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from launcher.config import (
    DEFAULTS,
    KEYS,
    ROOT,
    Hardware,
    Store,
    resolve,
    settings,
)
from launcher.runtime import (
    Runtime,
    docker_command,
    free_port,
    install_steps,
    listening,
)
from launcher.server import LauncherServer, bind_launcher, connection_help
from web.version import VERSION


def nvidia(gib=24, cpus=16, ram=64):
    return Hardware("Linux", "x86_64", "NVIDIA", gib * 1024, cpus, ram)


@pytest.fixture
def store(tmp_path, monkeypatch):
    for key in (*KEYS, "JEV_URL", "SAM3_CHECKPOINT"):
        monkeypatch.delenv(key, raising=False)
    return Store(tmp_path, tmp_path / "private")


@pytest.mark.parametrize(
    ("hw", "name", "workers"),
    [
        (nvidia(24), "nvidia-24gb", "1"),
        (nvidia(32), "nvidia-32gb", "1"),
        (nvidia(45), "nvidia-48gb", "2"),
        (nvidia(80, 8), "nvidia-80gb", "2"),
        (nvidia(80, 16, 32), "nvidia-80gb", "1"),
        (Hardware("Linux", "aarch64", "NVIDIA GB10", 0, 20, 128), "nvidia-spark", "1"),
        (Hardware("Darwin", "arm64", "Apple M5", 0, 12, 24), "apple-silicon", "1"),
        (Hardware("Linux", "x86_64", "AMD GPU", 24576, 12, 32), "amd-rocm", "1"),
        (Hardware("Linux", "x86_64", "L4", 23040, 12, 32, True), "colab", "1"),
        (Hardware("Linux", "x86_64", "", 0, 12, 32), "cpu", "1"),
    ],
)
def test_profiles(hw, name, workers):
    plan = resolve(hw, {}, {})
    assert plan["profile"] == name
    assert plan["runtime"] == "native"
    assert plan["env"]["SAM3_PARALLEL_MAX"] == workers
    assert plan["env"]["SAM3_VIEW_PROCESSES"] == str(int(workers != "1"))
    assert plan["env"]["FRC_HOST"] == "127.0.0.1"
    assert plan["env"]["SAM3_TRACK_FPS"] == "10"
    assert plan["env"]["SAM3_CHUNK_FRAMES"] == "200"
    if name in ("cpu", "apple-silicon", "amd-rocm"):
        assert plan["issues"]
        assert "JEV_URL" not in plan["env"]
    else:
        assert not plan["issues"]
        assert plan["env"]["JEV_URL"].startswith("http://127.0.0.1:")
        assert plan["env"]["JUDGE_PHASE_EXCLUSIVE"] == (
            "0" if name in ("nvidia-48gb", "nvidia-80gb") else "1"
        )


def test_hosted_is_explicit_and_requires_token(store):
    (store.root / ".env").write_text("JEV_URL=\nJEV_TYPESAFE_API_TOKEN=...\n")
    r = Runtime(store, nvidia())
    assert r.plan({})["reader"] == "local"
    assert r.plan({"reader": "hosted"})["issues"]
    store.save({"reader": "hosted"}, {"JEV_TYPESAFE_API_TOKEN": "example-key"})
    plan = r.plan(store.load())
    assert not plan["issues"]
    assert plan["env"]["JEV_URL"] == ""
    assert plan["env"]["ANNOUNCER"] == "0"
    assert "example-key" not in json.dumps(plan)
    assert r.child(plan)[1]["JEV_TYPESAFE_API_TOKEN"] == "example-key"


def test_respects_memory_and_backend():
    assert resolve(nvidia(), {"profile": "apple-silicon"}, {})["issues"]
    assert resolve(nvidia(), {"profile": "nvidia-80gb", "workers": 3}, {})["issues"]
    assert (
        resolve(nvidia(), {"profile": "nvidia-80gb"}, {})["env"][
            "JUDGE_PHASE_EXCLUSIVE"
        ]
        == "1"
    )


@pytest.mark.parametrize(
    ("hw", "profile", "jobs", "analysis"),
    [
        (nvidia(24), "auto", 1, True),
        (nvidia(32), "auto", 1, True),
        (nvidia(39), "nvidia-80gb", 1, False),
        (nvidia(40, 16, 56), "auto", 2, True),
        (nvidia(48, 16, 55), "auto", 1, True),
        (nvidia(48, 14), "auto", 2, True),
        (nvidia(48, 13), "auto", 1, True),
        (nvidia(48, 8), "auto", 1, True),
        (nvidia(48, 7), "auto", 1, True),
        (nvidia(24, 3), "auto", 1, False),
        (nvidia(80, 32), "auto", 2, True),
        (nvidia(80, 32), "nvidia-32gb", 1, True),
        (Hardware("Linux", "aarch64", "GB10", 0, 20, 128), "auto", 1, False),
        (Hardware("Linux", "x86_64", "A100", 81920, 24, 96, True), "auto", 1, False),
    ],
)
def test_parallel_defaults(hw, profile, jobs, analysis):
    plan = resolve(hw, {"profile": profile}, {})
    assert not plan["issues"]
    assert plan["settings"]["jobs"] == 0
    assert plan["settings"]["parallel_analysis"] == "auto"
    assert plan["recommendations"]["jobs"] == jobs
    assert plan["recommendations"]["parallel_analysis"] is analysis
    assert plan["env"]["MAX_CONCURRENT_JOBS"] == str(jobs)
    assert plan["env"]["SAM_PHASE_EXCLUSIVE"] == "1"
    assert plan["env"]["PARALLEL_ANALYSIS"] == str(int(analysis))


def test_measured_camera_limits_and_manual_opt_in():
    for hw, expected in (
        (nvidia(24, 12, 30), 1),
        (nvidia(32, 16, 58), 1),
        (nvidia(45, 8, 47), 2),
        (nvidia(45, 14, 58), 2),
        (nvidia(80, 14, 233), 2),
        (nvidia(80, 16, 64), 3),
    ):
        plan = resolve(hw, {}, {})
        assert plan["recommendations"]["workers"] == expected
        assert plan["env"]["PARALLEL_ANALYSIS"] == "1"
    assert not resolve(nvidia(32), {"workers": 2}, {})["issues"]
    assert resolve(nvidia(32), {"workers": 3}, {})["issues"]
    assert resolve(nvidia(24), {"workers": 2, "profile": "nvidia-32gb"}, {})["issues"]
    assert resolve(nvidia(32), {"jobs": 2}, {})["issues"]
    assert resolve(nvidia(24, 4, 30), {}, {})["env"]["PARALLEL_ANALYSIS"] == "1"
    assert resolve(nvidia(45, 7), {"jobs": 2}, {})["env"]["PARALLEL_ANALYSIS"] == "0"
    assert resolve(nvidia(45, 8), {"jobs": 2}, {})["env"]["PARALLEL_ANALYSIS"] == "1"
    assert resolve(nvidia(24, 12, 16), {}, {})["env"]["PARALLEL_ANALYSIS"] == "0"


def test_parallel_overrides_and_cpu_budget():
    hw = nvidia(48)
    manual = resolve(hw, {"workers": 1, "jobs": 1, "parallel_analysis": "off"}, {})
    assert manual["recommendations"] == {
        "workers": 2,
        "jobs": 2,
        "parallel_analysis": True,
    }
    assert manual["env"]["SAM3_PARALLEL_MAX"] == "1"
    assert manual["env"]["MAX_CONCURRENT_JOBS"] == "1"
    assert manual["env"]["PARALLEL_ANALYSIS"] == "0"
    assert not manual["issues"]

    extra = resolve(hw, {"jobs": 3}, {})
    assert not extra["issues"]
    assert extra["env"]["SAM3_PARALLEL_MAX"] == "2"
    assert extra["env"]["MAX_CONCURRENT_JOBS"] == "3"
    assert extra["env"]["PARALLEL_ANALYSIS"] == "0"
    assert any("More jobs" in note for note in extra["notes"])
    forced = resolve(hw, {"jobs": 3, "parallel_analysis": "on"}, {})
    assert forced["env"]["PARALLEL_ANALYSIS"] == "1"
    assert not forced["recommendations"]["parallel_analysis"]

    low = resolve(nvidia(24, 3), {"parallel_analysis": "on"}, {})
    assert any("4 available CPUs" in issue for issue in low["issues"])
    enough = resolve(nvidia(24, 4), {"parallel_analysis": "on"}, {})
    assert not enough["issues"]
    assert enough["env"]["PARALLEL_ANALYSIS"] == "1"


def test_job_override_respects_reader(store):
    runtime = Runtime(store, nvidia(24))
    store.save({"jobs": 2}, {"JEV_TYPESAFE_API_TOKEN": "example-key"})
    cfg = store.load()
    assert runtime.plan(cfg)["reader"] == "local"
    with pytest.raises(ValueError, match="unloads local Gemma"):
        runtime.start(cfg)
    hosted = runtime.plan(cfg | {"reader": "hosted"})
    assert not hosted["issues"]
    assert hosted["env"]["MAX_CONCURRENT_JOBS"] == "2"
    assert hosted["env"]["SAM_PHASE_EXCLUSIVE"] == "1"
    assert hosted["env"]["JEV_URL"] == ""


@pytest.mark.parametrize(
    "cfg",
    [
        {"port": 0},
        {"port": 65536},
        {"port": 1.1},
        {"mode": "x"},
        {"mode": []},
        {"chunk": 15},
        {"workers": True},
        {"workers": 4},
        {"jobs": -1},
        {"jobs": 5},
        {"jobs": True},
        {"jobs": 1.5},
        {"parallel_analysis": True},
        {"parallel_analysis": "yes"},
        {"reader": "X"},
        {"profile": "../x"},
        {"runtime": "cuda"},
        {"runtime": None},
        {"LD_PRELOAD": "x"},
        {"env": {"PATH": "/tmp"}},
    ],
)
def test_invalid_settings(cfg):
    with pytest.raises(ValueError):
        settings(cfg)


def test_secrets_and_precedence(store, monkeypatch):
    path = store.root / ".env"
    path.write_text("TBA_API_KEY=dotenv-key\nHF_TOKEN=hf_...\n")
    assert store.inputs()["TBA_API_KEY"] == "dotenv-key"
    store.save({"mode": "speed"}, {"TBA_API_KEY": "private-key"})
    assert store.inputs()["TBA_API_KEY"] == "private-key"
    assert "private-key" not in store.preferences.read_text()
    assert store.keys.stat().st_mode & 0o777 == 0o600
    monkeypatch.setenv("TBA_API_KEY", "shell-key")
    assert store.inputs()["TBA_API_KEY"] == "shell-key"
    assert not resolve(nvidia(), {}, store.inputs())["credentials"]["HF_TOKEN"]
    with pytest.raises(ValueError):
        store.save({}, {"PYTHONPATH": "bad"})
    assert store.load()["mode"] == "speed"
    assert path.read_text() == "TBA_API_KEY=dotenv-key\nHF_TOKEN=hf_...\n"


def test_docker_forwards_names_only():
    env = {"FRC_PORT": "9851", "JEV_URL": "", "HF_TOKEN": "hidden"}
    args = docker_command(env, "example")
    assert "127.0.0.1:9851:9851" in args
    assert env["FRC_HOST"] == "0.0.0.0"
    assert "hidden" not in " ".join(args)
    assert "HF_TOKEN" in args and "JEV_URL" in args


SPARK = Hardware("Linux", "aarch64", "NVIDIA GB10", 0, 20, 128)


@pytest.mark.parametrize("hw", [SPARK, nvidia(), nvidia(48), nvidia(80)])
@pytest.mark.parametrize("reader", ["local", "hosted"])
def test_runtime_is_orthogonal_to_hardware_and_reader(store, hw, reader):
    store.save({}, {"JEV_TYPESAFE_API_TOKEN": "test-secret"})
    r = Runtime(store, hw)
    native = r.plan({"reader": reader})
    container = r.plan({"reader": reader, "runtime": "docker"})
    for key in (
        "profile",
        "backend",
        "reader",
        "env",
        "issues",
        "hardware",
        "recommendations",
    ):
        assert native[key] == container[key]
    assert not native["issues"]
    assert native["backend"] == "CUDA"
    assert native["hardware"]["unified_memory"] == (hw == SPARK)
    assert not any("24 GB" in note for note in native["notes"])
    assert any(".venv" in error for error in native["missing"])
    assert not any(".venv" in error for error in container["missing"])
    cmd, env = r.child(native)
    assert cmd == [".venv/bin/python", "web/app.py"]
    assert env["FRC_HOST"] == "127.0.0.1"
    cmd, env = r.child(container)
    assert cmd[:2] == ["docker", "compose"]
    assert "127.0.0.1:8004:8004" in cmd
    assert "test-secret" not in cmd
    assert env["FRC_HOST"] == "0.0.0.0"
    assert env["JEV_URL"] == native["env"]["JEV_URL"]
    for key in ("MAX_CONCURRENT_JOBS", "SAM_PHASE_EXCLUSIVE", "PARALLEL_ANALYSIS"):
        assert key in cmd
        assert env[key] == native["env"][key]


def test_docker_requires_supported_gpu(store):
    hw = Hardware("Darwin", "arm64", "Apple M5", 0, 12, 24)
    r = Runtime(store, hw)
    values = {"runtime": "docker"}
    assert r.plan(values)["install_issue"]
    for action in (r.install, r.start, r.check):
        with pytest.raises(ValueError, match="Docker requires NVIDIA or AMD"):
            action(values)


def test_amd_docker_uses_rocm_for_build_and_start(store, monkeypatch):
    r = Runtime(store, Hardware("Linux", "x86_64", "AMD Radeon", 24576, 12, 32))
    values = {"runtime": "docker", "reader": "hosted"}
    monkeypatch.setattr("launcher.installer.missing_weights", lambda *_: [])
    monkeypatch.setattr("launcher.runtime.shutil.which", lambda name: name)
    monkeypatch.setenv("PARALLAX_HOME", str(store.root / "cache"))
    monkeypatch.setenv("PARALLAX_IMAGE", "some-nvidia-image")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("JEV_TYPESAFE_API_TOKEN", "test-credential")
    calls = []

    def run(cmd, **kwargs):
        assert kwargs["env"]["PARALLAX_GPU_ACCESS"] == "rocm"
        calls.append(cmd[-2:])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", run)
    plan = r.plan(values)
    assert not plan["install_issue"] and plan["backend"] == "ROCm"
    assert "deploy/docker/Dockerfile.rocm" in plan["installation"]["requirements"]
    assert not plan["installation"]["environments"]
    assert r.plan({"runtime": "docker"})["reader"] == "unselected"
    r.install(values)
    monkeypatch.setenv("PARALLAX_ROCM_IMAGE", "parallax:version-rocm")
    r.install(values)
    assert calls == [["build", "parallax"], ["pull", "parallax"]]
    cmd, env = r.child(plan)
    assert env["PARALLAX_GPU_ACCESS"] == "rocm"
    assert env["JEV_URL"] == "" and "test-credential" not in cmd
    assert "HIP_VISIBLE_DEVICES" in cmd and "FRC_JUDGE_VENV" not in cmd


def test_docker_build_and_diagnostics_do_not_use_native_venvs(store, monkeypatch):
    monkeypatch.setenv("PARALLAX_GPU_ACCESS", "toolkit")
    r = Runtime(store, nvidia(48))
    values = {"runtime": "docker"}
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if "launcher.diagnostics" in cmd:
            kwargs["stdout"].write(
                b'PARALLAX_RESULT {"name":"CUDA","status":"pass","detail":"OK"}\n'
            )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("launcher.installer.missing_weights", lambda *_: [])
    monkeypatch.setattr(
        "launcher.runtime.shutil.which",
        lambda name: "/usr/bin/docker" if name == "docker" else None,
    )
    monkeypatch.setenv("HOME", str(store.root))
    monkeypatch.setattr(subprocess, "run", run)
    r.install(values)
    r.check(values)
    r.check(values, models=True)
    assert all(cmd[:2] == ["docker", "compose"] for cmd in calls)
    assert calls[0][-2:] == ["build", "parallax"]
    assert "launcher.diagnostics" in calls[1] and "--docker" in calls[1]
    assert "--models" not in calls[1]
    assert "--models" in calls[2] and "--local" in calls[2]
    assert not (store.root / ".venv").exists()
    assert r.container is None


def test_native_spark_wheels_for_both_environments(store, monkeypatch):
    monkeypatch.setattr("launcher.installer.missing_weights", lambda *_: [])
    monkeypatch.setattr(
        "launcher.runtime.shutil.which",
        lambda name: "/usr/bin/uv" if name == "uv" else None,
    )
    (store.root / "deploy").symlink_to(ROOT / "deploy")
    generated = []

    def run(cmd, **kwargs):
        assert cmd[0] == "uv"
        if cmd[1] == "venv":
            (store.root / cmd[-1]).mkdir()
        elif "--index-strategy" in cmd:
            pins = Path(cmd[cmd.index("-r") + 1])
            assert "cu128" not in pins.read_text()
            assert "+cu130" in pins.read_text()
            generated.append(pins.parent.name)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", run)
    Runtime(store, SPARK).install({})
    assert generated == [".venv", ".venv-gemma4"]


def test_switch_runtime_after_listener_shutdown():
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        port = server.getsockname()[1]
        server.listen()
        assert not free_port(port)
        with socket.create_connection(server.getsockname()) as client:
            connection, _ = server.accept()
            connection.close()
            assert not client.recv(1)
    assert free_port(port)


def test_install_preserves_existing_envs(store, monkeypatch):
    monkeypatch.setattr("launcher.runtime.shutil.which", lambda name: "/usr/bin/uv")
    python = store.root / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    assert not list(install_steps(store.root, "CUDA", False))
    steps = install_steps(store.root, "CUDA", True)
    assert next(steps)[1][-1] == ".venv-gemma4"


def test_web_and_cli_parity(store):
    env = os.environ | {"PARALLAX_CONFIG_DIR": str(store.directory)}

    def cli(*args):
        return subprocess.check_output(
            [sys.executable, "-m", "launcher", *args], cwd=ROOT, env=env, text=True
        )

    assert cli("--version").strip() == VERSION
    store.preferences.parent.mkdir()
    store.preferences.write_text('{"mode":"speed","profile":"nvidia-spark"}')
    assert store.load()["runtime"] == "native"
    assert store.load()["jobs"] == 0
    assert store.load()["parallel_analysis"] == "auto"
    cli(
        "setup",
        "--profile",
        "auto",
        "--runtime",
        "docker",
        "--jobs",
        "1",
        "--parallel-analysis",
        "off",
    )
    with LauncherServer(Runtime(store, nvidia(48))) as server:
        loaded = server.api("load", {})["settings"]
        assert loaded["mode"] == "speed" and loaded["runtime"] == "docker"
        assert loaded["jobs"] == 1 and loaded["parallel_analysis"] == "off"
        plan = server.api(
            "save",
            {
                "settings": {
                    **loaded,
                    "mode": "detail",
                    "port": 9123,
                    "jobs": 2,
                    "parallel_analysis": "on",
                }
            },
        )
        assert plan["env"]["SAM3_TRACK_FPS"] == "15"
        assert json.loads(cli("config"))["settings"] == plan["settings"]
        temporary = json.loads(
            cli(
                "config",
                "--port",
                "9321",
                "--runtime",
                "native",
                "--jobs",
                "auto",
                "--parallel-analysis",
                "auto",
            )
        )
        assert temporary["runtime"] == "native"
        assert temporary["settings"]["jobs"] == 0
        assert temporary["settings"]["parallel_analysis"] == "auto"
        assert store.load() == plan["settings"]
        assert store.load()["runtime"] == "docker"
        assert store.load()["port"] == 9123
        cli("setup", "--reset")
        assert store.load() == DEFAULTS


def test_launcher_session(store):
    with LauncherServer(Runtime(store, nvidia())) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def post(**headers):
            conn = http.client.HTTPConnection(server.host, timeout=3)
            try:
                conn.request(
                    "POST",
                    "/save",
                    json.dumps(
                        {"settings": DEFAULTS, "keys": {"HF_TOKEN": "test-secret"}}
                    ),
                    {"Content-Type": "application/json", **headers},
                )
                resp = conn.getresponse()
                assert b"test-secret" not in resp.read()
                return resp.status
            finally:
                conn.close()

        try:
            headers = {"Origin": "http://" + server.host, "X-Launcher": server.token}
            assert post() == 403
            assert post(**(headers | {"Origin": "https://example.org"})) == 403
            assert post(**(headers | {"Host": "example.org"})) == 403
            assert not store.keys.exists()
            assert post(**headers) == 200
            assert store.inputs()["HF_TOKEN"] == "test-secret"
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize(
    ("system", "environment", "expected"),
    [
        ("Linux", {}, "web"),
        ("Linux", {"SSH_CONNECTION": "client 1234 server 22", "DISPLAY": ":10"}, "web"),
        (
            "Linux",
            {"SSH_CLIENT": "client 1234 22", "WAYLAND_DISPLAY": "wayland-0"},
            "web",
        ),
        ("Linux", {"DISPLAY": ":0"}, "desktop"),
        ("Linux", {"WAYLAND_DISPLAY": "wayland-0"}, "desktop"),
        ("Darwin", {}, "desktop"),
        ("Darwin", {"SSH_TTY": "/dev/ttys001"}, "web"),
    ],
)
def test_automatic_interface(system, environment, expected, monkeypatch):
    from launcher import __main__ as cli

    for key in (
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "SSH_CONNECTION",
        "SSH_CLIENT",
        "SSH_TTY",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(cli.platform, "system", lambda: system)
    monkeypatch.setattr(cli, "Runtime", object)
    calls = []
    monkeypatch.setattr(
        "launcher.server.serve",
        lambda runtime, desktop, port: calls.append((desktop, port)),
    )
    cli.main([])
    cli.main(["web", "--port", "9331"])
    cli.main(["desktop"])
    assert calls == [(expected == "desktop", None), (False, 9331), (True, None)]


def test_ssh_uses_actual_ports_and_keeps_token_out_of_command(store, monkeypatch):
    runtime = Runtime(store, nvidia())
    with LauncherServer(runtime) as busy:
        monkeypatch.setattr("launcher.server.WEB_PORT", busy.server_port)
        with pytest.raises(ValueError, match="busy"):
            bind_launcher(runtime, busy.server_port, 9004)
        with bind_launcher(runtime, None, 9004) as launcher:
            port = launcher.server_port
            assert launcher.server_address == ("127.0.0.1", port)
            assert port not in (busy.server_port, 9004)
            help_text = connection_help(launcher, 9004)
            command = next(line for line in help_text.splitlines() if "ssh -N" in line)
            assert f"-L 127.0.0.1:{port}:127.0.0.1:{port}" in command
            assert "-L 127.0.0.1:9004:127.0.0.1:9004" in command
            assert launcher.token not in command and launcher.url in help_text
            for action in ("preview", "save", "start"):
                with pytest.raises(ValueError, match="another scorer port"):
                    launcher.api(action, {"settings": {"port": port}})
            assert not store.preferences.exists()


def test_launcher_reserves_scorer_and_judge_ports(store):
    runtime = Runtime(store, nvidia())
    for port in (8004, 8105, 65536, -1, 443):
        with pytest.raises(ValueError, match="port"):
            bind_launcher(runtime, port, 8004)
    with bind_launcher(runtime, None, 8003) as launcher:
        assert launcher.server_port not in (8003, 8105)


def test_start_stop_and_port_conflict(store, monkeypatch):
    monkeypatch.setattr("launcher.installer.missing_weights", lambda *_: [])
    for name in (".venv", ".venv-gemma4"):
        directory = store.root / name / "bin"
        directory.mkdir(parents=True)
        (directory / "python").symlink_to(sys.executable)
    web = store.root / "web"
    web.mkdir()
    (web / "app.py").write_text("""
import http.server, os, pathlib
assert os.environ["SAM3_TRACK_FPS"] == "15"
assert os.environ["MAX_CONCURRENT_JOBS"] == "2"
assert os.environ["PARALLEL_ANALYSIS"] == "1"
assert os.environ["SAM_PHASE_EXCLUSIVE"] == "1"
assert os.environ["FRC_HOST"] == "127.0.0.1"
assert os.environ["JEV_URL"].startswith("http://127.0.0.1:")
pathlib.Path("started").touch()
http.server.HTTPServer(("127.0.0.1",int(os.environ["FRC_PORT"])),http.server.SimpleHTTPRequestHandler).serve_forever()
""")
    monkeypatch.setenv("MAX_CONCURRENT_JOBS", "1")
    monkeypatch.setenv("SAM_PHASE_EXCLUSIVE", "0")
    monkeypatch.setenv("PARALLEL_ANALYSIS", "0")
    r = Runtime(store, nvidia(48))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        cfg = {"port": port, "mode": "detail"}
        with pytest.raises(ValueError, match="is busy"):
            r.start(cfg)
    # Don't depend on whether a real local judge is running on this host.
    monkeypatch.setattr(
        "launcher.runtime.free_port", lambda p: p == 8105 or free_port(p)
    )
    try:
        r.start(cfg)
        for _ in range(100):
            if listening(port):
                break
            time.sleep(0.05)
        assert (store.root / "started").exists()
        assert r.running() and listening(port)
        with pytest.raises(ValueError, match="already running"):
            r.start(cfg)
    finally:
        r.stop()
    assert not r.running()
    assert not listening(port)


@pytest.mark.parametrize("backend", ["CUDA", "MPS", "ROCm"])
def test_fresh_and_interrupted_install(store, monkeypatch, backend):
    monkeypatch.setattr("launcher.runtime.shutil.which", lambda name: "/usr/bin/uv")
    req = store.root / "deploy/runpod"
    req.mkdir(parents=True)
    pins = req / "requirements-runpod.txt"
    pins.write_text("torch==2.10.0+cu128\nopencv-python-headless==5.1.0.95\n")
    steps = install_steps(store.root, backend, False)
    assert next(steps)[1] == ["uv", "venv", "--python", "3.12", ".venv"]
    directory = store.root / ".venv"
    directory.mkdir()
    args = next(steps)[1]
    pytest_pin = next(line for line in (ROOT / "tests/requirements-ci.txt").read_text().splitlines()
                      if line.startswith("pytest=="))
    assert pytest_pin in args
    assert ("deploy/mac/requirements-mac-overrides.txt" in args) == (backend == "MPS")
    assert ("rocm7.1" in Path(args[-1]).read_text()) == (backend == "ROCm")
    assert "cu128" in pins.read_text()
    steps.close()
    marker = directory / ".parallax-installing"
    assert marker.is_file()
    resumed = dict(install_steps(store.root, backend, False))
    assert resumed["Install tracking dependencies"] == args
    assert "--no-build-isolation" in resumed["Install SAM"]
    assert not marker.exists()


@pytest.mark.parametrize(
    ("arch", "response", "expected"),
    [
        ("aarch64", "NVIDIA GB10, [N/A]", "nvidia-spark"),
        ("aarch64", "", "nvidia-spark"),
        ("x86_64", "NVIDIA GeForce RTX 5090, 32607", "nvidia-32gb"),
    ],
)
def test_detect_selected_gpu(monkeypatch, arch, response, expected):
    from launcher import config

    monkeypatch.setattr(config.platform, "system", lambda: "Linux")
    monkeypatch.setattr(config.platform, "machine", lambda: arch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)

    def probe(*args):
        assert args[:3] == ("nvidia-smi", "-i", "2")
        return response if "memory.total" in args[3] else "NVIDIA GB10"

    monkeypatch.setattr(config, "probe", probe)
    assert config.detect().recommended == expected
