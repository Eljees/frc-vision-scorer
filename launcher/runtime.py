"""Installation, checks and ownership of one foreground Parallax server."""

from __future__ import annotations

import http.client
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
from pathlib import Path

from .config import KEYS, Store, detect, resolve
from .diagnostics import PREFIX
from .installer import APP, COMPOSE, JUDGE, install_blocker, install_steps, installation
from .tuning import apply_tuning, context, matches, resolve_tuning
from .weights import BUMPER, check_weights


def docker_command(env, name, python_args=None):
    port = env["FRC_PORT"]
    env.update(
        FRC_HOST="0.0.0.0", PARALLAX_UID=str(os.getuid()), PARALLAX_GID=str(os.getgid())
    )
    args = [*COMPOSE, "run", "--rm", "-T", "--name", name]
    if python_args is None:
        args += ["-p", f"127.0.0.1:{port}:{port}"]
    # Pass by name. Never put key values in argv.
    for key in env:
        if key not in ("PARALLAX_UID", "PARALLAX_GID"):
            args += ["-e", key]
    args += ["parallax"]
    if python_args is not None:
        args += ["python", *python_args]
    return args


def listening(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)
    try:
        conn.request("GET", "/")
        return conn.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def free_port(port):
    with socket.socket() as sock:
        try:
            # Match uvicorn's bind behavior when switching runtimes. The
            # previous listener may still have connections in TIME_WAIT.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
            sock.listen()
        except OSError:
            return False
        return True


class Runtime:
    def __init__(self, store=None, hw=None):
        self.store = store or Store()
        self.hw = hw or detect()
        self.proc = self.port = self.container = self.judge = None
        self.task = ""
        self.message = ""
        self.report = []
        self.candidate = None
        self.lock = threading.Lock()
        self.log = self.store.directory / "launcher.log"

    def plan(self, values):
        plan = resolve(self.hw, values, self.store.inputs())
        root = self.store.root
        missing = []
        plan["disk"] = shutil.disk_usage(root).free // 2**30
        plan["missing"] = missing
        setup = plan["installation"] = installation(root, plan)
        setup["blocked"] = install_blocker(plan)
        plan["probe_issue"] = plan["benchmark_issue"] = plan["install_issue"]
        resolve_tuning(self.store, plan, self.candidate)
        if plan["install_issue"]:
            return plan
        if plan["runtime"] == "docker":
            if not setup["tools"]["docker"]:
                plan["probe_issue"] = (
                    "Install Docker with Compose and NVIDIA GPU support."
                )
                missing.append(plan["probe_issue"])
        else:
            for name, state in setup["environments"].items():
                if state in ("missing", "interrupted", "broken"):
                    missing.append(f"Install the {name} environment ({state}).")
                    if name == ".venv":
                        plan["probe_issue"] = missing[-1]
                if state == "outdated":
                    plan["notes"].append(
                        f"Dependencies changed for {name}. Use Repair to apply the current pins."
                    )
            for program in ("ffmpeg", "tesseract", "deno"):
                if not setup["tools"][program]:
                    plan["notes"].append(
                        f"Missing system tool: {program}. See the installation guide."
                    )
        plan["benchmark_issue"] = plan["probe_issue"]
        if BUMPER in setup["weights"]:
            plan["benchmark_issue"] = "Install the bumper detector weights first."
        if setup["weights"]:
            missing.append(
                f"Install {len(setup['weights'])} missing model file(s) with Git LFS."
            )
        return plan

    def child(self, plan, python_args=None):
        inputs = self.store.inputs()
        env = dict(plan["env"])
        if inputs.get("SAM3_CHECKPOINT"):
            env["SAM3_CHECKPOINT"] = inputs["SAM3_CHECKPOINT"]
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
        for k in KEYS:
            if inputs[k] and (
                k != "JEV_TYPESAFE_API_TOKEN" or plan["reader"] == "hosted"
            ):
                env[k] = inputs[k]
        if plan["runtime"] == "docker":
            name = "parallax-" + secrets.token_hex(6)
            cmd = docker_command(env, name, python_args)
            if python_args is None:
                self.container = name
        else:
            cmd = [str(APP), *(python_args or ["web/app.py"])]
            if plan["reader"] == "local":
                env["FRC_JUDGE_VENV"] = str(self.store.root / JUDGE.parents[1])
                env["FRC_JUDGE_PORT"] = "8105"
                if python_args is None:
                    self.judge = (
                        self.store.directory / f"judge-{secrets.token_hex(6)}.pid"
                    )
                    env["FRC_JUDGE_PID"] = str(self.judge)
                    env["FRC_LOGS"] = str(self.store.directory)
        return cmd, os.environ | env

    def open_log(self):
        self.log.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        return open(self.log, "ab", opener=lambda p, flags: os.open(p, flags, 0o600))

    def install(self, values, repair=False):
        plan = self.plan(values)
        backend = plan["backend"]
        blocker = install_blocker(plan, repair)
        if blocker:
            raise ValueError(blocker)
        if plan["runtime"] == "docker":
            (Path.home() / ".cache/parallax").mkdir(parents=True, exist_ok=True)
            steps = [("Build the NVIDIA image", [*COMPOSE, "build", "parallax"])]
        else:
            steps = install_steps(
                self.store.root,
                backend,
                plan["reader"] == "local" and backend == "CUDA",
                arch=self.hw.arch,
                repair=repair,
            )
        with self.open_log() as log:

            def run(label, command):
                self.message = label
                print(label, flush=True)
                result = subprocess.run(
                    command,
                    check=False,
                    cwd=self.store.root,
                    stdout=log,
                    stderr=log,
                    env=os.environ | {"SAM2_BUILD_CUDA": "0"},
                )
                if result.returncode:
                    raise ValueError(f"{label} failed. See {self.log}.")

            weights = plan["installation"]["weights"]
            if weights:
                run(
                    "Fetch model weights",
                    [
                        "git",
                        "lfs",
                        "pull",
                        "--include=" + ",".join(weights),
                        "--exclude=",
                    ],
                )
                try:
                    check_weights(self.store.root, plan["reader"] == "local")
                except RuntimeError as exc:
                    raise ValueError(str(exc)) from None
            for label, cmd in steps:
                run(label, cmd)
        self.message = (
            "Installation finished. Run diagnostics to verify the environment."
        )

    def _probe(self, plan, args):
        cmd, env = self.child(plan, ["-m", *args])
        benchmark = None
        previous = len(self.report)
        # Collect structured results only. Dependency output stays in the local log.
        with self.open_log() as log, tempfile.TemporaryFile() as output:
            result = subprocess.run(
                cmd,
                check=False,
                cwd=self.store.root,
                env=env,
                stdout=output,
                stderr=log,
            )
            output.seek(0)
            for line in output:
                log.write(line)
                if line.startswith(PREFIX.encode()):
                    item = json.loads(line[len(PREFIX) :])
                    if "benchmark" in item:
                        benchmark = item["benchmark"]
                    else:
                        self.report.append(item)
        if result.returncode or len(self.report) == previous:
            if not any(row["status"] == "fail" for row in self.report[previous:]):
                self.report.append(
                    {
                        "name": "Runtime",
                        "status": "fail",
                        "detail": "Check the selected environment and launcher log.",
                    }
                )
            raise ValueError(f"Check failed. See {self.log}.")
        return benchmark

    def check(self, values, models=False):
        self.report = []
        plan = self.plan(values)

        def add(name, status, detail):
            self.report.append({"name": name, "status": status, "detail": detail})

        add(
            "Hardware",
            "warn" if plan["install_issue"] else "pass",
            plan["hardware"]["reason"],
        )
        setup = plan["installation"]
        if setup["weights"]:
            add("Missing model files", "fail", ", ".join(setup["weights"]))
        for note in plan["notes"]:
            add("Setup", "warn", note)
        for issue in plan["issues"] + plan["missing"]:
            add("Launch", "fail", issue)
        if plan["probe_issue"]:
            raise ValueError(plan["probe_issue"])
        args = ["launcher.diagnostics", "--backend", plan["backend"]]
        if plan["runtime"] == "docker":
            args.append("--docker")
        if models:
            args.append("--models")
        if plan["reader"] == "local" and plan["backend"] == "CUDA":
            args.append("--local")
        self._probe(plan, args)
        if any(row["status"] == "fail" for row in self.report):
            raise ValueError("Review launch requirements in the diagnostic report.")
        self.message = (
            "Model inference passed." if models else "GPU and Python imports passed."
        )

    def benchmark(self, values, apply=False):
        self.report = []
        self.candidate = None
        plan = self.plan(values)
        if plan["benchmark_issue"]:
            raise ValueError(plan["benchmark_issue"])
        result = self._probe(plan, ["launcher.benchmark", plan["backend"]])
        self.candidate = {"context": context(self.store.root, plan), "result": result}
        if not matches(self.candidate, self.candidate["context"]):
            self.candidate = None
            raise ValueError("Benchmark returned no usable results.")
        self.message = "Benchmark complete. Review the suggested settings."
        if apply:
            self.use_benchmark(values)
        return result

    def use_benchmark(self, values):
        apply_tuning(self.store, self.plan(values), self.candidate)
        self.candidate = None
        self.message = (
            "Benchmark applied to matching launches. Manual choices still win."
        )

    def clear_benchmark(self):
        self.store.tuning.unlink(missing_ok=True)
        self.candidate = None
        self.report = []
        self.message = "Restored profile recommendations."

    def start(self, values):
        if self.running():
            raise ValueError("Parallax is already running.")
        plan = self.plan(values)
        errors = plan["issues"] + plan["missing"]
        if errors:
            raise ValueError(" ".join(errors))
        port = plan["settings"]["port"]
        if not free_port(port):
            raise ValueError(f"Port {port} is busy. Choose another port.")
        if plan["reader"] == "local" and (
            port == 8105 or (plan["runtime"] == "native" and not free_port(8105))
        ):
            raise ValueError(
                "Local Gemma needs port 8105. Stop the existing reader or change the app port."
            )
        cmd, env = self.child(plan)
        self.port = port
        with self.open_log() as log:
            self.proc = subprocess.Popen(
                cmd,
                cwd=self.store.root,
                env=env,
                start_new_session=True,
                stdout=log,
                stderr=log,
                stdin=subprocess.DEVNULL,
            )
        self.message = ""

    def running(self):
        if self.proc is None:
            return False
        if self.proc.poll() is None:
            return True
        self.message = f"Server exited ({self.proc.returncode}). See {self.log}."
        self.cleanup()
        return False

    def cleanup(self):
        if self.judge and self.judge.is_file():
            subprocess.run(
                ["bash", "web/stop_judge.sh"],
                check=False,
                cwd=self.store.root,
                env=os.environ | {"FRC_JUDGE_PID": str(self.judge)},
            )
        self.proc = self.judge = self.port = self.container = None

    def stop(self):
        if not self.running():
            return
        if self.container:
            subprocess.run(["docker", "stop", self.container], timeout=40, check=True)
        else:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
        self.cleanup()
        self.message = "Parallax stopped."
