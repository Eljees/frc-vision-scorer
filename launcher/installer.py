"""Plan the selected installation and apply the repository's pinned dependencies."""

import hashlib
import shutil
from pathlib import Path

from .weights import missing_weights

APP = Path(".venv/bin/python")
JUDGE = Path(".venv-gemma4/bin/python")
REQ = Path("deploy/runpod")
COMPOSE = ["docker", "compose", "-f", "compose.yaml"]
MARKER = ".parallax-installing"
STAMP = ".parallax-requirements"
NATIVE_TOOLS = ("wheel", "pytest==8.4.2")


def wheel_source(backend, arch):
    if backend == "ROCm":
        return "rocm7.1"
    if backend == "MPS":
        return "Metal"
    return "cu130" if arch in ("arm64", "aarch64") else "cu128"


def requirements(python, backend):
    if python == JUDGE:
        return [REQ / "requirements-gemma-judge.txt"]
    sources = [
        REQ / "requirements-runpod.txt",
        REQ / "requirements-runpod-overrides.txt",
        REQ / "requirements-runpod-git.txt",
    ]
    if backend == "MPS":
        sources.append(Path("deploy/mac/requirements-mac-overrides.txt"))
    return sources


def fingerprint(root, python, backend, arch):
    digest = hashlib.sha256(wheel_source(backend, arch).encode())
    if python == APP:
        digest.update("\n".join(NATIVE_TOOLS).encode())
    for path in requirements(python, backend):
        if (root / path).is_file():
            digest.update((root / path).read_bytes())
    return digest.hexdigest()


def environment_status(root, python, backend, arch):
    directory = root / python.parents[1]
    if not directory.exists():
        return "missing"
    if (directory / MARKER).exists():
        return "interrupted"
    if not (root / python).is_file():
        return "broken"
    stamp = directory / STAMP
    if not stamp.exists():
        return "existing"
    if stamp.read_text().strip() != fingerprint(root, python, backend, arch):
        return "outdated"
    return "current"


def installation(root, plan):
    """The same preview feeds CLI dry runs, the UI and the installer."""
    backend, arch = plan["backend"], plan["hardware"]["arch"]
    docker = plan["runtime"] == "docker"
    local = plan["reader"] == "local" and backend == "CUDA"
    environments = {}
    sources = []
    tools = ["docker"] if docker else ["uv", "git", "ffmpeg", "tesseract", "deno"]
    weights = missing_weights(root, local)
    if weights:
        tools.append("git-lfs")
    if docker:
        recipe = "Dockerfile.rocm" if backend == "ROCm" else "Dockerfile"
        sources = ["compose.yaml", "deploy/docker/gpu.yaml", "deploy/docker/" + recipe]
    if not docker and backend != "CPU":
        for python in [APP] + ([JUDGE] if local else []):
            environments[str(python.parents[1])] = environment_status(
                root, python, backend, arch
            )
            sources.extend(map(str, requirements(python, backend)))
    return {
        "source": f"{backend} Compose image"
        if docker
        else "Python 3.12 · " + wheel_source(backend, arch)
        if environments
        else "Diagnostics only",
        "environments": environments,
        "requirements": sources,
        "tools": {p: bool(shutil.which(p)) for p in tools},
        "weights": weights,
    }


def install_blocker(plan, repair=False):
    if plan["install_issue"]:
        return plan["install_issue"]
    setup = plan["installation"]
    tools = setup["tools"]
    if plan["runtime"] == "docker":
        if repair:
            return "Use Install to rebuild the Docker image."
        if not tools["docker"]:
            return "Install Docker with Compose and GPU support."
    elif not tools["uv"]:
        return "Install uv first. See the native setup guide."
    if not tools.get("git-lfs", True):
        return "Install Git LFS to download the missing model files."
    return ""


def _native_pins(root, directory, python, backend, arch):
    """Keep the pinned package versions, selecting wheels for the actual host."""
    pins = root / requirements(python, backend)[0]
    index = wheel_source(backend, arch)
    if index in ("cu128", "Metal"):
        return pins
    target = directory / f"requirements-{index}.txt"
    target.write_text(pins.read_text().replace("cu128", index))
    return target


def install_steps(root, backend, local, *, arch=None, repair=False):
    """Yield argv lists, never shell snippets. Existing environments are left intact."""
    if backend not in ("CUDA", "ROCm", "MPS"):
        raise ValueError("Select a supported GPU before installing.")
    if not shutil.which("uv"):
        raise ValueError("Install uv first. See the native setup guide.")
    for python in [APP, JUDGE] if local else [APP]:
        directory = root / python.parents[1]
        marker = directory / MARKER
        status = environment_status(root, python, backend, arch)
        if status == "broken":
            raise ValueError(
                f"Check the existing {directory.name} directory before installing."
            )
        if status in ("existing", "current", "outdated") and not repair:
            continue
        if directory.is_symlink() or (
            repair and directory.exists() and not (directory / "pyvenv.cfg").is_file()
        ):
            raise ValueError(
                f"Refusing to modify {directory.name} outside a checkout-local virtual environment."
            )
        if not directory.exists():
            yield (
                f"Create {directory.name}",
                ["uv", "venv", "--python", "3.12", directory.name],
            )
        marker.touch()
        pip = ["uv", "pip", "install", "--python", str(python)]
        base = [*pip, "--index-strategy", "unsafe-best-match"]
        pins = _native_pins(root, directory, python, backend, arch)
        if python == JUDGE:
            yield "Install Gemma", [*base, "-r", str(pins)]
        else:
            sources = requirements(python, backend)
            base += ["--override", str(sources[1])]
            if backend == "MPS":
                base += ["--override", str(sources[3])]
            # SAM is built without isolation, so the wheel build command must
            # be available in the new environment.
            yield "Install tracking dependencies", [*base, *NATIVE_TOOLS, "-r", str(pins)]
            yield (
                "Remove GUI OpenCV",
                ["uv", "pip", "uninstall", "--python", str(python), "opencv-python"],
            )
            headless = next(
                line
                for line in pins.read_text().splitlines()
                if line.startswith("opencv-python-headless==")
            )
            yield (
                "Restore headless OpenCV",
                [*pip, "--reinstall", "--no-deps", headless],
            )
            yield (
                "Install SAM",
                [
                    *pip,
                    "--no-deps",
                    "--no-build-isolation",
                    "-r",
                    str(sources[2]),
                ],
            )
        (directory / STAMP).write_text(fingerprint(root, python, backend, arch))
        marker.unlink()
