"""Stable releases for checkout-based installations. No shell or arbitrary URLs."""

import json
import os
import re
import subprocess
import tomllib
from contextlib import contextmanager
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from web.version import VERSION

REPO = "Paradox2102/frc-vision-scorer"
REMOTE = "https://github.com/" + REPO + ".git"
API = "https://api.github.com/repos/" + REPO


def number(version):
    if not isinstance(version, str) or not re.fullmatch(
        r"20[0-9]{2}\.[1-9][0-9]*(?:\.(?:0|[1-9][0-9]*)){2}", version
    ):
        raise ValueError("Expected a YEAR.MAJOR.MINOR.PATCH release.")
    return tuple(map(int, version.split(".")))


def github(path):
    # Release commits can have multi-megabyte diffs. Ask for the ID alone.
    commit = path.startswith("/commits/")
    req = Request(
        API + path,
        headers={
            "Accept": "application/vnd.github.sha"
            if commit
            else "application/vnd.github+json",
            "User-Agent": "Parallax/" + VERSION,
        },
    )
    try:
        with urlopen(req, timeout=12) as response:
            if commit:
                return {"sha": response.read(64).decode("ascii").strip()}
            data = json.loads(response.read(1024 * 1024))
    except HTTPError as exc:
        if path == "/releases/latest" and exc.code == 404:
            return {}
        raise ValueError(f"GitHub returned HTTP {exc.code}. Try again later.") from None
    except (OSError, ValueError):
        raise ValueError(
            "Cannot reach GitHub or read its response. Check your connection and retry."
        ) from None
    if not isinstance(data, dict):
        raise TypeError("Unexpected GitHub response.")
    return data


def latest():
    data = github("/releases/latest")
    if not data:
        return None
    tag = data.get("tag_name")
    if (
        data.get("draft")
        or data.get("prerelease")
        or not isinstance(tag, str)
        or not tag.startswith("v")
    ):
        raise ValueError("Expected a published stable release tag.")
    version = tag[1:]
    if number(version) <= number(VERSION):
        return None
    return version


@contextmanager
def checkout_lock(root, *, updating=False):
    """Coordinate launcher processes even with different scorer ports or configs."""
    if os.name != "posix":
        yield
        return
    import fcntl

    fd = os.open(root, os.O_RDONLY)
    try:
        mode = fcntl.LOCK_EX if updating else fcntl.LOCK_SH
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(
                "This checkout is in use. Stop other scorers or wait for the update to finish."
            ) from None
        yield
    finally:
        os.close(fd)


def install(root, version):
    """Only fast-forward a clean main or detached release, including LFS files."""
    if number(version) <= number(VERSION) or latest() != version:
        raise ValueError("The available release changed. Check for updates again.")

    def git(*args, failure="Git update failed. Check network access and Git LFS."):
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            env=os.environ | {"GIT_TERMINAL_PROMPT": "0"},
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        if result.returncode:
            raise ValueError(failure)
        return result.stdout.strip()

    origin = git(
        "remote",
        "get-url",
        "origin",
        failure="Update requires a Git clone with an origin remote.",
    )
    if origin.removesuffix(".git").lower() not in {
        f"https://github.com/{REPO}".lower(),
        f"git@github.com:{REPO}".lower(),
    }:
        raise ValueError("Automatic updates require the official Parallax origin.")

    def checkout():
        branch = git("branch", "--show-current")
        if branch not in ("", "main"):
            raise ValueError("Update from main or a checked-out release tag.")
        if git("status", "--porcelain", "--untracked-files=no"):
            raise ValueError("Save or commit your tracked changes before updating.")
        return branch, git("rev-parse", "HEAD")

    original = checkout()
    git("lfs", "version", failure="Install Git LFS before updating.")
    tag = "v" + version
    sha = github("/commits/" + tag).get("sha")
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("GitHub did not return a release commit.")
    git("fetch", "--no-tags", "--no-recurse-submodules", REMOTE, "refs/tags/" + tag)
    if git("rev-parse", "FETCH_HEAD^{commit}") != sha:
        raise ValueError("Downloaded tag does not match the GitHub release commit.")
    metadata = tomllib.loads(git("show", sha + ":pyproject.toml"))
    if metadata.get("project", {}).get("version") != version:
        raise ValueError("Downloaded version does not match its release tag.")
    git(
        "merge-base",
        "--is-ancestor",
        "HEAD",
        sha,
        failure="This checkout cannot fast-forward. Update it manually or use a fresh clone.",
    )
    git(
        "lfs",
        "fetch",
        "origin",
        sha,
        failure="Could not download the release model weights. Check Git LFS.",
    )
    if checkout() != original:
        raise ValueError(
            "The checkout changed during download. Check for updates again."
        )
    git(
        "merge",
        "--ff-only",
        "--no-overwrite-ignore",
        sha,
        failure="Git could not install this release. Check for conflicting files and local changes.",
    )
    return f"Installed Parallax {version}. Reopen the launcher and run diagnostics."
