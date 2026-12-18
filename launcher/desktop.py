"""Desktop integration without importing browser libraries into the ML environment."""

import os
import platform
import plistlib
import shlex
import subprocess
from pathlib import Path

from .config import ROOT


def shortcut():
    if platform.system() == "Darwin":
        bundle = Path.home() / "Applications/Parallax Launcher.app"
        contents = bundle / "Contents"
        contents.mkdir(parents=True, exist_ok=True)
        from web.version import VERSION

        (contents / "Info.plist").write_bytes(
            plistlib.dumps(
                {
                    "CFBundleName": "Parallax Launcher",
                    "CFBundleIdentifier": "org.paradox2102.parallax.launcher",
                    "CFBundlePackageType": "APPL",
                    "CFBundleExecutable": "parallax",
                    "CFBundleVersion": VERSION,
                }
            )
        )
        path = contents / "MacOS/parallax"
        text = f"#!/bin/sh\nexec {shlex.quote(str(ROOT / 'parallax'))} desktop\n"
    elif platform.system() == "Linux":
        path = Path.home() / ".local/share/applications/parallax-launcher.desktop"
        exe = str(ROOT / "parallax").replace("%", "%%")
        for ch in ("\\", '"', "$", "`"):
            exe = exe.replace(ch, "\\\\" + ch)
        text = f"""[Desktop Entry]
Type=Application
Name=Parallax Launcher
Exec="{exe}" desktop
Icon={ROOT}/web/static/brand/apple-touch-icon.png
Terminal=false
Categories=Utility;
"""
    else:
        raise ValueError("Desktop shortcuts require Linux or macOS.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return bundle if platform.system() == "Darwin" else path


def open_window(url):
    if platform.system() == "Linux" and (
        os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
    ):
        python = Path("/usr/bin/python3")
        if python.exists():
            result = subprocess.run(
                [str(python), "-I", str(Path(__file__).with_name("window.py"))],
                input=url,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                return True
    if platform.system() == "Darwin":
        # A separate app window on machines with Chrome installed.
        chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        if chrome.exists():
            import tempfile

            with tempfile.TemporaryDirectory() as profile:
                subprocess.run(
                    [
                        str(chrome),
                        f"--user-data-dir={profile}",
                        "--no-first-run",
                        "--no-default-browser-check",
                        f"--app={url}",
                    ],
                    check=True,
                )
            return True
    return False
