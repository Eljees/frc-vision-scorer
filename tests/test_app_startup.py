"""Integration check for the import race seen on fresh GPU workers."""

import os
import subprocess
import sys
from pathlib import Path


def test_torchvision_initialized_before_frame_export():
    # A reused pytest interpreter can mask lazy imports by earlier tests.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, web.app; assert sys.modules['torchvision.ops'].StochasticDepth",
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=os.environ
        | {"CUDA_VISIBLE_DEVICES": "-1", "HF_HUB_OFFLINE": "1", "YOLO_OFFLINE": "true"},
        timeout=120,
        check=True,
    )
