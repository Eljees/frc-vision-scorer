"""Provision the Ultralytics person detector when the bundle has no local copy."""

import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
SHA256 = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"


def ensure_detector(path: Path) -> None:
    if path.is_file():
        return
    print(f"Downloading {path.name} from Ultralytics")
    with urlopen(URL, timeout=60) as response:
        weights = response.read(8 * 1024 * 1024)
    if hashlib.sha256(weights).hexdigest() != SHA256:
        raise SystemExit(f"Unexpected checksum for {path.name}. Check the Ultralytics release.")
    # Publish a complete file without replacing an operator's existing model.
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(weights)
        tmp.flush()
        os.link(tmp.name, path)


if __name__ == "__main__":
    ensure_detector(Path("yolo26n.pt"))
