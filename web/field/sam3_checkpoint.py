"""Resolve SAM 3 weights before building the predictor or running a match."""
from __future__ import annotations

import os
from pathlib import Path


def resolve_sam3_checkpoint(*, multiplex: bool) -> str:
    local = os.environ.get("SAM3_CHECKPOINT")
    if local:
        path = Path(local).expanduser()
        if not path.is_file() or not os.access(path, os.R_OK):
            raise RuntimeError(
                f"SAM3_CHECKPOINT={path} is not a readable file. In Docker, "
                "mount the checkpoint and use its path inside the container."
            )
        return str(path)

    from huggingface_hub import constants, hf_hub_download

    # Match download_ckpt_from_hf in the pinned sam3/model_builder.py. Resolve
    # each file here so a cache miss identifies the exact artifact in the UI.
    repo = "facebook/sam3.1" if multiplex else "facebook/sam3"
    weights = "sam3.1_multiplex.pt" if multiplex else "sam3.pt"

    def fetch(filename: str) -> str:
        try:
            return hf_hub_download(repo_id=repo, filename=filename)
        except Exception as exc:
            # Don't forward request headers or signed storage URLs to the UI.
            raise RuntimeError(
                f"Cannot load {repo}/{filename} ({type(exc).__name__}). "
                f"Check access at https://huggingface.co/{repo}, HF_TOKEN and "
                f"network access in the running environment. Hub cache: "
                f"{constants.HF_HUB_CACHE} (offline={constants.HF_HUB_OFFLINE}). "
                f"Or set SAM3_CHECKPOINT to a local {weights}."
            ) from exc

    fetch("config.json")
    return fetch(weights)
