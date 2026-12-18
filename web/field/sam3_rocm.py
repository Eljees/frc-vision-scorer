"""SAM 3 mask cleanup for AMD Instinct gfx950 GPUs."""

from __future__ import annotations

from functools import wraps


def label_masks(masks):
    """Label a batch of binary masks independently, with zero background area."""
    import cv2
    import numpy as np

    labels = np.empty(masks.shape, dtype=np.int32)
    counts = np.empty_like(labels)
    for i, mask in enumerate(masks):
        _, ids, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        areas = stats[:, cv2.CC_STAT_AREA]
        areas[0] = 0
        labels[i] = ids
        counts[i] = areas[ids]
    return labels, counts


def _dispatch(stock, torch):
    @wraps(stock)
    def connected_components(input_tensor):
        if not input_tensor.is_cuda:
            return stock(input_tensor)
        props = torch.cuda.get_device_properties(input_tensor.device)
        if props.gcnArchName.split(":")[0] != "gfx950":
            return stock(input_tensor)

        # Match SAM's public wrapper, including the singleton channel for BHW.
        x = input_tensor.unsqueeze(1) if input_tensor.ndim == 3 else input_tensor
        if x.ndim != 4 or x.shape[1] != 1:
            return stock(input_tensor)
        masks = x[:, 0].ne(0).to(device="cpu", dtype=torch.uint8).numpy()
        labels, counts = label_masks(masks)
        return tuple(
            torch.from_numpy(array).unsqueeze(1).to(x.device)
            for array in (labels, counts)
        )

    connected_components._parallax_gfx950 = True
    return connected_components


def install():
    """Bypass the stalled Triton component kernel without moving model inference."""
    import torch

    if not torch.version.hip:
        return
    from sam3.perflib import connected_components as cc

    # The pinned tracker imports this function at each mask cleanup. Keep the
    # optional compiled cc_torch backend and other GPU architectures untouched.
    if cc.HAS_CC_TORCH or getattr(cc.connected_components, "_parallax_gfx950", False):
        return
    cc.connected_components = _dispatch(cc.connected_components, torch)
