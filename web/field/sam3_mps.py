"""Run Meta's SAM 3 package on an Apple GPU.

The package is written for CUDA: ``.cuda()`` calls, "cuda" device strings,
pinned memory, a Triton kernel and an op with no Metal version. ``install()``
adds an import hook that rewrites the source of each ``sam3`` module while
Python imports it. The installed package and its bytecode cache are never
changed, and the hook is installed on macOS only (see ``sam3_tracker``).

Two kinds of rule:
- ``_EVERYWHERE``: the same few CUDA idioms, in every module.
- ``PATCHED_BY_NAME``: exact edits in named modules. Each must match the pinned
  package (deploy/runpod/requirements-runpod-git.txt) the stated number of times, or the import fails with
  the module's name, so an updated package cannot run half rewritten.

Base SAM 3 only. The SAM 3.1 multiplex modules read CUDA device properties at
import; ``Sam3FieldTracker`` refuses that knob on a Mac.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import re
import sys

_EVERYWHERE = [
    (re.compile(r"\.pin_memory\(\)"), ""),
    (re.compile(r"\bpin_memory=True"), "pin_memory=False"),
    # A non-blocking copy from the Apple GPU can be read before it has finished.
    (re.compile(r"\bnon_blocking=True"), "non_blocking=False"),
    (re.compile(r"\.cuda\(\s*(?:non_blocking=\w+\s*)?\)"), '.to("mps")'),
    (re.compile(r'"cuda"'), '"mps"'),
    (re.compile(r'("mps"\)?) if torch\.cuda\.is_available\(\)'),
     r"\1 if torch.backends.mps.is_available()"),
]

# Triton has no macOS build. OpenCV computes the same transform (upstream's own
# docstring names it as the reference).
_EDT = '''\
import cv2
import numpy as np
import torch


def edt_triton(data):
    """Distance of each True pixel to the nearest False one; data is (B, H, W)."""
    assert data.dim() == 3
    masks = data.detach().cpu().numpy().astype(np.uint8)
    out = np.stack([cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                    for m in masks])
    return torch.from_numpy(out).to(data.device)
'''

# aten::_addmm_activation has no Metal kernel; its CPU fallback took 9 s a frame.
_FUSED = '''\
import torch
import torch.nn.functional as F


def addmm_act(activation, linear, mat1):
    if torch.is_grad_enabled():
        raise ValueError("Expected grad to be disabled.")
    y = F.linear(mat1.to(torch.bfloat16),
                 linear.weight.detach().to(torch.bfloat16),
                 linear.bias.detach().to(torch.bfloat16))
    if activation in (F.relu, torch.nn.ReLU):
        return F.relu(y)
    if activation in (F.gelu, torch.nn.GELU):
        return F.gelu(y)
    raise ValueError(f"Unexpected activation {activation}")
'''

# Mask cleanup needs the pixel count of each connected fragment. Off CUDA the
# package scans the whole mask once per fragment: 20 s a frame on noisy masks.
_FRAGMENTS_OLD = """\
    from skimage.measure import label

    labels, num = label(values.cpu().numpy(), return_num=True)
    labels = torch.from_numpy(labels)
    counts = torch.zeros_like(labels)
    for i in range(1, num + 1):
        cur_mask = labels == i
        cur_count = cur_mask.sum()
        counts[cur_mask] = cur_count
    return labels, counts
"""
_FRAGMENTS_NEW = """\
    import cv2

    mask = (values != 0).to(torch.uint8).cpu().numpy()
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA]
    area[0] = 0  # the background
    return torch.from_numpy(labels), torch.from_numpy(area[labels])
"""

def attention(q, k, v, dropout_p=0.0):
    """``scaled_dot_product_attention`` for the tracker, faster on long sequences.

    The memory read compares 5,184 image points with up to 52,000 stored ones,
    four times per robot: two thirds of a frame with five robots (M5 Pro, torch 2.15).
    There a plain 16-bit matrix product takes about half the time of the torch op. With
    a short side (the mask decoder's few object tokens) the torch op is faster.
    """
    import torch
    import torch.nn.functional as F

    if dropout_p or min(q.shape[-2], k.shape[-2]) < 1024:
        return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
    # Autocast would run softmax in 32-bit and lose most of the gain.
    with torch.autocast(q.device.type, enabled=False):
        rows = q.half() * q.shape[-1] ** -0.5
        keys, values = k.half().transpose(-1, -2), v.half()
        # Blocks of rows: one 5,184 x 52,000 score matrix is 0.5 GB.
        return torch.cat([torch.softmax(block @ keys, -1) @ values
                          for block in rows.split(1296, -2)], -2).to(q.dtype)


_PREDICTOR = "sam3.model.sam3_video_predictor"

#: module -> its whole new source, or [(old text, new text, times it occurs)]
PATCHED_BY_NAME: dict = {
    "sam3.model.edt": _EDT,
    "sam3.perflib.fused": _FUSED,
    "sam3.perflib.connected_components": [(_FRAGMENTS_OLD, _FRAGMENTS_NEW, 1)],
    # Complex rotary embeddings fail on Metal ("repeat(): Not supported for
    # complex yet!"); the package has a real-valued version of the same math.
    "sam3.model_builder": [
        ("        use_rope_real=False,\n", "        use_rope_real=True,\n", 2),
    ],
    "sam3.sam.transformer": [
        ("import torch.nn.functional as F\n",
         f"import torch.nn.functional as F\nfrom {__name__} import attention\n", 1),
        ("F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)",
         "attention(q, k, v, dropout_p=dropout_p)", 2),
    ],
    # close_session reports GPU memory and empties the cache when it is 80% full.
    "sam3.model.sam3_base_predictor": [
        ("            free_bytes, total_bytes = torch.cuda.mem_get_info()\n",
         "            total_bytes = torch.mps.recommended_max_memory()\n"
         "            free_bytes = max(0, total_bytes - torch.mps.driver_allocated_memory())\n", 1),
        ("torch.cuda.memory_allocated() if torch.cuda.is_available() else 0",
         "torch.mps.current_allocated_memory()", 1),
        ("torch.cuda.memory_reserved() if torch.cuda.is_available() else 0",
         "torch.mps.driver_allocated_memory()", 1),
        ('torch.cuda.is_available()\n                    and gpu_mem["total_bytes"] > 0',
         'gpu_mem["total_bytes"] > 0', 1),
        ("                    torch.cuda.empty_cache()\n                    post_gpu_mem",
         "                    torch.mps.empty_cache()\n                    post_gpu_mem", 1),
    ],
    # A Mac has one GPU and no CUDA device index.
    _PREDICTOR: [
        ("gpus_to_use = [torch.cuda.current_device()]", "gpus_to_use = [0]", 1),
        ("            assert all(0 <= i < torch.cuda.device_count() for i in gpus_to_use)\n", "", 1),
        ('torch.device(f"cuda:{self.gpus_to_use[self.rank]}")', 'torch.device("mps")', 1),
        ("        torch.cuda.set_device(self.device)\n", "", 1),
    ],
}


def rewrite(module: str, source: str) -> str:
    """The Apple GPU version of one ``sam3`` module's source text."""
    rule = PATCHED_BY_NAME.get(module, [])
    if isinstance(rule, str):
        return rule
    for old, new, times in rule:
        found = source.count(old)
        if found != times:
            raise ImportError(
                f"{module}: expected {times} x {old.strip()!r}, found {found}. The installed "
                "sam3 is not the commit pinned in deploy/runpod/requirements-runpod-git.txt; update web/field/sam3_mps.py")
        source = source.replace(old, new)
    for pattern, replacement in _EVERYWHERE:
        source = pattern.sub(replacement, source)
    return source


class Sam3Loader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        # Skips SourceLoader.get_code: that one reads and writes __pycache__.
        path = self.get_filename(fullname)
        source = importlib.util.decode_source(self.get_data(path))
        return compile(rewrite(fullname, source), path, "exec", dont_inherit=True)


class Sam3Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "sam3" and not fullname.startswith("sam3."):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is not None and isinstance(spec.loader, importlib.machinery.SourceFileLoader):
            spec.loader = Sam3Loader(spec.loader.name, spec.loader.path)
        return spec


def install() -> None:
    """Rewrite every ``sam3`` module imported from now on. Idempotent."""
    if not any(isinstance(f, Sam3Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, Sam3Finder())
