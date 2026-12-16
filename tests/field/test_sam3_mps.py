"""web/field/sam3_mps.py: run Meta's CUDA-only SAM 3 package on an Apple GPU by
rewriting its source as Python imports it."""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from web.field import sam3_mps, sam3_tracker

apple_gpu = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")


# ── the rewrite rules ────────────────────────────────────────────────────

@pytest.mark.parametrize("cuda_code,mps_code", [
    ('x = y.cuda()', 'x = y.to("mps")'),
    ('x = y.cuda(non_blocking=True)', 'x = y.to("mps")'),
    ('x = y.cuda(\n    non_blocking=True\n)', 'x = y.to("mps")'),
    ('torch.autocast(device_type="cuda", dtype=t)', 'torch.autocast(device_type="mps", dtype=t)'),
    ('if d.type != "cuda":', 'if d.type != "mps":'),
    ('d = torch.device("cuda") if torch.cuda.is_available() else None',
     'd = torch.device("mps") if torch.backends.mps.is_available() else None'),
    ('device="cuda" if torch.cuda.is_available() else "cpu",',
     'device="mps" if torch.backends.mps.is_available() else "cpu",'),
    # pinned memory is a CUDA feature
    ('t.pin_memory().to(device=d, non_blocking=True)', 't.to(device=d, non_blocking=False)'),
    ('torch.empty(3, pin_memory=True)', 'torch.empty(3, pin_memory=False)'),
])
def test_cuda_calls_become_apple_gpu_calls(cuda_code, mps_code):
    assert sam3_mps.rewrite("sam3.model.anything", cuda_code) == mps_code


def test_a_changed_package_is_refused_by_name():
    """A silent miss would leave CUDA code in place and fail far from the cause."""
    with pytest.raises(ImportError, match=r"sam3\.model_builder.*pinned"):
        sam3_mps.rewrite("sam3.model_builder", "def build(): pass\n")


def _run(module: str) -> dict:
    ns: dict = {}
    exec(compile(sam3_mps.rewrite(module, ""), module, "exec"), ns)
    return ns


def test_distance_transform_without_triton():
    """Each True pixel gets its distance to the nearest False pixel."""
    mask = torch.ones(2, 9, 9, dtype=torch.bool)
    mask[0, 4, 4] = False
    mask[1, 0, 0] = False
    got = _run("sam3.model.edt")["edt_triton"](mask)
    assert got.shape == mask.shape and got.dtype == torch.float32
    for b, (zy, zx) in enumerate([(4, 4), (0, 0)]):
        want = [[math.hypot(y - zy, x - zx) for x in range(9)] for y in range(9)]
        assert np.allclose(got[b].numpy(), want, atol=1e-3)


@pytest.mark.parametrize("act,use_gelu", [(torch.nn.ReLU, False), (torch.nn.GELU, True)])
def test_fused_linear_matches_the_torch_op_it_replaces(act, use_gelu):
    torch.manual_seed(0)
    lin = torch.nn.Linear(16, 8)
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        got = _run("sam3.perflib.fused")["addmm_act"](act, lin, x)
        want = torch.ops.aten._addmm_activation(
            lin.bias.bfloat16(), x.bfloat16().view(-1, 16), lin.weight.bfloat16().t(),
            beta=1, alpha=1, use_gelu=use_gelu).view(2, 5, 8)
    assert got.dtype == torch.bfloat16 and torch.allclose(got, want, atol=0.02)


def _package_dir():
    spec = importlib.util.find_spec("sam3")
    if spec is None:
        pytest.skip("sam3 is not installed")
    return Path(spec.submodule_search_locations[0])


def test_every_rule_fits_the_installed_package():
    """Fails when the sam3 pin moves and a rule no longer matches."""
    root = _package_dir()
    for name in sam3_mps.PATCHED_BY_NAME:
        path = root.joinpath(*name.split(".")[1:]).with_suffix(".py")
        out = sam3_mps.rewrite(name, path.read_text())
        compile(out, str(path), "exec")
        assert '"cuda' not in out and ".cuda()" not in out, name


@pytest.mark.skipif(sys.platform != "darwin", reason="the hook is installed on macOS only")
def test_mask_fragments_are_counted_in_one_pass():
    """Upstream's non-CUDA code scans the whole mask once per fragment, so one
    noisy mask (thousands of specks) took seconds on every frame."""
    import time
    _package_dir()
    from skimage.measure import label
    from sam3.perflib.connected_components import connected_components
    noise = (np.random.default_rng(0).random((2, 1, 288, 288)) < 0.3).astype(np.uint8)
    t0 = time.perf_counter()
    labels, sizes = connected_components(torch.from_numpy(noise))
    seconds = time.perf_counter() - t0
    for b in range(2):
        want = label(noise[b, 0])                       # 8-connected, as upstream
        assert want.max() > 1000
        area = np.bincount(want.ravel())
        area[0] = 0
        assert np.array_equal(sizes[b, 0].numpy(), area[want])
        assert len(np.unique(labels[b, 0])) == want.max() + 1
    assert seconds < 0.1


# ── the import hook ──────────────────────────────────────────────────────

# ── attention between long sequences ─────────────────────────────────────

def _qkv(n_query, n_key, device="cpu", dtype=torch.float32):
    torch.manual_seed(0)
    return [torch.randn(1, 2, n, 32, device=device, dtype=dtype)
            for n in (n_query, n_key, n_key)]


def test_long_attention_gives_the_result_of_the_torch_op():
    """2500 queries do not divide evenly into the row blocks."""
    q, k, v = _qkv(2500, 3000)
    want = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    got = sam3_mps.attention(q, k, v)
    assert got.shape == want.shape and got.dtype == want.dtype
    assert torch.allclose(got, want, atol=2e-3)


@pytest.mark.parametrize("n_query,n_key,torch_op", [
    (2500, 3000, False),  # memory read: image points x stored points
    (2500, 8, True),      # mask decoder: image points x a few object tokens
    (8, 2500, True),
])
def test_only_long_attention_leaves_the_torch_op(monkeypatch, n_query, n_key, torch_op):
    """The matrix product is slower than the torch op when one side is short."""
    calls = []
    real = torch.nn.functional.scaled_dot_product_attention
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    sam3_mps.attention(*_qkv(n_query, n_key))
    assert bool(calls) is torch_op


@apple_gpu
def test_long_attention_stays_in_16_bit_under_autocast():
    """Autocast turns softmax into 32-bit, which loses the time that this saves."""
    seen = []

    class Watch(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if getattr(func, "__name__", "") == "softmax":
                seen.append(out.dtype)
            return out

    q, k, v = _qkv(1200, 1300, "mps", torch.bfloat16)
    with torch.autocast("mps", dtype=torch.bfloat16), Watch():
        out = sam3_mps.attention(q, k, v)
    assert seen and set(seen) == {torch.float16}
    assert out.dtype == torch.bfloat16


@pytest.mark.skipif(sys.platform != "darwin", reason="the hook is installed on macOS only")
def test_the_tracker_memory_read_uses_the_fast_attention():
    sam3_mps.install()
    from sam3.sam import transformer
    assert transformer.attention is sam3_mps.attention


def test_loader_never_writes_rewritten_bytecode(tmp_path):
    """The package on disk, its bytecode cache included, stays as installed."""
    src = tmp_path / "thing.py"
    src.write_text('WHERE = "cuda"\n')
    loader = sam3_mps.Sam3Loader("sam3.thing", str(src))
    ns: dict = {}
    exec(loader.get_code("sam3.thing"), ns)
    assert ns["WHERE"] == "mps"
    assert src.read_text() == 'WHERE = "cuda"\n' and list(tmp_path.iterdir()) == [src]


def test_install_is_idempotent(monkeypatch):
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    sam3_mps.install()
    sam3_mps.install()
    assert sum(isinstance(f, sam3_mps.Sam3Finder) for f in sys.meta_path) == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="the hook is installed on macOS only")
def test_the_real_package_imports_on_a_mac():
    _package_dir()
    from sam3 import model_builder
    from sam3.model import edt
    assert isinstance(model_builder.__spec__.loader, sam3_mps.Sam3Loader)
    assert "triton" not in vars(edt)


# ── the tracker ──────────────────────────────────────────────────────────

class _Predictor:
    model = None


def test_tracker_accepts_an_apple_gpu_and_refuses_the_cpu():
    assert sam3_tracker.Sam3FieldTracker(_Predictor(), device="mps")._device == "mps"
    with pytest.raises(RuntimeError, match="CUDA or an Apple GPU"):
        sam3_tracker.Sam3FieldTracker(_Predictor(), device="cpu")


def test_tracker_refuses_multiplex_on_an_apple_gpu():
    with pytest.raises(RuntimeError, match="sam3_multiplex"):
        sam3_tracker.Sam3FieldTracker(_Predictor(), device="mps", multiplex=True)


@apple_gpu
def test_threaded_loader_puts_frames_on_the_apple_gpu(tmp_path):
    import cv2
    _package_dir()
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i:05d}.jpg"), np.full((32, 48, 3), 40 * i, np.uint8))
    from sam3.model import io_utils
    load = sam3_tracker._make_threaded_loader(io_utils.load_video_frames_from_image_folder, 2)
    kw = dict(image_folder=str(tmp_path), image_size=56, img_mean=(0.5,) * 3, img_std=(0.5,) * 3,
              async_loading_frames=False)
    gpu, h, w = load(offload_video_to_cpu=False, **kw)
    cpu, _, _ = load(offload_video_to_cpu=True, **kw)
    assert gpu.device.type == "mps" and (h, w) == (32, 48)
    assert torch.allclose(gpu.cpu().float(), cpu.float(), atol=1e-3)


@apple_gpu
def test_closing_a_session_reports_apple_gpu_memory():
    """Upstream reads torch.cuda.mem_get_info() here, which raises on a Mac:
    every chunk of a match closes a session."""
    _package_dir()
    from sam3.model.sam3_base_predictor import Sam3BasePredictor
    p = Sam3BasePredictor.__new__(Sam3BasePredictor)
    p._all_inference_states = {"s": {"state": {"images": torch.zeros(4, device="mps")}}}
    gpu = p.close_session("s")["gpu_mem"]
    assert p._all_inference_states == {}
    assert gpu["total_bytes"] == torch.mps.recommended_max_memory()
    assert 0 < gpu["free_bytes"] <= gpu["total_bytes"]


@apple_gpu
@pytest.mark.model
def test_the_whole_network_crosses_a_chunk_boundary(tmp_path, monkeypatch):
    """Every layer, random weights (the real ones need a Hugging Face login), so
    this proves that the network runs on the Apple GPU, not that it tracks well."""
    import cv2
    _package_dir()
    from sam3 import model_builder
    from web.field.mask_tracker import _maybe_autocast
    build = model_builder.build_sam3_video_model
    monkeypatch.setattr(model_builder, "build_sam3_video_model",
                        lambda *a, **k: build(*a, **{**k, "load_from_HF": False}))
    noise = np.random.default_rng(0).integers(0, 255, (12, 20, 3), dtype=np.uint8)
    for i in range(5):
        cv2.imwrite(str(tmp_path / f"{i:05d}.jpg"), cv2.resize(noise, (640, 360)))
    tracker = sam3_tracker.Sam3FieldTracker(device="mps", chunk_frames=3, skip_detector_heads=True,
                                            frame_load_workers=2)
    adapter = tracker._predictor
    with torch.inference_mode(), _maybe_autocast("mps"):
        state = adapter.init_state(video_path=str(tmp_path), offload_video_to_cpu=True,
                                   offload_state_to_cpu=False)
        adapter.add_new_points_or_box(state, frame_idx=0, obj_id=1, box=[200, 100, 300, 200])
        frames = [out[0] for out in adapter.propagate_in_video(state, start_frame_idx=0)]
        adapter.reset_state(state)
    assert frames == [0, 1, 2, 3, 4]
