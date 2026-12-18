"""CPU regressions for the gfx950 SAM 3 mask cleanup path."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

from web.field import sam3_rocm


def test_label_masks_matches_eight_connected_areas():
    masks = np.zeros((5, 13, 17), dtype=np.uint8)
    masks[1] = 1
    masks[2, 1:5, 2:6] = 1
    masks[2, 5, 6] = 1  # touches the square only at a corner
    masks[2, 2, 3] = 0  # hole
    masks[2, 12, 15:] = 1
    masks[3:] = np.random.default_rng(2102).integers(2, size=masks[3:].shape)

    labels, counts = sam3_rocm.label_masks(masks)
    assert labels.shape == counts.shape == masks.shape
    assert labels.dtype == counts.dtype == np.int32
    for mask, ids, areas in zip(masks, labels, counts):
        ref, n = ndimage.label(mask, structure=np.ones((3, 3)))
        np.testing.assert_array_equal(ids == 0, mask == 0)
        np.testing.assert_array_equal(areas[mask == 0], 0)
        assert len(np.unique(ids[mask != 0])) == n
        for i in range(1, n + 1):
            pixels = ref == i
            assert len(np.unique(ids[pixels])) == 1
            np.testing.assert_array_equal(areas[pixels], pixels.sum())


@pytest.mark.parametrize(
    "is_cuda, arch", [(False, "gfx950"), (True, "gfx1100"), (True, "gfx942")]
)
def test_component_dispatch_keeps_other_devices(is_cuda, arch):
    mask = SimpleNamespace(is_cuda=is_cuda, device="cuda:1")

    def properties(device):
        assert is_cuda and device == mask.device
        return SimpleNamespace(gcnArchName=arch)

    torch = SimpleNamespace(cuda=SimpleNamespace(get_device_properties=properties))
    dispatch = sam3_rocm._dispatch(lambda x: x, torch)
    assert dispatch(mask) is mask
