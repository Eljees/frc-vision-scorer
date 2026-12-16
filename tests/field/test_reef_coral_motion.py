"""Moving CORAL, fixed reef, and unresolved observations."""
import cv2
import numpy as np
import pytest

from scripts.eval_l1_motion_2025 import summarize
from web.field import reef_coral_motion as motion


def scene(coral, mechanism):
    gray = np.full((192, 192), 50, np.uint8)
    for x in range(55, 142, 9):
        for y in range(55, 142, 9):
            if (x-102)**2 + (y-102)**2 > 26**2:
                cv2.rectangle(gray, (x+mechanism, y), (x+mechanism+4, y+4), 115+(x*y) % 35, -1)
    cv2.rectangle(gray, (94+coral, 95), (112+coral, 109), 230, -1)
    return gray


@pytest.mark.parametrize("tube,mechanism,expected", [
    (4, 4, 1), (-4, -4, 1), (0, 4, -1), (0, -5, -1), (-5, 4, 0), (0, 0, 0), (4, 0, 0),
])
def test_measure_motion_in_fixed_camera_box(tube, mechanism, expected):
    image = cv2.cvtColor(scene(0, 0), cv2.COLOR_GRAY2BGR)
    pair = [scene(-tube, -mechanism), scene(tube, mechanism)]
    flow = motion.track([image], [pair], np.array([[7, 7]]), np.array([4.]), np.array([220]))
    assert motion.evidence(flow).tolist() == [expected]
    if expected:
        np.testing.assert_allclose(flow[0], [tube, 0, mechanism, 0], atol=.5)


def test_clutter_or_invisible_tube_cannot_boost_detection():
    image = np.full((192, 192, 3), 100, np.uint8)
    neighbors = [scene(-4, -4), scene(4, 4)]
    assert motion.measure(image, neighbors, np.array([7, 7])) is None
    image = cv2.cvtColor(scene(0, 0), cv2.COLOR_GRAY2BGR)
    flow = motion.track([image], [neighbors], np.array([[7, 7]]), np.array([3.]), np.array([10]))
    assert motion.evidence(flow).tolist() == [0]


def test_adjust_only_when_motion_is_resolved():
    raw = np.array([4., 2.7, 3.5, 1.2])
    state = np.array([-1, 1, 0, -1])
    np.testing.assert_allclose(motion.adjust(raw, state, True), [1.5, 2.7, 3.5, 1.2])
    np.testing.assert_allclose(motion.adjust(raw, state), [1.5, 3.7, 3.5, 1.2])
    np.testing.assert_allclose(raw, [4., 2.7, 3.5, 1.2])


def test_count_controls_before_reconciliation():
    rows = [dict(official=0, baseline=0, proposals=[{}], extra_times=[], final_30s=0),
            dict(official=12, baseline=7, proposals=[{}, {}], extra_times=[144.], final_30s=2)]
    assert summarize(rows) == dict(official=12, candidates=8, late=2, raw=3, raw_controls=1)
