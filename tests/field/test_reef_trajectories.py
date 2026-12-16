"""Individual tube association, separation, and event accounting."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts import eval_l1_trajectories_2025 as bench
from web.field import reef_trajectories as tr


def test_crossing_paths_and_occlusion_do_not_duplicate_points():
    frames = []
    for i in range(12):
        here = [[100-5*i, 72, 200]]
        if i not in (5, 6):
            here.append([45+5*i, 70, 180])
        frames.append(np.array(sorted(here)))
    paths = tr.associate(frames, 100)
    assert len(paths) == 2
    assert sum(map(len, paths)) == 22
    np.testing.assert_equal(paths[0][:, 1], 45+5*paths[0][:, 0])
    np.testing.assert_equal(paths[1][:, 1], 100-5*paths[1][:, 0])


def test_long_occlusions_break_identity():
    one = np.array([[100, 50, 150]])
    paths = tr.associate([one]*6 + [np.empty((0, 3))]*3 + [one]*6, 100)
    assert [len(p) for p in paths] == [6, 6]


def test_detector_points_map_back_out_of_mirrored_crop():
    boxes = np.array([[300, 100, 70, 0], [300, 100, 70, 1]])
    np.testing.assert_allclose(bench.camera_points(np.array([[9, 6], [9, 6]]), boxes),
                               [[325, 95], [275, 95]])


def flight():
    x = np.minimum(100, np.arange(20)*4+40)
    path = np.column_stack((np.arange(len(x)), x, np.full(len(x), 60), np.full(len(x), 150)))
    arm = path[:, 1:3].copy()
    arm[:, 0] = np.minimum(68, x)
    return path, arm


@pytest.mark.parametrize("failure", ["retained", "retrieved", "lift", "fall", "small", "gap"])
def test_reject_ambiguous_or_failed_transfer(failure):
    path, arm = flight()
    if failure == "retained":
        arm[:] = path[:, 1:3]
    elif failure == "retrieved":
        path[-1, 1] = 50
    elif failure == "lift":
        path[-1, 2] = 20
    elif failure == "fall":
        path[-1, 2] = 106
    elif failure == "small":
        path[9:, 3] = 30
    elif failure == "gap":
        path[9:, 0] *= 2
    assert tr.separation(path, arm, 4, path[:, 1] >= 78, 100, np.array([100, 60])) is None


def test_brief_track_is_not_sustained():
    path, arm = flight()
    args = path[:13], arm[:13], 4, path[:13, 1] >= 78, 100, np.array([100, 60])
    assert tr.separation(*args, strict=False) == 10
    assert tr.separation(*args) is None


def test_end_to_end_delivery_with_stationary_pipe():
    images = np.full((45, 160, 200, 3), 40, np.uint8)
    images[:, 20:30, 110:130] = 255
    for f in range(18, len(images)):
        x = 60 + min(40, 4*(f-18))
        for dx in (-30, -20, -10, 0, 10):
            for dy in (-29, -19, 19, 29):
                cv2.rectangle(images[f], (x+dx, 80+dy), (x+dx+5, 85+dy), (125,)*3, -1)
        tube = 60 + min(70, 4*(f-18))
        cv2.rectangle(images[f], (tube-9, 74), (tube+9, 86), (240,)*3, -1)
    result = tr.follow(images, {19: (np.array([64, 80]), 5.)},
                       np.tile([85, 80], (len(images), 1)), np.full(len(images), .5),
                       100, np.array([130, 80]), 25, 41)
    assert result["tracks"] == 1
    hit = result["strict"]
    assert hit["anchor"] < hit["carry"] < hit["separation"] < hit["tube"][-1][0]


def test_no_double_count_for_shifted_visit_or_overlapping_time():
    row = dict(match="m", alliance="red", tba_teleop=4, timed=[dict(period="teleop", t=50.)])
    releases = dict(baseline=1, extra_times=[])
    hit = dict(face="red_AB", track="7", visit_s=100., t=100., status="attempt")
    previous = dict(baseline=1, official=4, extra_times=[100.], proposals=[hit], final_30s=0)
    records = [dict(key=str(i), strict=dict(hit, t=t, track=track), l2_before=l2)
               for i, (t, track, l2) in enumerate([(97., "7", .7), (51., "8", .7),
                                                  (130., "9", .2), (138., "10", .7)])]
    result = bench.combine(row, releases, previous, records, SimpleNamespace(teleop_start=20, match_end=160),
                           "strict")
    assert result["extra_times"] == [138.]
    assert result["final_30s"] == 1
    assert len(result["proposals"]) == 3
