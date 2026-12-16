"""Tests for camera pairing, visible releases and multiview accounting."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import eval_l1_multiview_2025 as bench
from web.field import reef_multiview as mv


def test_reproject_only_valid_rays_in_crop_coordinates():
    main = SimpleNamespace(image_to_field=lambda uv, z: (uv[0], uv[1]+z))
    corner = SimpleNamespace(project=lambda pts: (
        np.array(pts)[:, :2]*2, np.array(pts)[:, 2] > .9))
    peaks = mv.project_peaks(main, corner, [15, 8], [4, 9], [[5, 6], [20, 30]], [2., 4.])
    assert set(peaks) == {9}
    assert peaks[9][0] == 4.
    np.testing.assert_allclose(peaks[9][1], [[25, 53.9], [25, 54.]])


def run_delivery(*, facing=True, peak=20, front=70, distance=.4, cutoff=63, fall=False):
    images = np.full((cutoff, 140, 200, 3), 35, np.uint8)
    images[:, 32:46, 114:132] = 245  # Existing pipe.
    for f in range(18, cutoff):
        x = 60+min(70, 4*(f-18))
        y = 80+(max(0, f-42)*3 if fall else 0)
        images[f, y-6:y+6, x-8:x+8] = 245
    hull = np.array([[108, 62], [156, 62], [156, 92], [108, 92]], np.int32)
    return mv.follow(images, np.tile([front, 80], (cutoff, 1)), np.full(cutoff, distance),
                     {peak: (5., np.array([[68, 80]]))}, 100., np.array([130, 80]),
                     hull, 26, 41, facing)


def test_visible_settling_survives_missing_main_detection():
    result = run_delivery(peak=3)
    assert set(result) == {"settled"}
    assert 32 <= result["settled"]["frame"] <= 36


def test_obscured_rim_requires_synchronized_carry_and_never_proves_landing():
    result = run_delivery(facing=False)
    assert set(result) == {"paired"}
    assert result["paired"]["anchor"] == 20
    assert not run_delivery(facing=False, peak=4)


@pytest.mark.parametrize("options", [dict(front=190), dict(distance=2.)])
def test_reject_unrelated_robot(options):
    assert not run_delivery(**options)


@pytest.mark.parametrize("options", [dict(cutoff=50), dict(fall=True)])
def test_layout_cut_or_rollout_cannot_establish_settling(options):
    assert "settled" not in run_delivery(**options)


def test_reconcile_split_layout_same_visit_alliance_l2_and_controls():
    row = dict(match="m", alliance="blue", tba_teleop=3, timed=[])
    release = dict(baseline=0, extra_times=[], proposals=[])
    motion = dict(baseline=0, extra_times=[95.], official=3, final_30s=0,
                  proposals=[dict(face="blue_EF", track="4", visit_s=98., t=95.)])

    def clip(key, t, face="blue_EF", l2=.7):
        return dict(key=key, file=key, main_l2=.1, corner_l2=l2, separated=dict(t=t),
                    visit=dict(face=face, track=key, t=98., status="attempt"))

    records = [clip("1", 135.), clip("1", 138.), clip("2", 105., "red_EF"),
               clip("3", 115., l2=.2), clip("4", 98.), clip("5", 94.8), clip("6", 161.)]
    periods = SimpleNamespace(teleop_start=20, match_end=160)
    result = bench.combine(row, release, motion, records, periods, ("separated",))
    assert result["extra_times"] == [135.]
    assert result["final_30s"] == 1
    assert [p["overlap"] for p in result["proposals"]] == [False, True, True]
    control = bench.combine(dict(row, tba_teleop=0), release, dict(motion, official=0, extra_times=[]),
                            records[:1], periods, ("separated",))
    assert not control["extra_times"]
    assert len(control["proposals"]) == 1 and not control["proposals"][0]["overlap"]
