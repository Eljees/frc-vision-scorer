"""Motion evidence for L1. Pixel distances below use 100 px per metre."""
import cv2
import numpy as np
import pytest

from web.field import reef_releases as rr


def sequence(side=1, drop=False):
    images = np.zeros((80, 100, 160, 3), np.uint8)
    images[:, 12:24, 35:55] = 240  # a stationary branch
    for f in range(35, 50):
        x = 80 + side * min(4, (f-35)*4 - 28)
        y = 50 - (max(0, 7 - (f-35))*3 if drop else 0)
        cv2.rectangle(images[f], (x-8, y-5), (x+8, y+5), (220, 230, 240), -1)
    return rr.components(images, 100)


def detect(blobs, side=1, front=None):
    if front is None:
        front = np.tile([80 - side * 16, 50], (80, 1))
    return rr.motion(blobs, front, np.zeros(80), 100, [80, 50], side)


@pytest.mark.parametrize("side", [1, -1])
def test_transfer_and_drop(side):
    for drop in (False, True):
        blobs = sequence(side, drop)
        assert len(blobs) == 15
        hit = detect(blobs, side)
        assert hit["kind"] == ("drop" if drop else "transfer")
        assert hit["start_frame"] == 35
        assert 40 <= hit["rim_frame"] <= 49
        assert hit["support"] >= 5


def test_carrying_without_separation_and_disappearance():
    blobs = sequence()
    front = np.tile([52, 50], (80, 1))
    front[35:50] = blobs[:, 1:3]
    assert detect(blobs, front=front) is None
    assert detect(blobs[:4]) is None
    assert detect(blobs[:0]) is None
    assert detect(blobs, side=-1) is None


@pytest.mark.parametrize("step", [(-5, 0), (0, -5), (0, 5)])
def test_veto_retraction_lift_or_fall_to_carpet(step):
    blobs = sequence()
    follow = [[49+i, 84+step[0]*i, 50+step[1]*i, 150] for i in range(1, 10)]
    assert detect(np.vstack([blobs, follow])) is None


def test_extras_exclude_timed_other_camera_and_duplicate_release():
    row = dict(timed=[dict(period="teleop", t=81)], untimed_teleop=2)
    hits = [dict(t=t, start_s=t-.2, last_s=t+.3, visit_status="attempt") for t in (80, 90, 90.2)]
    assert rr.reconcile(row, hits) == [hits[1]]
    assert [h["overlap"] for h in hits] == [True, False, True]
    assert rr.reconcile(dict(row, untimed_teleop=0), hits) == []


def test_lost_at_contact_and_preexisting_endpoint_are_ambiguous():
    blobs = sequence()
    assert detect(blobs[:8]) is None
    static = [[f, 84, 50, 150] for f in range(25, 35)]
    assert detect(np.vstack([static, blobs])) is None
