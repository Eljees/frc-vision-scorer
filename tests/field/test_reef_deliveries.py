"""Regression cases for the L1 delivery experiment."""
from types import SimpleNamespace

import numpy as np

from scripts.l1_delivery_tracks import bumper_tracks
from web.field import reef_deliveries as d
from web.field import reef_timeline as rt

PERIODS = rt.Periods(0, 15, 18, 150, fps=10)


def visit(t=80, face="blue_AB", **kwargs):
    return dict(dict(t=t, start=t - 0.5, end=t + 0.5, face=face, approach=1.2,
                     leave=1.1, dist=0.1, branch_gain=0.0), **kwargs)


def patch(t=80, face="blue_AB"):
    return dict(t=t, face=face, cam="main", pixels=52, period="teleop")


def baseline(*direct, room=2):
    return dict(timed=list(direct), untimed_teleop=room)


def test_visit_uses_visible_same_alliance_teleop_motion_only():
    face = SimpleNamespace(alliance="blue", center=[0, 0, 0], normal=[1, 0, 0], letters="AB")
    rows = []
    for tid, al, state in [(1, "blue", None), (2, "red", None), (3, "blue", "coasting")]:
        for t in (5, 80, 90, 155):
            for i, x in enumerate([2, 1, 0.65, 0.8, 2]):
                rows.append((10*t + 4*i, tid, al, None, x, 0, state))
    visits = d.attempts(rt.RobotTracks(rows, fps=10), [face], PERIODS, "blue")
    assert [a["t"] for a in visits] == [80.8, 90.8]
    assert all(a["approach"] == a["leave"] == 1.35 and a["track"] == "1" for a in visits)


def test_bumper_links_keep_colours_and_split_after_dropout(monkeypatch):
    monkeypatch.setattr("web.field.calibration.push_from_camera", lambda cal, xy, offset: xy)
    cal = SimpleNamespace(image_to_field=lambda xy, z: xy)
    boxes = np.array([[f, cls, 0.9, x, 0, x + 1, 1] for f in (0, 2, 15)
                      for cls, x in ((3, 1), (3, 1.1), (4, 1))])
    tracks = bumper_tracks(boxes, cal, 10)
    for al in ("blue", "red"):
        assert [tr["f"].tolist() for tr in tracks.tracks.values() if tr["alliance"] == al] == [[0, 2], [15]]


def test_gain_only_on_visible_upper_slots_of_same_face():
    white = np.zeros((100, 4))
    white[50:] = [0.16, 0.5, 0.8, 0.9]
    valid = np.ones_like(white)
    valid[:, 1] = 0
    reads = dict(frames=np.arange(750, 850), slot_keys=["blue_BL2", "blue_AL3", "red_AL4", "blue_CL2"],
                 main__f_in=white, main__valid=valid)
    gain = d.branch_gain(reads, PERIODS, "blue_AB", 80)
    assert gain == 0.16
    assert not d.supplement(baseline(), [visit(branch_gain=gain)], [patch()], [81])["proposals"]


def test_weak_patch_requires_matching_motion_and_can_only_be_used_once():
    for visits in ([], [visit(70)], [visit(face="blue_CD")], [visit(approach=0, leave=0)]):
        assert not d.supplement(baseline(), visits, [patch()], [])["proposals"]
    result = d.supplement(baseline(), [visit()], [patch(79.3), patch(80.8)], [81])
    assert len(result["proposals"]) == len(result["visual"]) == 1
    assert not result["inferred"]


def test_proposals_on_zero_controls_survive_for_audit_only():
    result = d.supplement(baseline(room=0), [visit(), visit(90)], [patch()], [91])
    assert len(result["proposals"]) == 2
    assert not result["visual"] and not result["inferred"]


def test_direct_has_priority_over_nearby_or_duplicate_evidence():
    row = baseline(patch(78))
    result = d.supplement(row, [visit(78), visit(80, "blue_CD")], [patch(78.5)], [81])
    assert result["baseline_with_visit"] == 1
    assert not result["proposals"]
    assert row == baseline(patch(78))


def test_two_point_hint_requires_plateaus_and_no_retraction():
    seconds = np.arange(8) * 0.2 + 80
    for samples in ([40, 40, 42, 42, 42, 40, 40, 40], [40, -1, 42, 42, 42, 42, 42, 42],
                    [40, 40, 43, 43, 43, 43, 43, 43]):
        assert not d.two_point_updates(samples, seconds, PERIODS)
    assert d.two_point_updates([40, 40, 42, 42, 42, 42, 42, 42], seconds, PERIODS) == [80.4]


def test_hint_requires_full_visit_and_stays_separate_from_visual_times():
    for visits in ([], [visit(leave=0)], [visit(start=79.9, end=80.2)], [visit(65)]):
        assert not d.supplement(baseline(), visits, [], [81])["proposals"]
    result = d.supplement(baseline(), [visit(), visit(80.4, "blue_CD")], [], [81, 81.6])
    assert not result["visual"]
    assert [s["t"] for s in result["inferred"]] == [80]
