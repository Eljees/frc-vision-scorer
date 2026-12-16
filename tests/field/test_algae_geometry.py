"""Unit tests for 2025 REEFSCAPE algae, coral-mark, processor and barge-net geometry."""
import numpy as np

from web.field import algae_geometry as ageo
from web.field.field_model import FieldModel


def test_reef_algae_slots_count_and_alternation():
    field = FieldModel.load("2025-reefscape-welded")
    slots = ageo.reef_algae_slots(field)
    assert len(slots) == 12
    blue = {s.face: s for s in slots if s.alliance == "blue"}
    red = {s.face: s for s in slots if s.alliance == "red"}
    assert set(blue) == {"AB", "CD", "EF", "GH", "IJ", "KL"}
    assert set(red) == {"AB", "CD", "EF", "GH", "IJ", "KL"}
    for d in (blue, red):
        for f in ("AB", "EF", "IJ"):
            assert d[f].level == "high"
            assert np.isclose(d[f].center[2], ageo.REEF_ALGAE_Z_HIGH_M)
        for f in ("CD", "GH", "KL"):
            assert d[f].level == "low"
            assert np.isclose(d[f].center[2], ageo.REEF_ALGAE_Z_LOW_M)
    # 180-degree rotational symmetry across field centre
    L, W = ageo.field_dimensions(field)
    for f in ("AB", "CD", "EF", "GH", "IJ", "KL"):
        bc = blue[f].center
        rc = red[f].center
        assert np.allclose(bc[:2] + rc[:2], [L, W], atol=0.02)
        assert np.isclose(bc[2], rc[2])


def test_coral_marks_and_processors_and_nets():
    field = FieldModel.load("2025-reefscape-welded")
    L, W = ageo.field_dimensions(field)
    marks = ageo.coral_marks(field)
    assert len(marks) == 6
    assert sum(m.alliance == "blue" for m in marks) == 3
    assert sum(m.alliance == "red" for m in marks) == 3
    for m in marks:
        assert m.algae_center[2] > m.coral_center[2] > 0

    procs = ageo.processor_zones(field)
    assert set(procs) == {"blue", "red"}
    assert procs["blue"].receiving_hp_alliance == "red"
    assert procs["red"].receiving_hp_alliance == "blue"
    assert procs["blue"].hp_zone_xy[1] < 0.0
    assert procs["red"].hp_zone_xy[1] > W
    assert 0.0 < procs["blue"].scoring_pose_xy[1] < 2.0
    assert W - 2.0 < procs["red"].scoring_pose_xy[1] < W

    nets = ageo.barge_net_zones(field)
    assert set(nets) == {"blue", "red"}
    # Blue net is far half (y > W/2), Red net is near half (y < W/2)
    assert nets["blue"].y_bounds[0] > W * 0.5
    assert nets["red"].y_bounds[1] < W * 0.5
    assert nets["blue"].z_rim > nets["blue"].z_bottom > 1.8


def test_point_in_reef_hexagon():
    field = FieldModel.load("2025-reefscape-welded")
    centers = ageo.reef_centers(field)
    assert ageo.point_in_reef_hexagon(centers["blue"], centers)
    assert ageo.point_in_reef_hexagon(centers["red"], centers)
    assert not ageo.point_in_reef_hexagon(np.array([8.774, 4.026]), centers)
    assert not ageo.point_in_reef_hexagon(np.array([1.219, 4.026]), centers)
