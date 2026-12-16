"""Unit tests for REEF-staged ALGAE tracking and floor CORAL/ALGAE tracking."""
import numpy as np

from web.field import algae_geometry as ageo
from web.field import reef_algae_tracker as rat
from web.field.field_model import FieldModel


def test_score_algae_mask_separates_turquoise_from_blue_and_white():
    img = np.zeros((30, 90, 3), np.uint8)
    # Turquoise ALGAE (OpenCV HSV H~90, S~180, V~220 -> BGR ~ (200, 210, 50))
    img[:, 0:30] = (200, 210, 50)
    # Blue bumper (H~115 -> BGR ~ (220, 70, 30))
    img[:, 30:60] = (220, 70, 30)
    # White CORAL (BGR ~ (240, 240, 240))
    img[:, 60:90] = (240, 240, 240)
    m = rat.score_algae_mask(img)
    assert m[:, 0:30].all()
    assert not m[:, 30:60].any()
    assert not m[:, 60:90].any()


def test_solve_reef_algae_removals_monotonic():
    field = FieldModel.load("2025-reefscape-welded")
    slots = ageo.reef_algae_slots(field)
    t = np.linspace(0.0, 150.0, 1501)
    scores = np.full((len(t), 12), 0.75, np.float32)
    weights = np.full((len(t), 12), 1.0, np.float32)

    # Slot 0 removed at t=40.0 s; slot 3 briefly occluded at 60..62 s (stays present);
    # slot 5 removed at t=95.0 s
    scores[t >= 40.0, 0] = 0.03
    scores[(t >= 60.0) & (t <= 62.0), 3] = 0.02
    scores[t >= 95.0, 5] = 0.04

    events, present = rat.solve_reef_algae_removals(t, scores, weights, slots)
    assert len(events) == 12
    assert events[0].removed and abs(events[0].t_removed - 40.0) <= 0.3
    assert events[0].conf > 0.8
    assert not events[3].removed
    assert events[5].removed and abs(events[5].t_removed - 95.0) <= 0.3
    assert present[0, 0] and not present[-1, 0]
    assert present[-1, 3]
    assert not present[-1, 5]
