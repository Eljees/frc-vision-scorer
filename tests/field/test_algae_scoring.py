"""Unit tests for 2025 REEFSCAPE processor & barge net algae scoring."""
import numpy as np

from web.field import algae_scoring as asc
from web.field.field_model import FieldModel


def test_processor_episode_segmentation_and_tba_reconciliation():
    # Minimal synthetic view stub
    class _StubView:
        name = "main"
        size = (1920, 723)
        cam_pos = np.array([8.774, -6.0, 4.5])
        xform = None
        reef_cam_for = None

        def project(self, pts):
            pts = np.asarray(pts, float)
            uv = np.column_stack([pts[:, 0] * 100.0 + 50.0, 600.0 - pts[:, 1] * 60.0 - pts[:, 2] * 30.0])
            return uv, np.ones(len(pts), bool)

        def mask_image(self):
            return np.zeros((723, 1920), bool)

    field = FieldModel.load("2025-reefscape-welded")
    mon = asc.ProcessorMonitor(field, _StubView())
    ts = np.linspace(0.0, 120.0, 1201)
    mon.times = ts.tolist()
    # Two strong Red processor episodes (t=40..43s, t=75..78s) + 1 weak drive-by (t=95..95.6s)
    red_o = np.zeros_like(ts)
    red_c = np.zeros_like(ts)
    red_o[(ts >= 40.0) & (ts <= 43.0)] = 0.30
    red_c[(ts >= 40.5) & (ts <= 44.0)] = 0.14
    red_o[(ts >= 75.0) & (ts <= 78.0)] = 0.28
    red_c[(ts >= 75.5) & (ts <= 79.0)] = 0.12
    red_o[(ts >= 95.0) & (ts <= 95.6)] = 0.10
    mon.open_vals["red"] = red_o.tolist()
    mon.chute_vals["red"] = red_c.tolist()
    mon.open_vals["blue"] = np.zeros_like(ts).tolist()
    mon.chute_vals["blue"] = np.zeros_like(ts).tolist()

    # Fake robot track for team 5985 at Red Processor during both real scores
    fake_tracks = {
        "5985": {
            "alliance": "red",
            "t": ts,
            "xy": np.tile(mon.procs["red"].scoring_pose_xy, (len(ts), 1)),
            "trust": np.ones_like(ts),
        }
    }
    res = mon.solve(team_tracks=fake_tracks, tba_counts={"red": 2, "blue": 0})
    counted_red = [e for e in res["red"] if e.counted]
    assert len(counted_red) == 2
    assert abs(counted_red[0].t - 40.0) <= 0.5
    assert abs(counted_red[1].t - 75.0) <= 0.5
    assert counted_red[0].team == "5985"
    assert counted_red[1].team == "5985"
    assert len([e for e in res["blue"] if e.counted]) == 0
