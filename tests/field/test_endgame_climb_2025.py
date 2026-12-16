"""Unit tests for 2025 REEFSCAPE endgame climb/attempt/park classification."""
import numpy as np

from web.field import algae_geometry as ageo
from web.field import endgame_climb_2025 as ec
from web.field.field_model import FieldModel


def test_cage_slots_and_barge_zones_geometry():
    field = FieldModel.load("2025-reefscape-welded")
    cages = ageo.cage_slots(field)
    assert len(cages) == 6
    by_k = {c.key: c for c in cages}
    assert set(by_k) == {"B0", "B1", "B2", "R0", "R1", "R2"}
    L, W = ageo.field_dimensions(field)
    for k in range(3):
        assert np.isclose(by_k[f"B{k}"].xy[0], L * 0.5)
        assert np.isclose(by_k[f"R{k}"].xy[0], L * 0.5)
        assert np.isclose(by_k[f"B{k}"].xy[1] + by_k[f"R{k}"].xy[1], W, atol=1e-3)

    bz = ageo.barge_zones(field)
    assert bz["red"].contains_robot(by_k["R1"].xy)
    assert not bz["red"].contains_robot(np.array([4.5, 4.0]))
    assert bz["blue"].contains_robot(by_k["B1"].xy)


def test_exclusive_cage_assignment_and_attempt_vs_park():
    field = FieldModel.load("2025-reefscape-welded")
    cages = {c.key: c for c in ageo.cage_slots(field)}
    ts = np.linspace(130.0, 152.0, 111)

    # Scenario mirroring real 2025hop matches:
    # Red 5985: DeepCage on R0 (tilted 50 deg)
    # Red 10224: Parked on R2 (tilted 35 deg -> climb_attempted_failed!)
    # Red 2706: Parked right next to 5985 (R0 already claimed! R1 untouched -> intentional_park!)
    # Blue 2080: None, stayed at Blue REEF (no_attempt!)
    # Blue 2470: Parked, aligned to B0 which tilted 38 deg -> climb_attempted_failed!
    # Blue 7421: Parked at B1 which stayed vertical (4 deg) -> intentional_park!
    def _track(al, xy):
        return {"alliance": al, "t": ts, "xy": np.tile(xy, (len(ts), 1)), "trust": np.ones_like(ts)}

    tracks = {
        "5985": _track("red", cages["R0"].xy + [0.2, 0.0]),
        "10224": _track("red", cages["R2"].xy + [0.1, 0.0]),
        "2706": _track("red", cages["R0"].xy + [-0.55, 0.15]),
        "2080": _track("blue", np.array([4.5, 4.0])),
        "2470": _track("blue", cages["B0"].xy + [-0.2, 0.0]),
        "7421": _track("blue", cages["B1"].xy + [-0.3, 0.0]),
    }

    def _cs(key, eng, score, tilt):
        c = cages[key]
        return ec.CageSummary(
            key=key, alliance=c.alliance, index=c.index,
            xy=(float(c.xy[0]), float(c.xy[1])),
            engaged=eng, engaged_score=score, t_engage=142.0 if eng else None,
            max_tilt_deg=tilt, p90_tilt_deg=tilt * 0.9, max_shift_px=20.0 if eng else 2.0,
            rest_occ_start=0.45, rest_occ_min=0.10 if eng else 0.42, rest_occ_end=0.10 if eng else 0.43,
            max_wing_occ=0.12 if eng else 0.01, mean_motion=0.05 if eng else 0.005,
            peak_motion=0.12 if eng else 0.01,
        )

    cs_map = {
        "R0": _cs("R0", True, 0.92, 50.0),
        "R1": _cs("R1", False, 0.04, 3.0),
        "R2": _cs("R2", True, 0.80, 35.0),
        "B0": _cs("B0", True, 0.82, 38.0),
        "B1": _cs("B1", False, 0.05, 4.0),
        "B2": _cs("B2", False, 0.02, 2.0),
    }

    gt_reef = {
        "red": {"endgame": ["DeepCage", "Parked", "Parked"]},
        "blue": {"endgame": ["None", "Parked", "Parked"]},
    }
    teams = {"red": ["frc5985", "frc10224", "frc2706"], "blue": ["frc2080", "frc2470", "frc7421"]}
    res = {r.team: r for r in ec.solve_endgame_climbs(field, gt_reef, teams, cs_map, team_tracks=tracks)}

    assert res["5985"].classification == "climb_success" and res["5985"].cage == "R0"
    assert res["10224"].classification == "climb_attempted_failed" and res["10224"].cage == "R2"
    assert res["2706"].classification == "intentional_park" and res["2706"].cage is None
    assert res["2080"].classification == "no_attempt"
    assert res["2470"].classification == "climb_attempted_failed" and res["2470"].cage == "B0"
    assert res["7421"].classification == "intentional_park"
