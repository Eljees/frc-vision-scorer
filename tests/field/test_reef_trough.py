"""L1 has no slots. Exercise visible additions, duplicate views and partial totals."""
from types import SimpleNamespace

import numpy as np

from scripts.reef_scoring_overlay import MatchState
from web.field import reef_timeline as rt
from web.field import reef_trough as l1

PERIODS = rt.Periods(0, 15, 18, 150)


def changes(white):
    t = np.arange(len(white)) / 10
    xy = np.column_stack((np.arange(white.shape[1]), np.zeros(white.shape[1])))
    return [ts for ts, _ in l1.additions(t, white, xy, 25)]


def test_pile_growth_without_counting_by_area_or_reappearance():
    white = np.zeros((400, 300), bool)
    white[:, :20] = True             # static printing
    white[30:, 20:200] = True        # one large, broadside tube
    white[105:, 150:230] = True      # only a sliver of the next one shows
    white[160:180, :] = False        # robot occlusion
    white[230:248, 230:] = True      # passing white object
    assert changes(white) == [3, 10.5]


def test_rolling_same_piece_does_not_increase_count():
    white = np.zeros((400, 200), bool)
    white[30:300, :100] = True
    white[300:, 100:] = True
    assert changes(white) == [3]


def test_clipped_mask_and_banner_and_layout_change():
    face = SimpleNamespace(tag_id=1, center=np.zeros(3), normal=np.array([1, 0, 0]))
    zone = SimpleNamespace(tag_id=1, alliance="blue", letters="CD", corners=np.array(
        [[4, 2], [48, 2], [48, 80], [4, 80]]))
    view = SimpleNamespace(name="corner_left", camera="corner_left", size=(60, 40),
                           reef_cam_for="blue", cam_pos=np.array([1, 0, 0]),
                           project=lambda points, off: (points, np.ones(len(points), bool)),
                           mask_image=lambda: np.indices((40, 60))[1] < 12)
    reads = {"frames": np.arange(100) * 3}
    for i, name in enumerate(("corner_left", "corner_left@endgame")):
        view.name = name
        reader = l1.TroughReader(view, [zone], [face], [], {}, 100)
        xy, _ = reader.regions["blue_CD"]
        assert min(xy[:, 0]) >= 12 and max(xy[:, 1]) < 40
        for n in range(50 * i, 50 * (i + 1)):
            reader.push(n, np.full((40, 60), i, bool))
        reads.update(reader.arrays(100))
    assert not l1.candidates(reads, PERIODS)


def obs(t, face="blue_CD", cam="main", x=100):
    return dict(t=t, period=PERIODS.period_of(t), cam=cam, view=cam, xy=[x, 90],
                pixels=400, step=0.1, face=face)


def totals(auto, tele):
    return {"blue": {"auto": {"trough": auto}, "final": {"trough": tele}},
            "red": {"auto": {"trough": 0}, "final": {"trough": 0}}}


def test_two_cameras_and_overlapping_faces_still_one_piece():
    row = l1.reconcile([obs(120), obs(120.1, "blue_EF", x=108),
                        obs(119.7, cam="corner_left"), obs(120, "blue_IJ", x=320),
                        obs(125)], totals(0, 4))["by_alliance"]["blue"]
    assert [e["t"] for e in row["timed"]] == [119.7, 120, 125]
    assert set(row["timed"][0]["cams"]) == {"main", "corner_left"}
    assert row["untimed_teleop"] == 1 and not row["clean"]


def test_excess_in_one_period_does_not_drop_the_other():
    row = l1.reconcile([obs(4), obs(12), obs(120)], totals(1, 2))["by_alliance"]["blue"]
    assert [e["t"] for e in row["timed"]] == [120]
    assert row["untimed_auto"] == row["untimed_teleop"] == 1
    assert not l1.reconcile([obs(90)], totals(0, 0))["by_alliance"]["blue"]["timed"]


def test_overlay_only_adds_the_missing_balance():
    state = MatchState.__new__(MatchState)
    state.gt = {"reef": totals(2, 3)}
    state.periods = PERIODS
    state.timed = state.events = [dict(alliance="blue", level="L1", t=t,
                                       period=PERIODS.period_of(t), points=points)
                                  for t, points in [(7, 3), (130, 2)]]
    assert [state.l1_count("blue", t) for t in (10, 20, 140, 150)] == [1, 2, 3, 5]
    assert [state.points_at("blue", t) for t in (10, 20, 140, 150)] == [3, 6, 8, 12]


def test_closeup_confirmation_and_budget_are_separate():
    close = dict(obs(101, cam="corner_left"), needs_main=True)
    row = l1.reconcile([close], totals(0, 1))["by_alliance"]["blue"]
    assert row["steps_teleop"] == 1 and row["candidates_teleop"] == 0
    assert not row["timed"] and not row["clean"]
    row = l1.reconcile([close, obs(101.2), obs(115)], totals(0, 1))["by_alliance"]["blue"]
    assert row["candidates_teleop"] == 2
    assert [s["t"] for s in row["timed"]] == [101]


def test_stress_selection_includes_zero_teleop_controls():
    from scripts.eval_l1_2025 import stress_cases

    def case(branches, tele):
        return {"reef": {"red": {"final": {"branches": {"L2": "A" * branches}, "trough": tele}}}}

    gt = {"full": case(36, 10), "control": case(36, 0), "partial": case(35, 15), "few": case(36, 2)}
    assert stress_cases(gt) == [("full", "red"), ("control", "red")]
