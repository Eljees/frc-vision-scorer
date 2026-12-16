"""Loaded/empty classifier and L1 evidence gates."""
import numpy as np
import pytest

from scripts import train_l1_possession_2025 as train
from web.field import reef_possession as rp


def test_annotations_are_unique_and_in_bounds():
    labels, partial = train.load_labels(train.Path(train.__file__).with_name("l1_possession_labels.csv"))
    assert partial and all(labels[key] != (-1, -1) for key in partial)
    assert len({key.split("/")[0] for key, _ in labels}) == 11
    assert all(p == (-1, -1) or all(0 <= x < 14 for x in p) for p in labels.values())


def test_point_supervision_and_border_clutter():
    x = np.zeros((4, 14, 14, 2), np.float32)
    x[:, :, :, 0] = 1
    x[:2, 6, 8] = [0, 1]
    x[:, 0, 0] = [0, 1]
    params = train.fit_detector(x, np.array([[6, 8], [6, 8], [-1, -1], [-1, -1]]))
    scores, xy = train.predict(x, params)
    assert scores[:2].min() > scores[2:].max()
    assert xy[0].tolist() == [8, 6]


def visit(scores=None, white=100, l2=.6, **overrides):
    v = dict(t=77.5, start=77, end=78, status="attempt", approach=1, leave=1,
             face="blue_AB", track="8", branch_gain=.05)
    v.update(overrides)
    t = np.arange(76.5, 79, .2)
    scores = np.asarray(scores if scores is not None else [5, 4, 4]+[1]*10)
    return rp.transition(v, t, np.full(len(t), .3), scores, np.tile([8, 7], (len(t), 1)),
                         np.full(len(t), white), l2)


def test_loaded_then_empty_keeps_visit_and_observation_times_separate():
    hit = visit()
    assert hit["t"] == 77.5
    assert max(hit["loaded_s"]) < hit["empty_s"] < hit["t"]


@pytest.mark.parametrize("opts", [
    dict(white=0), dict(l2=.2), dict(approach=0), dict(leave=0), dict(branch_gain=.2),
    dict(scores=[4]+[1]*12), dict(scores=[4]*13), dict(scores=[4]*3+[1]*5+[4]*5),
])
def test_inconclusive_visits(opts):
    assert visit(**opts) is None


def test_preserve_raw_control_proposals_and_deduplicate():
    hit = visit()
    assert not rp.reconcile([hit], [], 0)
    assert not hit["overlap"]
    assert not rp.reconcile([hit], [77.6], 2)
    assert hit["overlap"]
    assert not rp.reconcile([visit(status="already_timed")], [], 1)
    assert rp.reconcile([hit, visit(t=77.7)], [], 2) == [77.5]


def test_cross_event_labels_cover_both_states_and_occlusions():
    jobs = train.external_labels()
    events = {match.split("_")[0] for match in jobs}
    assert len(events) >= 5 and "2025gal" not in events
    for event in events:
        states = {r[5] for match, rows in jobs.items() if match.startswith(event + "_") for r in rows}
        assert states == {"empty", "clear", "partial"}


@pytest.mark.parametrize("row", [
    "2025gal_qm20,12,0,0,20,0,empty,,",
    "2025hop_qm20,12,0,0,20,0,partial,12,192",
    "2025hop_qm20,12,0,0,20,0,empty,12,12",
    "2025hop_qm20,12,0,0,20,0,clear,12,12\n2025hop_qm20,12,0,0,20,1,empty,,",
])
def test_invalid_external_annotation(tmp_path, row):
    path = tmp_path / "labels.csv"
    path.write_text("match,frame,left,top,size,flip,state,x,y\n" + row + "\n")
    with pytest.raises(ValueError):
        train.external_labels(path)


def test_cross_event_crop_frame_and_flip(monkeypatch):
    class Video:
        frame = -1

        def grab(self):
            self.frame += 1
            return self.frame < 3

        def retrieve(self):
            im = np.full((4, 4, 3), self.frame, np.uint8)
            im[1, 1] = 99
            return True, im

        def release(self):
            pass

    monkeypatch.setattr(train.cv2, "VideoCapture", lambda *args: Video())
    crops = train.external_crops(("2025hop_qm12", [
        (1, 1, 1, 2, 1, "partial", (5, 10)),
        (1, 2, 1, 2, 0, "empty", (-1, -1)),
        (2, 1, 1, 2, 0, "clear", (11, 4)),
    ]))
    assert np.shape(crops) == (3, 192, 192, 3)
    assert crops[0][0, -1, 0] == crops[2][0, 0, 0] == 99
    assert [crop[-1, -1, 0] for crop in crops] == [1, 1, 2]


@pytest.mark.parametrize("training,extra", [("galileo", 0), ("clear", 2), ("expanded", 3)])
def test_only_external_training_examples_added(tmp_path, monkeypatch, training, extra):
    monkeypatch.setattr(train, "CACHE", tmp_path)
    matches = ["2025gal_qm1", "2025gal_qm2"]
    labels = {}
    tokens = np.zeros((2, 14, 14, 1), np.float32)
    for i, m in enumerate(matches):
        labels[(m, 1)] = (5, 6)
        labels[(m, 2)] = (-1, -1)
        np.savez(tmp_path / f"{m}.npz", keys=[m, m], frames=[1, 2])
        np.save(tmp_path / f"{m}_tokens.npy", tokens + i)
    monkeypatch.setattr(train, "load_labels", lambda _: (labels, {(matches[0], 1)}))
    np.savez(tmp_path / "external.npz", state=["clear", "empty", "partial"],
             matches=["2025hop_qm1"] * 3, points=[[4, 3], [-1, -1], [6, 5]],
             tokens=np.repeat(np.arange(2, 5)[:, None, None, None], 14, 1).repeat(14, 2))
    calls = []

    def record_fit(x, points):
        calls.append(x[:, 0, 0, 0].tolist())
        return np.zeros(2)

    monkeypatch.setattr(train, "fit_detector", record_fit)
    train.train(matches, training)
    suffix = list(range(2, 2+extra))
    assert calls == [[1, 1] + suffix, [0, 0] + suffix, [0, 0, 1, 1] + suffix]
