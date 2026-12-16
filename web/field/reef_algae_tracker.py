"""2025 REEFSCAPE: tracking the 12 staged REEF ALGAE (presence, removal timing, dealgae scorer).

At match start, 6 turquoise ALGAE sit on each REEF (one per face, alternating
HIGH on A/B, E/F, I/J and LOW on C/D, G/H, K/L). Robots remove ("dealgae")
them to clear branches or score in the PROCESSOR / BARGE NET.

Pipeline mirrors ``reef_reader.py`` + ``reef_timeline.py``:
  1. Project each of the 12 ``ReefAlgaeSlot`` spheres into each camera ``View``
     (main + both REEF cams, including endgame narrowed REEF cams via ``xform``).
  2. Down-weight / exclude pixels shared with nearer ALGAE slots so a front
     ball never leaks into a back slot's read.
  3. Read per-frame turquoise fraction at 10 Hz across views, flag robot
     occlusions from replay tracks, and fuse across views.
  4. Solve a monotonic ``present (1) -> removed (0)`` change point per slot
     (every slot starts present at ``auto_start``), yielding exact removal time,
     confidence, per-frame presence state, and robot dealgae attribution.

Pure NumPy/OpenCV; no video I/O.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Optional, Sequence

import cv2
import numpy as np

from web.field import algae_geometry as ageo
from web.field import reef_geometry as rgeo
from web.field import reef_reader as rr
from web.field import reef_timeline as rt

# Turquoise ALGAE HSV + BGR gate (rejects blue bumpers H~110 and grey carpet)
ALGAE_H_LO = 79
ALGAE_H_HI = 101
ALGAE_S_MIN = 62
ALGAE_V_MIN = 90
ALGAE_GR_MIN = 15       # G - R >= 15 (turquoise has strong G and B, weak R)
ALGAE_BR_MIN = 12       # B - R >= 12

# Slot geometry & validity
SPHERE_READ_SCALE = 0.82        # slightly eroded sphere limb to avoid edge spill
NEAR_OVERLAP_WEIGHT = 0.05      # weight of pixels behind a nearer staged ALGAE
FAR_OVERLAP_WEIGHT = 0.60       # weight of pixels in front of a farther staged ALGAE
MIN_READ_PIXELS = 40            # minimum effective pixels to trust a slot read
MIN_UNOCCLUDED_FRAC = 0.25      # minimum non-banner fraction
REEF_CAM_PREF = 2.0
REEF_CAM_HEADON = 0.45
BACK_HIGH_VALID = 0.55          # back-face HIGH algae peeks cleanly over the REEF
BACK_LOW_VALID = 0.15           # back-face LOW algae is mostly hidden behind the base
FACING_FRONT = 0.15

# Change-point solver (present=1 -> removed=0)
LLR_CENTER = 0.26               # turquoise fraction separating present vs removed
LLR_SCALE = 0.10
LLR_CAP = 2.5
WEIGHT_CAP = 2.5
REMOVAL_MIN_GAIN = 4.0          # minimum LLR gain over "stays present" to call removed
REMOVAL_POST_MAX = 0.22         # median score after removal must be below this
REMOVAL_PRE_MIN = 0.25          # median score before removal (when visible)
GUARD_S = 2.0
SIDE_S = 6.0
SIDE_MIN = 4
MARGIN_SCALE = 4.0

# Dealgae robot attribution
DEALGAE_WIN_BEFORE_S = 3.0
DEALGAE_WIN_AFTER_S = 1.2
DEALGAE_POSE_D_M = 0.70
DEALGAE_MAX_DIST_M = 1.85


def score_algae_mask(bgr: np.ndarray) -> np.ndarray:
    """Boolean (H, W) mask of turquoise ALGAE pixels in a BGR image."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    return (
        (h >= ALGAE_H_LO) & (h <= ALGAE_H_HI)
        & (s >= ALGAE_S_MIN) & (v >= ALGAE_V_MIN)
        & ((g - r) >= ALGAE_GR_MIN) & ((b - r) >= ALGAE_BR_MIN)
    )


@dataclass
class AlgaeSlotGeom:
    """One staged REEF ALGAE slot as projected into one camera ``View``."""
    idx: int
    key: str
    view: str
    facing: float
    depth: float
    poly: np.ndarray          # (K, 2) limb polygon in panel pixels
    x0: int
    y0: int
    x1: int
    y1: int
    core: np.ndarray          # bool ROI
    weight: np.ndarray        # float32 ROI (down-weighted where a nearer slot overlaps)
    area: float
    eff_area: float
    valid: float              # static validity in [0, 1]

    @property
    def wsum(self) -> float:
        return float(self.weight.sum())


def build_reef_algae_geometry(view: rr.View, slots: Sequence[ageo.ReefAlgaeSlot]) -> list[AlgaeSlotGeom]:
    """Build per-slot projected masks and depth-aware overlap weights for ``view``."""
    w, h = view.size
    banner = view.mask_image()
    cam_pos = np.asarray(view.cam_pos, float)

    # 1) Project all 12 slots that fall inside this camera
    raw = []
    for idx, sl in enumerate(slots):
        if view.reef_cam_for and sl.alliance != view.reef_cam_for:
            continue
        pts3 = sl.sphere_outline(cam_pos, n=16, radius_scale=SPHERE_READ_SCALE)
        uv, ok = view.project(pts3)
        if not ok.all():
            continue
        x0 = max(0, int(np.floor(uv[:, 0].min())))
        y0 = max(0, int(np.floor(uv[:, 1].min())))
        x1 = min(w, int(np.ceil(uv[:, 0].max())) + 1)
        y1 = min(h, int(np.ceil(uv[:, 1].max())) + 1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        poly_local = np.round((uv - [x0, y0]) * 16).astype(np.int32)
        cv2.fillPoly(mask, [poly_local], 1, lineType=cv2.LINE_8, shift=4)
        core = mask.astype(bool)
        raw_area = float(core.sum())
        if raw_area < MIN_READ_PIXELS:
            continue
        unmasked = core & ~banner[y0:y1, x0:x1]
        if unmasked.sum() / raw_area < MIN_UNOCCLUDED_FRAC:
            continue
        fac = rgeo.facing(sl, cam_pos)
        depth = float(np.linalg.norm(sl.center - cam_pos))
        raw.append((idx, sl, uv, x0, y0, x1, y1, unmasked, fac, depth))

    if not raw:
        return []

    # 2) Track minimum depth covering every pixel (front-to-back occlusion awareness)
    min_depth = np.full((h, w), np.inf, np.float32)
    count_map = np.zeros((h, w), np.int16)
    for _, _, _, x0, y0, x1, y1, core, _, depth in raw:
        sub_d = min_depth[y0:y1, x0:x1]
        sub_d[core] = np.minimum(sub_d[core], depth)
        count_map[y0:y1, x0:x1][core] += 1

    # 3) Build weighted geometry per slot
    out: list[AlgaeSlotGeom] = []
    for idx, sl, uv, x0, y0, x1, y1, core, fac, depth in raw:
        sub_d = min_depth[y0:y1, x0:x1]
        sub_c = count_map[y0:y1, x0:x1]
        behind_nearer = core & (sub_d < depth - 0.15)
        in_front_shared = core & (sub_c > 1) & ~behind_nearer
        wt = np.zeros(core.shape, np.float32)
        wt[core] = 1.0
        wt[in_front_shared] = FAR_OVERLAP_WEIGHT
        wt[behind_nearer] = NEAR_OVERLAP_WEIGHT

        eff = float(wt.sum())
        if eff < MIN_READ_PIXELS:
            continue

        # Static validity: front faces high, back HIGH faces moderate, back LOW faces low
        if fac >= FACING_FRONT:
            base_v = 0.55 + 0.45 * min(1.0, (fac - FACING_FRONT) / (1.0 - FACING_FRONT))
        elif sl.level == "high":
            base_v = BACK_HIGH_VALID
        else:
            base_v = BACK_LOW_VALID

        eff_frac = min(1.0, eff / max(1.0, float(core.sum())))
        size_factor = min(1.0, eff / 250.0)
        valid = float(base_v * eff_frac * size_factor)
        if view.reef_cam_for == sl.alliance and fac >= REEF_CAM_HEADON:
            valid = min(1.5, valid * REEF_CAM_PREF)

        out.append(AlgaeSlotGeom(
            idx=idx,
            key=sl.key,
            view=view.name,
            facing=float(fac),
            depth=depth,
            poly=uv.astype(np.float32),
            x0=x0, y0=y0, x1=x1, y1=y1,
            core=core,
            weight=wt,
            area=float(core.sum()),
            eff_area=eff,
            valid=valid,
        ))
    return out


def read_reef_algae_frame(algae_mask: np.ndarray, geoms: Sequence[AlgaeSlotGeom],
                          n_slots: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Read turquoise fraction (score) and static validity (weight) for all slots."""
    scores = np.full(n_slots, np.nan, np.float32)
    weights = np.zeros(n_slots, np.float32)
    for g in geoms:
        sub = algae_mask[g.y0:g.y1, g.x0:g.x1]
        wsum = g.wsum
        if wsum <= 1e-6:
            continue
        scores[g.idx] = float((sub * g.weight).sum() / wsum)
        weights[g.idx] = float(g.valid)
    return scores, weights


def fuse_reef_algae_reads(per_cam_scores: Mapping[str, np.ndarray],
                          per_cam_weights: Mapping[str, np.ndarray],
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Weighted average of per-camera reads ``(T, 12)`` -> ``(score, weight)``."""
    cams = list(per_cam_scores.keys())
    if not cams:
        return np.zeros((0, 12), np.float32), np.zeros((0, 12), np.float32)
    shape = per_cam_scores[cams[0]].shape
    num = np.zeros(shape, np.float64)
    den = np.zeros(shape, np.float64)
    for c in cams:
        s = np.asarray(per_cam_scores[c], np.float64)
        w = np.asarray(per_cam_weights[c], np.float64)
        ok = np.isfinite(s) & (w > 0)
        num += np.where(ok, s * w, 0.0)
        den += np.where(ok, w, 0.0)
    fused_s = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)
    fused_w = np.minimum(den, WEIGHT_CAP).astype(np.float32)
    return fused_s, fused_w


def _llr_present(score: np.ndarray) -> np.ndarray:
    s = np.asarray(score, float)
    return np.clip((np.nan_to_num(s, nan=LLR_CENTER) - LLR_CENTER) / LLR_SCALE, -LLR_CAP, LLR_CAP)


@dataclass
class ReefAlgaeEvent:
    slot: str
    alliance: str
    face: str
    level: str                 # "high" or "low"
    removed: bool
    t_removed: Optional[float]
    frame: Optional[int]
    clock: Optional[str]
    period: Optional[str]
    conf: float
    pre_score: float
    post_score: float
    team: Optional[str] = None
    attr_conf: float = 0.0
    attr_dist_m: Optional[float] = None
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def solve_reef_algae_removals(
    t: np.ndarray,
    scores: np.ndarray,
    weights: np.ndarray,
    slots: Sequence[ageo.ReefAlgaeSlot],
    periods: Optional[rt.Periods] = None,
    fps: float = 30000 / 1001,
) -> tuple[list[ReefAlgaeEvent], np.ndarray]:
    """Solve ``present (1) -> removed (0)`` for all 12 staged REEF ALGAE slots.

    Returns ``(events, present_mask)`` where ``present_mask`` is ``(T, 12)`` bool.
    """
    t = np.asarray(t, float)
    T = len(t)
    n_slots = len(slots)
    present = np.ones((T, n_slots), bool)
    events: list[ReefAlgaeEvent] = []

    lo = periods.auto_start if periods is not None else float(t[0]) if T else 0.0
    hi = (periods.match_end + 1.0) if periods is not None else (float(t[-1]) if T else 0.0)
    cand = np.nonzero((t >= lo) & (t <= hi))[0]

    for idx, sl in enumerate(slots):
        s = np.asarray(scores[:, idx], float)
        w = np.asarray(weights[:, idx], float)
        ok = np.isfinite(s) & (w > 0.05)

        if not len(cand) or ok[cand].sum() < 6:
            events.append(ReefAlgaeEvent(
                slot=sl.key, alliance=sl.alliance, face=sl.face, level=sl.level,
                removed=False, t_removed=None, frame=None, clock=None, period=None,
                conf=0.0, pre_score=float(np.nanmedian(s[ok])) if ok.any() else 0.0,
                post_score=float(np.nanmedian(s[ok])) if ok.any() else 0.0,
                note="unseen",
            ))
            continue

        # Evidence x[i] > 0 favours PRESENT; < 0 favours REMOVED
        x = np.where(ok, w * _llr_present(s), 0.0)
        # Gain of transitioning present -> removed at sample i (vs staying present):
        # changing [i..end] from present to removed changes log-likelihood by -2 * sum(x[i:end])
        # (equivalently suffix sum of -x[i:end], restricted up to hi)
        hi_end = int(np.searchsorted(t, hi, side="right"))
        neg_x = np.zeros_like(x)
        neg_x[:hi_end] = -x[:hi_end]
        suffix = np.concatenate([np.cumsum(neg_x[::-1])[::-1], [0.0]])
        gains = suffix[cand]
        best_k = int(np.argmax(gains))
        best_i = int(cand[best_k])
        best_gain = float(gains[best_k])

        pre_ok = ok & (t >= lo - 3.0) & (t < t[best_i])
        post_ok = ok & (t >= t[best_i]) & (t <= hi)
        pre_med = float(np.nanmedian(s[pre_ok])) if pre_ok.any() else float(np.nanmedian(s[ok]))
        post_med = float(np.nanmedian(s[post_ok])) if post_ok.any() else float(np.nanmedian(s[ok]))

        removed = (
            best_gain >= REMOVAL_MIN_GAIN
            and post_med <= REMOVAL_POST_MAX
            and (pre_med >= REMOVAL_PRE_MIN or pre_ok.sum() < 3)
        )

        if removed:
            tc = float(t[best_i])
            far = np.abs(t[cand] - tc) > GUARD_S
            alts = list(gains[far]) + [0.0]
            margin = max(0.0, best_gain - float(max(alts)))
            n_pre = int((ok & (t >= tc - SIDE_S) & (t < tc)).sum())
            n_post = int((ok & (t >= tc) & (t <= tc + SIDE_S)).sum())
            conf = float((1.0 - np.exp(-margin / MARGIN_SCALE))
                         * min(1.0, max(n_pre, 1) / SIDE_MIN)
                         * min(1.0, n_post / SIDE_MIN))
            present[best_i:, idx] = False
            frame = int(round(tc * fps))
            clock = periods.clock(tc) if periods is not None else None
            period = periods.period_of(tc) if periods is not None else None
            events.append(ReefAlgaeEvent(
                slot=sl.key, alliance=sl.alliance, face=sl.face, level=sl.level,
                removed=True, t_removed=round(tc, 2), frame=frame,
                clock=clock, period=period, conf=round(conf, 3),
                pre_score=round(pre_med, 3), post_score=round(post_med, 3),
            ))
        else:
            events.append(ReefAlgaeEvent(
                slot=sl.key, alliance=sl.alliance, face=sl.face, level=sl.level,
                removed=False, t_removed=None, frame=None, clock=None, period=None,
                conf=0.0, pre_score=round(pre_med, 3), post_score=round(post_med, 3),
                note="still_present",
            ))

    return events, present


def attribute_reef_algae_removals(
    events: Sequence[ReefAlgaeEvent],
    slots: Sequence[ageo.ReefAlgaeSlot],
    team_tracks,
) -> None:
    """Attribute each removed REEF ALGAE to the robot closest to that face around ``t_removed``.

    ``team_tracks`` is a ``web.field.reef_attribution.TeamTracks`` instance (with
    ``.teams[team] = {"t", "xy", "trust", "alliance"}``). Modifies ``events`` in place.
    """
    if team_tracks is None:
        return
    teams_map = getattr(team_tracks, "teams", team_tracks) or {}
    by_key = {sl.key: sl for sl in slots}
    for ev in events:
        if not ev.removed or ev.t_removed is None:
            continue
        sl = by_key.get(ev.slot)
        if sl is None:
            continue
        pose = sl.center[:2] + sl.normal[:2] * DEALGAE_POSE_D_M
        t0 = ev.t_removed - DEALGAE_WIN_BEFORE_S
        t1 = ev.t_removed + DEALGAE_WIN_AFTER_S

        scored: list[tuple[float, str, float]] = []
        for team, tr in teams_map.items():
            if tr.get("alliance") != ev.alliance:
                continue
            ts = np.asarray(tr["t"], float)
            xy = np.asarray(tr["xy"], float)
            trust = np.asarray(tr["trust"], float)
            sel = (ts >= t0) & (ts <= t1) & (trust > 0.15)
            if not sel.any():
                continue
            d = np.linalg.norm(xy[sel] - pose[None, :], axis=1)
            dt_err = np.abs(ts[sel] - ev.t_removed)
            w_s = trust[sel] * np.exp(-0.5 * (d / 0.65) ** 2 - 0.5 * (dt_err / 1.5) ** 2)
            best_w = float(w_s.max())
            min_d = float(d.min())
            if min_d <= DEALGAE_MAX_DIST_M:
                scored.append((best_w, str(team), min_d))

        if not scored:
            continue
        scored.sort(key=lambda r: -r[0])
        total = sum(r[0] for r in scored) + 0.08
        best_w, best_team, best_d = scored[0]
        ev.team = best_team
        ev.attr_conf = round(float(best_w / total), 3)
        ev.attr_dist_m = round(best_d, 2)
