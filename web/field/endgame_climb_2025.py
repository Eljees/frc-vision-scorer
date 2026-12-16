"""2025 REEFSCAPE endgame climbing analysis (barge camera + robot tracks + TBA outcome).

TBA tells us each robot's official endgame result (``DeepCage``, ``ShallowCage``,
``Parked``, or ``None``), but cannot distinguish WHY a robot ended up ``Parked``
(or ``None``). This module fuses:

  1. **Calibrated endgame barge camera** (the 3-panel bottom-centre close-up
     active during the last ~20 s of the match):
       - Monitors all 6 hanging CAGES (``B0..B2``, ``R0..R2``) strictly above
         flat-carpet bumper height (``z >= 0.26 m``) to detect cage engagement:
         **cage tilt angle**, **lateral displacement from the hanging plumb
         line**, **vertical rest-silhouette drop**, and **cage swing motion**.
       - Tracks robot bumper elevation in the barge camera (via optional 2-D
         bumper detections) to spot partial lifts off the carpet even when a
         robot drops back down before the buzzer.
  2. **Robot field trajectories** (``reef_attribution.TeamTracks`` + optional
     barge-camera projected detections when ``main`` is occluded by the truss):
       - When each robot entered its BARGE ZONE, how long it dwelled there, and
         how closely it aligned to a cage.
       - **Exclusive 1-to-1 robot <-> cage assignment** per alliance: TBA
         confirmed climbers claim their cages FIRST, so a parked robot sitting
         beside a climbing teammate never falsely inherits its teammate's
         tilted cage.
  3. **TBA official endgame outcome** (hard constraint):
       - ``DeepCage`` / ``ShallowCage`` -> ``climb_success`` (with cage, start/engage
         time, climb duration, max tilt & lift).
       - ``Parked`` -> ``climb_attempted_failed`` vs ``intentional_park``.
       - ``None`` -> ``no_attempt`` (or ``climb_attempted_failed`` if the robot
         strongly engaged an unclaimed cage and rolled/fell out of the barge zone).

Pure NumPy/OpenCV; no video I/O here (``scripts/endgame_climb_2025.py`` drives it).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Mapping, Optional, Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from web.field import algae_geometry as ageo
from web.field import reef_reader as rr
from web.field import reef_timeline as rt


@dataclass
class EndgameClimbConfig:
    # Endgame window relative to match_end
    pre_endgame_s: float = 25.0          # start checking barge approaches 25 s before buzzer
    post_buzzer_s: float = 3.0           # FRC §6.5 assessment window (3 s after 0:00)

    # Cage visual monitoring in barge camera (above flat bumper height z >= 0.26 m!)
    cage_z_min_m: float = 0.26           # excludes flat carpet robot bumpers (~0.03..0.20 m)
    cage_rest_pad_xy_m: float = 0.04
    cage_swing_x_m: float = 0.62         # tilted cage swings outward along ±x
    cage_swing_y_m: float = 0.24         # tight along y to avoid neighbouring cage (1.09 m apart)
    cage_swing_z_max_m: float = 1.18

    # Cage engagement thresholds
    tilt_engaged_deg: float = 15.0       # resting vertical cage < 8 deg; grabbed cage 20-80 deg
    shift_engaged_px: float = 11.0       # lateral shift of cage steel from vertical plumb line
    swing_occ_engaged: float = 0.055     # alliance steel pixels in tilted wing zones above bumpers
    rest_drop_thresh: float = 0.14       # drop in rest-box occupancy from untouched vertical state
    motion_engaged: float = 0.045        # sustained motion in cage envelope

    # Robot <-> cage assignment & attempt classification
    cage_assign_max_m: float = 1.15      # max distance from robot centre to cage centre
    cage_tight_align_m: float = 0.72     # closely lined up on a cage
    cage_min_dwell_s: float = 2.0        # minimum dwell aligned at a cage for an attempt
    attempt_thresh_parked: float = 0.45  # attempt_score >= this -> climb_attempted_failed
    attempt_thresh_none: float = 0.62    # stricter bar if TBA says None (must clearly engage cage)
    bumper_lift_px_min: float = 9.0      # bumper bottom rising >= 9 px in barge cam = lift


def score_cage_steel_mask(bgr: np.ndarray, alliance: str) -> np.ndarray:
    """Boolean (H, W) mask of painted red or blue steel CAGE pipes in BGR."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    if alliance == "red":
        # Bright saturated red steel (rejects grey carpet, pink robot metal, orange/yellow)
        return ((h <= 9) | (h >= 170)) & (s >= 95) & (v >= 85) & ((r - g) >= 45) & ((r - b) >= 40)
    # Bright saturated blue steel (rejects turquoise ALGAE H~90 and grey carpet)
    return (h >= 102) & (h <= 128) & (s >= 85) & (v >= 70) & ((b - r) >= 35) & ((b - g) >= 12)


def _hull_mask(view: rr.View, pts3: np.ndarray, shape_hw: tuple, pad_px: int = 0) -> tuple[np.ndarray, Optional[np.ndarray]]:
    h, w = shape_hw
    uv, ok = view.project(pts3)
    if ok.sum() < 3:
        return np.zeros((h, w), bool), None
    pts = np.round(uv[ok]).astype(np.int32)
    hull = cv2.convexHull(pts)
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, hull, 1)
    if pad_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_px + 1, 2 * pad_px + 1))
        m = cv2.dilate(m, k)
    return m > 0, hull.reshape(-1, 2)


@dataclass
class CageGeom:
    slot: ageo.CageSlot
    rest_mask: np.ndarray            # bool (H, W): vertical rest prism above bumper height
    rest_top_mask: np.ndarray        # bool (H, W): upper half of rest prism (near chain pivot)
    rest_bot_mask: np.ndarray        # bool (H, W): lower half of rest prism
    wing_mask: np.ndarray            # bool (H, W): tilted-cage wing envelope (minus rest & neighbours)
    full_mask: np.ndarray            # bool (H, W): rest | wing (for connected-component tilt & motion)
    rest_poly: Optional[np.ndarray]
    plumb_u: float                   # resting vertical cage centre u in barge cam
    plumb_v_mid: float               # resting vertical cage centre v in barge cam
    carpet_uv: tuple                 # projected (u, v) on carpet directly beneath cage
    scale_px_per_m: float            # vertical px/m at this cage's depth


@dataclass
class CageSummary:
    key: str
    alliance: str
    index: int
    xy: tuple
    engaged: bool
    engaged_score: float
    t_engage: Optional[float]
    max_tilt_deg: float
    p90_tilt_deg: float
    max_shift_px: float
    rest_occ_start: float
    rest_occ_min: float
    rest_occ_end: float
    max_wing_occ: float
    mean_motion: float
    peak_motion: float
    assigned_team: Optional[str] = None
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RobotEndgameResult:
    team: str
    alliance: str
    station: int                     # 1, 2, or 3
    tba_endgame: str                 # "DeepCage", "ShallowCage", "Parked", "None"
    classification: str              # "climb_success", "climb_attempted_failed", "intentional_park", "no_attempt"
    conf: float
    cage: Optional[str] = None       # e.g. "R0", "B2", or None
    t_enter_barge: Optional[float] = None
    t_attempt_start: Optional[float] = None
    time_in_barge_s: float = 0.0
    dwell_at_cage_s: float = 0.0
    min_cage_dist_m: Optional[float] = None
    climb_duration_s: Optional[float] = None
    cage_engaged_score: float = 0.0
    max_cage_tilt_deg: float = 0.0
    max_bumper_lift_px: float = 0.0
    attempt_score: float = 0.0
    reason: str = ""
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class BargeEndgameMonitor:
    """Monitors all 6 CAGES and robot bumper lift in the calibrated endgame barge camera."""

    def __init__(self, field, barge_view: rr.View, cfg: Optional[EndgameClimbConfig] = None):
        self.field = field
        self.view = barge_view
        self.cfg = cfg or EndgameClimbConfig()
        self.cages = ageo.cage_slots(field)
        self.barge_zones = ageo.barge_zones(field)
        self.w, self.h = barge_view.size
        self.banner = barge_view.mask_image()
        self.tape_mask = self._build_floor_tape_mask()

        self.geoms: dict[str, CageGeom] = self._build_cage_geoms()
        self.times: list[float] = []
        self._rest_occ: dict[str, list[float]] = {c.key: [] for c in self.cages}
        self._rest_intact: dict[str, list[bool]] = {c.key: [] for c in self.cages}
        self._wing_occ: dict[str, list[float]] = {c.key: [] for c in self.cages}
        self._tilt_deg: dict[str, list[float]] = {c.key: [] for c in self.cages}
        self._shift_px: dict[str, list[float]] = {c.key: [] for c in self.cages}
        self._motion: dict[str, list[float]] = {c.key: [] for c in self.cages}
        self._prev_gray: Optional[np.ndarray] = None

        # Optional per-frame barge-camera bumper/robot observations [(t, alliance, x_m, y_m, v_bot, box), ...]
        self.barge_robot_obs: list[dict] = []

    def _build_floor_tape_mask(self) -> np.ndarray:
        """Mask out the red/blue BARGE ZONE floor tape lines so carpet tape never
        leaks into cage steel tilt measurements."""
        m = np.zeros((self.h, self.w), np.uint8)
        for bz in self.barge_zones.values():
            uv, ok = self.view.project(bz.corners)
            for i in range(4):
                if ok[i] and ok[(i + 1) % 4]:
                    p0 = tuple(np.round(uv[i]).astype(int))
                    p1 = tuple(np.round(uv[(i + 1) % 4]).astype(int))
                    cv2.line(m, p0, p1, 1, thickness=12)
        return m > 0

    def _build_cage_geoms(self) -> dict[str, CageGeom]:
        cfg = self.cfg
        h, w = self.h, self.w
        raw_rest: dict[str, tuple[np.ndarray, Optional[np.ndarray]]] = {}
        raw_wing: dict[str, np.ndarray] = {}
        meta: dict[str, tuple] = {}

        # First pass: build raw rest & wing masks for every cage
        for c in self.cages:
            cx, cy = float(c.xy[0]), float(c.xy[1])
            hw = ageo.CAGE_WIDTH_M * 0.5 + cfg.cage_rest_pad_xy_m
            z0 = max(c.deep_z[0], cfg.cage_z_min_m)
            z1 = c.deep_z[1] + 0.04
            rest_pts = np.array([
                [cx + dx, cy + dy, z]
                for z in (z0, z1)
                for (dx, dy) in ((-hw, -hw), (hw, -hw), (hw, hw), (-hw, hw))
            ], float)
            rm, rpoly = _hull_mask(self.view, rest_pts, (h, w), pad_px=2)
            rm &= ~self.banner

            # Wing envelope where a grabbed/tilted cage swings (above carpet bumper height!)
            wx, wy = cfg.cage_swing_x_m, cfg.cage_swing_y_m
            wing_pts = np.array([
                [cx + dx, cy + dy, z]
                for z in (cfg.cage_z_min_m + 0.05, cfg.cage_swing_z_max_m)
                for (dx, dy) in ((-wx, -wy), (wx, -wy), (wx, wy), (-wx, wy))
            ], float)
            wm, _ = _hull_mask(self.view, wing_pts, (h, w), pad_px=0)
            wm &= ~self.banner

            # Plumb line reference & pixel scale
            ref_pts = np.array([[cx, cy, 0.0], [cx, cy, 0.5 * (z0 + z1)], [cx, cy, z1]], float)
            uv_ref, _ = self.view.project(ref_pts)
            carpet_uv = (float(uv_ref[0, 0]), float(uv_ref[0, 1]))
            plumb_u = float(uv_ref[1, 0])
            plumb_v_mid = float(uv_ref[1, 1])
            px_per_m = float(abs(uv_ref[0, 1] - uv_ref[2, 1]) / max(z1, 0.1))

            raw_rest[c.key] = (rm, rpoly)
            raw_wing[c.key] = wm
            meta[c.key] = (plumb_u, plumb_v_mid, carpet_uv, px_per_m)

        # Second pass: subtract ALL resting cages from each cage's wing mask so a
        # neighbouring untouched cage never leaks into this cage's tilted-wing read!
        all_rest_by_al = {
            al: np.logical_or.reduce([raw_rest[c.key][0] for c in self.cages if c.alliance == al])
            for al in ("blue", "red")
        }
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        all_rest_dil = {
            al: cv2.dilate(m.astype(np.uint8), k3) > 0 for al, m in all_rest_by_al.items()
        }

        out: dict[str, CageGeom] = {}
        for c in self.cages:
            rm, rpoly = raw_rest[c.key]
            # Split rest mask into upper half (near chain pivot) and lower half
            rys, _ = np.nonzero(rm)
            v_split = float(np.median(rys)) if len(rys) else float(meta[c.key][1])
            yy = np.arange(h)[:, None]
            rm_top = rm & (yy <= v_split)
            rm_bot = rm & (yy > v_split)

            other_rest = np.zeros((h, w), bool)
            for oc in self.cages:
                if oc.key != c.key and oc.alliance == c.alliance:
                    other_rest |= (cv2.dilate(raw_rest[oc.key][0].astype(np.uint8), k3) > 0)
            wm_clean = raw_wing[c.key] & ~all_rest_dil[c.alliance] & ~self.tape_mask
            full_clean = (rm | (raw_wing[c.key] & ~self.tape_mask)) & ~other_rest
            plumb_u, plumb_v_mid, carpet_uv, px_per_m = meta[c.key]
            out[c.key] = CageGeom(
                slot=c, rest_mask=rm, rest_top_mask=rm_top, rest_bot_mask=rm_bot,
                wing_mask=wm_clean, full_mask=full_clean,
                rest_poly=rpoly, plumb_u=plumb_u, plumb_v_mid=plumb_v_mid,
                carpet_uv=carpet_uv, scale_px_per_m=px_per_m,
            )
        return out

    def update(
        self,
        t_s: float,
        bgr_barge: np.ndarray,
        bumper_dets: Optional[Sequence[dict]] = None,
    ) -> None:
        """Process one endgame barge-camera frame (at ~5–10 Hz).

        ``bumper_dets`` is an optional list of ``{"alliance": "blue"|"red", "box": [x0,y0,x1,y1], "conf": float}``
        in barge-panel coordinates (e.g. from ``det_v5`` classes ``blue_bumper``/``red_bumper``).
        """
        if bgr_barge.shape[1] != self.w or bgr_barge.shape[0] != self.h:
            bgr_barge = cv2.resize(bgr_barge, (self.w, self.h), interpolation=cv2.INTER_AREA)

        self.times.append(float(t_s))
        gray = cv2.cvtColor(bgr_barge, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is not None:
            diff_m = cv2.absdiff(gray, self._prev_gray) >= 20
        else:
            diff_m = np.zeros((self.h, self.w), bool)
        self._prev_gray = gray

        steel = {
            "red": score_cage_steel_mask(bgr_barge, "red") & ~self.banner,
            "blue": score_cage_steel_mask(bgr_barge, "blue") & ~self.banner,
        }

        # Exclude detected robot bumper boxes from cage steel measurements so a lifted
        # or tall robot bumper doesn't fake a tilted cage (and record bumper height!).
        bumper_excl = {"red": np.zeros((self.h, self.w), bool), "blue": np.zeros((self.h, self.w), bool)}
        if bumper_dets:
            for bd in bumper_dets:
                al = bd.get("alliance")
                box = bd.get("box")
                if al not in ("blue", "red") or not box or len(box) < 4:
                    continue
                x0, y0, x1, y1 = [float(v) for v in box]
                # Project bumper bottom-centre onto carpet (z=0.08 m) for field position
                u_bc, v_bc = 0.5 * (x0 + x1), y1
                try:
                    xy = self.view.calib.image_to_field((u_bc, v_bc), z=0.08)
                except Exception:
                    xy = None
                if xy is not None and np.isfinite(xy[0]) and np.isfinite(xy[1]):
                    self.barge_robot_obs.append({
                        "t": float(t_s),
                        "alliance": al,
                        "x": float(xy[0]),
                        "y": float(xy[1]),
                        "u": u_bc,
                        "v_bot": v_bc,
                        "v_top": y0,
                        "box": [x0, y0, x1, y1],
                        "conf": float(bd.get("conf", 0.8)),
                    })
                # Exclude detected robot bumpers so background/adjacent bumpers never
                # contaminate cage tilt measurements (pad slightly horizontally).
                ix0 = max(0, int(math.floor(x0 - 4)))
                ix1 = min(self.w, int(math.ceil(x1 + 4)))
                iy0 = max(0, int(math.floor(y0 - 2)))
                iy1 = min(self.h, int(math.ceil(y1 + 2)))
                if ix1 > ix0 and iy1 > iy0:
                    bumper_excl[al][iy0:iy1, ix0:ix1] = True

        for c in self.cages:
            g = self.geoms[c.key]
            # Rest mask does NOT exclude bumpers on top of it (if a cage hangs in front of a
            # robot bumper, the cage is still visible), while wing mask DOES exclude bumpers
            # and floor tape so unrelated background red/blue bumpers never fake a tilted cage!
            st_rest = steel[c.alliance] & ~self.tape_mask
            st_wing = steel[c.alliance] & ~bumper_excl[c.alliance] & ~self.tape_mask

            r_occ = float(st_rest[g.rest_mask].mean()) if g.rest_mask.any() else 0.0
            r_top = float(st_rest[g.rest_top_mask].mean()) if g.rest_top_mask.any() else 0.0
            r_bot = float(st_rest[g.rest_bot_mask].mean()) if g.rest_bot_mask.any() else 0.0
            w_occ = float(st_wing[g.wing_mask].mean()) if g.wing_mask.any() else 0.0
            mot = float(diff_m[g.full_mask].mean()) if g.full_mask.any() else 0.0

            # Vertical intactness check: an untouched cage has alliance steel spanning BOTH
            # top and bottom halves of its vertical rest box!
            intact = (r_occ >= 0.24) and (r_top >= 0.18) and (r_bot >= 0.18)

            # Connected-component tilt: ONLY measure steel components anchored to the cage's
            # upper rest/pivot region (prevents an unrelated red/blue robot in the wing from
            # rotating the PCA axis of an untouched cage!).
            cage_region = ((st_rest & g.rest_mask) | (st_wing & g.wing_mask)) & g.full_mask
            k_br = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            bridged = cv2.morphologyEx(cage_region.astype(np.uint8), cv2.MORPH_CLOSE, k_br)
            n_cc, labels = cv2.connectedComponents(bridged, connectivity=8)
            # Keep only components overlapping the cage's rest box (anchored to the hanging cage!)
            keep_mask = np.zeros_like(cage_region)
            if n_cc > 1:
                seed_ids = set(np.unique(labels[g.rest_mask]).tolist()) - {0}
                for sid in seed_ids:
                    keep_mask |= (labels == sid) & cage_region
            if not keep_mask.any():
                # Fallback if cage swung completely outside rest_mask: use largest wing component
                ys_w, xs_w = np.nonzero(st_wing & g.wing_mask)
                if len(xs_w) >= 35:
                    keep_mask = st_wing & g.wing_mask

            ys, xs = np.nonzero(keep_mask)
            if len(xs) >= 25:
                cx_p = float(np.median(xs))
                shift = abs(cx_p - g.plumb_u)
                pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
                pts -= pts.mean(axis=0, keepdims=True)
                cov = (pts.T @ pts) / max(1, len(pts) - 1)
                eigvals, eigvecs = np.linalg.eigh(cov)
                if eigvals[1] > 1.8 * max(eigvals[0], 1.0):
                    vx, vy = float(eigvecs[0, 1]), float(eigvecs[1, 1])
                    tilt = float(math.degrees(math.atan2(abs(vx), abs(vy))))
                else:
                    tilt = 0.0
            else:
                shift = 0.0
                tilt = 0.0

            self._rest_occ[c.key].append(r_occ)
            self._rest_intact[c.key].append(intact)
            self._wing_occ[c.key].append(w_occ)
            self._tilt_deg[c.key].append(tilt)
            self._shift_px[c.key].append(shift)
            self._motion[c.key].append(mot)

    def summarize_cages(self) -> dict[str, CageSummary]:
        """Summarize engagement state for each of the 6 cages across the endgame window."""
        cfg = self.cfg
        ts = np.asarray(self.times, float)
        out: dict[str, CageSummary] = {}

        for c in self.cages:
            k = c.key
            if len(ts) < 3:
                out[k] = CageSummary(
                    key=k, alliance=c.alliance, index=c.index,
                    xy=(round(float(c.xy[0]), 3), round(float(c.xy[1]), 3)),
                    engaged=False, engaged_score=0.0, t_engage=None,
                    max_tilt_deg=0.0, p90_tilt_deg=0.0, max_shift_px=0.0,
                    rest_occ_start=0.0, rest_occ_min=0.0, rest_occ_end=0.0,
                    max_wing_occ=0.0, mean_motion=0.0, peak_motion=0.0,
                    note="no_barge_frames",
                )
                continue

            r_arr = np.asarray(self._rest_occ[k], float)
            intact_arr = np.asarray(self._rest_intact[k], bool)
            w_arr = np.asarray(self._wing_occ[k], float)
            t_arr = np.asarray(self._tilt_deg[k], float)
            s_arr = np.asarray(self._shift_px[k], float)
            m_arr = np.asarray(self._motion[k], float)

            # Smooth with a 3-sample median to kill 1-frame noise
            def _med3(a):
                if len(a) < 3:
                    return a
                b = a.copy()
                for i in range(1, len(a) - 1):
                    b[i] = float(np.median(a[i - 1:i + 2]))
                return b

            r_s = _med3(r_arr)
            w_s = _med3(w_arr)
            t_s = _med3(t_arr)
            s_s = _med3(s_arr)

            n_edge = max(1, min(5, len(ts) // 6))
            rest_start = float(np.median(r_s[:n_edge]))
            rest_end = float(np.median(r_s[-n_edge:]))
            rest_min = float(r_s.min())
            rest_drop = max(0.0, rest_start - rest_min)
            intact_frac = float(intact_arr.mean())
            intact_end = float(intact_arr[-max(3, n_edge):].mean())

            max_tilt = float(t_s.max())
            p90_tilt = float(np.percentile(t_s, 90))
            max_shift = float(s_s.max())
            max_wing = float(w_s.max())
            mean_mot = float(m_arr.mean())
            peak_mot = float(np.percentile(m_arr, 95))

            # Per-frame engagement signal (handles BOTH late grabs AND early grabs already
            # tilted before the barge camera appeared at 0:19!)
            tilt_sig = np.clip((t_s - 12.0) / 22.0, 0.0, 1.0)
            shift_sig = np.clip((s_s - 8.0) / 14.0, 0.0, 1.0)
            wing_sig = np.clip((w_s - 0.030) / 0.075, 0.0, 1.0)
            drop_sig = np.clip((rest_start - r_s - 0.09) / 0.18, 0.0, 1.0)
            mot_sig = np.clip((m_arr - 0.030) / 0.08, 0.0, 1.0)

            frame_eng = np.maximum(
                0.50 * tilt_sig + 0.30 * np.maximum(shift_sig, wing_sig) + 0.20 * np.maximum(drop_sig, mot_sig),
                0.70 * wing_sig * (tilt_sig > 0.25) + 0.30 * shift_sig,
            )
            eng_score = float(np.percentile(frame_eng, 92))
            if rest_drop >= cfg.rest_drop_thresh and max_wing >= cfg.swing_occ_engaged:
                eng_score = max(eng_score, 0.72)
            if p90_tilt >= 22.0 and (max_shift >= 10.0 or max_wing >= 0.045):
                eng_score = max(eng_score, 0.80)

            # Vertical intactness guard: if the cage hung cleanly intact inside its vertical
            # rest silhouette for >= 85% of endgame (AND is still intact & vertical at the end
            # with low rest drop), dampen stray background-bumper bleed!
            note = ""
            if intact_frac >= 0.85 and intact_end >= 0.80 and rest_min >= 0.22:
                eng_score *= 0.25
                note = "stayed_vertical_intact"

            eng_score = min(1.0, eng_score)
            engaged = eng_score >= 0.42
            t_engage = None
            if engaged:
                idx_e = np.nonzero(frame_eng >= 0.35)[0]
                if len(idx_e):
                    t_engage = round(float(ts[idx_e[0]]), 2)

            out[k] = CageSummary(
                key=k, alliance=c.alliance, index=c.index,
                xy=(round(float(c.xy[0]), 3), round(float(c.xy[1]), 3)),
                engaged=engaged,
                engaged_score=round(eng_score, 3),
                t_engage=t_engage,
                max_tilt_deg=round(max_tilt, 1),
                p90_tilt_deg=round(p90_tilt, 1),
                max_shift_px=round(max_shift, 1),
                rest_occ_start=round(rest_start, 3),
                rest_occ_min=round(rest_min, 3),
                rest_occ_end=round(rest_end, 3),
                max_wing_occ=round(max_wing, 3),
                mean_motion=round(mean_mot, 4),
                peak_motion=round(peak_mot, 4),
                note=note,
            )
        return out


# ---------------------------------------------------------------- per-robot endgame solver


def _robot_barge_metrics(
    team: str,
    alliance: str,
    tr: Optional[Mapping],
    barge_zone: ageo.BargeZone,
    cages_al: Sequence[ageo.CageSlot],
    barge_obs: Sequence[dict],
    barge_view: Optional[rr.View],
    t_win0: float,
    t_win1: float,
) -> dict:
    """Compute endgame barge-zone timing, per-cage proximity, and bumper-lift metrics for one robot."""
    ts_m = np.zeros(0, float)
    xy_m = np.zeros((0, 2), float)
    if tr is not None:
        rts = np.asarray(tr["t"], float)
        rxy = np.asarray(tr["xy"], float)
        rtr = np.asarray(tr["trust"], float)
        sel = (rts >= t_win0) & (rts <= t_win1) & (rtr > 0.12)
        if sel.any():
            ts_m = rts[sel]
            xy_m = rxy[sel]

    # Barge zone entry & dwell
    t_enter = None
    time_in_barge = 0.0
    in_barge_flags = np.array([barge_zone.contains_robot(p) for p in xy_m], bool) if len(xy_m) else np.zeros(0, bool)
    if len(ts_m) and in_barge_flags.any():
        first_i = int(np.nonzero(in_barge_flags)[0][0])
        t_enter = round(float(ts_m[first_i]), 2)
        dt_steps = np.diff(ts_m, append=ts_m[-1] + 0.1)
        dt_steps = np.clip(dt_steps, 0.0, 0.5)
        time_in_barge = float(dt_steps[in_barge_flags].sum())

    # Per-cage proximity & dwell in the final 18 s (when robots are actually setting up to climb!)
    per_cage: dict[str, dict] = {}
    t_late = t_win1 - 21.0
    for c in cages_al:
        if len(ts_m):
            late = ts_m >= t_late
            use_xy = xy_m[late] if late.any() else xy_m
            use_t = ts_m[late] if late.any() else ts_m
            d = np.linalg.norm(use_xy - c.xy[None, :], axis=1)
            min_d = float(d.min())
            # Median distance over the last 6 seconds (final resting/climbing position!)
            last6 = use_t >= (t_win1 - 7.0)
            end_d = float(np.median(d[last6])) if last6.any() else float(np.median(d))
            dt_s = np.clip(np.diff(use_t, append=use_t[-1] + 0.1), 0.0, 0.5)
            dwell_09 = float(dt_s[d <= 0.90].sum())
            dwell_07 = float(dt_s[d <= 0.72].sum())
            t_arr_c = float(use_t[np.nonzero(d <= 0.95)[0][0]]) if (d <= 0.95).any() else None
        else:
            min_d, end_d, dwell_09, dwell_07, t_arr_c = 99.0, 99.0, 0.0, 0.0, None
        per_cage[c.key] = {
            "min_dist_m": round(min_d, 3),
            "end_dist_m": round(end_d, 3),
            "dwell_09_s": round(dwell_09, 2),
            "dwell_07_s": round(dwell_07, 2),
            "t_arrive": round(t_arr_c, 2) if t_arr_c is not None else None,
        }

    # Bumper lift measurement from barge camera detections matched to this robot's track
    max_lift_px = 0.0
    if barge_obs and len(ts_m) and barge_view is not None:
        matched_v = []
        for ob in barge_obs:
            if ob["alliance"] != alliance:
                continue
            k = int(np.argmin(np.abs(ts_m - ob["t"])))
            if abs(ts_m[k] - ob["t"]) > 1.2:
                continue
            rx, ry = float(xy_m[k, 0]), float(xy_m[k, 1])
            # Match in field space (<= 1.1 m) OR image space
            if math.hypot(ob["x"] - rx, ob["y"] - ry) <= 1.20:
                # Expected carpet v at (rx, ry, z=0.05)
                uv_g, ok_g = barge_view.project(np.array([[rx, ry, 0.05]]))
                if ok_g[0]:
                    matched_v.append((ob["t"], ob["v_bot"], float(uv_g[0, 1])))
        if len(matched_v) >= 3:
            matched_v.sort(key=lambda r: r[0])
            vbots = np.array([r[1] for r in matched_v], float)
            # Lift = bumper bottom moving UP (smaller v) relative to arrival baseline
            v_base = float(np.percentile(vbots[:max(2, len(vbots) // 3)], 75))
            v_high = float(np.percentile(vbots, 10))
            max_lift_px = max(0.0, v_base - v_high)

    return {
        "n_samples": int(len(ts_m)),
        "t_enter_barge": t_enter,
        "time_in_barge_s": round(time_in_barge, 2),
        "per_cage": per_cage,
        "max_bumper_lift_px": round(max_lift_px, 1),
    }


def solve_endgame_climbs(
    field,
    gt_reef: Mapping,
    teams_by_alliance: Mapping[str, Sequence[str]],
    cage_summaries: Mapping[str, CageSummary],
    team_tracks=None,
    barge_obs: Sequence[dict] = (),
    barge_view: Optional[rr.View] = None,
    periods: Optional[rt.Periods] = None,
    cfg: Optional[EndgameClimbConfig] = None,
) -> list[RobotEndgameResult]:
    """Classify every robot's endgame behaviour grounded in TBA + barge cam + robot positions."""
    cfg = cfg or EndgameClimbConfig()
    cages = ageo.cage_slots(field)
    bzones = ageo.barge_zones(field)
    teams_map = getattr(team_tracks, "teams", team_tracks) if team_tracks is not None else {}

    t_end = periods.match_end if periods is not None else (
        max((ob["t"] for ob in barge_obs), default=150.0)
    )
    t_win0 = t_end - cfg.pre_endgame_s
    t_win1 = t_end + cfg.post_buzzer_s

    results: list[RobotEndgameResult] = []

    for al in ("blue", "red"):
        al_teams = [str(tm).replace("frc", "") for tm in teams_by_alliance[al]]
        al_tba = list(gt_reef[al]["endgame"])
        al_cages = [c for c in cages if c.alliance == al]
        bz = bzones[al]

        # 1) Gather per-robot spatial + lift metrics
        rmetrics = {}
        for tm in al_teams:
            rmetrics[tm] = _robot_barge_metrics(
                tm, al, teams_map.get(tm), bz, al_cages,
                barge_obs, barge_view, t_win0, t_win1,
            )

        # 2) Exclusive 1-to-1 Robot <-> Cage assignment (confirmed climbers claim FIRST!)
        climbers = [i for i, eg in enumerate(al_tba) if eg in ("DeepCage", "ShallowCage")]
        others = [i for i, eg in enumerate(al_tba) if eg not in ("DeepCage", "ShallowCage")]
        assigned: dict[int, Optional[str]] = {i: None for i in range(len(al_teams))}
        claimed_cages: set[str] = set()

        def _assign_group(rob_indices: list[int], strict_dist: bool) -> None:
            free_cages = [c for c in al_cages if c.key not in claimed_cages]
            if not rob_indices or not free_cages:
                return
            cost = np.full((len(rob_indices), len(free_cages)), 1e6, float)
            for ri, idx in enumerate(rob_indices):
                tm = al_teams[idx]
                has_track = rmetrics[tm]["n_samples"] > 0
                for ci, c in enumerate(free_cages):
                    cs = cage_summaries[c.key]
                    pc = rmetrics[tm]["per_cage"][c.key]
                    if has_track:
                        # Blend final distance & min distance; reward engaged cages slightly
                        d_eff = 0.65 * pc["end_dist_m"] + 0.35 * pc["min_dist_m"]
                        if strict_dist and pc["min_dist_m"] > cfg.cage_assign_max_m:
                            continue
                        # Small bonus (-0.25 m) if cage is visibly engaged
                        cost[ri, ci] = max(0.01, d_eff - (0.25 if cs.engaged else 0.0))
                    else:
                        # No robot track (e.g. qm1 without replay): assign climbers to most-engaged cages
                        if not strict_dist:
                            cost[ri, ci] = 1.5 - cs.engaged_score
            rows, cols = linear_sum_assignment(cost)
            for r, c_idx in zip(rows.tolist(), cols.tolist()):
                if cost[r, c_idx] >= 1e5:
                    continue
                rob_i = rob_indices[r]
                ckey = free_cages[c_idx].key
                assigned[rob_i] = ckey
                claimed_cages.add(ckey)
                cage_summaries[ckey].assigned_team = al_teams[rob_i]

        _assign_group(climbers, strict_dist=False)
        _assign_group(others, strict_dist=True)

        # 3) Classify each robot
        for idx, tm in enumerate(al_teams):
            tba_eg = al_tba[idx]
            rm = rmetrics[tm]
            ckey = assigned[idx]
            cs = cage_summaries[ckey] if ckey is not None else None
            pc = rm["per_cage"][ckey] if ckey is not None else None

            if tba_eg in ("DeepCage", "ShallowCage"):
                t_start = cs.t_engage if (cs and cs.t_engage is not None) else (
                    pc["t_arrive"] if pc else rm["t_enter_barge"]
                )
                climb_dur = round(max(0.0, t_end - t_start), 2) if t_start is not None else None
                results.append(RobotEndgameResult(
                    team=tm, alliance=al, station=idx + 1, tba_endgame=tba_eg,
                    classification="climb_success", conf=1.0, cage=ckey,
                    t_enter_barge=rm["t_enter_barge"], t_attempt_start=t_start,
                    time_in_barge_s=rm["time_in_barge_s"],
                    dwell_at_cage_s=pc["dwell_09_s"] if pc else 0.0,
                    min_cage_dist_m=pc["min_dist_m"] if pc else None,
                    climb_duration_s=climb_dur,
                    cage_engaged_score=cs.engaged_score if cs else 0.0,
                    max_cage_tilt_deg=cs.max_tilt_deg if cs else 0.0,
                    max_bumper_lift_px=rm["max_bumper_lift_px"],
                    attempt_score=1.0,
                    reason=f"TBA {tba_eg}" + (f" on {ckey} (tilt {cs.max_tilt_deg:.0f} deg)" if cs else ""),
                    evidence={"cage_summary": cs.to_dict() if cs else None, "barge_metrics": rm},
                ))
                continue

            # Non-climber (TBA = "Parked" or "None"): score climb-attempt evidence!
            cage_eng = cs.engaged_score if cs is not None else 0.0
            max_tilt = cs.max_tilt_deg if cs is not None else 0.0
            lift_px = rm["max_bumper_lift_px"]
            min_d = pc["min_dist_m"] if pc is not None else None
            dwell_09 = pc["dwell_09_s"] if pc is not None else 0.0
            dwell_07 = pc["dwell_07_s"] if pc is not None else 0.0

            # Weighted attempt score in [0, 1]:
            #   - Direct cage engagement (tilt/displacement/wing steel) on an UNCLAIMED cage is primary
            #   - Bumper lift off the carpet reinforces strongly
            #   - Tight alignment + long dwell directly under an unclaimed cage adds supporting weight
            #     (but flat sitting next to an untouched vertical cage stays well below threshold!)
            lift_sig = min(1.0, max(0.0, (lift_px - 5.0) / 12.0))
            align_sig = 0.0
            if min_d is not None and min_d <= cfg.cage_tight_align_m and dwell_07 >= cfg.cage_min_dwell_s:
                align_sig = min(1.0, dwell_07 / 6.0)

            attempt_score = float(min(1.0, 0.72 * cage_eng + 0.25 * lift_sig + 0.18 * align_sig))
            # If the assigned unclaimed cage visibly tilted >= 18 deg, that's unambiguous physical contact
            if cs is not None and cs.engaged and cs.max_tilt_deg >= 18.0:
                attempt_score = max(attempt_score, 0.78)

            if tba_eg == "Parked":
                if rm["n_samples"] == 0:
                    # No robot trajectory available for this robot: cannot tell which cage it visited!
                    cls = "unknown_no_track"
                    conf = 0.0
                    reason = "no robot trajectory available to link robot to an unclaimed cage"
                elif attempt_score >= cfg.attempt_thresh_parked and ckey is not None:
                    cls = "climb_attempted_failed"
                    conf = min(0.98, 0.55 + 0.45 * min(1.0, (attempt_score - cfg.attempt_thresh_parked) / 0.40))
                    reason = (
                        f"engaged unclaimed {ckey} (tilt {max_tilt:.0f} deg, eng={cage_eng:.2f}"
                        + (f", lift={lift_px:.0f}px" if lift_px >= 6 else "")
                        + (f", dwell={dwell_09:.1f}s" if dwell_09 > 0 else "")
                        + ") -> failed climb, got Park"
                    )
                else:
                    cls = "intentional_park"
                    margin = max(0.0, cfg.attempt_thresh_parked - attempt_score)
                    conf = min(0.95, 0.55 + 0.40 * min(1.0, margin / 0.35))
                    if ckey is None:
                        reason = f"parked in barge zone ({rm['time_in_barge_s']:.1f}s); not aligned to any unclaimed cage"
                    else:
                        reason = (
                            f"parked near {ckey} ({rm['time_in_barge_s']:.1f}s), "
                            f"but {ckey} stayed untouched (tilt {max_tilt:.0f} deg, eng={cage_eng:.2f})"
                        )
            else:
                # TBA == "None"
                if attempt_score >= cfg.attempt_thresh_none and ckey is not None:
                    cls = "climb_attempted_failed"
                    conf = min(0.92, 0.50 + 0.42 * min(1.0, (attempt_score - cfg.attempt_thresh_none) / 0.35))
                    reason = f"engaged unclaimed {ckey} (tilt {max_tilt:.0f} deg) but finished outside barge zone (TBA None)"
                else:
                    cls = "no_attempt"
                    conf = 0.95 if rm["time_in_barge_s"] < 1.5 else 0.75
                    reason = (
                        f"never entered barge zone ({rm['time_in_barge_s']:.1f}s)"
                        if rm["time_in_barge_s"] < 1.5
                        else f"briefly near barge ({rm['time_in_barge_s']:.1f}s), no cage engagement (TBA None)"
                    )

            t_att = None
            if cls == "climb_attempted_failed":
                t_att = cs.t_engage if (cs and cs.t_engage is not None) else (pc["t_arrive"] if pc else rm["t_enter_barge"])

            results.append(RobotEndgameResult(
                team=tm, alliance=al, station=idx + 1, tba_endgame=tba_eg,
                classification=cls, conf=round(conf, 3),
                cage=ckey if cls == "climb_attempted_failed" else None,
                t_enter_barge=rm["t_enter_barge"],
                t_attempt_start=t_att,
                time_in_barge_s=rm["time_in_barge_s"],
                dwell_at_cage_s=dwell_09,
                min_cage_dist_m=min_d,
                climb_duration_s=None,
                cage_engaged_score=round(cage_eng, 3),
                max_cage_tilt_deg=round(max_tilt, 1),
                max_bumper_lift_px=lift_px,
                attempt_score=round(attempt_score, 3),
                reason=reason,
                evidence={"cage_summary": cs.to_dict() if cs else None, "barge_metrics": rm},
            ))

    return results
