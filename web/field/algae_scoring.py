"""2025 REEFSCAPE: tracking ALGAE scored in the PROCESSOR and BARGE NET (robots & human players).

Two tightly-coupled trackers running on the calibrated main broadcast view
(pure NumPy/OpenCV, no video I/O here):

1. **``ProcessorMonitor`` (Robot -> PROCESSOR):**
   Monitors both the 3-D projected PROCESSOR openings (Blue on near wall, Red
   on far wall) and their exit chutes behind the guardrail. Detects distinct
   entry episodes, filters drive-bys via chute persistence + robot proximity,
   attributes each score to the scoring robot via ``TeamTracks``, and
   optionally reconciles counts against TBA ``wallAlgaeCount``.

2. **``BargeNetTracker`` (Robot Direct & Human Player -> BARGE NET):**
   Runs a 30 Hz airborne/elevated turquoise ALGAE tracker (internally at 0.5x
   scale inside the upper-field corridor for ~8x speedup, reporting full-res
   panel pixel coordinates) across the barge approach zones and both Human
   Player Processor Areas outside the guardrails. Combines:
     - Direct trajectory tracking into Blue/Red net polygons (bridging brief
       top-scoreboard occlusions up to ~0.40 s).
     - Net turquoise-area step detection to catch high-arcing far-wall throws
       (e.g. Blue HP throws arcing over/behind the top scoreboard banner) and
       link them back to the launching HP throw or nearby elevating robot.
     - Bounce-out / miss detection vs settled made scores.
     - Scorer classification (**direct robot** via 3-D vertical elevator column
       alignment + barge proximity vs **Human Player throw** from the opponent
       processor area, constrained by the rule that an HP can only throw ALGAE
       previously scored in the opponent's PROCESSOR).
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
from web.field.reef_algae_tracker import score_algae_mask


# ---------------------------------------------------------------- configs & events


@dataclass
class ProcessorConfig:
    open_thresh: float = 0.08
    chute_thresh: float = 0.045
    combined_thresh: float = 0.075
    min_episode_s: float = 0.35
    merge_gap_s: float = 1.6
    min_sep_s: float = 3.0
    robot_win_before_s: float = 2.8
    robot_win_after_s: float = 1.2
    robot_max_dist_m: float = 2.0


@dataclass
class BargeNetConfig:
    # Internal processing downscale (0.5 -> 4x fewer pixels, huge ALGAE balls stay crisp)
    work_scale: float = 0.5

    # 30 Hz airborne / elevated turquoise blob extraction (full-res pixel equivalents)
    motion_diff_min: int = 18
    blob_min_px: int = 75                # full-res equivalent (catches far-wall Blue HP balls)
    blob_max_px: int = 18000             # near-camera Red HP throws get huge (~12k px!)
    blob_max_aspect: float = 2.8

    # 2-D image-space tracker (30 Hz, full-res pixel units)
    base_gate_px: float = 60.0
    speed_gate_frac: float = 0.70
    max_speed_px_s: float = 3400.0
    gravity_px_s2: float = 550.0
    max_missed_frames: int = 12          # ~0.40 s bridges high arcs behind top scoreboard!
    min_track_hits: int = 4
    min_outside_hits: int = 2
    min_displacement_px: float = 35.0
    dedup_window_s: float = 2.2

    # Net turquoise-area step detector (catches balls arcing completely above/behind scoreboard)
    area_step_min: float = 0.022         # minimum step rise in net turquoise fraction
    area_step_win_s: float = 1.2         # before/after median window for step detection
    area_step_sep_s: float = 3.0         # minimum separation between area-step peaks

    # Scorer attribution (Robot vs Human Player)
    robot_barge_max_dx_m: float = 3.0
    robot_col_sigma_px: float = 55.0
    robot_win_before_s: float = 3.2
    robot_win_after_s: float = 0.6
    hp_min_speed_px_s: float = 180.0
    hp_min_horiz_px: float = 90.0


@dataclass
class AlgaeScoreEvent:
    target: str                 # "processor" or "net"
    alliance: str               # scoring alliance ("blue" or "red")
    scorer_type: str            # "robot", "human_player", or "unknown"
    t: float
    frame: int
    clock: Optional[str] = None
    period: Optional[str] = None
    team: Optional[str] = None  # team number (robot) or "blue_hp"/"red_hp" (human player)
    made: bool = True
    counted: bool = True
    conf: float = 0.0
    attr_conf: float = 0.0
    points: int = 0
    origin_uv: Optional[tuple] = None
    entry_uv: Optional[tuple] = None
    trajectory_uv: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    note: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        if d.get("trajectory_uv"):
            d["trajectory_uv"] = [
                [round(float(p[0]), 3), round(float(p[1]), 1), round(float(p[2]), 1), round(float(p[3]), 1)]
                for p in d["trajectory_uv"]
            ]
        return d


# ---------------------------------------------------------------- helpers


def _project_poly_mask(view: rr.View, pts3: np.ndarray, shape_hw: tuple,
                       pad_px: int = 0, scale: float = 1.0) -> tuple[np.ndarray, Optional[np.ndarray]]:
    h, w = shape_hw
    uv, ok = view.project(pts3)
    if ok.sum() < 3:
        return np.zeros((h, w), bool), None
    pts = np.round(uv[ok] * scale).astype(np.int32)
    hull = cv2.convexHull(pts)
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, hull, 1)
    sp = max(0, int(round(pad_px * scale)))
    if sp > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * sp + 1, 2 * sp + 1))
        m = cv2.dilate(m, k)
    return m > 0, hull.reshape(-1, 2)


def _rolling_median(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) < k:
        return x.copy()
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = np.median(xp[i:i + k])
    return out


# ---------------------------------------------------------------- 1. PROCESSOR scorer


class ProcessorMonitor:
    """Samples Blue and Red PROCESSOR opening + exit chute turquoise occupancy.

    Only runs HSV segmentation on the two compact processor bounding boxes
    instead of the entire main frame, so CPU overhead is negligible (< 0.2 ms/frame).
    """

    def __init__(self, field, main_view: rr.View, cfg: Optional[ProcessorConfig] = None):
        self.field = field
        self.view = main_view
        self.cfg = cfg or ProcessorConfig()
        self.procs = ageo.processor_zones(field)
        w, h = main_view.size
        self.open_masks: dict[str, np.ndarray] = {}
        self.chute_masks: dict[str, np.ndarray] = {}
        self.open_polys: dict[str, Optional[np.ndarray]] = {}
        self.chute_polys: dict[str, Optional[np.ndarray]] = {}
        self._roi_boxes: dict[str, tuple[int, int, int, int]] = {}
        self._open_local: dict[str, np.ndarray] = {}
        self._chute_local: dict[str, np.ndarray] = {}

        for al, pz in self.procs.items():
            om, op = _project_poly_mask(main_view, pz.opening_corners, (h, w), pad_px=4)
            cm, cp = _project_poly_mask(main_view, pz.chute_box, (h, w), pad_px=4)
            cm_only = cm & ~om
            if cm_only.sum() < 40:
                cm_only = cm
            self.open_masks[al] = om
            self.chute_masks[al] = cm_only
            self.open_polys[al] = op
            self.chute_polys[al] = cp
            union = om | cm_only
            ys, xs = np.nonzero(union)
            if len(xs):
                x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                self._roi_boxes[al] = (x0, y0, x1, y1)
                self._open_local[al] = om[y0:y1, x0:x1]
                self._chute_local[al] = cm_only[y0:y1, x0:x1]

        self.times: list[float] = []
        self.open_vals: dict[str, list[float]] = {"blue": [], "red": []}
        self.chute_vals: dict[str, list[float]] = {"blue": [], "red": []}

    def update(self, t_s: float, bgr_or_mask: np.ndarray,
               person_mask: Optional[np.ndarray] = None) -> None:
        """Accepts either a BGR main-view frame (fast ROI-only HSV!) or a precomputed bool mask."""
        self.times.append(float(t_s))
        is_bgr = (bgr_or_mask.ndim == 3)
        for al in ("blue", "red"):
            box = self._roi_boxes.get(al)
            if box is None:
                self.open_vals[al].append(0.0)
                self.chute_vals[al].append(0.0)
                continue
            x0, y0, x1, y1 = box
            sub = bgr_or_mask[y0:y1, x0:x1]
            am = score_algae_mask(sub) if is_bgr else sub
            if person_mask is not None:
                am = am & ~person_mask[y0:y1, x0:x1]
            om = self._open_local[al]
            cm = self._chute_local[al]
            self.open_vals[al].append(float(am[om].mean()) if om.any() else 0.0)
            self.chute_vals[al].append(float(am[cm].mean()) if cm.any() else 0.0)

    def solve(
        self,
        team_tracks=None,
        periods: Optional[rt.Periods] = None,
        tba_counts: Optional[Mapping[str, int]] = None,
        fps: float = 30000 / 1001,
    ) -> dict[str, list[AlgaeScoreEvent]]:
        """Detect & attribute PROCESSOR scoring events for both alliances."""
        cfg = self.cfg
        ts = np.asarray(self.times, float)
        if len(ts) < 5:
            return {"blue": [], "red": []}

        lo = periods.auto_start if periods is not None else float(ts[0])
        hi = (periods.match_end + 3.0) if periods is not None else float(ts[-1])
        dt_med = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.1
        med_k = max(1, int(round(0.30 / max(dt_med, 1e-3))) | 1)
        teams_map = getattr(team_tracks, "teams", team_tracks) if team_tracks is not None else {}

        out: dict[str, list[AlgaeScoreEvent]] = {"blue": [], "red": []}

        for al in ("blue", "red"):
            pz = self.procs[al]
            ov = _rolling_median(np.asarray(self.open_vals[al], float), med_k)
            cv_v = _rolling_median(np.asarray(self.chute_vals[al], float), med_k)

            if al == "blue":
                sig = 0.45 * ov + 0.55 * np.minimum(1.0, cv_v * 2.2)
            else:
                sig = 0.65 * ov + 0.35 * np.minimum(1.0, cv_v * 2.2)

            active = (
                (ts >= lo) & (ts <= hi)
                & ((sig >= cfg.combined_thresh) | (ov >= cfg.open_thresh) | (cv_v >= cfg.chute_thresh))
            )

            segs: list[list[int]] = []
            i = 0
            while i < len(active):
                if active[i]:
                    j = i
                    while j < len(active) and active[j]:
                        j += 1
                    if segs and (ts[i] - ts[segs[-1][1] - 1]) <= cfg.merge_gap_s:
                        segs[-1][1] = j
                    else:
                        segs.append([i, j])
                    i = j
                else:
                    i += 1

            split_segs: list[tuple[int, int]] = []
            for a, b in segs:
                if ts[b - 1] - ts[a] > 7.0:
                    sub_o = ov[a:b]
                    low_idx = np.nonzero(sub_o < 0.04)[0]
                    if len(low_idx) >= 3:
                        mid = low_idx[len(low_idx) // 2] + a
                        if mid > a + 2 and b > mid + 2:
                            split_segs.append((a, mid))
                            split_segs.append((mid + 1, b))
                            continue
                split_segs.append((a, b))

            cands: list[AlgaeScoreEvent] = []
            for a, b in split_segs:
                dur = float(ts[b - 1] - ts[a])
                if dur < cfg.min_episode_s:
                    continue
                t_start = float(ts[a])
                t_peak = float(ts[a + int(np.argmax(sig[a:b]))])
                peak_o = float(ov[a:b].max())
                peak_c = float(cv_v[a:b].max())
                peak_s = float(sig[a:b].max())

                best_team, attr_conf, best_dist = self._attribute_robot(
                    al, pz.scoring_pose_xy, t_start, teams_map
                )
                rob_bonus = 1.0 if (best_dist is not None and best_dist <= 1.5) else (
                    0.75 if not teams_map else 0.35
                )
                chute_ok = min(1.0, peak_c / 0.10)
                open_ok = min(1.0, peak_o / 0.22)
                dur_ok = min(1.0, dur / 1.2)
                score = float((0.45 * open_ok + 0.35 * chute_ok + 0.20 * dur_ok) * rob_bonus)

                uv_c, ok_c = self.view.project(pz.opening_corners.mean(axis=0, keepdims=True))
                e_uv = (float(uv_c[0, 0]), float(uv_c[0, 1])) if ok_c[0] else None

                cands.append(AlgaeScoreEvent(
                    target="processor",
                    alliance=al,
                    scorer_type="robot",
                    t=round(t_start, 2),
                    frame=int(round(t_start * fps)),
                    clock=periods.clock(t_start) if periods is not None else None,
                    period=periods.period_of(t_start) if periods is not None else None,
                    team=best_team,
                    made=True,
                    counted=True,
                    conf=round(min(1.0, score), 3),
                    attr_conf=round(attr_conf, 3),
                    points=6,
                    entry_uv=e_uv,
                    evidence={
                        "t_peak": round(t_peak, 2),
                        "dur_s": round(dur, 2),
                        "peak_open": round(peak_o, 3),
                        "peak_chute": round(peak_c, 3),
                        "peak_sig": round(peak_s, 3),
                        "robot_dist_m": round(best_dist, 2) if best_dist is not None else None,
                    },
                ))

            cands.sort(key=lambda e: -e.conf)
            dedup: list[AlgaeScoreEvent] = []
            for c in cands:
                if any(abs(c.t - k.t) < cfg.min_sep_s for k in dedup):
                    continue
                dedup.append(c)

            if tba_counts is not None and al in tba_counts:
                n_tba = int(tba_counts[al])
                dedup.sort(key=lambda e: -e.conf)
                for idx, e in enumerate(dedup):
                    if idx < n_tba:
                        e.counted = True
                    else:
                        e.counted = False
                        e.points = 0
                        e.note = "extra_attempt"
            else:
                dedup = [e for e in dedup if e.conf >= 0.30]

            dedup.sort(key=lambda e: e.t)
            out[al] = dedup

        return out

    def _attribute_robot(self, alliance: str, pose_xy: np.ndarray, t_event: float,
                         teams_map: Mapping) -> tuple[Optional[str], float, Optional[float]]:
        if not teams_map:
            return None, 0.0, None
        t0 = t_event - self.cfg.robot_win_before_s
        t1 = t_event + self.cfg.robot_win_after_s
        scored = []
        for team, tr in teams_map.items():
            if tr.get("alliance") != alliance:
                continue
            ts = np.asarray(tr["t"], float)
            xy = np.asarray(tr["xy"], float)
            trust = np.asarray(tr["trust"], float)
            sel = (ts >= t0) & (ts <= t1) & (trust > 0.15)
            if not sel.any():
                continue
            d = np.linalg.norm(xy[sel] - pose_xy[None, :], axis=1)
            dt_e = np.abs(ts[sel] - t_event)
            w = trust[sel] * np.exp(-0.5 * (d / 0.75) ** 2 - 0.5 * (dt_e / 1.5) ** 2)
            min_d = float(d.min())
            if min_d <= self.cfg.robot_max_dist_m:
                scored.append((float(w.max()), str(team), min_d))
        if not scored:
            return None, 0.0, None
        scored.sort(key=lambda r: -r[0])
        tot = sum(r[0] for r in scored) + 0.06
        return scored[0][1], float(scored[0][0] / tot), scored[0][2]


# ---------------------------------------------------------------- 2. BARGE NET scorer


@dataclass
class _AirborneTrack:
    tid: int
    pts: list         # [(t, u_full, v_full, r_full, in_net_alliance_or_None), ...]
    u: float
    v: float
    vu: float = 0.0
    vv: float = 0.0
    r: float = 20.0
    missed: int = 0
    last_t: float = 0.0
    entered_net: Optional[str] = None
    entry_idx: Optional[int] = None
    bounced_out: bool = False


class BargeNetTracker:
    """30 Hz airborne/elevated ALGAE tracker for direct robot & human-player BARGE NET scoring."""

    def __init__(self, field, main_view: rr.View, cfg: Optional[BargeNetConfig] = None):
        self.field = field
        self.L, self.W = ageo.field_dimensions(field)
        self.view = main_view
        self.cfg = cfg or BargeNetConfig()
        self.nets = ageo.barge_net_zones(field)
        self.procs = ageo.processor_zones(field)
        self.reef_ctrs = ageo.reef_centers(field)

        self.w, self.h = main_view.size
        self.scale = float(self.cfg.work_scale)
        self.sw = max(1, int(round(self.w * self.scale)))
        self.sh = max(1, int(round(self.h * self.scale)))

        # Build Blue & Red net polygons at work scale AND full scale
        self.net_inner_s: dict[str, np.ndarray] = {}
        self.net_entry_s: dict[str, np.ndarray] = {}
        self.net_polys: dict[str, Optional[np.ndarray]] = {}
        self.net_v_bottom: dict[str, float] = {}
        self.net_center_uv: dict[str, tuple[float, float]] = {}
        for al, nz in self.nets.items():
            pts_all = np.vstack([nz.rim_corners, nz.pocket_corners])
            m_in_s, _ = _project_poly_mask(main_view, pts_all, (self.sh, self.sw), pad_px=4, scale=self.scale)
            m_en_s, _ = _project_poly_mask(main_view, pts_all, (self.sh, self.sw), pad_px=22, scale=self.scale)
            _, poly_full = _project_poly_mask(main_view, pts_all, (self.h, self.w), pad_px=0, scale=1.0)
            self.net_inner_s[al] = m_in_s
            self.net_entry_s[al] = m_en_s
            self.net_polys[al] = poly_full
            self.net_v_bottom[al] = float(poly_full[:, 1].max()) if poly_full is not None else float(self.h)
            if poly_full is not None:
                self.net_center_uv[al] = (float(poly_full[:, 0].mean()), float(poly_full[:, 1].mean()))
            else:
                self.net_center_uv[al] = (self.w * 0.5, self.h * 0.3)

        # In perspective from the scoring-table camera, a ball sitting at the far edge
        # of the near (Red) net projects ~20-28 px upward into the bottom strip of the
        # far (Blue) net. Dilate the Red net upward by ~24 px full-res before subtracting
        # from Blue's inner area-measurement mask so a Red dunk never bleeds into Blue.
        up_px = max(3, int(round(24 * self.scale)))
        k_up = np.zeros((2 * up_px + 1, 7), np.uint8)
        k_up[:up_px + 3, :] = 1
        red_dil = cv2.dilate(self.net_inner_s["red"].astype(np.uint8), k_up) > 0
        self.net_inner_s["blue"] = self.net_inner_s["blue"] & ~red_dil
        self.net_entry_s["blue"] = self.net_entry_s["blue"] & ~self.net_inner_s["red"]

        mid_uv, _ = main_view.project(np.array([[self.L * 0.5, self.W * 0.5, 2.2]]))
        self.barge_u_mid = float(mid_uv[0, 0])

        self.hp_uv: dict[str, np.ndarray] = {}
        for al, nz in self.nets.items():
            p = np.array([[nz.hp_origin_xy[0], nz.hp_origin_xy[1], 1.35]])
            uv, _ = main_view.project(p)
            self.hp_uv[al] = uv[0]

        # Static exclusion mask at work scale
        banner_full = main_view.mask_image().astype(np.uint8)
        self.static_excl_s = cv2.resize(banner_full, (self.sw, self.sh), interpolation=cv2.INTER_NEAREST) > 0
        cx = self.L * 0.5
        sign_pts = np.array([
            [x, y, z]
            for x in (cx - 0.65, cx + 0.65)
            for y in (0.12, 0.45)
            for z in (1.92, 2.42)
        ], float)
        sm, _ = _project_poly_mask(main_view, sign_pts, (self.sh, self.sw), pad_px=3, scale=self.scale)
        self.static_excl_s |= sm
        for rc in self.reef_ctrs.values():
            rpts = ageo.reef_prism_points(rc, z_lo=0.35, z_hi=1.65, margin_m=0.14)
            rm, _ = _project_poly_mask(main_view, rpts, (self.sh, self.sw), pad_px=2, scale=self.scale)
            self.static_excl_s |= rm

        self._active: dict[int, _AirborneTrack] = {}
        self._finished: list[_AirborneTrack] = []
        self._next_id = 1
        self._prev_frames: list[tuple[float, np.ndarray, np.ndarray]] = []

        self.net_times: list[float] = []
        self.net_areas: dict[str, list[float]] = {"blue": [], "red": []}

    def _point_net(self, u_full: float, v_full: float, use_entry: bool = False) -> Optional[str]:
        iu = int(round(u_full * self.scale))
        iv = int(round(v_full * self.scale))
        if not (0 <= iu < self.sw and 0 <= iv < self.sh):
            return None
        if self.net_inner_s["blue"][iv, iu]:
            return "blue"
        if self.net_inner_s["red"][iv, iu]:
            return "red"
        if use_entry:
            if self.net_entry_s["blue"][iv, iu]:
                return "blue"
            if self.net_entry_s["red"][iv, iu]:
                return "red"
        return None

    def update(self, t_s: float, bgr_main: np.ndarray,
               person_boxes: Sequence = ()) -> list[dict]:
        """Process one 30 Hz main-camera BGR frame at ``work_scale``."""
        cfg = self.cfg
        if self.scale != 1.0:
            small = cv2.resize(bgr_main, (self.sw, self.sh), interpolation=cv2.INTER_AREA)
        else:
            small = bgr_main
        am = score_algae_mask(small)

        # Ignore full-screen broadcast graphic wipes (e.g. teal REEFSCAPE transition at 0:00)
        if float(am.mean()) > 0.28:
            return []

        # Record net turquoise coverage (fast at half-res!)
        self.net_times.append(float(t_s))
        for al in ("blue", "red"):
            m = self.net_inner_s[al]
            self.net_areas[al].append(float(am[m].mean()) if m.any() else 0.0)

        # Motion + newly-turquoise mask against ~2 frames ago (~67 ms)
        if len(self._prev_frames) >= 2:
            _, prev_bgr, prev_am = self._prev_frames[-2]
            diff = np.max(cv2.absdiff(small, prev_bgr), axis=2) >= cfg.motion_diff_min
            moving = diff | (am & ~prev_am)
        else:
            moving = np.zeros((self.sh, self.sw), bool)

        self._prev_frames.append((float(t_s), small, am))
        if len(self._prev_frames) > 4:
            self._prev_frames.pop(0)

        person_mask = np.zeros((self.sh, self.sw), bool)
        for b in person_boxes or ():
            if len(b) < 4:
                continue
            x0 = max(0, int(b[0] * self.scale))
            y0 = max(0, int(b[1] * self.scale))
            x1 = min(self.sw, int(b[2] * self.scale))
            y1 = min(self.sh, int(b[3] * self.scale))
            if x1 > x0 and y1 > y0:
                person_mask[y0:y1, x0:x1] = True

        cand = (am & moving & ~self.static_excl_s).astype(np.uint8)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k3)

        num, _, stats, centroids = cv2.connectedComponentsWithStats(cand, connectivity=8)
        inv_s = 1.0 / self.scale
        area_scale = self.scale * self.scale
        min_a = max(12, int(round(cfg.blob_min_px * area_scale)))
        max_a = int(round(cfg.blob_max_px * area_scale))
        dets: list[tuple[float, float, float, Optional[str]]] = []

        for cid in range(1, num):
            area_s = int(stats[cid, cv2.CC_STAT_AREA])
            if not (min_a <= area_s <= max_a):
                continue
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            cu_s, cv_s = float(centroids[cid, 0]), float(centroids[cid, 1])
            cu, cv_p = cu_s * inv_s, cv_s * inv_s
            if cu < 150 or cu > self.w - 150:
                continue
            if max(bw, bh) / max(1.0, min(bw, bh)) > cfg.blob_max_aspect:
                continue
            area_full = area_s / area_scale
            if person_mask[int(cv_s), int(cu_s)] and area_full < 600:
                d_hp = min(float(np.linalg.norm([cu - p[0], cv_p - p[1]])) for p in self.hp_uv.values())
                if d_hp > 220.0:
                    continue
            r_eq = math.sqrt(area_full / math.pi)
            net_al = self._point_net(cu, cv_p, use_entry=False)
            dets.append((cu, cv_p, r_eq, net_al))

        # Hungarian association (all coordinates in full-res panel pixels)
        tids = list(self._active.keys())
        matched_t: set[int] = set()
        matched_d: set[int] = set()

        if tids and dets:
            cost = np.full((len(tids), len(dets)), 1e6, np.float64)
            gates = np.zeros(len(tids), np.float64)
            for i, tid in enumerate(tids):
                tr = self._active[tid]
                dt = max(1e-3, min(0.45, float(t_s) - tr.last_t))
                grav_w = 1.0 if abs(tr.vu) > 120 else 0.25
                pu = tr.u + tr.vu * dt
                pv = tr.v + tr.vv * dt + 0.5 * cfg.gravity_px_s2 * dt * dt * grav_w
                spd = math.hypot(tr.vu, tr.vv)
                gate = max(cfg.base_gate_px, cfg.speed_gate_frac * spd * dt + 1.6 * tr.r)
                gates[i] = gate
                for j, (du, dv, dr, _) in enumerate(dets):
                    dist = math.hypot(du - pu, dv - pv)
                    if dist <= gate:
                        cost[i, j] = dist

            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows.tolist(), cols.tolist()):
                if cost[r, c] > gates[r]:
                    continue
                tid = tids[r]
                tr = self._active[tid]
                du, dv, dr, dnet = dets[c]
                dt = max(1e-3, float(t_s) - tr.last_t)
                ivu = (du - tr.u) / dt
                ivv = (dv - tr.v) / dt
                spd = math.hypot(ivu, ivv)
                if spd > cfg.max_speed_px_s:
                    sc = cfg.max_speed_px_s / spd
                    ivu *= sc
                    ivv *= sc
                alpha_v = 0.55 if len(tr.pts) >= 2 else 0.85
                tr.vu = (1.0 - alpha_v) * tr.vu + alpha_v * ivu
                tr.vv = (1.0 - alpha_v) * tr.vv + alpha_v * ivv
                tr.u, tr.v, tr.r = du, dv, 0.6 * tr.r + 0.4 * dr
                tr.missed = 0
                tr.last_t = float(t_s)
                tr.pts.append((float(t_s), du, dv, dr, dnet))

                en_al = self._point_net(du, dv, use_entry=True)
                if tr.entered_net is None and en_al is not None:
                    n_out = sum(1 for p in tr.pts[:-1] if p[4] is None)
                    if n_out >= cfg.min_outside_hits:
                        tr.entered_net = en_al
                        tr.entry_idx = len(tr.pts) - 1
                elif tr.entered_net is not None:
                    if dv > self.net_v_bottom[tr.entered_net] + 45.0 and tr.vv > 100.0:
                        tr.bounced_out = True

                matched_t.add(tid)
                matched_d.add(c)

        for tid in tids:
            if tid in matched_t:
                continue
            tr = self._active[tid]
            tr.missed += 1
            if tr.missed > cfg.max_missed_frames:
                self._finished.append(tr)
                del self._active[tid]

        for j, (du, dv, dr, dnet) in enumerate(dets):
            if j in matched_d or dnet is not None:
                continue
            tid = self._next_id
            self._next_id += 1
            self._active[tid] = _AirborneTrack(
                tid=tid, pts=[(float(t_s), du, dv, dr, dnet)],
                u=du, v=dv, r=dr, missed=0, last_t=float(t_s),
            )

        return [
            {"id": tr.tid, "u": round(tr.u, 1), "v": round(tr.v, 1), "r": round(tr.r, 1),
             "entered": tr.entered_net}
            for tr in self._active.values()
            if len(tr.pts) >= 2
        ]

    def _detect_area_steps(self, ts: np.ndarray, area: np.ndarray,
                           lo: float, hi: float) -> list[tuple[float, float]]:
        """Find timestamps ``(t_step, delta)`` where net turquoise coverage jumps cleanly
        and stays elevated (catches high-arcing throws hidden behind the top scoreboard)."""
        if len(ts) < 30:
            return []
        cfg = self.cfg
        # Downsample to ~5 Hz for clean step detection
        step = max(1, int(round(0.2 / max(float(np.median(np.diff(ts))), 1e-3))))
        t5 = ts[::step]
        a5 = area[::step]
        w_n = max(2, int(round(cfg.area_step_win_s / 0.2)))
        jumps = np.zeros(len(t5), float)
        for i in range(w_n, len(t5) - w_n):
            if not (lo <= t5[i] <= hi):
                continue
            pre = float(np.median(a5[max(0, i - w_n):i]))
            post = float(np.median(a5[i + 1:min(len(a5), i + 1 + w_n)]))
            jumps[i] = post - pre

        # Greedy local-maxima peak picking
        peaks: list[tuple[float, float]] = []
        order = np.argsort(-jumps)
        for idx in order.tolist():
            val = float(jumps[idx])
            if val < cfg.area_step_min:
                break
            ti = float(t5[idx])
            if any(abs(ti - pt) < cfg.area_step_sep_s for pt, _ in peaks):
                continue
            peaks.append((ti, val))
        peaks.sort(key=lambda r: r[0])
        return peaks

    def _find_launch_before(self, alliance: str, t_land: float,
                            all_tracks: Sequence[_AirborneTrack]) -> Optional[_AirborneTrack]:
        """Find an airborne launch track (e.g. Blue HP throwing up behind the scoreboard)
        in ``[t_land - 2.0, t_land + 0.1]`` heading toward ``alliance``'s net."""
        best = None
        best_sc = 0.0
        for tr in all_tracks:
            if len(tr.pts) < 3:
                continue
            t0, t1 = float(tr.pts[0][0]), float(tr.pts[-1][0])
            if not (t_land - 2.2 <= t1 <= t_land + 0.35):
                continue
            p0, pe = tr.pts[0], tr.pts[-1]
            du = pe[1] - p0[1]
            dv = pe[2] - p0[2]
            if alliance == "blue":
                # Either Blue HP throwing from right (u > barge_mid) leftward/upward,
                # OR Blue robot lifting from left (u < barge_mid) rightward/upward
                hp_like = (p0[1] > self.barge_u_mid + 30.0 and p0[2] < 360.0 and (du < -15.0 or dv < -20.0))
                rob_like = (p0[1] < self.barge_u_mid + 40.0 and abs(pe[1] - self.barge_u_mid) < 280.0 and dv < -25.0)
                if not (hp_like or rob_like):
                    continue
            else:
                hp_like = (p0[1] < self.barge_u_mid - 40.0 and du > 40.0 and dv < -20.0)
                rob_like = (abs(pe[1] - self.barge_u_mid) < 280.0 and dv < -25.0)
                if not (hp_like or rob_like):
                    continue
            sc = float(math.hypot(du, dv) + 10.0 * len(tr.pts))
            if sc > best_sc:
                best_sc = sc
                best = tr
        return best

    def solve(
        self,
        team_tracks=None,
        processor_events: Optional[Mapping[str, Sequence[AlgaeScoreEvent]]] = None,
        periods: Optional[rt.Periods] = None,
        tba_net_counts: Optional[Mapping[str, int]] = None,
        tba_proc_counts: Optional[Mapping[str, int]] = None,
        fps: float = 30000 / 1001,
    ) -> dict[str, list[AlgaeScoreEvent]]:
        """Finalise tracks + net-area steps into BARGE NET scoring events."""
        all_tracks = list(self._finished) + list(self._active.values())
        cfg = self.cfg
        lo = periods.auto_start if periods is not None else 0.0
        hi = (periods.match_end + 3.0) if periods is not None else 1e9
        teams_map = getattr(team_tracks, "teams", team_tracks) if team_tracks is not None else {}

        net_ts = np.asarray(self.net_times, float)
        net_ar = {al: np.asarray(self.net_areas[al], float) for al in ("blue", "red")}

        opp_proc_cap: dict[str, Optional[int]] = {"blue": None, "red": None}
        opp_proc_times: dict[str, list[float]] = {"blue": [], "red": []}
        for al in ("blue", "red"):
            opp = "red" if al == "blue" else "blue"
            if tba_proc_counts is not None and opp in tba_proc_counts:
                opp_proc_cap[al] = int(tba_proc_counts[opp])
            elif processor_events is not None:
                opp_evs = [e for e in processor_events.get(opp, ()) if e.counted]
                opp_proc_cap[al] = len(opp_evs)
            if processor_events is not None:
                opp_evs = sorted((e.t for e in processor_events.get(opp, ()) if e.counted))
                opp_proc_times[al] = list(opp_evs)
        opp_proc_first_t = {al: (opp_proc_times[al][0] if opp_proc_times[al] else None) for al in ("blue", "red")}

        out: dict[str, list[AlgaeScoreEvent]] = {"blue": [], "red": []}

        for al in ("blue", "red"):
            hp_allowed = (opp_proc_cap[al] is None or opp_proc_cap[al] > 0)
            cands: list[AlgaeScoreEvent] = []

            # A) Direct trajectory entries into the net polygon
            for tr in all_tracks:
                if tr.entered_net != al or tr.entry_idx is None:
                    continue
                if len(tr.pts) < cfg.min_track_hits:
                    continue
                p0 = tr.pts[0]
                pe = tr.pts[tr.entry_idx]
                t_entry = float(pe[0])
                if not (lo <= t_entry <= hi):
                    continue
                disp = math.hypot(pe[1] - p0[1], pe[2] - p0[2])
                if disp < cfg.min_displacement_px:
                    continue

                area_delta = self._net_area_delta(net_ts, net_ar[al], t_entry)
                made = not tr.bounced_out

                cls = self._classify_origin(
                    al, tr, teams_map,
                    hp_allowed=hp_allowed,
                    hp_earliest_t=opp_proc_first_t[al],
                )

                # Confidence strongly rewards genuine net-area increase (+0.02..+0.08)
                # and penalises jitter tracks with zero/negative area change!
                len_ok = min(1.0, len(tr.pts) / 10.0)
                disp_ok = min(1.0, disp / 110.0)
                if area_delta >= 0.020:
                    settle_ok = 1.0
                elif area_delta >= 0.008:
                    settle_ok = 0.72
                elif area_delta >= -0.002:
                    settle_ok = 0.35
                else:
                    settle_ok = 0.15
                conf = float((0.25 * len_ok + 0.25 * disp_ok + 0.50 * settle_ok) * (1.0 if made else 0.35))

                cands.append(AlgaeScoreEvent(
                    target="net",
                    alliance=al,
                    scorer_type=cls["scorer_type"],
                    t=round(t_entry, 2),
                    frame=int(round(t_entry * fps)),
                    clock=periods.clock(t_entry) if periods is not None else None,
                    period=periods.period_of(t_entry) if periods is not None else None,
                    team=cls["team"],
                    made=made,
                    counted=made,
                    conf=round(min(1.0, conf), 3),
                    attr_conf=round(cls["attr_conf"], 3),
                    points=4 if made else 0,
                    origin_uv=(round(p0[1], 1), round(p0[2], 1)),
                    entry_uv=(round(pe[1], 1), round(pe[2], 1)),
                    trajectory_uv=[(p[0], p[1], p[2], p[3]) for p in tr.pts],
                    evidence={
                        "source": "track",
                        "n_pts": len(tr.pts),
                        "disp_px": round(disp, 1),
                        "area_delta": round(area_delta, 4),
                        "bounced_out": tr.bounced_out,
                        "hp_score": round(cls["hp_score"], 3),
                        "robot_score": round(cls["robot_score"], 3),
                        "best_robot_team": cls["best_robot_team"],
                        "mean_speed_px_s": round(cls["mean_speed"], 1),
                        "horiz_px": round(cls["horiz_px"], 1),
                        "max_r_px": round(cls["max_r"], 1),
                        "robot_col_px": cls["robot_col_px"],
                    },
                    note="" if made else "bounced_out",
                ))

            # B) Net turquoise-area step jumps (recovers high-arcing throws hidden behind top scoreboard!)
            steps = self._detect_area_steps(net_ts, net_ar[al], lo, hi)
            for t_step, delta in steps:
                # Skip if already explained by a direct tracked entry within dedup_window_s
                if any(abs(c.t - t_step) <= cfg.dedup_window_s + 0.8 and c.made for c in cands):
                    continue
                launch_tr = self._find_launch_before(al, t_step, all_tracks)
                cls = self._classify_area_step(
                    al, t_step, launch_tr, teams_map,
                    hp_allowed=hp_allowed,
                    hp_earliest_t=opp_proc_first_t[al],
                )
                step_conf = min(0.95, 0.55 + 0.40 * min(1.0, delta / 0.07))
                traj = [(p[0], p[1], p[2], p[3]) for p in launch_tr.pts] if launch_tr is not None else []
                o_uv = (round(launch_tr.pts[0][1], 1), round(launch_tr.pts[0][2], 1)) if launch_tr else (
                    (round(float(self.hp_uv[al][0]), 1), round(float(self.hp_uv[al][1]), 1))
                    if cls["scorer_type"] == "human_player" else None
                )
                cands.append(AlgaeScoreEvent(
                    target="net",
                    alliance=al,
                    scorer_type=cls["scorer_type"],
                    t=round(t_step, 2),
                    frame=int(round(t_step * fps)),
                    clock=periods.clock(t_step) if periods is not None else None,
                    period=periods.period_of(t_step) if periods is not None else None,
                    team=cls["team"],
                    made=True,
                    counted=True,
                    conf=round(step_conf, 3),
                    attr_conf=round(cls["attr_conf"], 3),
                    points=4,
                    origin_uv=o_uv,
                    entry_uv=self.net_center_uv[al],
                    trajectory_uv=traj,
                    evidence={
                        "source": "area_step",
                        "area_delta": round(delta, 4),
                        "launch_pts": len(traj),
                        "hp_score": round(cls["hp_score"], 3),
                        "robot_score": round(cls["robot_score"], 3),
                        "best_robot_team": cls["best_robot_team"],
                    },
                    note="scoreboard_arc" if traj else "net_area_step",
                ))

            # Deduplicate overlapping entries (keep highest conf)
            cands.sort(key=lambda e: -e.conf)
            dedup: list[AlgaeScoreEvent] = []
            for c in cands:
                if any(abs(c.t - k.t) < cfg.dedup_window_s for k in dedup):
                    continue
                dedup.append(c)

            # Enforce physical causality rule: Human Players start with ZERO algae and
            # can only throw algae received from earlier opponent PROCESSOR scores.
            # Thus the k-th HP throw must occur after the k-th opponent processor score,
            # and total HP throws <= opponent processor count.
            cap = opp_proc_cap[al]
            p_times = opp_proc_times[al]
            if cap is not None:
                hp_evs = [e for e in dedup if e.made and e.scorer_type == "human_player"]
                if p_times:
                    # Match HP throw candidates greedily (highest conf first) to available
                    # opponent processor balls (each processor ball can supply at most 1 HP throw
                    # occurring >= 1.5 s after the processor entry).
                    used_p = [False] * len(p_times)
                    kept_hp: set[int] = set()
                    for e in sorted(hp_evs, key=lambda x: -x.conf):
                        # Pick latest available processor score with t_proc + 1.5 <= e.t
                        avail = [pi for pi, tp in enumerate(p_times) if (not used_p[pi]) and (tp + 1.5 <= e.t)]
                        if avail and len(kept_hp) < cap:
                            used_p[avail[-1]] = True
                            kept_hp.add(id(e))
                    for ex in hp_evs:
                        if id(ex) not in kept_hp:
                            if ex.evidence.get("robot_score", 0.0) > 0.15:
                                ex.scorer_type = "robot"
                                ex.team = ex.evidence.get("best_robot_team")
                                ex.note = (ex.note + ";hp_cap_to_robot").strip(";")
                            else:
                                # Cannot be an HP throw (no processor ball available yet) and no robot present
                                ex.made = False
                                ex.conf = round(ex.conf * 0.25, 3)
                                ex.note = (ex.note + ";no_proc_supply").strip(";")
                elif len(hp_evs) > cap:
                    hp_evs.sort(key=lambda e: -(e.evidence["hp_score"] - e.evidence["robot_score"]))
                    for ex in hp_evs[cap:]:
                        if ex.evidence.get("robot_score", 0.0) > 0.15:
                            ex.scorer_type = "robot"
                            ex.team = ex.evidence.get("best_robot_team")
                            ex.note = (ex.note + ";hp_cap_to_robot").strip(";")
                        else:
                            ex.made = False
                            ex.conf = round(ex.conf * 0.25, 3)
                            ex.note = (ex.note + ";hp_cap_exceeded").strip(";")

            # Reconcile against TBA netAlgaeCount if provided
            if tba_net_counts is not None and al in tba_net_counts:
                n_tba = int(tba_net_counts[al])
                dedup.sort(key=lambda e: (not e.made, -e.conf))
                for idx, e in enumerate(dedup):
                    if idx < n_tba:
                        e.counted = True
                        e.made = True
                        e.points = 4
                    else:
                        e.counted = False
                        e.points = 0
                        if not e.note:
                            e.note = "miss_or_extra"
            else:
                dedup = [e for e in dedup if e.conf >= 0.45]

            dedup.sort(key=lambda e: e.t)
            out[al] = dedup

        return out

    def _net_area_delta(self, ts: np.ndarray, area: np.ndarray, t_entry: float) -> float:
        if len(ts) < 5:
            return 0.0
        pre = area[(ts >= t_entry - 1.2) & (ts <= t_entry - 0.35)]
        post = area[(ts >= t_entry + 0.45) & (ts <= t_entry + 1.5)]
        if not len(pre) or not len(post):
            return 0.0
        return float(np.median(post) - np.median(pre))

    def _robot_barge_candidates(self, alliance: str, t_ref: float, teams_map: Mapping,
                                early_uv: Optional[np.ndarray] = None) -> list[tuple[float, str, Optional[float]]]:
        """Score same-alliance robots near the barge around ``t_ref``."""
        if not teams_map:
            return []
        cfg = self.cfg
        t_lo = t_ref - cfg.robot_win_before_s
        t_hi = t_ref + cfg.robot_win_after_s
        scored = []
        for team, rtr in teams_map.items():
            if rtr.get("alliance") != alliance:
                continue
            rts = np.asarray(rtr["t"], float)
            rxy = np.asarray(rtr["xy"], float)
            rtrust = np.asarray(rtr["trust"], float)
            sel = (rts >= t_lo) & (rts <= t_hi) & (rtrust > 0.15)
            if not sel.any():
                continue
            k = int(np.argmin(np.abs(rts[sel] - t_ref)))
            rx, ry = float(rxy[sel][k, 0]), float(rxy[sel][k, 1])
            tr_val = float(rtrust[sel][k])
            dx_barge = abs(rx - self.L * 0.5)
            if dx_barge > cfg.robot_barge_max_dx_m:
                continue
            barge_prox = math.exp(-0.5 * (dx_barge / 1.45) ** 2)
            # Check y proximity to own half of the barge
            y0, y1 = self.nets[alliance].y_bounds
            dy_net = 0.0 if y0 <= ry <= y1 else min(abs(ry - y0), abs(ry - y1))
            y_prox = math.exp(-0.5 * (dy_net / 1.8) ** 2)

            if early_uv is not None and len(early_uv):
                zs = np.linspace(0.4, 2.5, 10)
                col3 = np.column_stack([np.full_like(zs, rx), np.full_like(zs, ry), zs])
                col_uv, ok = self.view.project(col3)
                if ok.any():
                    dists = np.linalg.norm(early_uv[:, None, :] - col_uv[ok][None, :, :], axis=2)
                    min_col_px = float(dists.min())
                    col_align = math.exp(-0.5 * (min_col_px / cfg.robot_col_sigma_px) ** 2)
                    sc = float(tr_val * (0.20 * barge_prox * y_prox + 0.80 * col_align))
                    scored.append((sc, str(team), min_col_px))
                    continue
            sc = float(tr_val * 0.75 * barge_prox * y_prox)
            scored.append((sc, str(team), None))
        scored.sort(key=lambda r: -r[0])
        return scored

    def _classify_area_step(
        self,
        alliance: str,
        t_step: float,
        launch_tr: Optional[_AirborneTrack],
        teams_map: Mapping,
        hp_allowed: bool,
        hp_earliest_t: Optional[float],
    ) -> dict:
        """Classify a net-area-step event (e.g. ball arcing behind top scoreboard)."""
        early_uv = (np.array([[p[1], p[2]] for p in launch_tr.pts[:max(2, len(launch_tr.pts) // 2)]], float)
                    if launch_tr is not None else None)
        robs = self._robot_barge_candidates(alliance, t_step - 0.8, teams_map, early_uv=early_uv)
        best_rob = robs[0][0] if robs else 0.0
        best_team = robs[0][1] if robs else None
        sec_rob = robs[1][0] if len(robs) > 1 else 0.0

        hp_score = 0.0
        if hp_allowed and (hp_earliest_t is None or t_step >= hp_earliest_t - 1.5):
            # If no same-alliance robot is parked at the barge when a ball drops into the net
            # (and opponent already scored in the processor), a Human Player throw is strongly favoured!
            if best_rob < 0.25:
                hp_score = 0.75
            if launch_tr is not None:
                p0, pe = launch_tr.pts[0], launch_tr.pts[-1]
                if alliance == "blue" and p0[1] > self.barge_u_mid + 30.0 and p0[2] < 360.0:
                    hp_score = max(hp_score, 0.90)
                elif alliance == "red" and p0[1] < self.barge_u_mid - 40.0 and pe[1] > p0[1]:
                    hp_score = max(hp_score, 0.90)

        if hp_score > best_rob and hp_score >= 0.40:
            tot = hp_score + best_rob + 0.08
            return {
                "scorer_type": "human_player",
                "team": f"{alliance}_hp",
                "attr_conf": float(hp_score / tot),
                "hp_score": hp_score,
                "robot_score": best_rob,
                "best_robot_team": best_team,
            }
        tot = best_rob + sec_rob + hp_score + 0.08
        return {
            "scorer_type": "robot",
            "team": best_team,
            "attr_conf": float(best_rob / tot) if best_team else 0.0,
            "hp_score": hp_score,
            "robot_score": best_rob,
            "best_robot_team": best_team,
        }

    def _classify_origin(
        self,
        alliance: str,
        tr: _AirborneTrack,
        teams_map: Mapping,
        hp_allowed: bool,
        hp_earliest_t: Optional[float],
    ) -> dict:
        """Distinguish direct robot net score vs Human Player throw from origin & kinematics."""
        cfg = self.cfg
        pre_pts = tr.pts[: max(2, (tr.entry_idx or len(tr.pts) - 1) + 1)]
        p0 = pre_pts[0]
        pe = pre_pts[-1]
        t0, u0, v0 = float(p0[0]), float(p0[1]), float(p0[2])
        te, ue, ve = float(pe[0]), float(pe[1]), float(pe[2])
        dt_tot = max(0.05, te - t0)
        horiz_px = ue - u0
        mean_vx = horiz_px / dt_tot
        mean_vy = (ve - v0) / dt_tot
        mean_speed = math.hypot(mean_vx, mean_vy)
        max_r = max(float(p[3]) for p in pre_pts)

        # Use the final pre-entry window [te - 1.6, te] for robot elevator column matching
        # (a ball picked up at the REEF 5 s earlier should match the robot AT THE BARGE,
        # not a teammate who passed the barge 5 s earlier).
        t_lift0 = max(t0, te - 1.6)
        lift_pts = [p for p in pre_pts if p[0] >= t_lift0]
        if len(lift_pts) < 2:
            lift_pts = pre_pts[-min(len(pre_pts), 6):]
        t_lift_mid = 0.5 * (float(lift_pts[0][0]) + te)
        lift_uv = np.array([[p[1], p[2]] for p in lift_pts[:max(2, int(math.ceil(len(lift_pts) * 0.7)))]], float)

        robs = self._robot_barge_candidates(alliance, t_lift_mid, teams_map, early_uv=lift_uv)
        if robs:
            best_robot_score, best_robot_team, best_col_px = robs[0]
            second_robot_score = robs[1][0] if len(robs) > 1 else 0.0
        elif not teams_map:
            best_robot_team, best_col_px, second_robot_score = None, None, 0.0
            best_robot_score = 0.55 if (abs(u0 - self.barge_u_mid) < 260.0 and mean_speed < 480.0) else 0.0
        else:
            best_robot_score, best_robot_team, best_col_px, second_robot_score = 0.0, None, None, 0.0

        # Also check HP trajectory kinematics over the final fast arc [te - 1.5, te]
        p_arc0 = lift_pts[0]
        arc_dt = max(0.05, te - float(p_arc0[0]))
        arc_horiz = ue - float(p_arc0[1])
        arc_vx = arc_horiz / arc_dt
        arc_vy = (ve - float(p_arc0[2])) / arc_dt
        arc_speed = math.hypot(arc_vx, arc_vy)
        arc_u0, arc_v0 = float(p_arc0[1]), float(p_arc0[2])

        hp_score = 0.0
        if hp_allowed and (hp_earliest_t is None or te >= hp_earliest_t + 1.5):
            if alliance == "red":
                from_left = min(u0, arc_u0) < self.barge_u_mid - 70.0
                moving_right = max(horiz_px, arc_horiz) >= cfg.hp_min_horiz_px or max(mean_vx, arc_vx) >= 140.0
                if from_left and moving_right:
                    hp_score = 0.50
                    if max(mean_speed, arc_speed) >= cfg.hp_min_speed_px_s:
                        hp_score += 0.25
                    if max_r >= 26.0:
                        hp_score += 0.20
                    if max(v0, arc_v0) > 180.0:
                        hp_score += 0.10
            else:
                from_far_right = max(u0, arc_u0) > self.barge_u_mid + 55.0 and min(v0, arc_v0) < 360.0
                moving_left = min(horiz_px, arc_horiz) <= -75.0 or min(mean_vx, arc_vx) <= -95.0
                if from_far_right and moving_left:
                    hp_score = 0.55
                    if max(mean_speed, arc_speed) >= 160.0:
                        hp_score += 0.25
                    d_hp = float(np.linalg.norm(np.array([arc_u0, arc_v0]) - self.hp_uv["blue"]))
                    if d_hp < 240.0:
                        hp_score += 0.20

            if best_col_px is not None and best_col_px < 42.0 and max(mean_speed, arc_speed) < 340.0:
                hp_score *= 0.25

        hp_score = min(1.0, hp_score)
        best_robot_score = min(1.0, best_robot_score)

        if hp_score > best_robot_score and hp_score >= 0.40:
            tot = hp_score + best_robot_score + 0.08
            return {
                "scorer_type": "human_player",
                "team": f"{alliance}_hp",
                "attr_conf": float(hp_score / tot),
                "hp_score": hp_score,
                "robot_score": best_robot_score,
                "best_robot_team": best_robot_team,
                "mean_speed": mean_speed,
                "horiz_px": horiz_px,
                "max_r": max_r,
                "robot_col_px": round(best_col_px, 1) if best_col_px is not None else None,
            }
        tot = best_robot_score + second_robot_score + hp_score + 0.08
        return {
            "scorer_type": "robot",
            "team": best_robot_team,
            "attr_conf": float(best_robot_score / tot) if best_robot_team else 0.0,
            "hp_score": hp_score,
            "robot_score": best_robot_score,
            "best_robot_team": best_robot_team,
            "mean_speed": mean_speed,
            "horiz_px": horiz_px,
            "max_r": max_r,
            "robot_col_px": round(best_col_px, 1) if best_col_px is not None else None,
        }
