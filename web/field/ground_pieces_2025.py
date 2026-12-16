"""2025 REEFSCAPE: multi-camera floor CORAL & floor ALGAE detection and tracking.

Tracks unscored game pieces on the carpet (both the 6 starting CORAL+ALGAE
marks and pieces dropped/knocked onto the floor during the match):

* **Floor ALGAE** (16.25 in turquoise sphere, ``z = 0.206 m`` on carpet or
  ``0.483 m`` perched on an undisturbed starting CORAL mark):
  Turquoise HSV+BGR mask -> exclusion of static overlays, active REEF ALGAE,
  BARGE net/sign, and robot boxes -> connected components + distance-transform
  splitting for touching balls -> perspective-calibrated radius & circularity
  gate -> multi-view spatial NMS -> ``FieldPieceTracker``.

* **Floor CORAL** (11 7/8 in x 4.5 in white PVC tube, ``z = 0.057 m`` lying on
  carpet or ``0.151 m`` standing on a starting mark):
  Neutral bright white + local carpet contrast + pre-match static background
  delta (so static arena glare, AprilTags, and field tape vanish while the 6
  starting marks stay detectable via inpainted mark patches) -> exclusion of
  REEF prisms, BARGE, and robot boxes -> perspective-calibrated cylinder area &
  aspect gate -> multi-view spatial NMS -> ``FieldPieceTracker``.

Pure NumPy/OpenCV; consumes ``web.field.reef_reader.View`` and outputs
``TrackedPiece`` tracks via ``web.field.piece_tracker.FieldPieceTracker``.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Mapping, Optional, Sequence

import cv2
import numpy as np

from web.field import algae_geometry as ageo
from web.field import reef_reader as rr
from web.field.piece_tracker import FieldPieceTracker, PieceTrackerConfig
from web.field.reef_algae_tracker import score_algae_mask


@dataclass
class GroundPiecesConfig:
    # Floor ALGAE detection
    algae_min_px: int = 35
    algae_r_min_ratio: float = 0.38     # blob eq-radius >= ratio * expected projected sphere radius
    algae_r_max_ratio: float = 1.85     # single ball upper radius bound (above triggers split)
    algae_max_aspect: float = 2.3
    algae_min_fill: float = 0.35        # area / bbox_area
    algae_merge_dist_m: float = 0.36
    algae_split_area_ratio: float = 1.65  # split blobs larger than ratio * pi * r_exp^2

    # Floor CORAL detection
    coral_s_max: int = 52
    coral_v_min: int = 175
    coral_bg_delta_min: float = 28.0    # V - static_carpet_V >= this (kills static glare/tape)
    coral_local_delta_min: float = 32.0  # V - local surrounding carpet V >= this
    coral_min_px: int = 22
    coral_area_min_ratio: float = 0.32  # area >= ratio * d_px^2
    coral_area_max_ratio: float = 2.60  # area <= ratio * d_px * l_px
    coral_max_aspect: float = 4.6
    coral_min_solidity: float = 0.55
    coral_merge_dist_m: float = 0.28

    # Field & exclusion margins
    carpet_margin_m: float = 0.08
    reef_excl_margin_m: float = 0.14
    robot_footprint_m: float = 0.56     # exclude detections inside robot ground footprint
    robot_box_m: tuple = (1.10, 1.10, 1.32)  # 3D robot box projected as image occluder
    mark_match_radius_m: float = 0.34   # snap undisturbed starting marks to mark height
    reef_cam_max_range_m: float = 5.0   # REEF cams only read crisp foreground carpet around their REEF
    reef_cam_min_sin_elev: float = 0.12 # reject grazing-angle stands/wall reflections in REEF cams

    # FieldPieceTracker parameters (tuned for 10 Hz sampling)
    algae_match_gate_m: float = 0.70
    algae_min_hits: int = 2
    algae_max_missed_vis: int = 3
    algae_max_missed_occ: int = 18      # ~1.8 s hold behind robot/reef
    coral_match_gate_m: float = 0.55
    coral_min_hits: int = 3             # stricter to reject brief robot-edge white flashes
    coral_max_missed_vis: int = 3
    coral_max_missed_occ: int = 18


@dataclass
class PieceDetection:
    kind: str               # "algae" or "coral"
    x: float
    y: float
    z: float
    conf: float
    view: str
    category: str = "floor"  # "floor" or "coral_mark"
    uv: tuple = (0.0, 0.0)
    area_px: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _view_image_to_field(view: rr.View, u_panel: float, v_panel: float, z: float) -> Optional[np.ndarray]:
    """Invert panel pixel ``(u_panel, v_panel)`` to field ``(x, y)`` at height ``z``."""
    u, v = float(u_panel), float(v_panel)
    if view.xform is not None:
        A = np.vstack([np.asarray(view.xform, float), [0.0, 0.0, 1.0]])
        inv = np.linalg.inv(A)
        pt = inv @ np.array([u, v, 1.0])
        u, v = float(pt[0]), float(pt[1])
    try:
        xy = view.calib.image_to_field((u, v), z=float(z))
    except Exception:
        return None
    if xy is None or not (np.isfinite(xy[0]) and np.isfinite(xy[1])):
        return None
    return np.array([float(xy[0]), float(xy[1])], float)


def _project_hull_mask(view: rr.View, pts3: np.ndarray, shape_hw: tuple,
                       pad_px: int = 0) -> np.ndarray:
    """Boolean mask of the convex hull of projected 3D points in ``view``."""
    h, w = shape_hw
    uv, ok = view.project(pts3)
    if ok.sum() < 3:
        return np.zeros((h, w), bool)
    pts = np.round(uv[ok]).astype(np.int32)
    hull = cv2.convexHull(pts)
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, hull, 1)
    if pad_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_px + 1, 2 * pad_px + 1))
        m = cv2.dilate(m, k)
    return m > 0


def _build_static_exclusions(view: rr.View, field, marks: Sequence[ageo.CoralMark],
                             reef_ctrs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Precompute per-view static masks: banner, reef prisms, barge/sign, carpet polygon."""
    w, h = view.size
    banner = view.mask_image()

    # Carpet polygon: main view allows z=0..0.52m so perched mark algae stay inside;
    # low-angle REEF cams stay strictly at carpet level (z=0..0.12m) so stands above
    # the polycarbonate guardrail are never included.
    L, W = ageo.field_dimensions(field)
    m = 0.10
    xs = np.linspace(-m, L + m, 24)
    ys = np.linspace(-m, W + m, 14)
    border = np.vstack([
        np.column_stack([xs, np.full_like(xs, -m), np.zeros_like(xs)]),
        np.column_stack([np.full_like(ys, L + m), ys, np.zeros_like(ys)]),
        np.column_stack([xs[::-1], np.full_like(xs, W + m), np.zeros_like(xs)]),
        np.column_stack([np.full_like(ys, -m), ys[::-1], np.zeros_like(ys)]),
    ])
    if view.reef_cam_for is None:
        border_hi = border.copy()
        border_hi[:, 2] = 0.52
        carpet = _project_hull_mask(view, np.vstack([border, border_hi]), (h, w), pad_px=6)
    else:
        # Restrict REEF cam carpet to visible points strictly inside the field
        uv, ok = view.project(border)
        pts = uv[ok & (uv[:, 0] >= -50) & (uv[:, 0] <= w + 50) & (uv[:, 1] >= 0) & (uv[:, 1] <= h + 50)]
        if len(pts) >= 3:
            hull = cv2.convexHull(np.round(pts).astype(np.int32))
            cm = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(cm, hull, 1)
            carpet = cm > 0
        else:
            carpet = np.ones((h, w), bool)

    # REEF 3D prisms (excludes scored L1-L4 CORAL & purple branches for floor CORAL)
    reef_prism = np.zeros((h, w), bool)
    for c in reef_ctrs.values():
        pts = ageo.reef_prism_points(c, z_lo=0.05, z_hi=1.98, margin_m=0.24)
        reef_prism |= _project_hull_mask(view, pts, (h, w), pad_px=6)

    # BARGE overhead net + REEFSCAPE truss sign, segmented along y so the 2D convex
    # hull stays tight around the elevated net and never shadows the floor beside it.
    cx = L * 0.5
    barge_top = np.zeros((h, w), bool)
    y_edges = np.linspace(0.10, W - 0.10, 8)
    for ya, yb in zip(y_edges[:-1], y_edges[1:]):
        seg = np.array([
            [x, y, z]
            for x in (cx - 0.58, cx + 0.58)
            for y in (ya, yb)
            for z in (1.92, 2.58)
        ], float)
        barge_top |= _project_hull_mask(view, seg, (h, w), pad_px=2)
    # REEFSCAPE sign on near end of barge
    sign_pts = np.array([
        [x, y, z]
        for x in (cx - 0.65, cx + 0.65)
        for y in (0.12, 0.45)
        for z in (1.92, 2.42)
    ], float)
    barge_top |= _project_hull_mask(view, sign_pts, (h, w), pad_px=2)
    # Central barge truss leg near scoring table
    truss_pts = np.array([
        [x, y, z]
        for x in (cx - 0.22, cx + 0.22)
        for y in (-0.15, 0.30)
        for z in (0.0, 2.55)
    ], float)
    barge_top |= _project_hull_mask(view, truss_pts, (h, w), pad_px=2)

    # Starting mark masks (for inpainting the static carpet V background)
    mark_mask = np.zeros((h, w), bool)
    for mk in marks:
        pts = np.array([
            [mk.xy[0] + dx, mk.xy[1] + dy, z]
            for dx in (-0.26, 0.26)
            for dy in (-0.26, 0.26)
            for z in (0.0, 0.72)
        ], float)
        mark_mask |= _project_hull_mask(view, pts, (h, w), pad_px=4)

    return {
        "banner": banner,
        "carpet": carpet,
        "reef_prism": reef_prism,
        "barge_top": barge_top,
        "mark_mask": mark_mask,
    }


def build_carpet_v_background(view: rr.View, bgr_frames: Sequence[np.ndarray],
                              mark_mask: np.ndarray) -> np.ndarray:
    """Estimate static carpet Value channel (uint8) from pre-match / early frames,
    inpainting the 6 starting CORAL+ALGAE mark patches so those marks still stand
    out against the carpet background."""
    vs = [cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[:, :, 2] for f in bgr_frames if f is not None]
    if not vs:
        w, h = view.size
        return np.full((h, w), 120, np.uint8)
    bg = np.median(np.stack(vs, axis=0), axis=0).astype(np.uint8)
    if mark_mask.any():
        bg = cv2.inpaint(bg, (mark_mask.astype(np.uint8) * 255), inpaintRadius=9, flags=cv2.INPAINT_TELEA)
    return bg


def _robot_occluder_mask(
    view: rr.View,
    robot_positions_m: Sequence[tuple[float, float]],
    box_m: tuple = (0.95, 0.95, 1.10),
    robot_boxes: Sequence = (),
    person_boxes: Sequence = (),
) -> np.ndarray:
    """Project 3D robot boxes (when 2D ``robot_boxes`` are not supplied) and
    rasterise 2D robot/person boxes into ``view``."""
    w, h = view.size
    out = np.zeros((h, w), bool)
    if robot_boxes:
        for b in robot_boxes:
            if len(b) < 4:
                continue
            x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
            ix0 = max(0, int(math.floor(x0 - 0.04 * bw)))
            ix1 = min(w, int(math.ceil(x1 + 0.04 * bw)))
            iy0 = max(0, int(math.floor(y0 - 0.05 * bh)))
            iy1 = min(h, int(math.ceil(y1 + 0.03 * bh)))
            if ix1 > ix0 and iy1 > iy0:
                out[iy0:iy1, ix0:ix1] = True
    elif robot_positions_m:
        hx, hy, hz = box_m[0] * 0.5, box_m[1] * 0.5, box_m[2]
        for pos in robot_positions_m:
            if pos is None or len(pos) < 2:
                continue
            rx, ry = float(pos[0]), float(pos[1])
            pts = np.array([
                [rx + dx, ry + dy, z]
                for dx in (-hx, hx)
                for dy in (-hy, hy)
                for z in (0.0, hz)
            ], float)
            out |= _project_hull_mask(view, pts, (h, w), pad_px=2)
    for b in person_boxes or ():
        if len(b) < 4:
            continue
        x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
        ix0 = max(0, int(math.floor(x0 - 0.06 * bw)))
        ix1 = min(w, int(math.ceil(x1 + 0.06 * bw)))
        iy0 = max(0, int(math.floor(y0 - 0.05 * bh)))
        iy1 = min(h, int(math.ceil(y1 + 0.05 * bh)))
        if ix1 > ix0 and iy1 > iy0:
            out[iy0:iy1, ix0:ix1] = True
    return out


def _greedy_merge_pieces(dets: Sequence[PieceDetection], merge_dist_m: float) -> list[PieceDetection]:
    """Multi-view spatial NMS over ``PieceDetection`` sorted best-conf first."""
    ordered = sorted(dets, key=lambda d: (-d.conf, d.view != "main"))
    kept: list[PieceDetection] = []
    r2 = float(merge_dist_m) ** 2
    for d in ordered:
        if any((d.x - k.x) ** 2 + (d.y - k.y) ** 2 <= r2 for k in kept):
            continue
        kept.append(d)
    return kept


class GroundPiecesTracker2025:
    """Multi-camera detector & ``FieldPieceTracker`` wrapper for 2025 floor ALGAE & CORAL."""

    def __init__(
        self,
        field,
        views: Mapping[str, rr.View],
        cfg: Optional[GroundPiecesConfig] = None,
        reef_algae_slots: Optional[Sequence[ageo.ReefAlgaeSlot]] = None,
    ):
        self.field = field
        self.L, self.W = ageo.field_dimensions(field)
        self.cfg = cfg or GroundPiecesConfig()
        self.reef_ctrs = ageo.reef_centers(field)
        self.marks = ageo.coral_marks(field)
        self.reef_algae = list(reef_algae_slots or ageo.reef_algae_slots(field))

        self.views: dict[str, rr.View] = {}
        self._static: dict[str, dict[str, np.ndarray]] = {}
        self._reef_algae_masks: dict[str, list[np.ndarray]] = {}
        self._bg_v: dict[str, np.ndarray] = {}
        for vname, v in views.items():
            self.register_view(vname, v)

        # Two FieldPieceTrackers (algae + coral)
        a_cfg = PieceTrackerConfig(
            piece_diameter_m=ageo.ALGAE_DIAM_M,
            match_gate_m=self.cfg.algae_match_gate_m,
            min_hits=self.cfg.algae_min_hits,
            max_missed_visible=self.cfg.algae_max_missed_vis,
            max_missed_occluded=self.cfg.algae_max_missed_occ,
            max_speed_mps=6.5,
        )
        c_cfg = PieceTrackerConfig(
            piece_diameter_m=ageo.CORAL_LEN_M,
            match_gate_m=self.cfg.coral_match_gate_m,
            min_hits=self.cfg.coral_min_hits,
            max_missed_visible=self.cfg.coral_max_missed_vis,
            max_missed_occluded=self.cfg.coral_max_missed_occ,
            max_speed_mps=5.5,
        )
        self.algae_tracker = FieldPieceTracker((self.L, self.W), a_cfg)
        self.coral_tracker = FieldPieceTracker((self.L, self.W), c_cfg)

        # Observation grid (0.25 m cells) for occlusion-aware coasting
        self.obs_cell_m = 0.25
        self.obs_nx = int(math.ceil(self.L / self.obs_cell_m))
        self.obs_ny = int(math.ceil(self.W / self.obs_cell_m))

    def register_view(self, name: str, view: rr.View) -> None:
        """Register a camera view (including endgame narrowed REEF views)."""
        self.views[name] = view
        self._static[name] = _build_static_exclusions(view, self.field, self.marks, self.reef_ctrs)
        w, h = view.size
        cam_pos = np.asarray(view.cam_pos, float)
        masks = []
        for sl in self.reef_algae:
            pts3 = sl.sphere_outline(cam_pos, n=12, radius_scale=1.18)
            masks.append(_project_hull_mask(view, pts3, (h, w), pad_px=4))
        self._reef_algae_masks[name] = masks

    def set_background(self, view_frames: Mapping[str, Sequence[np.ndarray]]) -> None:
        """Fit static carpet V background per view from pre-match / early frames."""
        for vname, frames in view_frames.items():
            if vname not in self.views:
                continue
            self._bg_v[vname] = build_carpet_v_background(
                self.views[vname], frames, self._static[vname]["mark_mask"]
            )

    def _detect_view_algae(
        self,
        vname: str,
        bgr: np.ndarray,
        robot_occ: np.ndarray,
        robot_positions_m: Sequence,
        reef_algae_present: Optional[Sequence[bool]],
    ) -> list[PieceDetection]:
        view = self.views[vname]
        st = self._static[vname]
        cfg = self.cfg
        h, w = bgr.shape[:2]

        am = score_algae_mask(bgr)
        excl = st["banner"] | st["barge_top"] | robot_occ | ~st["carpet"]
        if reef_algae_present is None:
            present = [True] * len(self.reef_algae)
        else:
            present = list(reef_algae_present)
        for is_p, m_sl in zip(present, self._reef_algae_masks[vname]):
            if is_p:
                excl |= m_sl

        clean = (am & ~excl).astype(np.uint8)
        # Morphological opening kills 1-2 px confetti while preserving 16" spheres
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, k3)

        num, labels, stats, centroids = cv2.connectedComponentsWithStats(clean, connectivity=8)
        out: list[PieceDetection] = []
        view_pref = 1.08 if vname == "main" else 0.96

        for cid in range(1, num):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < cfg.algae_min_px:
                continue
            x0, y0 = int(stats[cid, cv2.CC_STAT_LEFT]), int(stats[cid, cv2.CC_STAT_TOP])
            bw, bh = int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT])
            cu, cv_p = float(centroids[cid, 0]), float(centroids[cid, 1])

            # Project at carpet ball-centre height first
            xy = _view_image_to_field(view, cu, cv_p, ageo.ALGAE_RADIUS_M)
            if xy is None:
                continue
            z_use = ageo.ALGAE_RADIUS_M
            cat = "floor"
            # Check if this matches a perched starting CORAL-MARK algae
            xy_hi = _view_image_to_field(view, cu, cv_p, ageo.ALGAE_ON_CORAL_Z_M)
            if xy_hi is not None:
                for mk in self.marks:
                    if float(np.linalg.norm(xy_hi - mk.xy)) <= cfg.mark_match_radius_m:
                        xy = xy_hi
                        z_use = ageo.ALGAE_ON_CORAL_Z_M
                        cat = "coral_mark"
                        break

            r_exp = ageo.sphere_projected_radius_px(view, np.array([xy[0], xy[1], z_use]), ageo.ALGAE_RADIUS_M)
            if r_exp is None or r_exp < 3.0:
                continue
            expected_area = math.pi * r_exp * r_exp

            # Split touching floor algae via distance transform peaks when blob is multi-ball sized
            if area > cfg.algae_split_area_ratio * expected_area and r_exp >= 6.0:
                sub = (labels[y0:y0 + bh, x0:x0 + bw] == cid).astype(np.uint8)
                dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
                rad_k = max(3, int(round(r_exp * 0.75)))
                ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_k + 1, 2 * rad_k + 1))
                dil = cv2.dilate(dist, ker)
                pks = (dist >= dil - 1e-4) & (dist >= r_exp * 0.40)
                pys, pxs = np.nonzero(pks)
                if len(pxs) >= 2:
                    # NMS peaks at r_exp * 0.9
                    order = np.argsort(-dist[pys, pxs])
                    kept_p: list[tuple[float, float]] = []
                    for oi in order.tolist():
                        pu, pv = x0 + float(pxs[oi]), y0 + float(pys[oi])
                        if any((pu - ku) ** 2 + (pv - kv) ** 2 < (0.85 * r_exp) ** 2 for ku, kv in kept_p):
                            continue
                        kept_p.append((pu, pv))
                        pxy = _view_image_to_field(view, pu, pv, ageo.ALGAE_RADIUS_M)
                        if pxy is None:
                            continue
                        if not self._valid_carpet_xy(pxy, robot_positions_m, view):
                            continue
                        out.append(PieceDetection(
                            kind="algae", x=float(pxy[0]), y=float(pxy[1]), z=ageo.ALGAE_RADIUS_M,
                            conf=round(min(1.0, 0.85 * view_pref), 3), view=vname,
                            category="floor", uv=(round(pu, 1), round(pv, 1)),
                            area_px=round(expected_area, 1),
                        ))
                    continue

            r_eq = math.sqrt(area / math.pi)
            ratio = r_eq / r_exp
            if not (cfg.algae_r_min_ratio <= ratio <= cfg.algae_r_max_ratio):
                continue
            aspect = max(bw, bh) / max(1.0, min(bw, bh))
            if aspect > cfg.algae_max_aspect:
                continue
            fill = area / max(1.0, float(bw * bh))
            if fill < cfg.algae_min_fill:
                continue
            if not self._valid_carpet_xy(xy, robot_positions_m, view):
                continue

            # Confidence peaks when r_eq ≈ r_exp and fill ≈ pi/4
            size_score = math.exp(-0.5 * ((ratio - 1.0) / 0.45) ** 2)
            fill_score = min(1.0, fill / 0.62)
            conf = min(1.0, (0.35 + 0.65 * size_score * fill_score) * view_pref)
            out.append(PieceDetection(
                kind="algae", x=float(xy[0]), y=float(xy[1]), z=z_use,
                conf=round(conf, 3), view=vname, category=cat,
                uv=(round(cu, 1), round(cv_p, 1)), area_px=float(area),
            ))
        return out

    def _detect_view_coral(
        self,
        vname: str,
        bgr: np.ndarray,
        robot_occ: np.ndarray,
        robot_positions_m: Sequence,
        algae_mask_in_view: np.ndarray,
    ) -> list[PieceDetection]:
        view = self.views[vname]
        st = self._static[vname]
        cfg = self.cfg

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        s_ch, v_ch = hsv[:, :, 1], hsv[:, :, 2]

        # Neutral bright white gate
        white = (s_ch <= cfg.coral_s_max) & (v_ch >= cfg.coral_v_min)

        # Local contrast against surrounding carpet (box blur ~41 px)
        v_f = v_ch.astype(np.float32)
        local_bg = cv2.blur(v_f, (41, 41))
        white &= (v_f - local_bg) >= cfg.coral_local_delta_min

        # Static background delta (kills static tape lines, AprilTag borders, arena glare)
        if vname in self._bg_v:
            bg_f = self._bg_v[vname].astype(np.float32)
            white &= (v_f - bg_f) >= cfg.coral_bg_delta_min

        # Exclude static overlays, reef prisms (all scored coral!), barge, robots, algae glare
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        algae_dil = cv2.dilate(algae_mask_in_view.astype(np.uint8), k5) > 0
        excl = st["banner"] | st["reef_prism"] | st["barge_top"] | robot_occ | algae_dil | ~st["carpet"]

        clean = (white & ~excl).astype(np.uint8)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, k3)

        num, labels, stats, centroids = cv2.connectedComponentsWithStats(clean, connectivity=8)
        out: list[PieceDetection] = []
        view_pref = 1.05 if vname == "main" else 0.98

        for cid in range(1, num):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < cfg.coral_min_px:
                continue
            x0, y0 = int(stats[cid, cv2.CC_STAT_LEFT]), int(stats[cid, cv2.CC_STAT_TOP])
            bw, bh = int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT])
            cu, cv_p = float(centroids[cid, 0]), float(centroids[cid, 1])

            # Check solidity & rotated-rect aspect ratio
            sub = (labels[y0:y0 + bh, x0:x0 + bw] == cid).astype(np.uint8)
            cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
            if hull_area <= 1.0 or (area / hull_area) < cfg.coral_min_solidity:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
            s_min, s_max = min(rw, rh), max(rw, rh)
            if s_min < 2.0 or (s_max / s_min) > cfg.coral_max_aspect:
                continue

            # Project at lying-CORAL height (or standing mark height)
            xy = _view_image_to_field(view, cu, cv_p, ageo.CORAL_FLOOR_Z_M)
            if xy is None:
                continue
            z_use = ageo.CORAL_FLOOR_Z_M
            cat = "floor"
            xy_mk = _view_image_to_field(view, cu, cv_p, ageo.CORAL_MARK_Z_M)
            if xy_mk is not None:
                for mk in self.marks:
                    if float(np.linalg.norm(xy_mk - mk.xy)) <= cfg.mark_match_radius_m:
                        xy = xy_mk
                        z_use = ageo.CORAL_MARK_Z_M
                        cat = "coral_mark"
                        break

            if not self._valid_carpet_xy(xy, robot_positions_m, view):
                continue

            sz = ageo.coral_projected_size_px(view, xy, z_use)
            if sz is None:
                continue
            d_px, l_px = sz
            a_min = cfg.coral_area_min_ratio * d_px * d_px
            a_max = cfg.coral_area_max_ratio * d_px * l_px
            if not (a_min <= area <= a_max):
                continue
            if s_max > l_px * 1.9 or s_min > d_px * 2.1:
                continue

            # Mean local contrast & whiteness give clean confidence score
            contrast = float((v_f[y0:y0 + bh, x0:x0 + bw][sub > 0] - local_bg[y0:y0 + bh, x0:x0 + bw][sub > 0]).mean())
            conf = min(1.0, (0.45 + 0.55 * min(1.0, (contrast - 25.0) / 80.0)) * view_pref)
            out.append(PieceDetection(
                kind="coral", x=float(xy[0]), y=float(xy[1]), z=z_use,
                conf=round(conf, 3), view=vname, category=cat,
                uv=(round(cu, 1), round(cv_p, 1)), area_px=float(area),
            ))
        return out

    def _valid_carpet_xy(self, xy: np.ndarray, robot_positions_m: Sequence,
                         view: Optional[rr.View] = None) -> bool:
        m = self.cfg.carpet_margin_m
        if not (m <= xy[0] <= self.L - m and m <= xy[1] <= self.W - m):
            return False
        if view is not None and view.reef_cam_for is not None:
            # Low-angle REEF cam: keep only crisp foreground carpet around its own REEF
            rc = self.reef_ctrs.get(view.reef_cam_for)
            if rc is not None and float(np.linalg.norm(xy - rc)) > self.cfg.reef_cam_max_range_m:
                return False
            if view.cam_pos is not None:
                d = np.array([xy[0] - view.cam_pos[0], xy[1] - view.cam_pos[1], -view.cam_pos[2]])
                dist = float(np.linalg.norm(d))
                sin_el = abs(d[2]) / max(dist, 1e-6)
                if sin_el < self.cfg.reef_cam_min_sin_elev:
                    return False
        if ageo.point_in_reef_hexagon(xy, self.reef_ctrs, margin_m=self.cfg.reef_excl_margin_m):
            return False
        rf2 = self.cfg.robot_footprint_m ** 2
        for pos in robot_positions_m:
            if pos is None or len(pos) < 2:
                continue
            if (xy[0] - pos[0]) ** 2 + (xy[1] - pos[1]) ** 2 < rf2:
                return False
        return True

    def _build_obs_grid(self, robot_positions_m: Sequence) -> np.ndarray:
        """Boolean (ny, nx) carpet visibility grid (False inside robots / REEFs)."""
        obs = np.ones((self.obs_ny, self.obs_nx), np.uint8)
        # REEF footprints are unobservable carpet cells
        for c in self.reef_ctrs.values():
            cx = int(round(c[0] / self.obs_cell_m))
            cy = int(round(c[1] / self.obs_cell_m))
            rad = int(math.ceil((ageo.REEF_CIRCUMRADIUS_M + 0.15) / self.obs_cell_m))
            cv2.circle(obs, (cx, cy), rad, 0, -1)
        # Robot footprints occlude carpet cells (lets FieldPieceTracker coast!)
        r_px = int(math.ceil((self.cfg.robot_footprint_m + 0.15) / self.obs_cell_m))
        for pos in robot_positions_m:
            if pos is None or len(pos) < 2:
                continue
            rx = int(round(float(pos[0]) / self.obs_cell_m))
            ry = int(round(float(pos[1]) / self.obs_cell_m))
            cv2.circle(obs, (rx, ry), r_px, 0, -1)
        return obs > 0

    def detect_frame(
        self,
        view_frames: Mapping[str, np.ndarray],
        robot_positions_m: Sequence = (),
        reef_algae_present: Optional[Sequence[bool]] = None,
        robot_boxes: Optional[Mapping[str, Sequence]] = None,
        person_boxes: Optional[Mapping[str, Sequence]] = None,
    ) -> tuple[list[PieceDetection], list[PieceDetection], np.ndarray]:
        """Run multi-view detection for one timestamp.

        Returns ``(algae_dets, coral_dets, obs_grid)``.
        """
        robot_boxes = robot_boxes or {}
        person_boxes = person_boxes or {}
        raw_algae: list[PieceDetection] = []
        raw_coral: list[PieceDetection] = []
        for vname, bgr in view_frames.items():
            if bgr is None or vname not in self.views:
                continue
            view = self.views[vname]
            w, h = view.size
            if bgr.shape[1] != w or bgr.shape[0] != h:
                bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
            rboxes_v = robot_boxes.get(vname, ())
            rob_positions_filter = () if rboxes_v else robot_positions_m
            rob_occ = _robot_occluder_mask(
                view, robot_positions_m, self.cfg.robot_box_m,
                robot_boxes=rboxes_v,
                person_boxes=person_boxes.get(vname, ()),
            )
            am = score_algae_mask(bgr)
            raw_algae.extend(self._detect_view_algae(vname, bgr, rob_occ, rob_positions_filter, reef_algae_present))
            raw_coral.extend(self._detect_view_coral(vname, bgr, rob_occ, rob_positions_filter, am))

        merged_algae = _greedy_merge_pieces(raw_algae, self.cfg.algae_merge_dist_m)
        merged_coral = _greedy_merge_pieces(raw_coral, self.cfg.coral_merge_dist_m)
        obs_grid = self._build_obs_grid(robot_positions_m)
        return merged_algae, merged_coral, obs_grid

    def update(
        self,
        t_s: float,
        view_frames: Mapping[str, np.ndarray],
        robot_positions_m: Sequence = (),
        reef_algae_present: Optional[Sequence[bool]] = None,
        robot_boxes: Optional[Mapping[str, Sequence]] = None,
        person_boxes: Optional[Mapping[str, Sequence]] = None,
    ) -> dict:
        """Detect and update persistent ``FieldPieceTracker`` tracks at ``t_s``."""
        a_dets, c_dets, obs_grid = self.detect_frame(
            view_frames, robot_positions_m=robot_positions_m,
            reef_algae_present=reef_algae_present,
            robot_boxes=robot_boxes, person_boxes=person_boxes,
        )
        a_tracks = self.algae_tracker.update(
            t_s, [(d.x, d.y, d.conf) for d in a_dets],
            obs_grid=obs_grid, obs_cell_m=self.obs_cell_m,
        )
        c_tracks = self.coral_tracker.update(
            t_s, [(d.x, d.y, d.conf) for d in c_dets],
            obs_grid=obs_grid, obs_cell_m=self.obs_cell_m,
        )
        return {
            "t": round(float(t_s), 2),
            "algae_tracks": [tr.to_dict() for tr in a_tracks],
            "coral_tracks": [tr.to_dict() for tr in c_tracks],
            "algae_dets": [d.to_dict() for d in a_dets],
            "coral_dets": [d.to_dict() for d in c_dets],
        }
