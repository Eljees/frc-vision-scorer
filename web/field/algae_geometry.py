"""2025 REEFSCAPE geometry for ALGAE, starting CORAL marks, PROCESSORs and BARGE NETs.

Complements ``web/field/reef_geometry.py`` (which covers the 72 CORAL branches
and 12 trough zones). All coordinates are in the WPILib field frame (metres,
origin at Blue-Right corner on the scoring-table side, +x toward Red, +y across
the field, +z up).

Physical constants from the 2025 Game Manual (V4/V13 §5.3–5.7, §6.3.4) and
fitted against real 2025hop broadcast footage + the welded 3D wireframe:

* **ALGAE:** 16.25 in (0.4128 m) diameter turquoise playground ball (radius
  0.2064 m).
* **Staged REEF ALGAE (12 total, 6 per REEF):** one ball per face nestled
  between its pair of branches, alternating HIGH (faces A/B, E/F, I/J:
  centre z ≈ 1.34 m, between L3 and L4) and LOW (faces C/D, G/H, K/L:
  centre z ≈ 0.93 m, between L2 and L3), inset ~0.06 m from the tag face.
* **Starting CORAL + ALGAE marks (6 total, 3 per alliance):** 48 in (1.219 m)
  from each alliance wall at y = 2.197, 4.026, 5.855 m. Each starts with a
  standing CORAL (z centre ≈ 0.151 m) and an ALGAE perched on top (z ≈ 0.48 m).
* **PROCESSOR (2 total, 1 per alliance):** rectangular opening 2 ft 4 in wide
  (0.711 m), 1 ft 8 in tall (0.508 m), bottom 7 in (0.178 m) above the carpet,
  centred under its AprilTag (Blue tag 16 on the scoring-table wall y = 0; Red
  tag 3 on the far wall y = W). Scored ALGAE roll down the chute into the
  OPPONENT'S Processor Area behind the guardrail.
* **BARGE NET (2 total, 1 per alliance):** 4 ft (1.219 m) wide in x along the
  midline (x = L/2), 12 ft (3.658 m) long in y per alliance, lowest pocket
  z = 1.93 m, top rim z ≈ 2.38 m. Blue NET is the far half (y > W/2, next to
  Blue HP behind Red Processor); Red NET is the near half (y < W/2, next to
  Red HP behind Blue Processor).

Pure NumPy; projection goes through ``View.project`` / ``CameraCalibration``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from web.field import reef_geometry as rgeo

IN = 0.0254
FT = 12 * IN

# Game-piece dimensions
ALGAE_DIAM_M = 16.25 * IN                  # 0.41275 m
ALGAE_RADIUS_M = ALGAE_DIAM_M * 0.5        # 0.206375 m
CORAL_LEN_M = rgeo.CORAL_LEN_M             # 0.301625 m
CORAL_OD_M = rgeo.CORAL_OD_M               # 0.1143 m
CORAL_FLOOR_Z_M = CORAL_OD_M * 0.5         # ~0.057 m lying flat on carpet
CORAL_MARK_Z_M = CORAL_LEN_M * 0.5         # ~0.151 m standing upright on mark
ALGAE_ON_CORAL_Z_M = CORAL_LEN_M + ALGAE_RADIUS_M - 0.025  # ~0.483 m perched on tube rim

# Staged REEF ALGAE (empirically verified on 2025hop main + both REEF cams)
REEF_ALGAE_HIGH_FACES = frozenset({"AB", "EF", "IJ"})
REEF_ALGAE_Z_HIGH_M = 1.34
REEF_ALGAE_Z_LOW_M = 0.93
REEF_ALGAE_INSET_M = 0.06

# Starting CORAL / ALGAE mark positions (Manual Fig 6-2, welded field)
CORAL_MARK_WALL_DIST_M = 48.0 * IN         # 1.2192 m from alliance wall
CORAL_MARK_Y_OFFSETS_M = (-72.0 * IN, 0.0, 72.0 * IN)  # ±1.8288 m around field centre y

# PROCESSOR dimensions (Manual §5.5 + welded wireframe)
PROCESSOR_TAGS = {"blue": 16, "red": 3}
PROCESSOR_OPEN_W_M = 28.0 * IN             # 0.7112 m (2 ft 4 in)
PROCESSOR_OPEN_H_M = 20.0 * IN             # 0.5080 m (1 ft 8 in)
PROCESSOR_OPEN_Z0_M = 7.0 * IN             # 0.1778 m (7 in off carpet)
PROCESSOR_OPEN_Z1_M = PROCESSOR_OPEN_Z0_M + PROCESSOR_OPEN_H_M  # 0.6858 m
PROCESSOR_CHUTE_DEPTH_M = 0.55             # chute depth behind guardrail
PROCESSOR_CHUTE_RUN_M = 1.35               # chute exit ramp length toward midfield
PROCESSOR_ROBOT_STANDOFF_M = 0.72          # typical robot centre distance from wall when scoring

# BARGE NET dimensions (Manual §5.4.2 + welded wireframe)
NET_WIDTH_X_M = 1.12                       # inner mesh width across midline (wireframe 8.217..9.333)
NET_LENGTH_Y_M = 3.68                      # ~12 ft per alliance half
NET_GAP_Y_M = 0.16                         # half-gap at centre truss
NET_BOTTOM_Z_M = 1.93                      # 6 ft 4 in lowest point of suspended mesh
NET_RIM_Z_M = 2.38                         # upper rim where balls drop in
BARGE_TRUSS_Z_TOP_M = 2.57                 # top of barge truss

# BARGE ZONE & CAGES (Manual §5.2, §5.4, §5.4.1 + welded wireframe)
BARGE_ZONE_HALF_X_M = 0.584                # 3 ft 10 in (1.168 m) total width across midline: 8.190..9.358
BARGE_ZONE_Y_GAP_M = 0.305                 # centre truss clearance from midline y=4.026 -> 3.721 / 4.331
CAGE_Y_OFFSETS_M = (1.054, 2.143, 3.235)   # 3 ft 5.5 in, 7 ft 0.375 in, 10 ft 7.375 in from y_mid
CAGE_WIDTH_M = 0.1873                      # 7 3/8 in square outside dimension
CAGE_HEIGHT_M = 0.6096                     # 2 ft tall welded frame
CAGE_DEEP_Z0_M = 0.0794                    # 3 1/8 in off carpet (deep cage)
CAGE_SHALLOW_Z0_M = 0.7652                 # 2 ft 6 1/8 in off carpet (shallow cage)
CAGE_TRUSS_PIVOT_Z_M = 1.57                # horizontal barge truss where chains hang

# REEF hexagonal footprint (for floor-piece exclusion)
REEF_APOTHEM_M = 0.832                     # centre to tag face
REEF_CIRCUMRADIUS_M = REEF_APOTHEM_M / np.cos(np.pi / 6.0)  # ~0.961 m


# ---------------------------------------------------------------- dataclasses


@dataclass(frozen=True)
class ReefAlgaeSlot:
    """One of the 12 staged ALGAE positions on the two REEFs."""
    alliance: str          # "blue" or "red"
    face: str              # e.g. "AB", "CD", ..., "KL"
    tag_id: int
    level: str             # "high" or "low"
    center: np.ndarray     # (3,) sphere centre in field metres
    normal: np.ndarray     # (3,) outward face normal (horizontal)
    radius_m: float = ALGAE_RADIUS_M

    @property
    def key(self) -> str:
        return f"{self.alliance}_{self.face}_algae"

    def sphere_outline(self, cam_pos: np.ndarray, n: int = 16,
                       radius_scale: float = 1.0) -> np.ndarray:
        """(n, 3) points on the sphere's apparent silhouette limb as seen from
        ``cam_pos`` (exact circle perpendicular to the viewing ray)."""
        c = np.asarray(self.center, float)
        d = np.asarray(cam_pos, float) - c
        dist = float(np.linalg.norm(d))
        if dist <= 1e-6:
            return np.repeat(c[None, :], n, axis=0)
        d = d / dist
        ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(d, ref)
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        r = self.radius_m * float(radius_scale)
        # Angular perspective correction for finite viewing distance
        if dist > r * 1.05:
            cos_t = r / dist
            sin_t = float(np.sqrt(max(0.0, 1.0 - cos_t * cos_t)))
            limb_c = c + d * (r * cos_t)
            limb_r = r * sin_t
        else:
            limb_c, limb_r = c, r
        th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        return limb_c[None, :] + (np.outer(np.cos(th), u) + np.outer(np.sin(th), v)) * limb_r


@dataclass(frozen=True)
class CoralMark:
    """One of the 6 starting CORAL + ALGAE marks (3 per alliance)."""
    alliance: str
    index: int             # 0 (near scoring table), 1 (centre), 2 (far)
    xy: np.ndarray         # (2,) field metres
    coral_center: np.ndarray   # (3,) standing CORAL centre
    algae_center: np.ndarray   # (3,) perched ALGAE centre

    @property
    def key(self) -> str:
        return f"{self.alliance}_mark_{self.index}"


@dataclass(frozen=True)
class ProcessorZone:
    """One alliance's PROCESSOR slot, chute ramp, robot scoring pose and receiving HP zone.

    Note: ``alliance`` is the alliance that SCORES into this processor (and gets
    +6 points). ``receiving_hp_alliance`` is the OPPONENT alliance whose Human
    Player receives the ball out of the chute and can throw it into their own NET.
    """
    alliance: str
    receiving_hp_alliance: str
    tag_id: int
    tag_center: np.ndarray        # (3,)
    inward_normal: np.ndarray     # (3,) pointing INTO the field (+y for blue, -y for red)
    opening_corners: np.ndarray   # (4, 3) rectangle of the opening in the guardrail
    chute_box: np.ndarray         # (8, 3) 3D volume of the exit chute behind the guardrail
    scoring_pose_xy: np.ndarray   # (2,) where a scoring robot stands inside the field
    hp_zone_xy: np.ndarray        # (2,) where the receiving Human Player stands behind the wall


@dataclass(frozen=True)
class BargeNetZone:
    """One alliance's half of the BARGE NET."""
    alliance: str                 # alliance that scores in this net
    x_bounds: tuple               # (x0, x1) across midline
    y_bounds: tuple               # (y0, y1) along the barge
    z_bottom: float               # pocket bottom (~1.93 m)
    z_rim: float                  # upper rim (~2.38 m)
    rim_corners: np.ndarray       # (4, 3) top opening rectangle
    pocket_corners: np.ndarray    # (4, 3) bottom pocket rectangle
    hp_alliance: str              # same as alliance (own HP throws here)
    hp_origin_xy: np.ndarray      # (2,) where this alliance's HP throws from


@dataclass(frozen=True)
class CageSlot:
    """One of the 6 hanging CAGES on the BARGE (3 per alliance, index 0 = closest to centre truss)."""
    alliance: str                 # "blue" or "red"
    index: int                    # 0 (inner/truss), 1 (middle), 2 (outer/guardrail)
    xy: np.ndarray                # (2,) hanging centre (8.774, y_k)
    pivot_xyz: np.ndarray         # (3,) chain attachment point on truss (z=1.57 m)
    deep_z: tuple                 # (z0, z1) deep hanging bounds
    shallow_z: tuple              # (z0, z1) shallow hanging bounds

    @property
    def key(self) -> str:
        return f"{self.alliance[0].upper()}{self.index}"

    def prism_corners(self, mode: str = "deep", pad_xy_m: float = 0.0, pad_z_m: float = 0.0) -> np.ndarray:
        """(8, 3) corners of the hanging cage box."""
        z0, z1 = self.deep_z if mode == "deep" else self.shallow_z
        hw = CAGE_WIDTH_M * 0.5 + float(pad_xy_m)
        cx, cy = float(self.xy[0]), float(self.xy[1])
        return np.array([
            [cx + dx, cy + dy, z]
            for z in (max(0.0, z0 - pad_z_m), z1 + pad_z_m)
            for (dx, dy) in ((-hw, -hw), (hw, -hw), (hw, hw), (-hw, hw))
        ], float)


@dataclass(frozen=True)
class BargeZone:
    """One alliance's BARGE ZONE carpet rectangle (for PARK scoring)."""
    alliance: str
    x_bounds: tuple               # (x0, x1)
    y_bounds: tuple               # (y0, y1)
    corners: np.ndarray           # (4, 3) floor rectangle at z=0

    def contains_robot(self, xy: np.ndarray, bumper_radius_m: float = 0.48) -> bool:
        """True if a robot centred at ``xy`` overlaps this alliance's BARGE ZONE tape."""
        x, y = float(xy[0]), float(xy[1])
        return (
            self.x_bounds[0] - bumper_radius_m <= x <= self.x_bounds[1] + bumper_radius_m
            and self.y_bounds[0] - bumper_radius_m <= y <= self.y_bounds[1] + bumper_radius_m
        )

    def distance_to(self, xy: np.ndarray) -> float:
        """Euclidean distance (m) from ``xy`` to the BARGE ZONE rectangle (0 if inside)."""
        x, y = float(xy[0]), float(xy[1])
        dx = max(self.x_bounds[0] - x, 0.0, x - self.x_bounds[1])
        dy = max(self.y_bounds[0] - y, 0.0, y - self.y_bounds[1])
        return float(np.hypot(dx, dy))


# ---------------------------------------------------------------- builders


def field_dimensions(field) -> tuple[float, float]:
    """(length_m, width_m) from a 2025 FieldModel."""
    return float(field.length_m), float(field.width_m)


def reef_centers(field) -> dict[str, np.ndarray]:
    """{'blue': (2,), 'red': (2,)} REEF hexagon centres in field metres."""
    by_a: dict[str, list] = {"blue": [], "red": []}
    for f in rgeo.reef_faces(field):
        by_a[f.alliance].append(f.center[:2])
    return {a: np.mean(pts, axis=0) for a, pts in by_a.items()}


def reef_algae_slots(field, high_faces: frozenset = REEF_ALGAE_HIGH_FACES) -> list[ReefAlgaeSlot]:
    """The 12 staged REEF ALGAE slots (6 per REEF)."""
    out = []
    for f in rgeo.reef_faces(field):
        is_high = f.letters in high_faces
        z = REEF_ALGAE_Z_HIGH_M if is_high else REEF_ALGAE_Z_LOW_M
        xy = f.center[:2] - f.normal[:2] * REEF_ALGAE_INSET_M
        out.append(ReefAlgaeSlot(
            alliance=f.alliance,
            face=f.letters,
            tag_id=f.tag_id,
            level="high" if is_high else "low",
            center=np.array([xy[0], xy[1], z], float),
            normal=f.normal.copy(),
        ))
    return out


def coral_marks(field) -> list[CoralMark]:
    """The 6 starting CORAL+ALGAE marks (3 per alliance)."""
    L, W = field_dimensions(field)
    cy = W * 0.5
    out = []
    for alliance, x in (("blue", CORAL_MARK_WALL_DIST_M), ("red", L - CORAL_MARK_WALL_DIST_M)):
        for idx, dy in enumerate(CORAL_MARK_Y_OFFSETS_M):
            y = cy + dy
            out.append(CoralMark(
                alliance=alliance,
                index=idx,
                xy=np.array([x, y], float),
                coral_center=np.array([x, y, CORAL_MARK_Z_M], float),
                algae_center=np.array([x, y, ALGAE_ON_CORAL_Z_M], float),
            ))
    return out


def processor_zones(field) -> dict[str, ProcessorZone]:
    """Blue and Red PROCESSOR zones from the 2025 AprilTag layout."""
    L, W = field_dimensions(field)
    out = {}
    for alliance, tid in PROCESSOR_TAGS.items():
        opp = "red" if alliance == "blue" else "blue"
        t = np.asarray(field.tag_translation(tid), float)
        inward = np.array([0.0, 1.0, 0.0]) if alliance == "blue" else np.array([0.0, -1.0, 0.0])
        hw = PROCESSOR_OPEN_W_M * 0.5
        y_wall = 0.0 if alliance == "blue" else W
        opening = np.array([
            [t[0] - hw, y_wall, PROCESSOR_OPEN_Z0_M],
            [t[0] + hw, y_wall, PROCESSOR_OPEN_Z0_M],
            [t[0] + hw, y_wall, PROCESSOR_OPEN_Z1_M],
            [t[0] - hw, y_wall, PROCESSOR_OPEN_Z1_M],
        ], float)
        # Exit chute extends behind the guardrail AND toward midfield into the HP's Processor Area
        if alliance == "blue":
            cx0, cx1 = t[0] - hw, t[0] + PROCESSOR_CHUTE_RUN_M
            cy0, cy1 = -PROCESSOR_CHUTE_DEPTH_M, 0.02
            hp_xy = np.array([t[0] + 0.95, -0.75], float)
        else:
            cx0, cx1 = t[0] - PROCESSOR_CHUTE_RUN_M, t[0] + hw
            cy0, cy1 = W - 0.02, W + PROCESSOR_CHUTE_DEPTH_M
            hp_xy = np.array([t[0] - 0.95, W + 0.75], float)
        chute = np.array([
            [x, y, z]
            for z in (0.02, 0.60)
            for (x, y) in ((cx0, cy0), (cx1, cy0), (cx1, cy1), (cx0, cy1))
        ], float)
        pose_xy = np.array([t[0], y_wall + inward[1] * PROCESSOR_ROBOT_STANDOFF_M], float)
        out[alliance] = ProcessorZone(
            alliance=alliance,
            receiving_hp_alliance=opp,
            tag_id=tid,
            tag_center=t,
            inward_normal=inward,
            opening_corners=opening,
            chute_box=chute,
            scoring_pose_xy=pose_xy,
            hp_zone_xy=hp_xy,
        )
    return out


def barge_net_zones(field) -> dict[str, BargeNetZone]:
    """Blue (far half, y > W/2) and Red (near half, y < W/2) BARGE NET zones."""
    L, W = field_dimensions(field)
    cx = L * 0.5
    cy = W * 0.5
    hx = NET_WIDTH_X_M * 0.5
    procs = processor_zones(field)
    specs = {
        # Blue HP stands behind Red processor (y > W) and throws into Blue net (y > W/2)
        "blue": ((cx - hx, cx + hx), (cy + NET_GAP_Y_M, min(W - 0.14, cy + NET_GAP_Y_M + NET_LENGTH_Y_M)),
                 procs["red"].hp_zone_xy),
        # Red HP stands behind Blue processor (y < 0) and throws into Red net (y < W/2)
        "red": ((cx - hx, cx + hx), (max(0.14, cy - NET_GAP_Y_M - NET_LENGTH_Y_M), cy - NET_GAP_Y_M),
                procs["blue"].hp_zone_xy),
    }
    out = {}
    for alliance, (xb, yb, hp_xy) in specs.items():
        x0, x1 = xb
        y0, y1 = yb
        rim = np.array([[x0, y0, NET_RIM_Z_M], [x1, y0, NET_RIM_Z_M],
                        [x1, y1, NET_RIM_Z_M], [x0, y1, NET_RIM_Z_M]], float)
        pocket = np.array([[x0, y0, NET_BOTTOM_Z_M], [x1, y0, NET_BOTTOM_Z_M],
                           [x1, y1, NET_BOTTOM_Z_M], [x0, y1, NET_BOTTOM_Z_M]], float)
        out[alliance] = BargeNetZone(
            alliance=alliance,
            x_bounds=xb,
            y_bounds=yb,
            z_bottom=NET_BOTTOM_Z_M,
            z_rim=NET_RIM_Z_M,
            rim_corners=rim,
            pocket_corners=pocket,
            hp_alliance=alliance,
            hp_origin_xy=hp_xy.copy(),
        )
    return out


def cage_slots(field) -> list[CageSlot]:
    """The 6 hanging CAGES (3 Blue on y > W/2, 3 Red on y < W/2; index 0 nearest truss)."""
    L, W = field_dimensions(field)
    cx, cy = L * 0.5, W * 0.5
    deep_z = (CAGE_DEEP_Z0_M, CAGE_DEEP_Z0_M + CAGE_HEIGHT_M)
    shallow_z = (CAGE_SHALLOW_Z0_M, CAGE_SHALLOW_Z0_M + CAGE_HEIGHT_M)
    out = []
    for alliance, sign in (("blue", +1.0), ("red", -1.0)):
        for idx, dy in enumerate(CAGE_Y_OFFSETS_M):
            y = cy + sign * dy
            out.append(CageSlot(
                alliance=alliance,
                index=idx,
                xy=np.array([cx, y], float),
                pivot_xyz=np.array([cx, y, CAGE_TRUSS_PIVOT_Z_M], float),
                deep_z=deep_z,
                shallow_z=shallow_z,
            ))
    return out


def barge_zones(field) -> dict[str, BargeZone]:
    """Blue (y > W/2) and Red (y < W/2) BARGE ZONE carpet rectangles."""
    L, W = field_dimensions(field)
    cx, cy = L * 0.5, W * 0.5
    xb = (cx - BARGE_ZONE_HALF_X_M, cx + BARGE_ZONE_HALF_X_M)
    specs = {
        "blue": (cy + BARGE_ZONE_Y_GAP_M, W),
        "red": (0.0, cy - BARGE_ZONE_Y_GAP_M),
    }
    out = {}
    for al, yb in specs.items():
        x0, x1 = xb
        y0, y1 = yb
        corners = np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]], float)
        out[al] = BargeZone(alliance=al, x_bounds=xb, y_bounds=yb, corners=corners)
    return out


# ---------------------------------------------------------------- projection helpers


def sphere_projected_radius_px(view, center_xyz: np.ndarray,
                               radius_m: float = ALGAE_RADIUS_M) -> Optional[float]:
    """Expected apparent radius (in panel pixels) of a sphere of ``radius_m``
    centred at ``center_xyz`` when projected into ``view``."""
    c = np.asarray(center_xyz, float).reshape(3)
    d = np.asarray(view.cam_pos, float).reshape(3) - c
    dist = float(np.linalg.norm(d))
    if dist <= radius_m * 1.1:
        return None
    d = d / dist
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(d, ref)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    pts = np.vstack([c, c + u * radius_m, c - u * radius_m, c + v * radius_m, c - v * radius_m])
    uv, ok = view.project(pts)
    if not ok.all():
        return None
    dists = np.linalg.norm(uv[1:] - uv[0:1], axis=1)
    return float(np.mean(dists))


def coral_projected_size_px(view, xy: np.ndarray,
                            z: float = CORAL_FLOOR_Z_M) -> Optional[tuple[float, float]]:
    """Expected (diameter_px, length_px) of a CORAL tube at field ``(x, y, z)``."""
    r_d = sphere_projected_radius_px(view, np.array([xy[0], xy[1], z]), CORAL_OD_M * 0.5)
    r_l = sphere_projected_radius_px(view, np.array([xy[0], xy[1], z]), CORAL_LEN_M * 0.5)
    if r_d is None or r_l is None:
        return None
    return (2.0 * r_d, 2.0 * r_l)


def point_in_reef_hexagon(xy: np.ndarray, centers: dict[str, np.ndarray],
                          margin_m: float = 0.08) -> bool:
    """True if 2D carpet point ``xy`` lies inside either REEF hexagonal base
    (expanded outward by ``margin_m``)."""
    p = np.asarray(xy, float)[:2]
    r_max = REEF_CIRCUMRADIUS_M + float(margin_m)
    # Approximate with tight circumradius first, then exact 6-face half-plane test
    apothem = REEF_APOTHEM_M + float(margin_m)
    angles = np.radians(np.arange(0, 360, 60))
    normals = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    for c in centers.values():
        d = p - c
        if float(np.dot(d, d)) > r_max * r_max:
            continue
        if np.all((normals @ d) <= apothem):
            return True
    return False


def reef_prism_points(center_xy: np.ndarray, z_lo: float = 0.0, z_hi: float = 1.95,
                      margin_m: float = 0.12) -> np.ndarray:
    """(12, 3) vertices of a hexagonal prism enclosing a REEF (base to L4 tips)."""
    r = (REEF_APOTHEM_M + float(margin_m)) / np.cos(np.pi / 6.0)
    # Faces have normals at 0, 60, ..., 300 deg -> vertices at 30, 90, ..., 330 deg
    ang = np.radians(np.arange(30, 390, 60))
    ring = np.stack([center_xy[0] + r * np.cos(ang), center_xy[1] + r * np.sin(ang)], axis=1)
    return np.vstack([
        np.column_stack([ring, np.full(6, z_lo)]),
        np.column_stack([ring, np.full(6, z_hi)]),
    ])
