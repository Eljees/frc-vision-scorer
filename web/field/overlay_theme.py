"""Shared Kinetic Sports (Option B) broadcast overlay theme for 2023–2025 FRC videos.

Provides fast tight-ROI compositing primitives used by:
  - scripts/unified_overlay_2025.py  (2025 REEFSCAPE)
  - scripts/crescendo_overlay.py     (2024 CRESCENDO)
  - scripts/chargedup_overlay.py     (2023 CHARGED UP)

Design language:
  - Chamfered dark-slate frosted-glass cards with electric alliance accent strips
    and subtle diagonal speed slashes.
  - Perspective elliptical floor halos & robot spotlight rings.
  - Tapered comet-tail trajectory arcs with glowing cores and impact ripples.
  - 2x-supersampled CourtVision 2D scoring maps with alliance territory washes,
    heading chevrons, velocity trails, and game-specific live scoring layers.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Palette (RGB)
# ---------------------------------------------------------------------------
KINETIC = {
    "panel_bg": (10, 11, 18, 226),
    "panel_bg2": (18, 20, 34, 238),
    "panel_border": (90, 210, 255, 120),
    "blue": (0, 184, 255),
    "red": (255, 42, 92),
    "gold": (255, 214, 10),
    "algae": (0, 255, 214),
    "coral": (255, 255, 255),
    "note": (255, 118, 12),
    "cone": (255, 230, 0),
    "cube": (198, 86, 255),
    "green": (38, 255, 152),
    "ink": (255, 255, 255),
    "muted": (164, 174, 202),
    "map_bg": (11, 13, 22, 238),
    "map_grid": (56, 62, 92, 120),
}

TEAM_PAL_BLUE = [(56, 189, 248), (129, 140, 248), (52, 211, 153)]
TEAM_PAL_RED = [(251, 113, 133), (251, 191, 36), (249, 115, 22)]

_FONT_DIRS = [
    Path("/usr/share/fonts/opentype/fira"),
    Path("/usr/share/fonts/truetype/fira"),
    Path("/usr/share/fonts/truetype/noto"),
    Path("/usr/share/fonts/truetype/dejavu"),
]
_FONT_FILES = {
    "cond_heavy": ["FiraSansCondensed-ExtraBold.otf", "NotoSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "cond_bold": ["FiraSansCondensed-Bold.otf", "NotoSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "cond_semi": ["FiraSansCondensed-SemiBold.otf", "NotoSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "cond_med": ["FiraSansCondensed-Medium.otf", "NotoSans-Regular.ttf", "DejaVuSans.ttf"],
    "bold": ["FiraSans-Bold.otf", "NotoSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "semi": ["FiraSans-SemiBold.otf", "NotoSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "reg": ["FiraSans-Regular.otf", "NotoSans-Regular.ttf", "DejaVuSans.ttf"],
    "mono_bold": ["FiraMono-Bold.otf", "DejaVuSansMono-Bold.ttf"],
    "mono": ["FiraMono-Medium.otf", "DejaVuSansMono.ttf"],
}
_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(style: str, size: int) -> ImageFont.FreeTypeFont:
    key = (style, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    for name in _FONT_FILES.get(style, _FONT_FILES["reg"]):
        for d in _FONT_DIRS:
            p = d / name
            if p.is_file():
                f = ImageFont.truetype(str(p), size)
                _FONT_CACHE[key] = f
                return f
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def rgb2bgr(c: tuple[int, int, int]) -> tuple[int, int, int]:
    return (c[2], c[1], c[0])


def rgba(rgb: tuple[int, int, int], a: int) -> tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], a)


# ---------------------------------------------------------------------------
# Fast Tight-ROI Compositing Primitives
# ---------------------------------------------------------------------------
_CARD_SHELL_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_CALLOUT_CACHE: dict[tuple, Image.Image] = {}


def _get_card_shell(
    w: int,
    h: int,
    accent: Optional[tuple[int, int, int]],
    accent_side: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = (w, h, accent, accent_side)
    if key in _CARD_SHELL_CACHE:
        return _CARD_SHELL_CACHE[key]

    P = KINETIC
    cut = min(14, h // 4, w // 10)
    poly = [(cut, 0), (w - 1, 0), (w - 1, h - 1 - cut), (w - 1 - cut, h - 1), (0, h - 1), (0, cut)]

    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)

    ov = Image.new("RGBA", (w, h), P["panel_bg"])
    od = ImageDraw.Draw(ov, "RGBA")
    for yy in range(min(h, 34)):
        a = int(16 * (1.0 - yy / 34.0))
        od.line([(0, yy), (w, yy)], fill=(255, 255, 255, a))
    if accent is not None:
        od.polygon([(w - 42, 0), (w - 22, 0), (w - 52, h), (w - 72, h)], fill=rgba(accent, 22))
        if accent_side == "top":
            od.rectangle((0, 0, w, 3), fill=rgba(accent, 245))
        elif accent_side == "left":
            od.rectangle((0, 0, 4, h), fill=rgba(accent, 245))
        elif accent_side == "split":
            od.rectangle((0, 0, w // 2, 3), fill=rgba(P["blue"], 245))
            od.rectangle((w // 2, 0, w, 3), fill=rgba(P["red"], 245))

    od.polygon(poly, outline=rgba(accent, 155) if accent else P["panel_border"], width=1)

    ov_np = np.asarray(ov, dtype=np.uint8)
    ov_bgr = ov_np[:, :, [2, 1, 0]].astype(np.float32)
    ov_a = ov_np[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    mask_f = np.asarray(mask, dtype=np.float32)[:, :, None] * (1.0 / 255.0)
    _CARD_SHELL_CACHE[key] = (ov_bgr, ov_a, mask_f)
    return ov_bgr, ov_a, mask_f


def composite_rgba_roi(frame_bgr: np.ndarray, rgba_img: Image.Image, x0: int, y0: int) -> None:
    """Alpha-composite a PIL RGBA image onto a BGR frame at (x0, y0)."""
    H, W = frame_bgr.shape[:2]
    iw, ih = rgba_img.size
    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    dx1 = min(W, x0 + iw)
    dy1 = min(H, y0 + ih)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    arr = np.asarray(rgba_img, dtype=np.uint8)[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    a = arr[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    src_bgr = arr[:, :, [2, 1, 0]].astype(np.float32)
    dst = frame_bgr[dy0:dy1, dx0:dx1].astype(np.float32)
    frame_bgr[dy0:dy1, dx0:dx1] = np.clip(dst * (1.0 - a) + src_bgr * a, 0, 255).astype(np.uint8)


def draw_chamfered_card(
    frame_bgr: np.ndarray,
    box: tuple[int, int, int, int],
    accent: Optional[tuple[int, int, int]] = None,
    accent_side: str = "top",
) -> None:
    """Fast frosted-glass chamfered Kinetic card drawn directly on BGR frame."""
    H, W = frame_bgr.shape[:2]
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])
    w, h = x1 - x0, y1 - y0
    if w <= 4 or h <= 4:
        return
    roi = frame_bgr[y0:y1, x0:x1]
    small = cv2.resize(roi, (max(2, w // 4), max(2, h // 4)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (7, 7), 0)
    blurred = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    ov_bgr, ov_a, mask_f = _get_card_shell(w, h, accent, accent_side)
    card = blurred * (1.0 - ov_a) + ov_bgr * ov_a
    out = roi.astype(np.float32) * (1.0 - mask_f) + card * mask_f
    frame_bgr[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)


def draw_translucent_poly(
    frame_bgr: np.ndarray,
    pts: np.ndarray,
    color_rgb: tuple[int, int, int],
    fill_alpha: float,
    outline_rgb: tuple[int, int, int],
    outline_w: int = 2,
) -> None:
    """Tight-ROI translucent polygon fill + anti-aliased outline."""
    H, W = frame_bgr.shape[:2]
    x0 = max(0, int(pts[:, 0].min()) - 4)
    y0 = max(0, int(pts[:, 1].min()) - 4)
    x1 = min(W, int(pts[:, 0].max()) + 5)
    y1 = min(H, int(pts[:, 1].max()) + 5)
    if x1 <= x0 or y1 <= y0:
        return
    local = pts - np.array([x0, y0], dtype=np.int32)
    roi = frame_bgr[y0:y1, x0:x1]
    if fill_alpha > 0.01:
        tmp = roi.copy()
        cv2.fillPoly(tmp, [local], rgb2bgr(color_rgb), cv2.LINE_AA)
        cv2.addWeighted(tmp, fill_alpha, roi, 1.0 - fill_alpha, 0.0, roi)
    if outline_w > 0:
        cv2.polylines(roi, [local], True, rgb2bgr(outline_rgb), outline_w, cv2.LINE_AA)


def draw_comet_arc(
    frame_bgr: np.ndarray,
    pts: list[tuple[float, float]],
    color_rgb: tuple[int, int, int],
) -> None:
    """Kinetic tapered comet-tail trajectory arc with soft glow and impact ripple."""
    if len(pts) < 2:
        return
    H, W = frame_bgr.shape[:2]
    arr = np.array(pts, dtype=np.int32)
    pad = 24
    x0 = max(0, int(arr[:, 0].min()) - pad)
    y0 = max(0, int(arr[:, 1].min()) - pad)
    x1 = min(W, int(arr[:, 0].max()) + pad)
    y1 = min(H, int(arr[:, 1].max()) + pad)
    if x1 <= x0 or y1 <= y0:
        return
    local = arr - np.array([x0, y0], dtype=np.int32)
    bgr = rgb2bgr(color_rgb)
    glow = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
    n = len(local) - 1
    for i in range(n):
        frac = (i + 1) / max(n, 1)
        cv2.line(glow, tuple(local[i]), tuple(local[i + 1]), bgr, max(4, int(14 * frac)), cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (15, 15), 0)
    roi = frame_bgr[y0:y1, x0:x1]
    frame_bgr[y0:y1, x0:x1] = cv2.add(roi, (glow.astype(np.float32) * 0.68).astype(np.uint8))
    roi = frame_bgr[y0:y1, x0:x1]
    for i in range(n):
        frac = (i + 1) / max(n, 1)
        w_c = max(2, int(5 * frac))
        cv2.line(roi, tuple(local[i]), tuple(local[i + 1]), bgr, w_c, cv2.LINE_AA)
        if frac > 0.45:
            cv2.line(roi, tuple(local[i]), tuple(local[i + 1]), (255, 255, 255), max(1, w_c - 2), cv2.LINE_AA)
    tip = tuple(local[-1])
    cv2.circle(roi, tip, 16, bgr, 1, cv2.LINE_AA)
    cv2.circle(roi, tip, 11, bgr, 2, cv2.LINE_AA)
    cv2.circle(roi, tip, 6, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(roi, tip, 6, bgr, 2, cv2.LINE_AA)


def draw_floor_piece(
    frame_bgr: np.ndarray,
    u: float,
    v: float,
    color_rgb: tuple[int, int, int],
    shape: str = "circle",
) -> None:
    """Perspective elliptical ground halo + crisp shaped pip (triangle for Cone, diamond for others)."""
    u, v = int(round(u)), int(round(v))
    H, W = frame_bgr.shape[:2]
    if not (22 <= u < W - 22 and 22 <= v < H - 22):
        return
    bgr = rgb2bgr(color_rgb)
    rx, ry = (18, 9) if shape == "circle" else (15, 8)
    roi = frame_bgr[v - ry - 4:v + ry + 10, u - rx - 6:u + rx + 7]
    if roi.size:
        tmp = roi.copy()
        cv2.ellipse(tmp, (rx + 6, ry + 8), (rx, ry), 0, 0, 360, bgr, -1, cv2.LINE_AA)
        cv2.addWeighted(tmp, 0.24, roi, 0.76, 0.0, roi)
    cv2.ellipse(frame_bgr, (u, v + 4), (rx, ry), 0, 0, 360, bgr, 2, cv2.LINE_AA)
    cv2.ellipse(frame_bgr, (u, v + 4), (rx + 4, ry + 3), 0, 0, 360, bgr, 1, cv2.LINE_AA)
    if shape == "triangle":
        pts = np.array([[u, v - 7], [u - 6, v + 4], [u + 6, v + 4]], dtype=np.int32)
    else:
        pts = np.array([[u, v - 6], [u + 6, v], [u, v + 6], [u - 6, v]], dtype=np.int32)
    cv2.fillConvexPoly(frame_bgr, pts, bgr, cv2.LINE_AA)
    cv2.polylines(frame_bgr, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)


def draw_callout(
    frame_bgr: np.ndarray,
    pos: tuple[int, int],
    target: Optional[tuple[int, int]],
    primary: str,
    badge: str,
    accent: tuple[int, int, int],
) -> None:
    """Chamfered callout pill with solid high-contrast badge and optional leader line."""
    P = KINETIC
    ckey = (primary, badge, accent)
    if ckey not in _CALLOUT_CACHE:
        f1 = font("cond_bold", 16)
        f2 = font("mono_bold", 14)
        tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        w1 = int(tmp.textlength(primary, font=f1))
        w2 = int(tmp.textlength(badge, font=f2)) if badge else 0
        pad_x = 10
        gap = 8 if badge else 0
        pw = pad_x * 2 + w1 + gap + (w2 + 10 if badge else 0) + 4
        ph = 28
        im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.text((pad_x + 2, 5), primary, font=f1, fill=P["ink"])
        if badge:
            bx = pad_x + 2 + w1 + gap
            d.rectangle((bx, 4, bx + w2 + 10, ph - 4), fill=rgba(accent, 240))
            d.text((bx + 5, 6), badge, font=f2, fill=(10, 12, 18, 255))
        _CALLOUT_CACHE[ckey] = im
    im = _CALLOUT_CACHE[ckey]
    pw, ph = im.size
    H, W = frame_bgr.shape[:2]
    x0 = max(8, min(W - pw - 8, int(pos[0])))
    y0 = max(8, min(H - ph - 8, int(pos[1])))

    if target is not None:
        ax = x0 + pw // 2
        ay = y0 + ph if target[1] > y0 else y0
        bgr = rgb2bgr(accent)
        cv2.line(frame_bgr, (ax, ay), (int(target[0]), int(target[1])), bgr, 2, cv2.LINE_AA)
        cv2.circle(frame_bgr, (int(target[0]), int(target[1])), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame_bgr, (int(target[0]), int(target[1])), 4, bgr, 2, cv2.LINE_AA)

    draw_chamfered_card(frame_bgr, (x0, y0, x0 + pw, y0 + ph), accent=accent, accent_side="left")
    composite_rgba_roi(frame_bgr, im, x0, y0)


def draw_robot_spotlight(
    frame_bgr: np.ndarray,
    u: float,
    v: float,
    team: str,
    accent: tuple[int, int, int],
) -> None:
    """Multi-ring CourtVision perspective spotlight under a scoring robot + team tag."""
    u, v = int(round(u)), int(round(v))
    H, W = frame_bgr.shape[:2]
    if not (35 <= u < W - 35 and 20 <= v < H - 45):
        return
    bgr = rgb2bgr(accent)
    roi = frame_bgr[v - 16:v + 17, u - 34:u + 35]
    if roi.size:
        tmp = roi.copy()
        cv2.ellipse(tmp, (34, 16), (18, 8), 0, 0, 360, bgr, -1, cv2.LINE_AA)
        cv2.addWeighted(tmp, 0.25, roi, 0.75, 0.0, roi)
    cv2.ellipse(frame_bgr, (u, v), (30, 13), 0, 0, 360, bgr, 1, cv2.LINE_AA)
    cv2.ellipse(frame_bgr, (u, v), (23, 10), 0, 0, 360, bgr, 2, cv2.LINE_AA)
    cv2.ellipse(frame_bgr, (u, v), (17, 7), 0, 0, 360, (255, 255, 255), 1, cv2.LINE_AA)
    draw_callout(frame_bgr, (u - 28, v + 12), None, f"#{team}", "", accent)


# ---------------------------------------------------------------------------
# 2x-Supersampled CourtVision 2D Scoring Map Helpers
# ---------------------------------------------------------------------------
def make_map_canvas(w: int, h: int, title: str) -> tuple[Image.Image, ImageDraw.ImageDraw, int, int, int, int]:
    """Create 2x-supersampled CourtVision 2D field canvas with split accent header & territory washes."""
    S = 2
    P = KINETIC
    W, H = w * S, h * S
    im = Image.new("RGBA", (W, H), P["map_bg"])
    d = ImageDraw.Draw(im)

    hdr_h = 24 * S
    d.rectangle((0, 0, W, hdr_h), fill=P["panel_bg2"])
    d.line([(0, hdr_h), (W, hdr_h)], fill=P["panel_border"], width=S)
    d.rectangle((0, 0, W // 2, 3 * S), fill=rgba(P["blue"], 255))
    d.rectangle((W // 2, 0, W, 3 * S), fill=rgba(P["red"], 255))
    d.text((10 * S, 5 * S), title, font=font("cond_bold", 12 * S), fill=P["ink"])

    pad = 10 * S
    fx0, fy0, fx1, fy1 = pad, hdr_h + pad, W - pad, H - pad
    mx = (fx0 + fx1) // 2
    d.rectangle((fx0, fy0, mx, fy1), fill=(P["blue"][0] // 10, P["blue"][1] // 10, P["blue"][2] // 10, 238))
    d.rectangle((mx, fy0, fx1, fy1), fill=(P["red"][0] // 10, P["red"][1] // 10, P["red"][2] // 10, 238))

    for i in range(1, 8):
        gx = fx0 + int((fx1 - fx0) * i / 8)
        d.line([(gx, fy0), (gx, fy1)], fill=P["map_grid"], width=1)
    for j in range(1, 4):
        gy = fy0 + int((fy1 - fy0) * j / 4)
        d.line([(fx0, gy), (fx1, gy)], fill=P["map_grid"], width=1)
    d.rectangle((fx0, fy0, fx1, fy1), outline=(140, 156, 180, 175), width=S)
    return im, d, fx0, fy0, fx1, fy1


def draw_map_subtitle(d: ImageDraw.ImageDraw, w: int, subtitle: str) -> None:
    S = 2
    f = font("mono", 10 * S)
    d.text((w * S - int(d.textlength(subtitle, font=f)) - 10 * S, 6 * S), subtitle, font=f, fill=KINETIC["muted"])


def draw_map_robot(
    d: ImageDraw.ImageDraw,
    u: int,
    v: int,
    team: str,
    color: tuple[int, int, int],
    vel: Optional[tuple[float, float]] = None,
) -> None:
    """Draw a CourtVision robot token with halo, optional velocity trail & heading chevron."""
    S = 2
    r = 7 * S
    if vel is not None:
        vx, vy = vel
        spd = math.hypot(vx, vy)
        if spd > 0.25:
            ux, uy = vx / spd, -vy / spd
            tx, ty = int(u - ux * 16 * S), int(v - uy * 16 * S)
            d.line([(tx, ty), (u, v)], fill=rgba(color, 135), width=4 * S)
            hx, hy = u + ux * (r + 5 * S), v + uy * (r + 5 * S)
            px, py = -uy, ux
            d.polygon(
                [
                    (hx, hy),
                    (u + ux * (r + S) + px * 3.5 * S, v + uy * (r + S) + py * 3.5 * S),
                    (u + ux * (r + S) - px * 3.5 * S, v + uy * (r + S) - py * 3.5 * S),
                ],
                fill=(255, 255, 255, 235),
            )
    d.ellipse((u - r - 3 * S, v - r - 3 * S, u + r + 3 * S, v + r + 3 * S), outline=rgba(color, 130), width=2 * S)
    d.ellipse((u - r, v - r, u + r, v + r), fill=rgba(color, 245), outline=(255, 255, 255, 245), width=S + 1)
    f = font("cond_bold", 9 * S)
    lx, ly = u + r + 3 * S, v - 5 * S
    d.text((lx + 1, ly + 1), str(team), font=f, fill=(0, 0, 0, 210))
    d.text((lx, ly), str(team), font=f, fill=(245, 248, 255, 255))
