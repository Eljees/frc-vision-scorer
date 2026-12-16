#!/usr/bin/env python3
"""Visual spot-check contact sheets & full-match overlay video for 2025 unscored pieces + ALGAE scoring.

Renders the JSON output of ``scripts/algae_and_pieces.py`` onto broadcast video:
  * **12 staged REEF ALGAE** slots (turquoise circle while present, fading ring +
    dealgae flash + team label when removed).
  * **Floor ALGAE** (bright cyan circles with track IDs) and **Floor CORAL**
    (magenta/white boxes with track IDs) on the main view AND a crisp live
    **top-down 2-D field radar** inset showing every tracked floor piece, active
    REEF algae, and robot!
  * **PROCESSOR** opening polygons flashing +6 when scored (with scorer team).
  * **BARGE NET** polygons + glowing airborne trajectory trails colour-coded by
    scorer type (**team colour** for direct robot scores, **gold/amber** for
    Human Player throws!) + live HUD ticker of all ALGAE events and running
    PROCESSOR / NET counts vs TBA.
  * **Contact sheets**:
    - ``<match>_algae_events_sheet.jpg``: before / during / after crops for every
      counted PROCESSOR and BARGE NET event (showing trajectory + scorer badge!).
    - ``<match>_ground_sheet.jpg``: 6 snapshots across the match (pre, auto,
      early/mid/late teleop, endgame) with floor ALGAE/CORAL & REEF ALGAE overlays
      plus 2-D radar!

Usage:
  .venv/bin/python scripts/pieces_overlay_2025.py 2025hop_qm2 --sheet-only
  .venv/bin/python scripts/pieces_overlay_2025.py 2025hop_qm2
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import reef_events as E  # noqa: E402
from web.field import algae_geometry as ageo  # noqa: E402
from web.field.field_model import FieldModel  # noqa: E402

DATA_DIR = ROOT / f"data/prior_years/{E.EVENT}/algae_events"
OUT_DIR = ROOT / f"data/prior_years/{E.EVENT}/algae_overlay"

ALGAE_BGR = (230, 235, 30)       # bright cyan-turquoise
CORAL_BGR = (255, 80, 255)       # crisp magenta for floor coral boxes
ROBOT_BLUE_BGR = (255, 160, 40)
ROBOT_RED_BGR = (60, 75, 255)
HP_BGR = (30, 200, 255)          # bright amber-gold for Human Player throws!
PROC_FLASH_BGR = (80, 255, 120)  # emerald flash for processor score
DIM_GREY = (110, 110, 110)


def _draw_radar(field, doc: dict, gp_snap: dict, t_s: float,
                ra_slots, size=(340, 165)) -> np.ndarray:
    """Render a compact top-down 2-D field radar of floor CORAL, floor ALGAE & REEF ALGAE."""
    rw, rh = size
    L, W = ageo.field_dimensions(field)
    pad = 10
    sx = (rw - 2 * pad) / L
    sy = (rh - 2 * pad) / W

    def to_px(x, y):
        return (int(round(pad + x * sx)), int(round(rh - pad - y * sy)))

    img = np.full((rh, rw, 3), (36, 38, 42), np.uint8)
    # Field border & midline
    cv2.rectangle(img, to_px(0, W), to_px(L, 0), (95, 95, 100), 1)
    cv2.line(img, to_px(L * 0.5, 0), to_px(L * 0.5, W), (100, 100, 110), 1)

    # Barge net halves (Blue far y>W/2, Red near y<W/2)
    nets = ageo.barge_net_zones(field)
    for al, col in (("blue", (160, 90, 20)), ("red", (30, 40, 160))):
        nz = nets[al]
        p0 = to_px(nz.x_bounds[0], nz.y_bounds[1])
        p1 = to_px(nz.x_bounds[1], nz.y_bounds[0])
        cv2.rectangle(img, p0, p1, col, -1)
        cv2.rectangle(img, p0, p1, (200, 200, 200), 1)

    # REEF hexagons
    ctrs = ageo.reef_centers(field)
    for al, c in ctrs.items():
        ang = np.radians(np.arange(30, 390, 60))
        pts = np.array([to_px(c[0] + 0.96 * np.cos(a), c[1] + 0.96 * np.sin(a)) for a in ang], np.int32)
        col = (120, 60, 30) if al == "blue" else (40, 40, 130)
        cv2.fillConvexPoly(img, pts, col)
        cv2.polylines(img, [pts], True, (180, 180, 180), 1)

    # Active staged REEF ALGAE dots
    ra_by_key = {e["slot"]: e for e in doc["reef_algae"]}
    for sl in ra_slots:
        ev = ra_by_key.get(sl.key)
        present = True
        if ev and ev["removed"] and ev["t_removed"] is not None and t_s >= ev["t_removed"]:
            present = False
        pt = to_px(sl.center[0], sl.center[1])
        if present:
            cv2.circle(img, pt, 4, ALGAE_BGR, -1)
        else:
            cv2.circle(img, pt, 3, (80, 80, 80), 1)

    # Floor CORAL tracks
    for tr in gp_snap.get("coral_tracks", ()):
        pt = to_px(tr["x"], tr["y"])
        cv2.rectangle(img, (pt[0] - 3, pt[1] - 3), (pt[0] + 3, pt[1] + 3), (255, 255, 255), -1)
        cv2.rectangle(img, (pt[0] - 4, pt[1] - 4), (pt[0] + 4, pt[1] + 4), CORAL_BGR, 1)

    # Floor ALGAE tracks
    for tr in gp_snap.get("algae_tracks", ()):
        pt = to_px(tr["x"], tr["y"])
        col = ALGAE_BGR if tr.get("state") == "visible" else (140, 160, 70)
        cv2.circle(img, pt, 5, col, -1)
        cv2.circle(img, pt, 5, (20, 20, 20), 1)

    # Legend bar
    cv2.putText(img, f"FLOOR: A={len(gp_snap.get('algae_tracks',()))}  C={len(gp_snap.get('coral_tracks',()))}",
                (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    return img


def _draw_frame_overlay(frame: np.ndarray, t_s: float, field, views: dict,
                        doc: dict, gp_snap: dict, ra_slots, procs, nets) -> np.ndarray:
    vis = frame.copy()
    vmain = views["main"]
    ox, oy = vmain.origin
    cam_pos = np.asarray(vmain.cam_pos, float)

    # 1) Staged REEF ALGAE (present = thin cyan ring; recently removed = bright flash + team)
    ra_by_key = {e["slot"]: e for e in doc["reef_algae"]}
    for sl in ra_slots:
        ev = ra_by_key.get(sl.key)
        uv, ok = vmain.project(sl.sphere_outline(cam_pos, n=16, radius_scale=0.92))
        if not ok.all():
            continue
        poly = np.round(uv + [ox, oy]).astype(np.int32)
        removed = bool(ev and ev["removed"] and ev["t_removed"] is not None and t_s >= ev["t_removed"])
        if not removed:
            cv2.polylines(vis, [poly], True, (210, 210, 40), 1, cv2.LINE_AA)
        else:
            dt = t_s - float(ev["t_removed"])
            if 0.0 <= dt <= 2.2:
                cv2.polylines(vis, [poly], True, (0, 255, 255), 3, cv2.LINE_AA)
                cx, cy = int(poly[:, 0].mean()), int(poly[:, 1].mean())
                lbl = f"DEALGAE {ev['team'] or '?'}"
                cv2.putText(vis, lbl, (cx - 40, cy - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 2, cv2.LINE_AA)

    # 2) Floor ALGAE & Floor CORAL tracks on main view
    for tr in gp_snap.get("algae_tracks", ()):
        uv, ok = vmain.project(np.array([[tr["x"], tr["y"], ageo.ALGAE_RADIUS_M]]))
        if ok[0]:
            u, v = int(uv[0, 0] + ox), int(uv[0, 1] + oy)
            col = ALGAE_BGR if tr.get("state") == "visible" else (140, 150, 80)
            cv2.circle(vis, (u, v), 16, col, 2, cv2.LINE_AA)
            cv2.putText(vis, f"A{tr['id']}", (u - 12, v - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)

    for tr in gp_snap.get("coral_tracks", ()):
        uv, ok = vmain.project(np.array([[tr["x"], tr["y"], ageo.CORAL_FLOOR_Z_M]]))
        if ok[0]:
            u, v = int(uv[0, 0] + ox), int(uv[0, 1] + oy)
            cv2.rectangle(vis, (u - 12, v - 9), (u + 12, v + 9), CORAL_BGR, 2)
            cv2.putText(vis, f"C{tr['id']}", (u - 10, v - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, CORAL_BGR, 1, cv2.LINE_AA)

    # 3) PROCESSOR polygons & score flashes
    for al in ("blue", "red"):
        pz = procs[al]
        uv, ok = vmain.project(pz.opening_corners)
        if ok.all():
            poly = np.round(uv + [ox, oy]).astype(np.int32)
            base_col = ROBOT_BLUE_BGR if al == "blue" else ROBOT_RED_BGR
            cv2.polylines(vis, [poly], True, base_col, 2)
            for ev in doc["processor_events"][al]:
                if ev["counted"] and -0.4 <= (t_s - ev["t"]) <= 2.4:
                    cv2.polylines(vis, [poly], True, PROC_FLASH_BGR, 4)
                    cx, cy = int(poly[:, 0].mean()), int(poly[:, 1].min()) - 10
                    txt = f"PROC +6 ({ev['team'] or al})"
                    cv2.putText(vis, txt, (cx - 55, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.60, PROC_FLASH_BGR, 2, cv2.LINE_AA)

    # 4) BARGE NET polygons & airborne trajectory trails (Robot vs Human Player!)
    for al in ("blue", "red"):
        nz = nets[al]
        uv, ok = vmain.project(nz.rim_corners)
        if ok.all():
            poly = np.round(uv + [ox, oy]).astype(np.int32)
            base_col = ROBOT_BLUE_BGR if al == "blue" else ROBOT_RED_BGR
            cv2.polylines(vis, [poly], True, base_col, 2)

        for ev in doc["net_events"][al]:
            if not ev["counted"]:
                continue
            dt = t_s - ev["t"]
            if -2.0 <= dt <= 2.6:
                is_hp = (ev["scorer_type"] == "human_player")
                col = HP_BGR if is_hp else (ROBOT_BLUE_BGR if al == "blue" else ROBOT_RED_BGR)
                traj = ev.get("trajectory_uv") or []
                if len(traj) >= 2:
                    pts = np.array([[int(p[1] + ox), int(p[2] + oy)] for p in traj if p[0] <= t_s + 0.15], np.int32)
                    if len(pts) >= 2:
                        cv2.polylines(vis, [pts], False, col, 4, cv2.LINE_AA)
                        cv2.circle(vis, tuple(pts[-1]), 9, col, -1)
                if -0.2 <= dt <= 2.6 and ev.get("entry_uv"):
                    eu, ev_p = int(ev["entry_uv"][0] + ox), int(ev["entry_uv"][1] + oy)
                    who = f"{al.upper()} HP" if is_hp else f"ROBOT {ev['team'] or '?'}"
                    lbl = f"NET +4 {who}"
                    cv2.putText(vis, lbl, (eu - 80, max(135, ev_p - 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(vis, lbl, (eu - 80, max(135, ev_p - 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)

    # 5) Compact top-left / top-right ALGAE scoreboard & live 2D radar inset
    for al, x_box in (("blue", 14), ("red", 1920 - 314)):
        p_so_far = sum(1 for e in doc["processor_events"][al] if e["counted"] and e["t"] <= t_s)
        n_rob = sum(1 for e in doc["net_events"][al] if e["counted"] and e["scorer_type"] == "robot" and e["t"] <= t_s)
        n_hp = sum(1 for e in doc["net_events"][al] if e["counted"] and e["scorer_type"] == "human_player" and e["t"] <= t_s)
        ra_rem = sum(1 for e in doc["reef_algae"] if e["alliance"] == al and e["removed"] and (e["t_removed"] or 999) <= t_s)
        cv2.rectangle(vis, (x_box, 118), (x_box + 300, 188), (22, 24, 28), -1)
        bcol = ROBOT_BLUE_BGR if al == "blue" else ROBOT_RED_BGR
        cv2.rectangle(vis, (x_box, 118), (x_box + 300, 188), bcol, 2)
        cv2.putText(vis, f"{al.upper()} ALGAE  (Dealgae {ra_rem}/6)", (x_box + 8, 138),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(vis, f"PROC: {p_so_far}   NET: {n_rob + n_hp} (Rob {n_rob}, HP {n_hp})", (x_box + 8, 162),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, ALGAE_BGR, 1, cv2.LINE_AA)
        tba = doc["summary"].get("tba") or {}
        if tba.get("net") and tba.get("processor"):
            cv2.putText(vis, f"TBA Final -> PROC {tba['processor'][al]}, NET {tba['net'][al]}", (x_box + 8, 181),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)

    # Place 2D radar inset at bottom-center above the division banner
    radar = _draw_radar(field, doc, gp_snap, t_s, ra_slots, size=(340, 160))
    rx0, ry0 = (1920 - 340) // 2, 725 - 165
    vis[ry0:ry0 + 160, rx0:rx0 + 340] = radar
    cv2.rectangle(vis, (rx0, ry0), (rx0 + 340, ry0 + 160), (200, 200, 200), 1)
    return vis


def render_contact_sheets(match: str, doc: dict, field, views: dict, out_dir: Path) -> None:
    """Render event & ground-piece contact sheets for rapid visual verification."""
    cap = cv2.VideoCapture(doc["video"])
    fps = float(doc["fps"])
    ra_slots = ageo.reef_algae_slots(field)
    procs = ageo.processor_zones(field)
    nets = ageo.barge_net_zones(field)
    gp_tl = doc.get("ground_timeline") or []

    def nearest_gp(t_s):
        if not gp_tl:
            return {"algae_tracks": [], "coral_tracks": []}
        return min(gp_tl, key=lambda s: abs(s["t"] - t_s))

    # 1) Ground pieces sheet: 6 snapshots across the match
    if gp_tl:
        t0, t1 = gp_tl[0]["t"], gp_tl[-1]["t"]
        snaps = np.linspace(t0 + 2.0, t1 - 5.0, 6)
        tiles = []
        for ts in snaps:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(ts * fps)))
            ok, fr = cap.read()
            if not ok:
                continue
            ov = _draw_frame_overlay(fr, float(ts), field, views, doc, nearest_gp(ts), ra_slots, procs, nets)
            # Crop main view + resize for crisp 2x3 contact sheet
            tile = cv2.resize(ov[:723, :], (640, 241), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, f"t={ts:.1f}s", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(tile)
        if tiles:
            while len(tiles) < 6:
                tiles.append(np.zeros_like(tiles[0]))
            grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
            cv2.imwrite(str(out_dir / f"{match}_ground_sheet.jpg"), grid)

    # 2) Algae scoring events sheet: every counted PROCESSOR & BARGE NET event
    all_evs = []
    for al in ("blue", "red"):
        for e in doc["processor_events"][al]:
            if e["counted"]:
                all_evs.append(e)
        for e in doc["net_events"][al]:
            if e["counted"]:
                all_evs.append(e)
    all_evs.sort(key=lambda e: e["t"])

    rows = []
    for e in all_evs:
        t_ev = float(e["t"])
        # 3 panels per event: t-1.0s, t, t+1.0s (cropped around target!)
        row_imgs = []
        is_net = (e["target"] == "net")
        crop_box = (460, 60, 1460, 620) if is_net else (
            (100, 340, 960, 723) if e["alliance"] == "blue" else (780, 90, 1520, 440)
        )
        x0, y0, x1, y1 = crop_box
        for dt_s in (-1.0, 0.0, 1.0):
            ts = max(0.0, t_ev + dt_s)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(ts * fps)))
            ok, fr = cap.read()
            if not ok:
                row_imgs.append(np.zeros((220, 380, 3), np.uint8))
                continue
            ov = _draw_frame_overlay(fr, ts, field, views, doc, nearest_gp(ts), ra_slots, procs, nets)
            c = ov[y0:y1, x0:x1]
            c = cv2.resize(c, (380, 220), interpolation=cv2.INTER_AREA)
            tag = f"{e['alliance'].upper()} {e['target'].upper()} ({e['scorer_type']}:{e['team'] or '?'}) t={t_ev:.1f}s ({dt_s:+.1f}s)"
            cv2.putText(c, tag, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1, cv2.LINE_AA)
            row_imgs.append(c)
        rows.append(np.hstack(row_imgs))

    if rows:
        sheet = np.vstack(rows)
        cv2.imwrite(str(out_dir / f"{match}_algae_events_sheet.jpg"), sheet)
    cap.release()


def render_video(match: str, doc: dict, field, views: dict, out_dir: Path) -> Path:
    """Render full-match H.264 overlay video via ffmpeg pipe."""
    out_mp4 = out_dir / f"{match}_pieces_algae.mp4"
    cap = cv2.VideoCapture(doc["video"])
    fps = float(doc["fps"])
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ra_slots = ageo.reef_algae_slots(field)
    procs = ageo.processor_zones(field)
    nets = ageo.barge_net_zones(field)
    gp_tl = doc.get("ground_timeline") or []
    gp_ts = np.array([s["t"] for s in gp_tl], float) if gp_tl else np.zeros(0)

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "1920x1080", "-r", f"{fps:.6f}", "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(n_frames):
        ok, fr = cap.read()
        if not ok:
            break
        t_s = f / fps
        if len(gp_ts):
            idx = int(np.clip(np.searchsorted(gp_ts, t_s), 0, len(gp_tl) - 1))
            gp_snap = gp_tl[idx]
        else:
            gp_snap = {"algae_tracks": [], "coral_tracks": []}
        ov = _draw_frame_overlay(fr, t_s, field, views, doc, gp_snap, ra_slots, procs, nets)
        proc.stdin.write(ov.tobytes())
    proc.stdin.close()
    proc.wait()
    cap.release()
    return out_mp4


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("matches", nargs="+")
    ap.add_argument("--sheet-only", action="store_true")
    args = ap.parse_args()

    field = FieldModel.load(E.SEASON)
    views = E.base_views()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for m in args.matches:
        t0 = time.time()
        doc = json.loads((DATA_DIR / f"{m}.json").read_text())
        render_contact_sheets(m, doc, field, views, OUT_DIR)
        print(f"{m}: contact sheets written in {time.time() - t0:.1f}s -> {OUT_DIR}")
        if not args.sheet_only:
            mp4 = render_video(m, doc, field, views, OUT_DIR)
            print(f"{m}: overlay video written in {time.time() - t0:.1f}s -> {mp4}")


if __name__ == "__main__":
    main()
