#!/usr/bin/env python3
"""Unified 2025 REEFSCAPE all-overlays video renderer (Kinetic Sports theme).

Combines every 2025 tracking layer onto a single full-match 1080p H.264 video
with original match audio:
  1. Scored REEF CORAL: translucent team-colored Coral silhouettes on all 3
     panels with fresh-score glow pulses and top-left / top-right chamfered
     Reef Hex + per-robot progress + Algae KPI cards.
  2. Staged REEF ALGAE: 12 Reef algae outlines + DEALGAE callout pills.
  3. Unscored Floor Pieces: perspective floor halos for Algae & Coral on main
     view + live 2x-supersampled CourtVision 2D scoring map inset.
  4. Scored ALGAE: Processor flashes (+6), Barge Net polygons + tapered
     comet-tail airborne trajectory arcs + NET +4 callouts.
  5. Endgame CLIMBING: during the endgame 3-panel layout, overlays the 6 Barge
     cages and a clean chamfered climb verdict bar positioned above the banner.

Usage:
  .venv/bin/python scripts/unified_overlay_2025.py 2025hop_qm15 2025hop_f1m1 2025hop_f1m2
"""
from __future__ import annotations

import argparse
import os
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import endgame_climb_2025 as ec_script  # noqa: E402
import reef_events as E  # noqa: E402
import reef_scoring_overlay as rso  # noqa: E402
from web.field import algae_geometry as ageo  # noqa: E402
from web.field import endgame_climb_2025 as ec  # noqa: E402
from web.field import overlay_theme as ot  # noqa: E402
from web.field import reef_attribution as ra  # noqa: E402
from web.field.field_model import FieldModel  # noqa: E402

OUT_DIR = ROOT / f"data/prior_years/{E.EVENT}/unified_overlay"
_MAP_BASE_CACHE: dict[tuple[int, int], tuple[Image.Image, int, int, int, int]] = {}


def _get_map_base_2025(w: int, h: int) -> tuple[Image.Image, int, int, int, int]:
    key = (w, h)
    if key in _MAP_BASE_CACHE:
        return _MAP_BASE_CACHE[key]
    P = ot.KINETIC
    S = 2
    im, d, fx0, fy0, fx1, fy1 = ot.make_map_canvas(w, h, "2025 REEFSCAPE · LIVE FIELD")
    L, W_m = 17.55, 8.05
    to_px = lambda x, y: (int(round(fx0 + (x / L) * (fx1 - fx0))), int(round(fy1 - (y / W_m) * (fy1 - fy0))))
    mx = (fx0 + fx1) // 2
    d.line([(mx, fy0), (mx, fy1)], fill=(200, 210, 225, 110), width=S)
    cs = 1.45
    for pts_m, col in (
        ([(0, 0), (cs, 0), (0, cs)], P["blue"]),
        ([(0, W_m), (cs, W_m), (0, W_m - cs)], P["blue"]),
        ([(L, 0), (L - cs, 0), (L, cs)], P["red"]),
        ([(L, W_m), (L - cs, W_m), (L, W_m - cs)], P["red"]),
    ):
        d.polygon([to_px(x, y) for x, y in pts_m], outline=ot.rgba(col, 175))
    b_top = to_px(L / 2 - 0.52, W_m - 0.25)
    b_mid = to_px(L / 2 + 0.52, W_m / 2)
    b_bot = to_px(L / 2 + 0.52, 0.25)
    d.rectangle((b_top[0], b_top[1], b_mid[0], b_mid[1] - 2 * S), fill=(18, 48, 92, 235), outline=ot.rgba(P["blue"], 220), width=S)
    d.rectangle((b_top[0], b_mid[1] + 2 * S, b_bot[0], b_bot[1]), fill=(88, 22, 34, 235), outline=ot.rgba(P["red"], 220), width=S)
    for cy_m in (1.2, 2.2, 3.2, 4.85, 5.85, 6.85):
        cu, cv = to_px(L / 2, cy_m)
        d.ellipse((cu - 2 * S, cv - 2 * S, cu + 2 * S, cv + 2 * S), fill=(240, 245, 255, 210))
    for al, px_m, py_m, col in (("blue", 6.1, 0.0, P["blue"]), ("red", L - 6.1, W_m, P["red"])):
        pu, pv = to_px(px_m, py_m)
        dy = -4 * S if al == "blue" else 4 * S
        d.rectangle((pu - 10 * S, min(pv, pv + dy), pu + 10 * S, max(pv, pv + dy)), fill=ot.rgba(col, 220))
    _MAP_BASE_CACHE[key] = (im, fx0, fy0, fx1, fy1)
    return im, fx0, fy0, fx1, fy1


def _build_hud_card_rgba(
    al: str,
    card_w: int,
    card_h: int,
    lineup: list[str],
    reef_state: dict,
    evs_al: list[dict],
    n_net: int,
    n_proc: int,
    n_dealg: int,
    l1_count: int,
    coral_pts: int,
) -> Image.Image:
    P = ot.KINETIC
    col = P["blue"] if al == "blue" else P["red"]
    t_cols = ot.TEAM_PAL_BLUE if al == "blue" else ot.TEAM_PAL_RED
    im = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.text((12, 10), f"{al.upper()} REEF", font=ot.font("cond_bold", 15), fill=col)

    n_coral = sum(e["level"] != "L1" for e in evs_al) + l1_count
    pts_str = f"{coral_pts}"
    pw = int(d.textlength(pts_str, font=ot.font("cond_heavy", 26)))
    d.text((card_w - pw - 104, 13), "CORAL", font=ot.font("cond_bold", 14), fill=P["muted"])
    d.text((card_w - pw - 42, 6), pts_str, font=ot.font("cond_heavy", 26), fill=P["ink"])
    d.text((card_w - 38, 16), "PTS", font=ot.font("cond_med", 11), fill=P["muted"])

    # 2x-supersampled Hex Reef
    hex_sz = 128
    hs = Image.new("RGBA", (hex_sz * 2, hex_sz * 2), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hs)
    cx, cy = hex_sz, hex_sz
    for rad in (48, 68, 88):
        ring_pts = [(cx + rad * math.cos(math.radians(60 * k + 30)),
                     cy + rad * math.sin(math.radians(60 * k + 30))) for k in range(6)]
        hd.polygon(ring_pts, outline=(120, 134, 158, 95), width=2)
    core_pts = [(cx + 30 * math.cos(math.radians(60 * k + 30)),
                 cy + 30 * math.sin(math.radians(60 * k + 30))) for k in range(6)]
    hd.polygon(core_pts, fill=(col[0] // 4, col[1] // 4, col[2] // 4, 210), outline=ot.rgba(col, 200), width=3)
    for bi, br in enumerate("ABCDEFGHIJKL"):
        ang = math.radians(bi * 30 - 90)
        for lv, rad in (("L2", 48), ("L3", 68), ("L4", 88)):
            ev = reef_state.get(f"{al}_{br}{lv}")
            px, py = cx + rad * math.cos(ang), cy + rad * math.sin(ang)
            if ev is not None:
                tm = ev.get("team")
                tc = t_cols[lineup.index(tm)] if tm in lineup else P["coral"]
                hd.ellipse((px - 7, py - 7, px + 7, py + 7), fill=ot.rgba(tc, 250), outline=(255, 255, 255, 230), width=2)
            else:
                hd.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(58, 66, 82, 160))
    fc = ot.font("cond_bold", 26)
    ct = f"{n_coral}"
    hd.text((cx - int(hd.textlength(ct, font=fc)) // 2, cy - 15), ct, font=fc, fill=P["ink"])
    d.text((152, 12), f"L1   {l1_count}", font=ot.font("cond_bold", 14), fill=P["ink"])
    im.alpha_composite(hs.resize((hex_sz, hex_sz), Image.Resampling.LANCZOS), (8, 34))

    rx, ry = hex_sz + 18, 40
    for i, tm in enumerate(lineup):
        revs = [e for e in evs_al if e.get("team") == tm]
        cnt, pts = len(revs), sum(e["points"] for e in revs)
        tc = t_cols[i % len(t_cols)]
        d.rounded_rectangle((rx, ry + 3, rx + 8, ry + 14), radius=2, fill=ot.rgba(tc, 255))
        d.text((rx + 14, ry), f"#{tm}", font=ot.font("cond_bold", 14), fill=P["ink"])
        bar_x, bar_w = rx + 66, max(40, card_w - (rx + 66) - 93)
        d.rounded_rectangle((bar_x, ry + 5, bar_x + bar_w, ry + 12), radius=3, fill=(42, 50, 66, 220))
        fw = int(bar_w * min(1.0, cnt / 20.0))
        if fw > 2:
            d.rounded_rectangle((bar_x, ry + 5, bar_x + fw, ry + 12), radius=3, fill=ot.rgba(tc, 240))
        stat_s = f"{cnt:>2d} · {pts:>2d}p"
        d.text((card_w - int(d.textlength(stat_s, font=ot.font("mono", 12))) - 12, ry + 1), stat_s, font=ot.font("mono", 12), fill=P["muted"])
        ry += 24
    ry += 8
    d.line([(rx, ry - 4), (card_w - 12, ry - 4)], fill=P["panel_border"], width=1)
    px = rx
    for lbl, val, pc in (("NET", str(n_net), P["algae"]), ("PROC", str(n_proc), P["gold"]), ("DEALG", f"{n_dealg}/6", P["muted"])):
        d.rounded_rectangle((px, ry + 4, px + 74, ry + 30), radius=5, fill=(24, 30, 44, 225), outline=ot.rgba(pc, 145), width=1)
        d.text((px + 7, ry + 7), lbl, font=ot.font("cond_med", 10), fill=P["muted"])
        d.text((px + 7, ry + 16), val, font=ot.font("cond_bold", 12), fill=pc)
        px += 80
    return im


class CageTracker:
    """Per-frame pose of each barge CAGE from its painted steel, so the HUD box follows it when a robot pulls it.

    The cage is the only alliance-coloured steel above bumper height inside its envelope (the monitor's rest|wing
    mask), so each frame we take that steel near the cage's previous box, bound it with a robust (3-97 %) rotated
    rectangle along its principal axis and smooth centre, extents and angle.  When too little steel is visible
    (robot in front) the last box is held.
    """

    def __init__(self, monitor):
        self.m = monitor
        self.st: dict[str, dict] = {}
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.k = k
        for c in monitor.cages:
            g = monitor.geoms[c.key]
            if g.rest_poly is None:
                continue
            ctr, (rw, rh), ang = cv2.minAreaRect(g.rest_poly.astype(np.float32))
            pts = g.rest_poly.astype(np.float64)
            self.st[c.key] = dict(c=pts.mean(axis=0), u=np.array([0.0, -1.0]), a=float(max(rw, rh)) / 2,
                                  b=float(min(rw, rh)) / 2, miss=0)

    @staticmethod
    def corners(s: dict) -> np.ndarray:
        u = s["u"]
        v = np.array([-u[1], u[0]])
        return np.array([s["c"] + sa * s["a"] * u + sb * s["b"] * v for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))])

    def update(self, bgr: np.ndarray) -> None:
        m = self.m
        if bgr.shape[1] != m.w or bgr.shape[0] != m.h:
            bgr = cv2.resize(bgr, (m.w, m.h), interpolation=cv2.INTER_AREA)
        steel = {al: ec.score_cage_steel_mask(bgr, al) & ~m.banner & ~m.tape_mask for al in ("blue", "red")}
        for c in m.cages:
            s = self.st.get(c.key)
            if s is None:
                continue
            g = m.geoms[c.key]
            gate = np.zeros((m.h, m.w), np.uint8)
            cv2.fillConvexPoly(gate, np.round(self.corners(s)).astype(np.int32), 1)
            gate = cv2.dilate(gate, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81)))
            cand = (steel[c.alliance] & g.full_mask & (gate > 0)).astype(np.uint8)
            cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, self.k)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
            keep = np.zeros_like(cand, bool)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] >= 18:
                    keep |= lab == i
            ys, xs = np.nonzero(keep)
            if len(xs) < 70:
                s["miss"] += 1
                continue
            P = np.column_stack([xs, ys]).astype(np.float64)
            c0 = P.mean(axis=0)
            ev, evec = np.linalg.eigh(np.cov((P - c0).T))
            u = evec[:, 1] if ev[1] > 1.5 * ev[0] else s["u"]
            u = u if float(u @ s["u"]) >= 0 else -u
            v = np.array([-u[1], u[0]])
            pu, pv = (P - c0) @ u, (P - c0) @ v
            lo_u, hi_u = np.percentile(pu, [9, 91])
            lo_v, hi_v = np.percentile(pv, [9, 91])
            cen = c0 + u * (lo_u + hi_u) / 2 + v * (lo_v + hi_v) / 2
            a, b = max(14.0, 1.12 * (hi_u - lo_u) / 2 + 3), max(10.0, 1.12 * (hi_v - lo_v) / 2 + 3)
            al = 0.55 if s["miss"] == 0 else 0.8
            s["c"] = s["c"] * (1 - al) + cen * al
            su = s["u"] * (1 - al) + u * al
            s["u"] = su / (np.linalg.norm(su) + 1e-9)
            s["a"] = s["a"] * (1 - al) + a * al
            s["b"] = s["b"] * (1 - al) + b * al
            s["miss"] = 0

    def poly(self, key: str) -> np.ndarray | None:
        s = self.st.get(key)
        return None if s is None else np.round(self.corners(s)).astype(np.int32)


def place_labels(items: list[tuple[int, int, int]], x_lo: int, x_hi: int, y_lo: int) -> list[tuple[int, int]]:
    """Greedy non-overlapping callout positions.

    ``items`` = (anchor_x, anchor_y, label_width).  Rows start at ``y_lo`` and repeat every 34 px; each label
    tries the rows nearest to just above its anchor first, and left / right / far-left of the anchor in each
    row, taking the first spot that clears every label already placed.
    """
    placed: list[tuple[int, int, int, int]] = []
    out: dict[int, tuple[int, int]] = {}
    h = 30
    rows = [y_lo + 34 * k for k in range(5)]
    for i in sorted(range(len(items)), key=lambda i: items[i][0]):
        ax, ay, w = items[i]
        best = None
        for y in sorted(rows, key=lambda r: abs(r - (ay - 44))):
            for dx in (-46, 24, -w + 40, 70):
                x = int(np.clip(ax + dx, x_lo, x_hi - w))
                if all(x + w + 6 <= px or px + pw + 6 <= x or y + h + 4 <= py or py + ph + 4 <= y for px, py, pw, ph in placed):
                    best = (x, y)
                    break
            if best:
                break
        if best is None:
            best = (int(np.clip(ax - 46, x_lo, x_hi - w)), max(y_lo, ay - 44))
        placed.append((best[0], best[1], w, h))
        out[i] = best
    return [out[i] for i in range(len(items))]


def climb_state(r: dict, t_s: float, verdict_at: float | None) -> tuple[str, str]:
    """(label, colour key) for one robot's endgame bar entry.

    ``no_attempt`` robots never entered the barge; attempters read ATTEMPTING from the moment the
    tracker saw them engage a cage and flip to the end-of-match verdict (CLIMBED or ATTEMPT FAILED,
    i.e. engaged the cage but ended parked) at ``verdict_at`` (None = verdict always shown).
    """
    cls = r.get("classification", "")
    if cls == "no_attempt":
        return "NO ATTEMPT", "muted"
    if cls == "unknown_no_track":
        return "NO TRACK", "muted"
    if cls == "intentional_park":
        return "PARKED", "gold"
    final = verdict_at is None or t_s >= verdict_at
    ta = r.get("t_attempt_start")
    if not final:
        return ("ATTEMPTING", "gold") if ta is not None and t_s >= ta else ("IN BARGE", "muted")
    return ("CLIMBED", "green") if cls == "climb_success" else ("ATTEMPT FAILED", "note")


def render_unified(match: str, out_dir: Path = OUT_DIR, t_start: float | None = None,
                   t_end: float | None = None, out_name: str | None = None,
                   verdict_at: float | None = None, *, review=None) -> tuple[Path, Path]:
    """Whole match, or only video seconds [t_start, t_end] (no audio, no spot-check sheet)."""
    t0 = time.time()
    windowed = t_start is not None or t_end is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    P = ot.KINETIC

    st = rso.MatchState(match)
    out = ROOT / "data/prior_years" / E.EVENT
    if review is not None:
        review.attach(st, out_dir)
        out = review.CACHE
        verdict_at = st.periods.match_end
    algae_path = out / f"algae_events/{match}.json"
    algae_doc = json.loads(algae_path.read_text()) if algae_path.exists() else None

    eg_path = out / f"endgame/{match}.json"
    eg_doc = json.loads(eg_path.read_text()) if eg_path.exists() else None

    field = FieldModel.load(E.SEASON)
    views = E.base_views()
    vmain = views["main"]
    ox, oy = vmain.origin
    cam_pos = np.asarray(vmain.cam_pos, float)
    ra_slots = ageo.reef_algae_slots(field)
    procs = ageo.processor_zones(field)
    nets = ageo.barge_net_zones(field)

    barge_view = ec_script.load_barge_view() if eg_doc is not None else None
    monitor = ec.BargeEndgameMonitor(field, barge_view) if barge_view is not None else None
    eg_start_s = float(eg_doc.get("endgame_cam_start_s") or 9999.0) if eg_doc is not None else 9999.0
    cage_trk = None                      # CageTracker kept in the file but unused (Nick: static rest boxes)

    # Pre-project static 3D polygons once
    ra_polys = {}
    for sl in ra_slots:
        uv, ok = vmain.project(sl.sphere_outline(cam_pos, n=18, radius_scale=0.92))
        if ok.all():
            ra_polys[sl.key] = np.round(uv + [ox, oy]).astype(np.int32)
    proc_polys = {}
    net_polys = {}
    for al in ("blue", "red"):
        uv, ok = vmain.project(procs[al].opening_corners)
        if ok.all():
            proc_polys[al] = np.round(uv + [ox, oy]).astype(np.int32)
        uv, ok = vmain.project(nets[al].rim_corners)
        if ok.all():
            net_polys[al] = np.round(uv + [ox, oy]).astype(np.int32)
    ra_by_key = {e["slot"]: e for e in (algae_doc.get("reef_algae", ()) if algae_doc else ())}

    slot_polys_by_view = {}
    for vname in ("main", "corner_left", "corner_right"):
        vox, voy = views[vname].origin
        # Back-face slots (coral seen through the reef from the far side) first, so the front faces draw on top;
        # without them only the near-facing coral gets an outline.
        slot_polys_by_view[vname] = [
            (sg.key, np.round(sg.poly + [vox, voy]).astype(np.int32), True)
            for sg in st.back_geo.get(("std", vname), ())
        ] + [
            (sg.key, np.round(sg.poly + [vox, voy]).astype(np.int32), False)
            for sg in st.geo.get(("std", vname), ())
        ]

    for cam, v in st.egv.items():
        if cam == "main":
            continue
        slot_polys_by_view[cam+'_late'] = [
            (sg.key, np.round(sg.poly+list(v.origin)).astype(np.int32), back)
            for geoms,back in [(st.back_geo,True),(st.geo,False)]
            for sg in geoms.get(('eg',cam),())]
    # Team tracks for 2D map
    replay = E.load_replay(match)
    gt = E.load_gt(match)
    tracks = E.replay_tracks(replay) if replay else None
    lineups = {al: [t.replace("frc", "") for t in gt["teams"][al]] for al in ("blue", "red")}
    team_tracks = ra.team_tracks(tracks, lineups, identity=True)[0] if tracks is not None else None
    teams_map = getattr(team_tracks, "teams", team_tracks) if team_tracks is not None else {}
    teams_arr = {tm: (np.asarray(tr["t"], float), np.asarray(tr["xy"], float))
                 for tm, tr in (teams_map or {}).items() if len(tr.get("t", ()))}

    snaps = (algae_doc.get("ground_timeline") or algae_doc.get("ground_snapshots") or ()) if algae_doc else ()
    snap_ts = np.array([s["t"] for s in snaps], float) if snaps else np.zeros(0)

    vid_path = E.video_path(match)
    cap = cv2.VideoCapture(str(vid_path))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or E.FPS)

    f_lo = max(0, int(round((t_start or 0.0) * fps)))
    f_hi = min(N, int(round(t_end * fps))) if t_end is not None else N
    if cage_trk is not None and cage_trk.st:
        # run the cage tracker from the start of the endgame camera so a window opens on tracked cages
        f_w0 = int(round(eg_start_s * fps))
        if f_w0 < f_lo or not windowed:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_w0)
            for _ in range(f_w0, f_lo if windowed else f_w0):
                ok_w, fr_w = cap.read()
                if not ok_w:
                    break
                cage_trk.update(fr_w[barge_view.origin[1]:barge_view.origin[1] + barge_view.size[1],
                                     barge_view.origin[0]:barge_view.origin[0] + barge_view.size[0]])
    if f_hi <= f_lo:
        cap.release()
        raise ValueError(f"No video frames in the selected range for {match}")
    if windowed:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_lo)
    out_mp4 = out_dir / (out_name or f"{match}_all_overlays.mp4")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", "30000/1001" if abs(fps-E.FPS) < .0001 else str(fps), "-i", "-",
        *(["-an"] if windowed else ["-i", str(vid_path), "-map", "0:v:0", "-map", "1:a:0?"]),
        "-c:v", "libx264", "-preset", "veryfast" if not windowed else "slow",
        "-crf", "20" if not windowed else "12", "-pix_fmt", "yuv420p",
        *([] if windowed else ["-c:a", "copy"]), "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    p = st.periods
    pick_ts = [
        p.auto_start + 10.0,
        p.teleop_start + 25.0,
        p.teleop_start + 65.0,
        p.teleop_start + 105.0,
        min(p.match_end - 6.0, eg_start_s + 8.0) if eg_start_s < p.match_end else p.match_end - 10.0,
        p.match_end - 0.5,
    ]
    pick_frames = {int(round(ts * fps)): i for i, ts in enumerate(pick_ts)}
    sheet_tiles = [None] * len(pick_ts)

    hud_cache = {"blue": (None, None), "red": (None, None)}
    card_w, card_h = 426, 178
    mw, mh = 368, 174
    mx0, my0 = (1920 - mw) // 2, 704 - mh - 4

    for f in range(f_lo if windowed else 0, f_hi):
        ok, frame = cap.read()
        if not ok:
            break
        t_s = f / fps
        layout = int(st.layout[st.sample_at(f)])
        if review is not None and (t_s < p.auto_start-.45 or t_s > p.match_end+4.8):
            proc.stdin.write(memoryview(frame))
            continue
        if cage_trk is not None and t_s >= eg_start_s:
            cage_trk.update(frame[barge_view.origin[1]:barge_view.origin[1] + barge_view.size[1],
                                  barge_view.origin[0]:barge_view.origin[0] + barge_view.size[0]])
        clock_pixels = frame[12:125,880:1040].copy()
        done_coral = [e for e in st.timed if e["t"] <= t_s]
        reef_state = {e["slot"]: e for e in done_coral}

        # 1) Scored REEF CORAL silhouettes
        vnames = ["main"]
        if layout == 0:
            vnames.extend(E.REEF_CAMS)
        elif layout == 1:
            vnames.extend(c+"_late" for c in E.REEF_CAMS if c+"_late" in slot_polys_by_view)
        for vname in vnames:
            for skey, poly, is_back in slot_polys_by_view[vname]:
                ev = reef_state.get(skey)
                if ev is None:
                    continue
                al = ev["alliance"]
                tm = ev.get("team")
                lu = lineups[al]
                t_cols = ot.TEAM_PAL_BLUE if al == "blue" else ot.TEAM_PAL_RED
                tc = t_cols[lu.index(tm) % len(t_cols)] if tm in lu else (P["blue"] if al == "blue" else P["red"])
                fresh = (t_s - ev["t"]) <= 2.5
                ot.draw_translucent_poly(
                    frame, poly, tc, (0.56 if fresh else 0.30) * (0.75 if is_back else 1.0),
                    (255, 255, 255) if fresh else tc, 3 if fresh else 2,
                )
                if vname == "main" and 0.0 <= (t_s - ev["t"]) <= 1.8:
                    cx, cy = int(poly[:, 0].mean()), int(poly[:, 1].min())
                    who = f"#{tm}" if tm else al.upper()
                    stack = sum(1 for e2 in done_coral if 0.0 <= (t_s - e2["t"]) <= 1.8 and e2["t"] < ev["t"])
                    ot.draw_callout(frame, (cx - 52, max(150, cy - 40 - 30 * stack)), (cx, cy), who,
                                    f"{ev['level']} +{ev.get('points', '')}", tc)

        # 2) Staged REEF ALGAE, Floor Pieces, Processor & Barge Net trajectories
        gp_snap = {}
        if algae_doc is not None:
            for skey, poly in ra_polys.items():
                ev = ra_by_key.get(skey)
                removed = bool(ev and ev.get("removed") and ev.get("t_removed") is not None and t_s >= ev["t_removed"])
                if not removed:
                    ot.draw_translucent_poly(frame, poly, P["algae"], 0.12, P["algae"], 2)
                else:
                    dt = t_s - float(ev["t_removed"])
                    if 0.0 <= dt <= 2.0:
                        ot.draw_translucent_poly(frame, poly, P["gold"], 0.35, P["gold"], 3)
                        cx, cy = int(poly[:, 0].mean()), int(poly[:, 1].min())
                        ot.draw_callout(frame, (cx - 50, cy - 34), (cx, cy), f"#{ev.get('team') or '?'}", "DEALGAE", P["gold"])

            if len(snap_ts):
                idx = int(np.clip(np.searchsorted(snap_ts, t_s), 0, len(snaps) - 1))
                if abs(snap_ts[idx] - t_s) <= 0.8:
                    gp_snap = snaps[idx]
            for tr in gp_snap.get("algae_tracks", ()):
                uv, ok_p = vmain.project(np.array([[tr["x"], tr["y"], ageo.ALGAE_RADIUS_M]]))
                if ok_p[0]:
                    ot.draw_floor_piece(frame, uv[0, 0] + ox, uv[0, 1] + oy, P["algae"], "circle")
            for tr in gp_snap.get("coral_tracks", ()):
                uv, ok_p = vmain.project(np.array([[tr["x"], tr["y"], ageo.CORAL_FLOOR_Z_M]]))
                if ok_p[0]:
                    ot.draw_floor_piece(frame, uv[0, 0] + ox, uv[0, 1] + oy, P["coral"], "square")

            for al in ("blue", "red"):
                col = P["blue"] if al == "blue" else P["red"]
                if al in proc_polys:
                    cv2.polylines(frame, [proc_polys[al]], True, ot.rgb2bgr(col), 1, cv2.LINE_AA)
                    for ev in algae_doc["processor_events"][al]:
                        if ev.get("counted") and -0.4 <= (t_s - ev["t"]) <= 2.4:
                            ot.draw_translucent_poly(frame, proc_polys[al], P["gold"], 0.35, P["gold"], 3)
                            cx, cy = int(proc_polys[al][:, 0].mean()), int(proc_polys[al][:, 1].min())
                            ot.draw_callout(frame, (cx - 55, cy - 36), (cx, cy), f"#{ev.get('team') or al.upper()}", "PROC +6", P["gold"])
                if al in net_polys:
                    cv2.polylines(frame, [net_polys[al]], True, ot.rgb2bgr(col), 2, cv2.LINE_AA)
                for ev in algae_doc["net_events"][al]:
                    if not ev.get("counted"):
                        continue
                    dt = t_s - ev["t"]
                    if -1.6 <= dt <= 2.4:
                        traj = ev.get("trajectory_uv") or []
                        pts = [(float(pt[1] + ox), float(pt[2] + oy)) for pt in traj if pt[0] <= t_s + 0.12]
                        if len(pts) >= 2:
                            is_hp = (ev.get("scorer_type") == "human_player")
                            acol = P["gold"] if is_hp else P["algae"]
                            ot.draw_comet_arc(frame, pts, acol)
                            if dt >= -0.2:
                                who = f"{al.upper()} HP" if is_hp else f"#{ev.get('team') or '?'}"
                                ex, ey = int(pts[-1][0]), int(pts[-1][1])
                                px = ex - 135 if al == "blue" else ex + 26
                                ot.draw_callout(frame, (px, max(140, ey - 38)), (ex, ey), who, "NET +4", acol)

        # 3) Endgame Barge Climb overlay (verdict bar positioned cleanly above the sponsor strip)
        if eg_doc is not None and monitor is not None and layout == 1 and t_s >= eg_start_s:
            bx0, by0 = barge_view.origin
            bw, bh = barge_view.size
            raw_cages = eg_doc.get("cages") or {}
            cages_by_key = raw_cages if isinstance(raw_cages, dict) else {c["cage"]: c for c in raw_cages}
            lbls: list = []
            for c in monitor.cages:
                g = monitor.geoms[c.key]
                cs = cages_by_key.get(c.key) or {}
                engaged = bool(cs.get("engaged")) and t_s >= float(cs.get("t_engage") or 0.0)
                ccol = P["gold"] if engaged else P["green"]
                if g.rest_poly is not None:
                    poly = g.rest_poly + np.array([bx0, by0], dtype=np.int32)   # static rest box (the tracker was dropped: boxes did not follow swinging cages)
                    ot.draw_translucent_poly(frame, poly, ccol, 0.22 if engaged else 0.08, ccol, 2)
                    tm_c = cs.get("assigned_team")
                    rr_ = next((r for r in eg_doc.get("robots", ()) if str(r["team"]) == str(tm_c)), None) if tm_c else None
                    if engaged and rr_ is not None:
                        lab, ck = climb_state(rr_, t_s, verdict_at)
                        cx, cy = int(poly[:, 0].mean()), int(poly[:, 1].min())
                        lbls.append((cx, cy, 28 + 9 * (len(f"#{tm_c}") + len(lab)) + 14, f"#{tm_c}", lab, ck))
            if lbls:
                for (ax, ay, _, who_, lab_, ck_), (lx, ly) in zip(
                        lbls, place_labels([(a_, b_, w_) for a_, b_, w_, *_ in lbls], bx0 + 4, bx0 + bw - 4, by0 - 26)):
                    ot.draw_callout(frame, (lx, ly), (ax, ay), who_, lab_, P[ck_])
            bar_y0 = 937 if review is not None else by0 + bh - 102
            bar_box = (bx0 + 8, bar_y0, bx0 + bw - 8, bar_y0 + 48)
            ot.draw_chamfered_card(frame, bar_box, accent=P["gold"], accent_side="top")
            bar_im = Image.new("RGBA", (bw - 16, 48), (0, 0, 0, 0))
            bd = ImageDraw.Draw(bar_im)
            for ri, al in enumerate(("blue", "red")):
                rbs = [r for r in eg_doc.get("robots", ()) if r["alliance"] == al]
                col = P["blue"] if al == "blue" else P["red"]
                y_r = 7 + ri * 20
                bd.text((10, y_r), al[:1].upper(), font=ot.font("cond_bold", 14), fill=col)
                x_r = 32
                for r in rbs:
                    short, ck = climb_state(r, t_s, verdict_at)
                    bd.text((x_r, y_r), f"#{r['team']} {short}", font=ot.font("mono", 12), fill=P[ck])
                    x_r += 176
            ot.composite_rgba_roi(frame, bar_im, bx0 + 8, bar_y0)

        # 4) Top-Left & Top-Right Chamfered Reef + Algae Cards (cached)
        for al, x_card in (("blue", 12), ("red", 1920 - 12 - card_w)):
            evs_al = [e for e in done_coral if e["alliance"] == al]
            n_net = sum(1 for e in algae_doc["net_events"][al] if e["counted"] and e["t"] <= t_s) if algae_doc else 0
            n_proc = sum(1 for e in algae_doc["processor_events"][al] if e["counted"] and e["t"] <= t_s) if algae_doc else 0
            n_dealg = sum(1 for e in algae_doc["reef_algae"] if e["slot"].startswith(al) and e.get("removed") and e.get("t_removed") is not None and e["t_removed"] <= t_s) if algae_doc else 0
            l1_count = st.l1_count(al, t_s)
            coral_pts = st.points_at(al, t_s)
            sig = (len(evs_al), n_net, n_proc, n_dealg, l1_count, coral_pts)
            if hud_cache[al][0] != sig:
                hud_cache[al] = (sig, _build_hud_card_rgba(
                    al, card_w, card_h, lineups[al], reef_state, evs_al,
                    n_net, n_proc, n_dealg, l1_count, coral_pts))
                panel = np.full((card_h,card_w,3),(29,16,11),np.uint8)
                panel[:4] = ot.rgb2bgr(P[al])
                ot.composite_rgba_roi(panel,hud_cache[al][1],0,0)
                hud_cache[al] = (sig,panel)
            frame[8:8+card_h,x_card:x_card+card_w] = hud_cache[al][1]

        # 5) Bottom-Center Live CourtVision 2D Scoring Map
        robots_xy = []
        for al in ("blue", "red"):
            for tm in lineups[al]:
                if tm not in teams_arr:
                    continue
                rts, rxy = teams_arr[tm]
                k = min(int(np.searchsorted(rts, t_s)), len(rts) - 1)
                if k > 0 and abs(rts[k - 1] - t_s) < abs(rts[k] - t_s):
                    k -= 1
                if abs(rts[k] - t_s) > 1.5:
                    continue
                rx, ry = float(rxy[k, 0]), float(rxy[k, 1])
                k0 = max(0, k - 3)
                dt = max(1e-3, float(rts[k] - rts[k0]))
                vx = (rx - float(rxy[k0, 0])) / dt if k > k0 else 0.0
                vy = (ry - float(rxy[k0, 1])) / dt if k > k0 else 0.0
                robots_xy.append((tm, al, rx, ry, vx, vy))

        base_m, fx0, fy0, fx1, fy1 = _get_map_base_2025(mw, mh)
        m_im = base_m.copy()
        md = ImageDraw.Draw(m_im)
        S = 2
        n_a, n_c = len(gp_snap.get("algae_tracks", ())), len(gp_snap.get("coral_tracks", ()))
        ot.draw_map_subtitle(md, mw, f"FLOOR {n_a}A · {n_c}C")
        L, W_m = 17.55, 8.05
        to_px = lambda x, y: (int(round(fx0 + (x / L) * (fx1 - fx0))), int(round(fy1 - (y / W_m) * (fy1 - fy0))))
        for al, rx_m, col in (("blue", 4.49, P["blue"]), ("red", L - 4.49, P["red"])):
            rcx, rcy = to_px(rx_m, W_m / 2)
            rad = int((0.92 / L) * (fx1 - fx0))
            hex_pts = [(rcx + rad * math.cos(math.radians(60 * k + 30)),
                        rcy + rad * math.sin(math.radians(60 * k + 30))) for k in range(6)]
            md.polygon(hex_pts, fill=(col[0] // 4, col[1] // 4, col[2] // 4, 210), outline=ot.rgba(col, 235), width=S + 1)
            for bi, br in enumerate("ABCDEFGHIJKL"):
                ang = math.radians(bi * 30 + (180 if al == "blue" else 0))
                nf = sum(1 for lv in ("L2", "L3", "L4") if reef_state.get(f"{al}_{br}{lv}"))
                bx, by = rcx + (rad + 5 * S) * math.cos(ang), rcy + (rad + 5 * S) * math.sin(ang)
                if nf > 0:
                    dc = P["gold"] if nf == 3 else (P["coral"] if nf == 2 else col)
                    dr = (2.6 + 0.5 * nf) * S
                    md.ellipse((bx - dr, by - dr, bx + dr, by + dr), fill=ot.rgba(dc, 245))
                else:
                    md.ellipse((bx - 1.5 * S, by - 1.5 * S, bx + 1.5 * S, by + 1.5 * S), fill=(110, 120, 138, 120))
        for tr in gp_snap.get("algae_tracks", ()):
            u, v = to_px(float(tr["x"]), float(tr["y"]))
            md.ellipse((u - 4 * S, v - 4 * S, u + 4 * S, v + 4 * S), fill=ot.rgba(P["algae"], 235), outline=(255, 255, 255, 200), width=1)
        for tr in gp_snap.get("coral_tracks", ()):
            u, v = to_px(float(tr["x"]), float(tr["y"]))
            md.rounded_rectangle((u - 4 * S, v - 2 * S, u + 4 * S, v + 2 * S), radius=S, fill=ot.rgba(P["coral"], 235))
        for tm, al, rx, ry, vx, vy in robots_xy:
            u, v = to_px(rx, ry)
            ot.draw_map_robot(md, u, v, tm, P["blue"] if al == "blue" else P["red"], (vx, vy))
        ot.composite_rgba_roi(frame, m_im.resize((mw, mh), Image.Resampling.BILINEAR), mx0, my0)

        frame[12:125,880:1040] = clock_pixels
        if review is not None:
            review.stamp(frame, st, t_s, layout)
        if f in pick_frames:
            sheet_tiles[pick_frames[f]] = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)

        proc.stdin.write(memoryview(frame))

    proc.stdin.close()
    cap.release()
    if proc.wait() or not ok or f+1 != f_hi:
        raise RuntimeError(f"Incomplete render for {match}")

    if windowed:
        print(f"{match}: windowed overlay {t_start}-{t_end}s -> {out_mp4} in {time.time() - t0:.1f}s", flush=True)
        return out_mp4, out_mp4
    sheet_path = out_dir / f"{match}_spotcheck.jpg"
    valid_tiles = [t if t is not None else np.zeros((540, 960, 3), np.uint8) for t in sheet_tiles]
    grid = np.vstack([
        np.hstack(valid_tiles[0:2]),
        np.hstack(valid_tiles[2:4]),
        np.hstack(valid_tiles[4:6]),
    ])
    cv2.imwrite(str(sheet_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    print(f"{match}: unified overlay -> {out_mp4} ({out_mp4.stat().st_size / 1e6:.1f} MB) + {sheet_path.name} in {time.time() - t0:.1f}s", flush=True)
    return out_mp4, sheet_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("matches", nargs="+")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--start", type=float, default=None, help="render from this video second (single match)")
    ap.add_argument("--end", type=float, default=None, help="render to this video second (single match)")
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--verdict-at", type=float, default=None,
                    help="video second at which attempting robots flip to CLIMBED / ATTEMPT FAILED (default: always final)")
    args = ap.parse_args()
    if len(args.matches) == 1:
        render_unified(args.matches[0], args.out_dir, args.start, args.end, args.out_name, args.verdict_at)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(3, len(args.matches))) as ex:
            futs = [ex.submit(render_unified, m, args.out_dir) for m in args.matches]
            for f in futs:
                f.result()


if __name__ == "__main__":
    main()
