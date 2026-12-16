"""Synchronized main and corner clips for reviewing L1 evidence."""
import subprocess

import cv2
import numpy as np

if __package__:
    from . import l1_corner_crops as clips
    from .l1_trajectory_review import BLUE, BG, GOLD, label
else:
    import l1_corner_crops as clips
    from l1_trajectory_review import BLUE, BG, GOLD, label


def frames(match, record, hit):
    """Render both views from the same composite frame, with a clean aftermath."""
    view = clips.views_for(match)[0]["main"]
    face = next(f for f in clips.E.slots_and_faces()[1]
                if f"{f.alliance}_{f.letters}" == record["visit"]["face"])
    center = view.project([clips.target_point(face)])[0][0]
    x, y = np.clip(np.rint(center).astype(int)-[192, 110], 0, np.array(view.size)-clips.SIZE)
    images = np.load(clips.OUTPUT / record["file"], mmap_mode="r")
    images = images[record["offset"]:record["offset"]+record["count"]]
    path = np.array(hit["tube"])
    start = max(0, int(path[0, 0])-10)
    stop = min(len(images), max(hit["frame"]+75, round(
        (record["visit"]["end"]+1.1)*clips.E.FPS)-record["first"]))
    cap = cv2.VideoCapture(str(clips.FOLDER / f"{match}.mp4"))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, record["first"]+start)
        for i in range(start, stop):
            ok, im = cap.read()
            if not ok:
                raise ValueError(f"Cannot review {match} at {record['first']+i}")
            main = view.crop(im)[y:y+220, x:x+384].copy()
            corner = images[i].copy()
            if "main_xy" in hit and i == hit["anchor"]:
                point = np.rint(np.asarray(hit["main_xy"])-[x, y]).astype(int)
                cv2.circle(main, tuple(point), 13, GOLD, 1, cv2.LINE_AA)
            if path[0, 0] <= i <= min(hit["frame"]+12, path[-1, 0]):
                for points, color in ((hit["arm"], BLUE), (path[:, 1:3], GOLD)):
                    for j, p in enumerate(np.rint(points).astype(int)):
                        f = path[j, 0]
                        if f > i:
                            break
                        if j and f-path[j-1, 0] == 1:
                            cv2.line(corner, prev, tuple(p), color, 2, cv2.LINE_AA)
                        if f == i:
                            cv2.circle(corner, tuple(p), 10, color, 1, cv2.LINE_AA)
                        prev = tuple(p)
            yield i, np.hstack([main, corner])
    finally:
        cap.release()


def review(visits, summary):
    cards = []
    by_file = {r["file"]: r for r in visits}
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "1536x544", "-r", "15", "-i", "-", "-c:v", "libx264", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(clips.OUTPUT / "review.mp4")]
    modes = {"separated": "Separation", "settled": "Settled", "paired": "Approach only"}
    proposals = [(row, p) for row in summary for p in row["proposals"]]
    proposals.sort(key=lambda rp: (rp[1]["mode"] == "paired", rp[0]["match"], rp[1]["t"]))
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for row, p in proposals:
            record = by_file[p["file"]]
            hit = record[p["mode"]]
            t = p["t"]
            status = "Overlap" if p["overlap"] else "New" if t in row["extra_times"] else "Over cap"
            title = (f"{row['match']}    /    {record['visit']['face']}    /    "
                     f"{modes[p['mode']]} at {t:.3f} s    /    {status}")
            card = np.full((260, 1536, 3), BG, np.uint8)
            label(card, title, 12, 26)
            for i, pair in frames(row["match"], record, hit):
                if i == hit["frame"]:
                    card[40:, :768] = pair
                out = np.full((544, 1536, 3), BG, np.uint8)
                label(out, title, 14, 33, .78)
                label(out, f"{(record['first']+i)/clips.E.FPS:.3f} s   /   Half speed", 1200, 33, .67)
                out[52:492] = cv2.resize(pair, (1536, 440))
                label(out, "Main camera", 14, 525, .72)
                label(out, record["cam"].replace("_", " ").capitalize(), 782, 525, .72)
                label(out, "Tube candidate", 1010, 525, .68, GOLD)
                if hit["arm"]:
                    label(out, "Expected if held", 1260, 525, .68, BLUE)
                proc.stdin.write(out.tobytes())
            card[40:, 768:] = pair
            label(card, f"Later view at {(record['first']+i)/clips.E.FPS:.3f} s", 782, 26)
            cards.append(card)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command)
    if cards and not cv2.imwrite(str(clips.OUTPUT / "review.jpg"), np.vstack(cards)):
        raise OSError("Cannot write review sheet")
