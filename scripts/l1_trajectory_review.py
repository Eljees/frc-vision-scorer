"""Side-by-side footage and observed tube paths for L1 review."""
import subprocess

import cv2
import numpy as np

if __package__:
    from . import l1_trajectory_crops as clips
else:
    import l1_trajectory_crops as clips

GOLD = (38, 210, 255)
BLUE = (252, 205, 81)
TEXT = (235, 239, 244)
BG = (33, 24, 20)


def label(im, text, x, y, size=.62, color=TEXT):
    cv2.putText(im, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def annotated(image, hit, f, zoom):
    out = cv2.resize(image, (400*zoom, 224*zoom))
    if not hit:
        return out
    tube = np.array(hit["tube"])
    frames = tube[:, 0]
    if f < frames[0] or f > frames[-1]:
        return out
    for points, color, radius in ((hit["arm"], BLUE, 10), (tube[:, 1:3], GOLD, 6)):
        xy = np.rint(np.asarray(points)*zoom).astype(int)
        for i, frame in enumerate(frames[:len(xy)]):
            if frame > f:
                break
            if i and frames[i-1] == frame-1:
                cv2.line(out, xy[i-1], xy[i], color, zoom, cv2.LINE_AA)
            if frame == f:
                cv2.circle(out, xy[i], radius*zoom, color, zoom, cv2.LINE_AA)
    return out


def review(output, records, previous):
    """Show every proposal after L2 screening plus earlier motion extras."""
    cards = []
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "1600x570", "-r", "15", "-i", "-", "-c:v", "libx264", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output / "review.mp4")]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for record in records:
            v = record["visit"]
            match = record["key"].split("/")[0]
            baseline = previous[match, v["face"].split("_")[0]]
            old = any(h["track"] == v["track"] and h["face"] == v["face"] and h["visit_s"] == v["t"]
                      and h["t"] in baseline["extra_times"] for h in baseline["proposals"])
            if not old and ("brief" not in record or record["l2_before"] < .38):
                continue
            hit = record.get("strict") or record.get("brief") or record.get("approach")
            if "strict" in record:
                status = "Sustained separation"
            elif "brief" in record:
                status = "Brief separation only"
            else:
                status = "Unresolved separation" if hit else "No linked carry"
            with np.load(clips.clip_path(match, v)) as data:
                images = data["images"]
            first = record["first_frame"]
            fps = clips.E.FPS
            tick = lambda t: int(round(t*fps)) - first
            start = int(hit["tube"][0][0]) if hit else tick(v["start"])
            last = int(hit["tube"][-1][0]) if hit else tick(v["end"])
            split = hit["separation"] if hit else None
            middle = split if split is not None else (start+last)//2
            after = min(len(images)-1, max(last+9, tick(v["end"]+.55)))
            title = f"{match}    /    {v['face']}    /    Visit {v['t']:.2f} s    /    {status}"
            card = np.full((288, 1600, 3), BG, np.uint8)
            label(card, title, 12, 26, .65)
            label(card, "Tube", 1090, 26, color=GOLD)
            label(card, "Expected if held", 1180, 26, color=BLUE)
            for j, frame in enumerate((start, middle, last, after)):
                card[36:260, j*400:(j+1)*400] = annotated(images[frame], hit, frame, 1)
                label(card, f"{(first+frame)/fps:.3f} s", j*400+10, 280, .52)
            cards.append(card)
            for f in range(max(0, start-12), min(len(images), after+8)):
                out = np.full((570, 1600, 3), BG, np.uint8)
                label(out, title, 16, 35, .8)
                label(out, f"{(first+f)/fps:.3f} s    /    Half speed", 1240, 35, .7)
                out[60:508, :800] = cv2.resize(images[f], (800, 448))
                out[60:508, 800:] = annotated(images[f], hit, f, 2)
                label(out, "Main camera", 16, 546, .7)
                label(out, "Tube", 821, 546, .7, GOLD)
                label(out, "Expected if held", 931, 546, .7, BLUE)
                if split is not None:
                    label(out, f"Separation at {(first+split)/fps:.3f} s", 1250, 546)
                proc.stdin.write(out.tobytes())
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command)
    if cards and not cv2.imwrite(str(output / "review.jpg"), np.vstack(cards)):
        raise OSError("Cannot write trajectory contact sheet")
