"""Fixed-camera frames around the 6 Hz robot-centred possession crops."""
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

if __package__:
    from .train_l1_possession_2025 import CACHE, FOLDER, crop_requests, groups
else:
    from train_l1_possession_2025 import CACHE, FOLDER, crop_requests, groups

OFFSET = 2
MOTION = CACHE / "motion"


def extract(job):
    match, visits = job
    cv2.setNumThreads(1)
    path = MOTION / f"{match}.npz"
    source = CACHE / f"{match}.npz"
    if path.exists() and path.stat().st_mtime >= source.stat().st_mtime:
        return
    view, requests, _, _ = crop_requests(match, visits)
    with np.load(source) as data:
        keys, frames = data["keys"], data["frames"]
    # The two surrounding frames must use the exact same box, including
    # its mirror and scale, so a fixed piece on the reef has zero flow.
    boxes = [(key, f, x, y, radius, flip) for f in sorted(requests)
             for key, x, y, radius, flip, _ in requests[f]]
    if [(k, f) for k, f, *_ in boxes] != list(zip(keys, frames)):
        raise ValueError(f"Stale robot crops for {match}. Rebuild the possession cache.")
    neighbors = np.empty((len(boxes), 2, 192, 192), np.uint8)
    centers = np.array([[x, y, radius, flip] for _, _, x, y, radius, flip in boxes])
    pending = {}
    for i, (_, f, x, y, radius, flip) in enumerate(boxes):
        for j, offset in enumerate((-OFFSET, OFFSET)):
            pending.setdefault(f + offset, []).append((i, j, x, y, radius, flip))
    left, top = view.origin
    cap = cv2.VideoCapture(str(FOLDER / f"{match}.mp4"), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        for f in range(max(pending) + 1):
            if not cap.grab():
                raise ValueError(f"Early EOF in {match} at {f}")
            if f not in pending:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode {match} at {f}")
            for i, j, x, y, r, flip in pending[f]:
                crop = image[top+y-r:top+y+r, left+x-r:left+x+r]
                crop = cv2.resize(crop[:, ::-1] if flip else crop, (192, 192))
                neighbors[i, j] = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()
    np.savez(path, neighbors=neighbors, centers=centers, frames=frames, keys=keys, offset=OFFSET)
    print(match, len(boxes), flush=True)


def prepare(workers=4):
    MOTION.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(extract, groups().items()))


if __name__ == "__main__":
    prepare()
