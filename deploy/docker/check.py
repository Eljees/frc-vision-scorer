"""Exercise the default Parallax GPU pipeline without a video or paid API calls."""
import gc
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from web import judge_lifecycle
from web.field.sam3_checkpoint import resolve_sam3_checkpoint


def check_weights():
    for name in (
        "runs/train/det_v5_yolo26l_1280/weights/best.pt",
        "runs/train/det_v5_rtdetrl_1024/weights/best.pt",
        "runs/train/frc_bumpers_2026cur_v3/weights/best.pt",
        "data/teacher/models/s1_digits.pt",
        "data/teacher/models/s4_embedder.pt",
        "data/teacher/models/field_keypoints_2026.pt",
    ):
        path = Path(name)
        if not path.is_file() or path.stat().st_size < 1024:
            raise RuntimeError(f"Missing or Git LFS pointer: {path}. Run git lfs pull on the host.")


def check_gemma():
    """Run in the judge's own Transformers environment and warm the model cache."""
    from PIL import Image
    from web.frc_judge.server import DEFAULT_MODEL, Gemma4JudgeBackend, resolve_adapter_dir

    adapter = resolve_adapter_dir(os.getenv("FRC_JUDGE_ADAPTER"))
    if adapter is None:
        raise RuntimeError("Missing FRC Judge LoRA adapter. Run git lfs pull on the host.")
    judge = Gemma4JudgeBackend(model=os.getenv("FRC_JUDGE_MODEL", DEFAULT_MODEL),
                                adapter=str(adapter))
    judge.answer({}, {"crop": Image.new("RGB", (128, 64))},
                 {"test": {"criteria": {"team": "2102", "none": "unreadable"}}})
    print("Local Gemma FRC Judge passed.")


def main():
    load_dotenv(".env")
    judge_lifecycle.configure_app_reader()
    if sys.argv[1:] == ["--judge"]:
        return check_gemma()

    import cv2
    import numpy as np
    import torch
    import torchvision

    from web.field.sam3_tracker import Sam3FieldTracker
    from web.field.window_student import StudentReader
    from web.job_config import JobConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the host driver and Docker GPU access (--gpus all).")
    print(platform.machine(), torch.cuda.get_device_name(), torch.cuda.get_device_capability(),
          "torch", torch.__version__, "CUDA", torch.version.cuda)
    # Exercise a compiled torchvision kernel as well as PyTorch itself.
    torchvision.ops.nms(torch.tensor([[0., 0., 1., 1.]], device="cuda"),
                        torch.ones(1, device="cuda"), 0.5)
    check_weights()
    multiplex = JobConfig().sam3_multiplex
    checkpoint = resolve_sam3_checkpoint(multiplex=multiplex)
    print("SAM checkpoint:", checkpoint)
    tracker = Sam3FieldTracker(checkpoint=checkpoint, multiplex=multiplex)
    with tempfile.TemporaryDirectory() as frames:
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        image[64:192, 64:192] = 255
        for i in range(2):
            cv2.imwrite(f"{frames}/{i:05d}.jpg", image)
        result = tracker.track(frames, prompt_idx=0, prompt_boxes=[(64, 64, 192, 192)])
        if not all(result.get(i) for i in range(2)):
            raise RuntimeError("SAM did not track the test object across both frames.")
    print("SAM tracking passed.")
    del tracker
    gc.collect()
    torch.cuda.empty_cache()
    student = StudentReader()
    student.read([image], [["2102", "3128"]], [None])
    student.close()
    print("PARSeq digit reader passed.")
    keys = ["TBA_API_KEY"]
    if judge_lifecycle.is_local_jev_url():
        python = Path(os.getenv("FRC_JUDGE_VENV", ".venv-gemma4")) / "bin/python"
        subprocess.run([str(python), "-m", "deploy.docker.check", "--judge"], check=True)
    else:
        print("Hosted Jev selected. Skipping the local Gemma check.")
        keys.append("JEV_TYPESAFE_API_TOKEN")
    for key in keys:
        if os.getenv(key, "") in ("", "...", "your-tba-read-key"):
            print(f"Warning: configure {key} in .env before scouting.")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
