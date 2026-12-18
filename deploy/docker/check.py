"""Keep the standalone Docker inference check on the launcher's shared probes."""

import os
import sys

from dotenv import load_dotenv

from launcher.diagnostics import accelerator, check, check_gemma, run
from web import judge_lifecycle
from web.cpu_budget import seed_omp_env


def main():
    load_dotenv(".env")
    # The backend probe imports torch before diagnostics.run can size OpenMP.
    # On shared hosts torch would otherwise see the entire machine.
    seed_omp_env()
    judge_lifecycle.configure_app_reader()
    if sys.argv[1:] == ["--judge"]:
        return check_gemma()
    if sys.argv[1:] == ["--serve-rocm"]:
        # Direct Compose starts bypass the launcher's reader validation.
        # Never fall through to an unavailable local Gemma or opt into paid reads.
        from launcher.config import valid_key

        if judge_lifecycle.is_local_jev_url() or (
            not os.environ["JEV_URL"].strip()
            and not valid_key(os.getenv("JEV_TYPESAFE_API_TOKEN"))
        ):
            raise SystemExit(
                "ROCm has no local Gemma judge. For hosted reads, set JEV_URL= "
                "and JEV_TYPESAFE_API_TOKEN in .env. Charges may apply. To test "
                "models without hosted reads, run python -m deploy.docker.check."
            )
        if not check(
            "ROCm",
            lambda: accelerator("ROCm"),
            "Check AMD GPU access and the ROCm build.",
        ):
            raise SystemExit(1)
        os.execv(sys.executable, [sys.executable, "web/app.py"])
    import torch

    backend = "ROCm" if torch.version.hip else "CUDA"
    local = backend == "CUDA" and judge_lifecycle.is_local_jev_url()
    if not run(backend, local, models=True, docker=True):
        raise SystemExit(1)
    keys = ["TBA_API_KEY"]
    if not local:
        if judge_lifecycle.is_local_jev_url():
            print(
                "ROCm has no local Gemma judge. To use hosted Jev, set JEV_URL= and a token in .env. Hosted reads may incur charges."
            )
        else:
            print("Hosted Jev selected. Skipping the local Gemma check.")
        keys.append("JEV_TYPESAFE_API_TOKEN")
    for key in keys:
        if os.getenv(key, "") in ("", "...", "your-tba-read-key"):
            print(f"Warning: configure {key} in .env before scouting.")


if __name__ == "__main__":
    main()
