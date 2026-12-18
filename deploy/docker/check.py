"""Keep the standalone Docker inference check on the launcher's shared probes."""

import os
import sys

from dotenv import load_dotenv

from launcher.diagnostics import check_gemma, run
from web import judge_lifecycle


def main():
    load_dotenv(".env")
    judge_lifecycle.configure_app_reader()
    if sys.argv[1:] == ["--judge"]:
        return check_gemma()
    local = judge_lifecycle.is_local_jev_url()
    if not run("CUDA", local, models=True, docker=True):
        raise SystemExit(1)
    keys = ["TBA_API_KEY"]
    if not local:
        print("Hosted Jev selected. Skipping the local Gemma check.")
        keys.append("JEV_TYPESAFE_API_TOKEN")
    for key in keys:
        if os.getenv(key, "") in ("", "...", "your-tba-read-key"):
            print(f"Warning: configure {key} in .env before scouting.")


if __name__ == "__main__":
    main()
