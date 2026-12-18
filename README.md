![Parallax — Team 2102 vision scouting](docs/brand/splash.png)

# Parallax

Automated vision scouting for FRC from the event livestream. Point it at an
event on The Blue Alliance and it tracks every robot on the field in meters,
puts a team number on each one by reading bumpers, and turns that into
scouting data: auto paths, heatmaps, cycle counts, defense time and more. No
human scouters, no cameras or equipment at the event, and no per-event
training.

[Install](#install) · [Contribute](CONTRIBUTING.md) · [Developer guide](docs/development.md) · [Compatibility](#compatibility-chart) · [Hardware benchmarks](benchmarks/RESULTS.md) · [Releases](docs/releases.md) · [Report an issue](https://github.com/Paradox2102/frc-vision-scorer/issues/new/choose)

Built by FRC Team 2102 (Team Paradox) during the 2026 REBUILT season. It's a
work in progress. Tracking and identity are the best-tested parts. Treat
individual scoring estimates as experimental.

[Email Team 2102](mailto:parallax@team2102.org) or
[message Nick Foote on Chief Delphi](https://www.chiefdelphi.com/u/footie/summary).

- **Demo reel** (20 minutes of the whole 2026 Curie Division, good, middling
  and bad): https://youtu.be/ZpAQoMeAiNk
- **Full write-up** with every chart and how it was tested:
  [docs/blog/vision-scouting.md](docs/blog/vision-scouting.md)

![Six robots tracked and labelled in a 2026 San Diego qual, with the top-down field map and corner cameras below](docs/blog/img/hud_casnd_qm14.jpg)

## Install

Choose the setup that matches your machine. [Check the hardware requirements](#minimum-specs) before downloading weights.

| Where you run Parallax | Start here |
|---|---|
| Linux with NVIDIA | [Native setup](docs/installation.md#native-installs) or [Docker](deploy/docker/README.md) |
| AMD Linux | [Native ROCm](docs/installation.md#amd-gpus-rocm) or [Docker](deploy/docker/README.md#amd-rocm) |
| Apple Silicon | [Metal](docs/installation.md#apple-silicon-macs) |
| DGX Spark | [ARM64 setup](launcher/README.md#native-or-docker) |
| Remote GPU over SSH | [Private launcher and scorer tunnels](launcher/README.md#ssh-and-headless-machines) |
| Vast.ai or RunPod | [Rent, run and shut down](docs/scouting.md#running-in-the-cloud) |

### Get the code

Install Git, Git LFS and [the tools for your system](docs/installation.md#native-installs). For Docker, follow the [Docker prerequisites](deploy/docker/README.md#first-run). Install `uv` for the launcher.

```bash
git lfs install
git clone https://github.com/Paradox2102/frc-vision-scorer.git
cd frc-vision-scorer
./parallax
```

### Desktop launcher

1. Leave **Hardware profile** on Automatic and choose **Native** or **Docker**. SSH users get a private link and forwarding command.
2. Save a [TBA read key](https://www.thebluealliance.com/account) and a Hugging Face read token with [SAM 3 access](https://huggingface.co/facebook/sam3). The default NVIDIA reader also needs [Gemma access](https://huggingface.co/google/gemma-4-E4B-it). Hosted Jev is opt-in and can incur charges.
3. Install dependencies or build the image, then run **Test models**. Select **Launch Parallax** and **Open Parallax**. Load one event and [check calibration and team numbers](docs/scouting.md#scouting-an-event) before processing a batch.

Prefer a terminal? Use the [CLI walkthrough](docs/installation.md#cli-setup). See the [launcher guide](launcher/README.md) for profiles, [model weights](docs/installation.md#model-weights) for downloads, and the [scouting guide](docs/scouting.md) for configuration and batch processing.

### Check the first match

Before queuing an event, open the replay and confirm that tracks have team
numbers. Check the job warnings if you see any of the following.

| Symptom | What to check |
|---|---|
| “Falling back to Kalman tracking” with a Hub error | The default SAM 3 loader needs both `config.json` and `sam3.pt`. Check gated access, `HF_TOKEN`, network access and the cache **where the app runs**. Git LFS cannot supply these files. [Docker troubleshooting](deploy/docker/README.md#if-tracking-falls-back-to-kalman) |
| Local judge fails to start | Check the judge log, the `.venv-gemma4` install on native NVIDIA, the v3 adapter and free GPU memory. The first run needs to download the Gemma base weights. |
| Hosted reads fail | Check the empty `JEV_URL=` setting, the TypeSafe token and account credits. The local judge does not need a TypeSafe token. |
| Tiny weight files or missing detector | Run `git lfs pull` from the checkout mounted or copied to the server. |
| Missing scoreboard text | Run `tesseract --list-langs` and look for `eng`. If needed set `TESSDATA_PREFIX` to the directory holding `eng.traineddata`. |

## Updates and benchmarks

Use **Check for updates** followed by **Download & install**, or run `./parallax update --install`. To automate future updates, choose **Download & install automatically** under **Updates on startup** and save. This is opt-in for each checkout. Reopen after installation. [Versioned releases](docs/releases.md) pair the checkout with a Docker runtime image.

Choose **Compare hardware benchmarks** in the launcher to see [Speed, Balanced and Detail](benchmarks/RESULTS.md) across Vast.ai, RunPod and local systems, even offline. The times beside the presets cover one 20-second synthetic clip. The separate [camera, job and analysis trials](benchmarks/CONCURRENCY.md) use real match footage. [Contribute a result](benchmarks/README.md) with a local report. No measurements are uploaded automatically.

## What It Does

![Pipeline overview: calibrate, detect, track, identify, output](docs/blog/img/diagram_pipeline.png)

1. **Set up.** Work out where each broadcast camera is and how its lens bends
   the image, using the AprilTags on the field. Read the scoreboard clock so
   only auto and teleop get processed.
2. **See.** YOLO detectors find bumpers (and their alliance color), robots,
   fuel, hub openings and people.
3. **Follow.** All three camera views (the main camera and two corner
   cameras) are projected onto the field in meters and merged into one
   tracker, so a robot is a point on the field, not a box in a video.
4. **Name.** Bumper numbers are read to put a team on each track, then the
   whole match is relabelled with hindsight once it's over.
5. **Use.** A replay video with overlays and a top-down map, per-team auto
   paths and heatmaps, event-wide rankings, and a JSON export.

Match time depends on the GPU, CPU, tracking rate and reader. Our
[10 fps comparison](deploy/runpod/README.md#parallel-camera-tracking) took
30 minutes on a desktop RTX 3090 and 24 minutes on a RunPod L40S for the
same match, including final team labels. Older runs below used different settings.

## Results So Far

**Hand-tracked ground truth.** On 4 matches from 4 events across 2 seasons,
tracked by hand robot by robot, the pipeline tracks 86% of robot time and has
the right team number on 75% of it. It has the wrong team number about 1% of
the time; the rest is "tracked, but not confident enough to name yet", which
is deliberate.

![Hand-tracked ground truth vs the pipeline, per match](docs/blog/img/chart_gt_results.png)

**A whole event.** The entire 2026 Curie Division (138 matches) ran unattended
straight from the TBA videos:

- 137 of 138 matches processed in 16.7 hours on one RTX 3090 (median 7.5
  minutes a match), with about $8 of reads for the whole event when using hosted Jev.
- 86% of robot time tracked and 79% of that named, in line with the
  hand-tracked numbers. About 1% of named time has the wrong team, estimated
  by an automatic auditor that checked about 4,400 sampled moments.
- The main camera moved twice during the event; both times the match noticed,
  re-solved its calibration from its own frames and carried on.

**Against human scouting.** The event-wide rankings were checked against
3128's human-scouted Manta data and Match13's team ratings. Auto cycles and
defense time line up with the scouts at about 0.8 (Spearman); speed is
looser, and stuck-on-the-bump is the weakest. It's good for sorting teams
into tiers, not for deciding whether a team is 12th or 15th. Details and
charts are in the [write-up](docs/blog/vision-scouting.md).

## How It Works

The [pipeline guide](docs/pipeline.md) follows a frame from camera calibration through detection, tracking, bumper reads and scouting output. It also explains [how we measure accuracy](docs/pipeline.md#how-its-tested).

## Limitations

- Ground truth is 4 matches: enough to catch regressions, not to promise how
  it does at your event.
- Some matches are just harder. Camera height and angle matter a lot: a
  high, steep camera gives better positions but makes bumpers nearly
  unreadable.
- About a fifth of bumper fonts are too thin or tightly spaced to read at
  broadcast resolution, and low bumpers are easily hidden.
- Corner cameras sit too close and too low to cover the field ends well, and
  the event banner covers part of their view.
- Run-to-run noise is a few points. Fine for trends, not for exact seconds.
- Scoring depends on the game. Individual point estimates have less
  validation than robot positions and team labels.

## Hardware

### Compatibility chart

**Team tested** means Team 2102 ran the listed workload. **Community confirmed**
means a contributor reported a successful run. **Expected** means the software
targets that platform and we still need a complete match result. The last column
gives the reader configuration to use when you follow [Install](#install).

| System | Evidence | What ran | Setup and team reader |
|---|---|---|---|
| Linux x86_64, RTX 3090 (24 GB) | Team tested | Full match on native. [Native and Docker](docs/testing.md#rtx-3090-deployment-comparison) produced the same tracks and events on a short excerpt. | [Native NVIDIA](docs/installation.md#nvidia-linux) or [Docker](deploy/docker/README.md), local Gemma |
| Linux x86_64, RTX 5090 (32 GB) or L40S (48 GB) | Team tested | Four-match batches on Vast.ai and RunPod | [Cloud](docs/scouting.md#running-in-the-cloud), local Gemma |
| Google Colab, NVIDIA L4 | Team tested | Four matches run sequentially | [Native NVIDIA](docs/installation.md#nvidia-linux) in a GPU runtime, one match at a time |
| Apple Silicon, M5 Pro (24 GB unified), macOS 14+ | Team tested | Full match on Metal with hosted Jev | [Mac](docs/installation.md#apple-silicon-macs), PARSeq and hosted Jev |
| Linux x86_64, AMD RX 7900 XTX (24 GB) | Community confirmed by Team 4481 | Full match on ROCm 7.1 with Jev reads off. Local Gemma unverified. | [AMD](docs/installation.md#amd-gpus-rocm), opt into hosted Jev for judge calls |
| Linux x86_64, AMD Instinct MI350X | Tracking tested | [Docker](benchmarks/results/2026-12-18-mi350-docker.json) and [native](benchmarks/results/2026-12-18-mi350-native-fixed.json) passed all three tracking presets with CPU mask cleanup. Full match validation is pending. | [AMD test notes](docs/testing.md#amd-instinct-mi350x) |
| DGX Spark, GB10 (Linux ARM64) | Native tracking tested on GB10 | [All nine SAM 3 preset runs](benchmarks/results/2026-12-18-gb10-native.json) passed on a Vast.ai GB10. Full match and ARM64 Docker checks pending. | [Native ARM64](launcher/README.md#native-or-docker) or [Docker](deploy/docker/README.md), local Gemma. Run the GPU check first. |
| RTX 4090 (24 GB), A40 (48 GB), A100 (80 GB) | Tracking tested | [Three SAM 3 presets and component tests](benchmarks/RESULTS.md) on Vast.ai and RunPod. Full matches still need verification. | [Cloud](docs/scouting.md#running-in-the-cloud) |
| Other NVIDIA CUDA GPUs, e.g. H100 | Expected with sufficient memory | Same CUDA path as the tested Linux systems | [Native NVIDIA](docs/installation.md#nvidia-linux) or [cloud](docs/scouting.md#running-in-the-cloud) |
| Other Apple Silicon Macs or ROCm-compatible RDNA3 cards | Expected with sufficient memory | No full-match result for these models | [Mac](docs/installation.md#apple-silicon-macs) or [AMD](docs/installation.md#amd-gpus-rocm), hosted Jev |

CPU-only machines cannot run the default SAM 3 tracker. We have no verified
native Windows setup. A working web page alone does not establish GPU support.

### Minimum specs

These are **practical planning targets** for Linux with local Gemma. We have
not established a hard lower limit. A hosted reader reduces GPU memory use,
but the tracker still needs a GPU.

| Resource | One match at a time | Recommended for overlapping matches |
|---|---|---|
| GPU memory | 24 GB | 48 GB |
| CPU | 4 fast cores | 16 vCPUs |
| System RAM | 32 GB | 64 GB |
| Free SSD space | 60 GB | 150 GB |
| Gemma | Load after tracking (default) | Keep resident if memory allows |

Allow extra space for saved replays and about 120 MB per source video. On
a Mac, the CPU and GPU share memory. Our smallest tested Mac had 24 GB
unified memory, with about 12 GB available to Parallax. The Linux RAM and
VRAM figures do not add together on a Mac or Spark.

See [the batch results](showcase/static/hosting/benchmark.csv) and
[full-match measurements](deploy/runpod/README.md#parallel-camera-tracking)
for the hardware, settings and timing differences.

## Contributing

[Run a reference match](docs/development.md), [find the stage and its tests](docs/code-map.md) or [submit a hardware report](benchmarks/README.md). The [contributor guide](CONTRIBUTING.md) lists six project skills for Claude Code and Codex. Check [past experiments](docs/experiments.md) and [current settings](docs/settings.md) before planning an A/B test.

## Tests

GitHub Actions runs [CPU regressions](docs/testing.md) on pull requests and pushes to main. Generated frames and scripted predictions exercise geometry, tracking decisions, team labels and scoring. A headless browser tests the launcher against simulated hardware and releases. CI validates the benchmark files and Docker Compose settings without running GPU inference. Use `./parallax doctor --models` for GPU inference and [a real match](docs/scouting.md#check-the-first-match) for end-to-end validation.

## Project Structure

```
parallax                CLI and desktop entry point
launcher/               hardware profiles, shared launch configuration and desktop UI
benchmarks/             validated community reports and generated timing tables
web/                    FastAPI app, job runner and UI (/, /calibrate, /scouting)
  app.py                API and pipeline orchestration
  job_config.py         every pipeline knob, with defaults
  field/                the vision pipeline: calibration, tracking, fusion, identity
  students/             runtime for our digit reader and robot embedder
  scouting/             scouting metrics (auto paths, heatmaps, rankings)
  static/               frontend
deploy/docker/          NVIDIA and AMD ROCm images and GPU checks for Compose
deploy/mac/             Apple Silicon Python package overrides
deploy/runpod/          cloud CLI: RunPod and vast.ai servers, swarm batch and live mode
scripts/                training, ground truth, scoring, audits and the demo reel
  teacher/              crop harvesting and teacher/student training
runs/train/             shipped YOLO weights (Git LFS)
data/                   field geometry and AprilTag layouts (2019-2026), ground truth
docs/                   design notes
  blog/                 the write-up, its images and chart sources
tests/                  pytest suite
```

## Release numbering

Parallax uses `YEAR.MAJOR.MINOR.PATCH` starting with **2026.1.0.0**.
The first release of a new year starts at `YEAR.1.0.0`. Within the year, increment
the major number for breaking changes, minor for compatible features and patch
for fixes. Reset subsequent fields to zero. The [project version](pyproject.toml)
feeds the CLI, launcher and FastAPI metadata.

## Acknowledgements

Parallax was built on the work of other FRC teams. This is a record of who
helped and how.

### Contributed directly

Teams whose work is part of this repository or its training data.

| Team | Contribution |
|------|--------------|
| 3128 | Simulation for training. Their simulator's rendered frames trained our models, and their Manta scouting data from Curie made it possible to check the rankings against human scouts. |
| 4481 | AMD support (ROCm) and staggering of overlapping jobs on one GPU. |
| 1241 | RunPod CLI update. |

### Learned from

Teams whose public projects we studied and learned from.

- 1148, including [Project Vector](https://www.chiefdelphi.com/t/1148-project-vector-ai-scouting-for-rebuilt/519559)
- 334, [Building AI-assisted FRC scouting: what worked, what failed and what we learned](https://www.chiefdelphi.com/t/building-ai-assisted-frc-scouting-what-worked-what-failed-and-what-we-learned/522442)
- 2481, [AI Match Scouting](https://www.chiefdelphi.com/t/ai-match-scouting/525258)
- 1306, [AI Scouting Retrospective](https://www.chiefdelphi.com/t/ai-scouting-retrospective/517438)

### Inspiration

[Roboflow's basketball player detection, tracking and identification](https://www.youtube.com/watch?v=yGQb9KkvQ1Q)
and Team 1148's Project Vector, which showed this kind of scouting was possible.

## License

Copyright (C) 2026 Nick Foote, FRC Team 2102 "Team Paradox"
(https://github.com/Paradox2102).

Licensed under the [GNU Affero General Public License v3.0](LICENSE)
(AGPL-3.0-only): free to use, study, modify and share. If you distribute a
modified version, or run one as a network service for others, you must make
its complete source available under the same license.

This project builds on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics),
which is itself AGPL-3.0; the shipped YOLO weights were trained with it.
Models downloaded at first use carry their own licenses, notably SAM 3
(Meta's SAM License) and DINOv3.
