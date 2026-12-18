![Parallax — Team 2102 vision scouting](docs/brand/splash.png)

# Parallax

Automated vision scouting for FRC from the event livestream. Point it at an
event on The Blue Alliance and it tracks every robot on the field in meters,
puts a team number on each one by reading bumpers, and turns that into
scouting data: auto paths, heatmaps, cycle counts, defense time and more. No
human scouters, no cameras or equipment at the event, and no per-event
training.

**Getting started** · [Desktop launcher](#desktop-launcher) · [Compatibility chart](#compatibility-chart) ·
[Minimum specs](#minimum-specs) · [Install](#install) ·
[SSH setup](launcher/README.md#ssh-and-headless-machines) · [NVIDIA Docker](#nvidia-docker) · [Cloud GPUs](#running-in-the-cloud)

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

## Contents

- [What It Does](#what-it-does)
- [Results So Far](#results-so-far)
- [How It Works](#how-it-works)
- [How It's Tested](#how-its-tested)
- [Limitations](#limitations)
- [Compatibility chart](#compatibility-chart) and [minimum specs](#minimum-specs)
- [Install](#install)
  - [Code and keys](#get-the-code)
  - [DGX Spark](launcher/README.md#native-or-docker)
  - [NVIDIA Docker](#nvidia-docker)
  - [Native Linux and macOS](#native-installs)
- [Model Weights](#model-weights)
- [Running Locally](#running-locally)
- [Running in the Cloud](#running-in-the-cloud)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Tests](#tests)
- [Acknowledgements](#acknowledgements)
- [License](#license)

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

### Camera calibration: AprilTags + field geometry

The broadcast cameras are the same at every event, but their angles aren't,
and they get bumped mid-event. Calibration solves each camera's position,
angle and lens distortion from the AprilTags and the known field layout. Most
tags are too small on the stream to decode, so the app finds tag-shaped
squares, asks the configured judge to confirm each tag, and uses the field map to work out
which tag it must be. It runs automatically when an event is loaded; you
review the overlay at `/calibrate` and confirm it, or correct it by hand.

The lenses are wide-angle with strong fisheye warp at the edges, so the solve
needs tags from the middle *and* the far edges of each view; otherwise the
overlay looks right in the middle and robots near the edges land in the wrong
place. Every match is checked against the calibration: if a camera moved
between matches it re-solves from that match, and if one moves *during* a
match that camera is dropped for the match rather than producing garbage
positions. The broadcast layout (where the main and corner cameras sit in the
stream) is detected too, since it varies a lot between events.

![Calibration on very different broadcasts: Curie and a 2025 corner camera on top, Hawaii and Utah below](docs/blog/img/calibration_combined.jpg)

Field geometry also lets the tracker ignore anything outside the field
(robots in queue, the stands) and refuse to start a new robot on static
structures such as hubs and FMS radio poles.

### Detection: YOLO

- **Bumper model** (trained by us): red and blue bumpers, which also gives the
  alliance color, with hard negatives for field equipment that kept getting
  detected as robots.
- **Field model** (trained by us): robots, fuel and hub openings.
- **Stock YOLO person model**, so refs and field staff don't become robots.

On top of the models are sanity checks added one false positive at a time:
boxes that overlap a person, or that are implausibly wide for their distance
from the camera, are rejected.

### Tracking: multi-camera field tracker + SAM 3

The tracker turns per-frame detections into six robots moving around the
field, merging all three cameras in field coordinates. When a robot goes
somewhere no camera can see, it coasts instead of becoming a "new" robot when
it reappears. **SAM 3** (Meta's Segment Anything 3) masks and follows whole
robots, but only runs where it's needed: when robots get close, cross, or
disappear behind something. Running SAM 3 on every robot every frame was
tried and was both slower and worse on the ground truth, as were higher
frame rates.

### Identity: reading bumper numbers

The bumper number is the only thing that reliably tells two robots on the
same alliance apart, so everything else only supports it.

![How a track gets a team number: live reads during the match, then a hindsight relabel at the end](docs/blog/img/diagram_identity.png)

- **Our FRC Judge** (Gemma 4 E4B with the v3 LoRA adapter) runs locally by
  default. For live bumper reads it chooses from the roster or declines to
  identify the robot. Hosted TypeSafe Jev is an opt-in alternative.
- **Our digit reader** (PARSeq, fine-tuned on about 54,000 bumper crops from 15
  events across 2024-2026). On events it never saw, it gets about 92% of
  readable bumpers right and is wrong on under 0.5%; otherwise it declines.
- **Our robot embedder** (DINOv3, fine-tuned on pairs of the same robot from
  different matches). It keeps tracks on the same robot through crossings; it
  is never allowed to name a robot by itself.

During the match, a team locks after 3 agreeing reads and unlocks after 2
contradicting ones; a confidently wrong lock is much worse than an
unconfident one. After the match, the **hindsight relabel** cuts every track
into short windows, reads digits with PARSeq, builds a "lineup card" of each
robot *from this match* out of the sure reads, and has the judge match the
remaining windows against it. Anything still unsure stays unlabelled.

Many event streams are **interlaced** (each frame is two half-frames 1/60 s
apart), which combs moving bumpers into stripes. The relabel de-interlaces
its crops first.

![Interlaced vs de-interlaced crops from the Curie stream](docs/blog/img/deinterlace.png)

### Training our own models: teacher and students

The digit reader and embedder were trained by downloading qual videos from 15
events across 3 seasons, saving about 455,000 bumper and robot crops, having
Jev label them in bulk (about $8 total), having Claude judge a few hundred as
a gold test set, and training small fast models that are only tested on
events they never saw. Claude is a judge and teacher here; it is not part of
the runtime pipeline.

### Scouting output

Once robots have positions and team numbers, `/scouting` shows per-team auto
paths (repeated routines grouped, red-side matches rotated onto the same
side), heatmaps of where a team spends each hub shift split by driver
station, and event-wide rankings for movement, cycles, defense and getting
stuck on the bump. Everything exports as JSON.

![Auto paths for one team across 13 Curie matches](docs/blog/img/scouting_auto_paths_cur.png)

![Event-wide rankings: defense and cycles per teleop minute](docs/blog/img/scouting_rankings_combined.png)

## How It's Tested

Changes are judged against **hand-tracked ground truth**, not the pipeline's
own opinion. The annotator (`scripts/gt_annotator_server.py`) lets you follow
one robot at quarter speed with the mouse; a scorer
(`scripts/score_ground_truth.py`) compares every pipeline run to the hand
tracks every 0.25 s. Identical runs differ by a few points, so every change
runs twice on all 4 ground-truth matches and only becomes a default if it
beats that noise and no match gets worse.

![The ground truth annotator, and how changes get tested](docs/blog/img/testing_combined.png)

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
| Linux x86_64, RTX 3090 (24 GB) | Team tested | Full match with SAM 3, PARSeq and Gemma. Docker also passed model checks. | [Native NVIDIA](#nvidia-linux) or [Docker](#nvidia-docker), local Gemma |
| Linux x86_64, RTX 5090 (32 GB) or L40S (48 GB) | Team tested | Four-match batches on Vast.ai and RunPod | [Cloud](#running-in-the-cloud), local Gemma |
| Google Colab, NVIDIA L4 | Team tested | Four matches run sequentially | [Native NVIDIA](#nvidia-linux) in a GPU runtime, one match at a time |
| Apple Silicon, M5 Pro (24 GB unified), macOS 14+ | Team tested | Full match on Metal with hosted Jev | [Mac](#apple-silicon-macs), PARSeq and hosted Jev |
| Linux x86_64, AMD RX 7900 XTX (24 GB) | Community confirmed by Team 4481 | Full match on ROCm 7.1 with Jev reads off. Local Gemma unverified. | [AMD](#amd-gpus-rocm), opt into hosted Jev for judge calls |
| DGX Spark, GB10 (Linux ARM64) | Expected | ARM64 dependencies resolve. A community member reported partial startup with a tracking fallback. | [Native ARM64](launcher/README.md#native-or-docker) or [Docker](#nvidia-docker), local Gemma. Run the GPU check first. |
| Other NVIDIA CUDA GPUs, e.g. RTX 4090, A40, A100 and H100 | Expected with sufficient memory | Same CUDA path as the tested Linux systems | [Native NVIDIA](#nvidia-linux) or [cloud](#running-in-the-cloud) |
| Other Apple Silicon Macs or ROCm-compatible RDNA3 cards | Expected with sufficient memory | No full-match result for these models | [Mac](#apple-silicon-macs) or [AMD](#amd-gpus-rocm), hosted Jev |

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

## Install

### What the current pipeline needs

| Stage | Default | Where it comes from |
|---|---|---|
| Event schedule, rosters and video links | The Blue Alliance | A TBA read key and network access |
| Detection and identity tracking | det_v5 detectors, S4 robot embedder, SAM 3 | Git LFS for our models, a separate gated Hugging Face download for SAM 3 |
| Live bumper reads and lineup matching | Local Gemma 4 E4B FRC Judge on NVIDIA | Gemma base model from Hugging Face and our v3 adapter from Git LFS |
| Post-match digit reads | PARSeq (S1) and the bumper detector | Git LFS, including when you choose hosted Jev |
| Announcer notes, when audio and a roster are available | Whisper and the local Gemma judge | Additional model download. Set `ANNOUNCER=0` to skip. Hosted Jev skips this stage. |

**You do not need vLLM, Qwen or a Jev subscription for the default NVIDIA
setup.** The local judge uses a separate Python environment. Docker and
the cloud bootstrap install it for you. The native NVIDIA instructions
install it alongside the tracker. Internet access is still needed for TBA,
videos and first-use downloads.

### Get the code

Install Git and Git LFS on the machine where you clone the project. On
Ubuntu or Debian use `sudo apt install git git-lfs`. On macOS use
`brew install git git-lfs`. Then run the following in a terminal.

```bash
git lfs install
git clone https://github.com/Paradox2102/frc-vision-scorer.git
cd frc-vision-scorer
git lfs pull
cp -n .env.example .env
```

Run the remaining commands from this directory. If the detector or reader
weights listed under [Model Weights](#model-weights) are a few hundred bytes,
they are LFS pointers. Run `git lfs pull` before starting a job.

### Desktop launcher

After cloning, install `uv` and run `./parallax` from the project root.
On a desktop, use `./parallax install-desktop` for an optional shortcut.
[Over SSH or on headless Linux](launcher/README.md#ssh-and-headless-machines),
`./parallax` opens a local web server and prints a private browser link
and SSH tunnel instructions. The launcher defaults to port 8003 and the
scorer to 8004.

Choose the hardware profile and [launch method](launcher/README.md#native-or-docker)
independently. Native is the default. NVIDIA Linux hosts, including DGX Spark,
can also use Docker. Install the [native system tools](#native-installs) or
[prepare Docker](#nvidia-docker) for your chosen method.
The launcher installs dependencies, checks GPU access and shares preferences
with the CLI. Select **Launch Parallax**, then **Open Parallax**. Hosted Jev
requires explicit selection. See the [launcher guide](launcher/README.md) for
setup, profiles and credential storage.

**Camera limit**, **Parallel jobs** and **Parallel analysis** each show their
[automatic recommendation](launcher/README.md#parallel-processing). The 48 GB
and 80 GB NVIDIA profiles can overlap two matches on hosts with enough CPU
and memory. Use `./parallax config` to inspect the resolved settings or
`./parallax setup --jobs 1 --parallel-analysis on` to save an override.

Preview dependencies with `./parallax install --dry-run`. After installation,
use `./parallax doctor --models` to [test local inference](launcher/README.md#installation-and-diagnostics).
Run `./parallax benchmark` on an idle system to compare frame loading and HUD
drawing settings. [Apply tuning](launcher/README.md#benchmark-and-tuning)
in the launcher or run `./parallax benchmark --apply` to save the result.

### Choose the reader and set the keys

Edit `.env` in the repository root. Keep this file private.

1. Set `TBA_API_KEY` to a [TBA read key](https://www.thebluealliance.com/account).
2. Request access to [facebook/sam3](https://huggingface.co/facebook/sam3).
   Once approved, set `HF_TOKEN` to a [read token](https://huggingface.co/settings/tokens)
   from that account. If you already have `sam3.pt`, you can set
   `SAM3_CHECKPOINT` to its readable path instead.
3. Choose **one** judge configuration below.

**Local Gemma on NVIDIA.** Leave both `JEV_URL` and `JEV_TYPESAFE_API_TOKEN`
commented out. The app starts the judge on demand at
`http://127.0.0.1:8105/v1/systemone`. Leave `JUDGE_PHASE_EXCLUSIVE=1`
on 24 GB GPUs so SAM 3 and Gemma take turns using the GPU.

**Hosted TypeSafe Jev.** Use this option for the Mac setup and for judge
calls on AMD. It is also available on NVIDIA. Uncomment both lines in
`.env`, leave the first value empty and supply your own token. Hosted
calls send image crops to TypeSafe and may incur charges.

```dotenv
JEV_URL=
JEV_TYPESAFE_API_TOKEN=your-token
```

Both judges use the same `TEAM_READER=jev` client. **Unset** `JEV_URL` selects
local Gemma. **Empty** `JEV_URL=` selects hosted Jev. The app does not switch
to the paid service if the local model fails. Restart after changing `.env`.

### NVIDIA Docker

Docker is optional on NVIDIA Linux hosts with container GPU support. It uses NVIDIA's native ARM64 or x86_64 PyTorch image with CUDA 13.1.
Skip the native Python installation. See the [Docker guide](deploy/docker/README.md)
for driver checks, file ownership and cache mounts.

```bash
mkdir -p "$HOME/.cache/parallax"
docker compose build
docker compose run --rm parallax python -m deploy.docker.check
docker compose up
```

The check tracks a synthetic object with SAM 3 and runs PARSeq and the
selected local judge. It makes no paid API calls. Open
[localhost:8004](http://localhost:8004) and [try one match](#scouting-an-event).
Use `docker compose down` to stop. The checkout holds results and
`~/.cache/parallax` retains downloaded models. For a remote Spark, run
`ssh -N -L 8004:localhost:8004 user@spark-host` on your laptop.

### Native installs

Install the tools for your OS, then run **one** GPU recipe and
[finish the installation](#finish-the-native-install). The pinned
requirements include runtime packages missing from `pyproject.toml`.

**Ubuntu or Debian** (NVIDIA or AMD)

```bash
sudo apt install ffmpeg tesseract-ocr tesseract-ocr-eng libgl1 libglib2.0-0 curl unzip
curl -LsSf https://astral.sh/uv/install.sh | sh
curl -fsSL https://deno.land/install.sh | sh
export PATH="$HOME/.local/bin:$HOME/.deno/bin:$PATH"
```

**macOS** (Apple Silicon)

```bash
brew install ffmpeg tesseract deno uv
```

#### NVIDIA Linux

For DGX Spark, use the [native ARM64 launcher instructions](launcher/README.md#native-or-docker).
The following manual commands target x86_64 Linux with a CUDA 12.8 compatible driver.
Check that `nvidia-smi` lists the GPU.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
  --override deploy/runpod/requirements-runpod-overrides.txt \
  -r deploy/runpod/requirements-runpod.txt
```

For **local Gemma**, also run the next block. The judge requires a newer
Transformers version than the app. Skip this block if you chose hosted Jev.

```bash
uv venv --python 3.12 .venv-gemma4
uv pip install --python .venv-gemma4/bin/python --index-strategy unsafe-best-match \
  -r deploy/runpod/requirements-gemma-judge.txt
```

Continue to [finish the native install](#finish-the-native-install).

#### AMD GPUs (ROCm)

Use Linux x86_64 with ROCm 7.1. Check that `rocminfo` sees the card.
The command below switches the PyTorch index and both GPU wheel pins
to ROCm in a temporary copy. Keep the NVIDIA judge environment out of
this install and [configure hosted Jev](#choose-the-reader-and-set-the-keys).

```bash
uv venv --python 3.12 .venv
sed 's/cu128/rocm7.1/g' deploy/runpod/requirements-runpod.txt > .venv/requirements-rocm.txt
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
  --override deploy/runpod/requirements-runpod-overrides.txt \
  -r .venv/requirements-rocm.txt
```

Continue to [finish the native install](#finish-the-native-install).

<details>
<summary>RX 7900 XTX benchmark and automatic ROCm optimizations</summary>

Three things in the app make RDNA3 cards fast enough, all automatic on ROCm:

- `PYTORCH_MIOPEN_SUGGEST_NHWC=0` (top of `web/app.py`). SAM 3's features reach
  its convolutions in channels-last layout, and MIOpen has only its slow
  reference kernels for bf16 channels-last on RDNA3: a 3x3 conv at 288x288 took
  641 ms instead of 3.9 ms.
- A Triton flash-attention kernel (`web/rocm_attention.py`) replaces PyTorch's
  SDPA on gfx11 GPUs. PyTorch's ROCm kernels reach about 12 TFLOPS at SAM 3's
  head_dim 256; this one about 40. `ROCM_TRITON_SDPA=0` turns it off.
- SAM 3's memory attention projects its 64-d memory values to 256-d before
  attention. Since attention weights sum to 1, the same projection can be
  applied after it, so half of the attention work runs at 64-d instead of 256-d
  (same result up to bf16 rounding; 1.9x faster on that kernel).
  `ROCM_SAM3_DEFER_V=0` turns it off.

Measured on an RX 7900 XTX (Ryzen 7 9800X3D, 2026cur qm8, Jev reads off):

| | SAM 3 tracking | Full match |
|---|---|---|
| Stock PyTorch on ROCm | about 2.5 s/frame | about 60 min (estimated: run stopped at 50%) |
| + `PYTORCH_MIOPEN_SUGGEST_NHWC=0` | 0.37-0.48 s/frame | 35 min |
| + Triton attention | 0.22-0.28 s/frame | 24 min |
| + value projection after attention | 0.21-0.23 s/frame | 22 min |

</details>

#### Apple Silicon Macs

Use macOS 14 or later and [configure hosted Jev](#choose-the-reader-and-set-the-keys).
The app picks Metal (MPS) automatically. Use base SAM 3 and keep
`SAM3_MULTIPLEX`, `SAM3_COMPILE`, `SAM3_PARALLEL_VIEWS` and
`SAM3_VIEW_PROCESSES` off. The local Gemma and vLLM launchers require CUDA.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
  --override deploy/runpod/requirements-runpod-overrides.txt \
  --override deploy/mac/requirements-mac-overrides.txt \
  -r deploy/runpod/requirements-runpod.txt
```

On the M5 Pro, matches took 38–63 minutes. Curie QM8 at 10 fps took 63
minutes with 85% coverage and 0.30 m median position error. Keep the pinned
SAM 3 revision. [The Mac adapter](web/field/sam3_mps.py) adjusts that
revision in memory at import time and leaves installed files unchanged.

#### Finish the native install

All three native recipes finish here. Restore the pinned headless OpenCV
build, then install the two Meta packages without replacing your GPU wheels.

```bash
uv pip uninstall --python .venv/bin/python opencv-python
uv pip install --python .venv/bin/python --reinstall --no-deps \
  "$(grep '^opencv-python-headless==' deploy/runpod/requirements-runpod.txt)"
SAM2_BUILD_CUDA=0 uv pip install --python .venv/bin/python --no-deps --no-build-isolation \
  -r deploy/runpod/requirements-runpod-git.txt
.venv/bin/python -c 'from web.device import best_device; print(best_device())'
```

Expect `cuda` for NVIDIA **or ROCm**, and `mps` for Apple Silicon. If you see
`cpu`, check the driver and the selected PyTorch wheels before starting a match.
On NVIDIA you can also run `.venv/bin/python -m deploy.docker.check` to load
the models and check inference. Continue to [Start and stop](#start-and-stop).

## Model Weights

Every model we trained ships in the repo through Git LFS. A default clone gets the active weights, and older and ablation
models stay as small pointer files until you run `git lfs pull -I "*" -X ""`. The ones in use are also on Hugging Face
under [TeamParadox](https://huggingface.co/TeamParadox), with model cards. Third-party models download themselves on first
use.

| Model | Path | Hugging Face |
|---|---|---|
| Unified detector det_v5, main view (default) | `runs/train/det_v5_yolo26l_1280/weights/best.pt` | [parallax-det-v5](https://huggingface.co/TeamParadox/parallax-det-v5) |
| Unified detector det_v5, corner views (default) | `runs/train/det_v5_rtdetrl_1024/weights/best.pt` | [parallax-det-v5](https://huggingface.co/TeamParadox/parallax-det-v5) |
| Unified detector det_v4 (fallback) | `runs/train/det_v4_yolo26l_synth/weights/best.pt`, `runs/train/det_v4_rtdetrl_1024/weights/best.pt` | [parallax-det-v4](https://huggingface.co/TeamParadox/parallax-det-v4) |
| Field model, 2026cur (robots, fuel, hub openings; two-model fallback) | `runs/train/hub_zone_yolo26s_2026cur_v2/weights/best.pt` | [parallax-field-detector](https://huggingface.co/TeamParadox/parallax-field-detector) |
| Field model, original (fallback) | `runs/train/hub_zone_yolo26s/weights/best.pt` | |
| Bumper detector (with equipment hard negatives) | `runs/train/frc_bumpers_equipment_hardneg/weights/best.pt` | [parallax-bumper-detector](https://huggingface.co/TeamParadox/parallax-bumper-detector) |
| Bumper detector, 2026cur (used by the digit reader) | `runs/train/frc_bumpers_2026cur_v3/weights/best.pt` | [parallax-bumper-detector](https://huggingface.co/TeamParadox/parallax-bumper-detector) |
| Bumper detector, original (fallback) | `runs/train/frc_bumpers/weights/best.pt` | |
| Our digit reader | `data/teacher/models/s1_digits.pt` | [parallax-team-number-reader](https://huggingface.co/TeamParadox/parallax-team-number-reader) |
| Our robot embedder (DINOv3 derivative, [DINOv3 License](docs/hf/DINOV3_LICENSE.md)) | `data/teacher/models/s4_embedder.pt` | [parallax-robot-embedder](https://huggingface.co/TeamParadox/parallax-robot-embedder) |
| FRC Judge (Gemma 4 E4B LoRA) | `data/teacher/models/frc_judge_e4b_v3.tar` | [parallax-frc-judge-gemma4-e4b](https://huggingface.co/TeamParadox/parallax-frc-judge-gemma4-e4b) |
| Field keypoints (auto-calibration) | `data/teacher/models/field_keypoints_2026.pt` | [parallax-field-keypoints-2026](https://huggingface.co/TeamParadox/parallax-field-keypoints-2026) |
| Fuel piece detector | `models/fuel_yolo26s.pt` | [parallax-fuel-detector](https://huggingface.co/TeamParadox/parallax-fuel-detector) |
| Fuel launch detector | `models/fuel_launch_net.pt` | [parallax-fuel-launch](https://huggingface.co/TeamParadox/parallax-fuel-launch) |
| Person detector (downloaded) | `yolo26n.pt`, from Ultralytics | |
| SAM 3 (downloaded) | `config.json` and `sam3.pt` from gated [`facebook/sam3`](https://huggingface.co/facebook/sam3), or a local `SAM3_CHECKPOINT` | |
| DINOv3 (optional alternative to S4) | Hugging Face `timm/vit_small_patch16_dinov3.lvd1689m` | |
| Gemma 4 E4B, base of the FRC Judge (downloaded) | Hugging Face [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) | |
| Whisper (announcer notes only) | [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) | |

The training sets are on Hugging Face too, in YOLO format:
[det_v5](https://huggingface.co/datasets/TeamParadox/parallax-det-v5) (det_v4's set is a subset),
[bumper detector](https://huggingface.co/datasets/TeamParadox/parallax-bumper-detector) and
[field detector](https://huggingface.co/datasets/TeamParadox/parallax-field-detector). Frames rendered from team 3128's
simulator are left out, so the fuel detector and field keypoint sets are not published.
`scripts/hf_publish.py` publishes the models and the dataset; the model cards are in `docs/hf/`.

## Running Locally

### Start and stop

For a native install, start the app from the repository root. It has no
login, so bind it to loopback on a shared network.

```bash
FRC_HOST=127.0.0.1 web/start_all.sh
```

Open [localhost:8004](http://localhost:8004). Use `web/stop_all.sh` to stop
the app and its local readers. For foreground logs use
`FRC_HOST=127.0.0.1 .venv/bin/python web/app.py` instead of the start script.
For Docker, use the launcher with `--runtime docker` or the [Compose commands](#nvidia-docker).

| What | Where |
|---|---|
| App log (background launcher) | `/tmp/frc-vision-dev.log` |
| Local Gemma log | `/tmp/frc-judge.log` |
| App PID | `/tmp/frc-vision-dev.pid` |
| Database | `frc_scorer.db` (SQLite, project root) |
| Port | 8004 (`FRC_PORT` to change) |

### Scouting an event

1. **Load the event.** Paste a TBA event key or URL (for example `2026cur`).
   Schedules, rosters and match video links come from TBA, and camera
   calibration starts automatically in the background.
2. **Review calibration** at `/calibrate`. Check that the wireframe overlay
   lines up with the field in each camera, then confirm it or correct it by
   clicking tags.
3. **Run a match.** Pick a match and start it. One job runs at a time.
4. **Review** the replay (camera views, overlays and the top-down map) in the
   Replays tab.
5. **Scout** at `/scouting`: auto paths, heatmaps and rankings for every team
   with processed matches.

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

### Processing a whole event

The batch tool in `deploy/runpod/` can also drive your own machine. Load the
event in the UI first, then:

```bash
alias rp='.venv/bin/python deploy/runpod/runpod_cli.py'
rp swarm plan --name myevent --event 2026cur --download   # downloads every match video
rp swarm run --name myevent --local                        # runs them one by one on :8004
```

Results land in the local app as each match finishes.

### Overlapping matches on one GPU

A match spends about two thirds of its time in SAM 3 tracking (GPU) and the
rest in an analysis loop that mostly uses the CPU. With staggering, the next
match tracks while the previous one is analysed; only one job tracks at a
time. Run one app per job, sharing a lock file:

```bash
export SAM_PHASE_LOCK_FILE=/tmp/frc-sam-phase.lock
FRC_HOST=127.0.0.1 FRC_PORT=8004 .venv/bin/python web/app.py > /tmp/frc-8004.log 2>&1 &
FRC_HOST=127.0.0.1 FRC_PORT=8005 .venv/bin/python web/app.py > /tmp/frc-8005.log 2>&1 &
```

and send matches to both ports. `MAX_CONCURRENT_JOBS=2` in a single app also
staggers, but two jobs in one Python process slow each other down (the
earlier job's analysis took up to 4.8x longer per stage in testing).

On an RX 7900 XTX, two matches finished in 34 minutes instead of about 47
one after the other, with identical scores; peak VRAM was 16.9 GB. The bumper
reader has to stay available during tracking: a local FRC Judge or vLLM that
is stopped for tracking (the default on 24 GB cards) does not work with
staggering, and the app warns about it at startup. Use a hosted reader, or a
GPU with room to keep the reader loaded (`JUDGE_PHASE_EXCLUSIVE=0`).

| Variable | What it does |
|---|---|
| `SAM_PHASE_LOCK_FILE` | Lock file shared by several apps on one GPU; enables staggering. |
| `MAX_CONCURRENT_JOBS` | Jobs per app (default 1); above 1 also enables staggering in that app. |
| `SAM_PHASE_EXCLUSIVE` | `0` lets jobs track at the same time again. |
| `SAM3_STATE_GPU_MIN_FREE_GB` | Free VRAM needed to keep SAM 3's tracker state on the GPU (default 16). |
| `SAM_STREAM_HIGH_PRIORITY` | `0` stops running tracking on a high-priority GPU stream while staggering. |

### Parallel camera tracking

On a many-core GPU host, enable **sam3_view_processes** under Tracking backend
in Settings, or launch the server with the following command.

```bash
FRC_HOST=127.0.0.1 SAM3_VIEW_PROCESSES=1 .venv/bin/python web/app.py
```

This runs up to three cameras from the same match in separate Python
processes. Each gets its own detector, appearance model and SAM 3 predictor.
The extra model copies use more RAM and VRAM. The app checks available
memory and the container's CPU quota, then reduces concurrency if necessary.
Use `SAM3_PARALLEL_MAX=2` to cap it at two views. The default stays serial.

The mode uses selective SAM 3 tracking on CUDA. It keeps the configured
tracking rate and corner stride. In Colab, launch the server as a Python
script so spawned workers can import the project. See the
[RunPod measurements and benchmark commands](deploy/runpod/README.md#parallel-camera-tracking).

### Parallel floor tracking and HUD drawing

Enable **parallel_analysis** under Tracking backend to use one extra CPU
worker per job on hosts with at least four available CPUs. The worker
tracks floor fuel while the main thread detects launches, then draws the
radar while the main thread draws the camera views. Each frame finishes
before the next begins. The radar reuses the heatmap while its density
grid stays unchanged. Moving pieces, contours, trails and labels still
update every frame.

This option is independent of parallel camera tracking. It defaults to off
when starting the scorer directly. The [launcher](launcher/README.md#parallel-processing)
can enable it automatically on larger NVIDIA systems.
To enable both from the command line, run

```bash
FRC_HOST=127.0.0.1 SAM3_VIEW_PROCESSES=1 PARALLEL_ANALYSIS=1 .venv/bin/python web/app.py
```

## Running in the Cloud

Start with [the checkout and keys](#get-the-code) on your own machine.
For a single rented GPU you need Python 3.12, SSH with a key pair and the
Git LFS weights locally. The remote bootstrap installs the GPU environments.
Use `--no-vllm` for the default PARSeq and Gemma pipeline. Add `--no-judge`
and supply `JEV_TYPESAFE_API_TOKEN` if you want hosted Jev instead.

The [deployment CLI](deploy/runpod/README.md) ships code, weights and selected
credentials to the server. It prompts for server keys unless you opt into
`--secrets-from-env`. Keep `RUNPOD_API` and `VASTAI_API` on your own machine.

```bash
alias rp='python3.12 deploy/runpod/runpod_cli.py'
```

Expose only SSH and use `rp tunnel --reconnect` to reach the app at
[localhost:8014](http://localhost:8014). Run the commands below one at a time.
After scouting, use `rp pull`, verify your results and then run
`rp terminate` to stop rental charges.

### vast.ai

Add `VASTAI_API` to `.env` and register your SSH public key on your vast.ai
account.

```bash
rp vast-offers --gpu "RTX 5090" --max-dph 0.8      # pick an offer ID (fast CPUs listed first)
rp up --provider vast --offer OFFER_ID --no-vllm
rp tunnel --reconnect                              # UI at http://localhost:8014
```

The host's container RAM limit can kill the server with no traceback, and the
host operator can read your `.env`.

### RunPod

Add `RUNPOD_API` to `.env`.

```bash
rp gpus                                            # types, VRAM, prices, stock
rp up --gpu "NVIDIA GeForce RTX 5090" --no-vllm              # or any type from `rp gpus`
rp tunnel --reconnect
rp status          # or: rp logs -f, rp ssh, rp push (re-ship code)
```

### Any other Linux GPU server

There's no provider plugin for other hosts, but the bootstrap script works on
any Ubuntu/Debian x86_64 machine with root and an NVIDIA driver for CUDA 12.8:

1. Copy the repo to `/workspace/frc` (or set `FRC_WS` to another directory
   that contains it as `frc/`).
2. Create a server `.env` with the TBA and Hugging Face keys only for the
   default setup. Run `git lfs pull` if the weights are small pointer files.
3. Run `bash deploy/runpod/bootstrap.sh --no-vllm`. It installs packages and
   the Python environment, prefetches SAM 3 and the other downloads, and
   starts the app on port 8004 (log in `$FRC_WS/logs/server.log`).
4. Reach it with `ssh -N -L 8014:localhost:8004 user@host`. Use
   `bash deploy/runpod/serve.sh stop` on the server to stop the app.

### A whole past event on a swarm

```bash
rp swarm plan --name cur --event 2026cur --download    # downloads videos at home
rp swarm up --name cur --count 8
rp swarm run --name cur --terminate-when-done
rp swarm import --name cur --apply                     # merge results into the local app
```

### Live at an event

```bash
rp swarm up --name ev --count 2
rp swarm live --name ev --event 2026xyz --auto-import --hours 9 --terminate-when-done
```

Your home PC polls TBA every minute, downloads each new match video (YouTube
blocks datacenter IPs, so downloads happen at home), sends it to whichever
server has been idle longest, and imports the results as they finish. If one
server re-solves a moved camera, the calibration is copied to the others.
Rehearse first by replaying a past event's schedule:
`rp swarm live --name reh --event 2026cur --rehearse --speed 10 --matches qm1-qm6 --local`.

At about 5 minutes a match and quals every 7 minutes, two RTX 5090s keep up
with room to catch up after a backlog: roughly $40-55 of GPU time for a
3-day event. Hosted Jev adds about $8 if selected. Live mode has been tested against a
local server and a full-event rehearsal, but not yet at a live event.

## Configuration

Almost every pipeline setting is a "knob" with an environment variable and a
per-job override. The full list with defaults and notes is in
[web/job_config.py](web/job_config.py). The ones you're most likely to touch:

| Variable | What it does |
|---|---|
| `TEAM_READER` | `jev` is the client shared by the local Gemma judge (default) and hosted Jev. `JEV_URL` selects the endpoint. The optional `vllm` backend runs Qwen for live reads in a separate `.venv-vllm`. |
| `WINDOW_LABELS_READER` | `student_only` (default) uses PARSeq for post-match digit reads. The judge handles lineup matching. |
| `SAM3_TRACK_FPS` | Tracking frame rate; the main speed-vs-quality trade-off. |
| `ROBOT_EMBEDDER` | `s4` (our embedder, default) or `dinov3`. |
| `AUTO_CALIB_ON_LOAD` | `1` (default) calibrates automatically when an event loads. |
| `FRC_HOST` | Native server bind address. Set to `127.0.0.1` for local use. The default `0.0.0.0` listens on all interfaces. Docker publishes the port only on host loopback. |
| `FRC_PORT` | Web server port (default 8004). |
| `ANNOUNCER` | `1` by default. Set `0` to skip local audio transcription and notes. |

## Project Structure

```
parallax                CLI and desktop entry point
launcher/               hardware profiles, shared launch configuration and desktop UI
web/                    FastAPI app, job runner and UI (/, /calibrate, /scouting)
  app.py                API and pipeline orchestration
  job_config.py         every pipeline knob, with defaults
  field/                the vision pipeline: calibration, tracking, fusion, identity
  students/             runtime for our digit reader and robot embedder
  scouting/             scouting metrics (auto paths, heatmaps, rankings)
  static/               frontend
deploy/docker/          NVIDIA runtime image and GPU check for Compose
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

## Tests

```bash
.venv/bin/python -m pytest
```

One test, `tests/field/test_sam2_streaming.py::...test_sam2_precomputation_and_lookup`,
is a known pre-existing failure. Don't run the suite while a job is using the
local vLLM reader; one test path stops the reader server.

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
