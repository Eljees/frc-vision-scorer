# Parallax in Docker on NVIDIA Linux

Docker is one launch method for NVIDIA x86_64 hosts and DGX Spark. For a native setup, see
the [launcher guide](../../launcher/README.md#native-or-docker).

Run these commands on the GPU host from the [cloned repository](../../README.md#get-the-code).
Use a dedicated checkout because the container can read and write that directory,
including its `.env`, database and match videos. The direct Compose commands below require no host Python installation.
The [SSH launcher](../../launcher/README.md#ssh-and-headless-machines) also supports Docker.
Choose Docker in the UI or run `./parallax setup --runtime docker`.

The image uses [NVIDIA PyTorch 25.12](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-25-12.html)
with CUDA 13.1 and the host's native architecture. It keeps NVIDIA's torch,
torchvision and Triton builds. Allow space for a large image (about 22 GB
on x86_64), the Gemma base model (about 15 GB), SAM 3 and videos. The x86_64 image passed the SAM
check on an RTX 3090. A run on a Spark is still needed to verify GB10 support.

## First run

Use a current NVIDIA driver, Docker with GPU support and Docker Compose
2.30 or later. Verify that Docker sees the GPU before building.

```bash
docker run --rm --gpus all nvcr.io/nvidia/pytorch:25.12-py3 nvidia-smi
git lfs pull
cp -n .env.example .env
mkdir -p "$HOME/.cache/parallax"
printf 'PARALLAX_UID=%s\nPARALLAX_GID=%s\n' "$(id -u)" "$(id -g)"
```

If either ID differs from 1000, put the two printed lines in `.env` so
the container writes files as your account. Fill in these keys in `.env`.

- `TBA_API_KEY` loads event information from The Blue Alliance.
- `HF_TOKEN` downloads SAM 3. Request [model access](https://huggingface.co/facebook/sam3)
  and use a [read token](https://huggingface.co/settings/tokens) from the approved account.

```bash
docker compose build
docker compose run --rm parallax python -m deploy.docker.check
docker compose up
```

The check tests CUDA and torchvision, checks for missing Git LFS weights,
tracks two synthetic frames with SAM 3 and runs the readers on synthetic
images. It downloads the SAM 3 and Gemma weights on first use. Look for
`pass` results for SAM 3, PARSeq and, when selected, local Gemma.
It makes no TBA or hosted Jev calls. Use `./parallax doctor --runtime docker --models --json`
for a structured [launcher report](../../launcher/README.md#installation-and-diagnostics).

Open [Parallax](http://localhost:8004) on the GPU host. For a remote host,
run `ssh -N -L 8004:localhost:8004 user@gpu-host` from your computer and
open the same URL there. The port is bound to loopback. Stop with
`docker compose down`. The checkout holds the database and results, and
`~/.cache/parallax` holds the container's home directory across rebuilds.

## Team numbers

By default, the local Gemma 4 E4B FRC Judge handles live bumper reads and
lineup matching. PARSeq reads digits in short windows after the match.
The image runs Gemma in its own Python environment in bf16. The app starts
it on demand after SAM tracking. No Jev token or vLLM server is required.
Qwen is an optional live reader that needs a separate vLLM setup.

To opt into hosted TypeSafe Jev, set both lines below in `.env` and recreate
the container with `docker compose up --force-recreate`. This sends crops
to TypeSafe and may incur charges. The check skips Gemma in this mode.

```dotenv
JEV_URL=
JEV_TYPESAFE_API_TOKEN=your-token
```

Remove both lines to return to local Gemma. Both modes use the same
`TEAM_READER=jev` client. An unset URL selects Gemma and an explicitly
empty URL selects hosted Jev.

## If tracking falls back to Kalman

The default SAM 3 loader fetches `config.json` and `sam3.pt` from
`facebook/sam3`. These files are separate from Parallax's Git LFS models.
An empty container cache and a failed Hub request can produce the same
message for several reasons. Run the check above and look for the filename.

- For access errors, verify the account has been approved and its token can
  read the gated repository. Restart the container after editing `.env`.
- For a cache miss, check the container's network, proxy, certificates,
  `HF_HUB_OFFLINE` and write access to `HF_HOME`. A host login or cache is
  only available inside Docker if you pass it through.
- If you already have the weights, copy `sam3.pt` to `~/.cache/parallax/sam3.pt`
  on the host and set `SAM3_CHECKPOINT=/home/parallax/sam3.pt` in `.env`.
  This skips both Hub requests for SAM 3. Other downloads and hosted
  services still need network access.
- The optional `SAM3_MULTIPLEX=1` tracker uses `facebook/sam3.1` and
  `sam3.1_multiplex.pt`. Use a checkpoint matching the selected tracker.

For an existing custom Docker image, pass `HF_TOKEN` at **runtime**, set
`HF_HOME=/cache/huggingface`, and mount a writable volume at that path for
both the check and the app. Keep credentials out of Dockerfiles and image layers.
