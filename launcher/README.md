# Parallax Launcher

The desktop window, local browser and CLI share one profile resolver and one set of preferences per user. You can switch between them without copying a configuration file. The launcher works from a checkout of the repository. Keep that directory in place after creating a desktop shortcut.

## First run

1. [Clone with Git LFS](../README.md#get-the-code) and install `uv`. The launcher uses an existing Python 3.11+ with `python-dotenv` when available. Otherwise `uv` supplies a small Python 3.12 environment.
2. From the checkout, run `./parallax`. On a desktop this opens the launcher window. [Over SSH or on headless Linux](#ssh-and-headless-machines) it prints a private browser link and port forwarding instructions.
3. Check **Hardware profile** and choose a separate [**Launch method**](#native-or-docker). Save your preferences to share them with the CLI.
4. Under **Credentials**, add a [TBA read key](https://www.thebluealliance.com/account) and [Hugging Face token](https://huggingface.co/settings/tokens). Request [SAM 3 access](https://huggingface.co/facebook/sam3). Local judging also needs [Gemma access](https://huggingface.co/google/gemma-4-E4B-it). Existing keys in `.env` work. Press **Save**.
5. Check **Hardware & dependencies**, then choose **Install** or **Build image**. Run [**Run diagnostics** and **Test models**](#installation-and-diagnostics). The model check may download gated weights on first use.
6. Optionally run [**Benchmark**](#benchmark-and-tuning) while the system is idle. Review the results and choose **Apply tuning** to use the measurements on future launches.
7. Select **Launch Parallax**, then **Open Parallax** once ready. Review the [first match](../README.md#check-the-first-match) before processing an event. Keep the launcher running. Use **Stop** before closing, changing settings or switching to the CLI. Closing the desktop window also stops its server and interrupts active work. Saved edits take effect on the next launch.

### SSH and headless machines

On the remote machine run `./parallax`. SSH sessions use the web interface even with X forwarding enabled. Linux sessions without an X11 or Wayland display do the same. You can explicitly select `./parallax desktop` or `./parallax web`.

Leave the launcher running. In **another terminal on your computer**, use the SSH command printed by the launcher. Replace `USER@HOST` with the same SSH target you used to connect and include your usual options such as `-p` or `-i`. With default ports the command is

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8003:127.0.0.1:8003 -L 127.0.0.1:8004:127.0.0.1:8004 USER@HOST
```

The first forward reaches the launcher. The second reaches the scorer after you start it. You can also add both `-L` options to your original SSH login and omit `-N` to use a single terminal.

Open the **complete private URL** from the launcher in your computer's browser. Keep `127.0.0.1`, the port and the fragment after `#` intact. The link grants control over settings and launching processes. Both ports stay on loopback. No public firewall ports are required.

- If 8003 is occupied or reserved by the scorer, the launcher finds a free port and prints the updated command. Use `./parallax web --port 9003` for a fixed launcher port or `--port 0` for an automatically allocated port.
- To change the scorer port, run `./parallax setup --port 9004` before starting the launcher, or use **Advanced settings** and update the second SSH forward. Match the local and remote port numbers.
- Closing a browser tab leaves the launcher alive. Use **Stop**, then **Quit launcher** or press Ctrl+C in the launcher terminal. Keep the SSH session alive while processing matches.

### Desktop shortcuts

Run `./parallax install-desktop` to add **Parallax Launcher** to the Linux app menu or your home folder’s Applications directory on macOS. Linux uses GTK 3 and WebKitGTK 4.1 through the system Python. On Ubuntu the optional packages are `python3-gi gir1.2-gtk-3.0 gir1.2-webkit2-4.1`. On macOS the launcher can use a dedicated Chrome window. If a desktop window is unavailable it falls back to your browser.

### Native or Docker

The hardware profile controls GPU settings, reader behavior and concurrency. Changing profiles leaves the launch method alone. Existing settings without a runtime use **Native**, including on DGX Spark. If you previously used the Spark container, choose **Docker** and save once.

- **Native** uses Python environments in the checkout. Install the [system tools](../README.md#native-installs) first. **Install** fetches missing Git LFS weights, creates missing environments and resumes interrupted installs. Use **Repair dependencies** under **Hardware & dependencies** to update existing environments.
- **Docker** builds the [NVIDIA Linux Compose image](../deploy/docker/README.md#first-run). This option works with NVIDIA x86-64 and ARM64 profiles and needs Docker GPU access. It does not need host ML environments. The container mounts the checkout including `.env`. Apple Silicon and AMD currently use Native.

**DGX Spark** uses the CUDA backend with shared memory. For a native install, use a CUDA 13 compatible driver, the Linux system tools and `build-essential cmake python3-dev`. Run `./parallax install --runtime native` to use [CUDA 13.0 PyTorch wheels](https://build.nvidia.com/spark/llama-factory/instructions) in the tracking and local Gemma environments. For Docker, choose **Build image** instead. Both paths still need a full match on GB10.

## CLI

Run these commands from the repository root. Use `./parallax --help` for the full command list.

```bash
./parallax --version
./parallax profiles
./parallax config
./parallax setup --profile auto --runtime native --mode balanced --keys
./parallax install --dry-run
./parallax install
./parallax doctor
./parallax doctor --models
./parallax benchmark
./parallax start
```

`setup` saves CLI preferences. Use `./parallax setup --runtime docker` to select Compose while keeping your hardware preferences. For example, `./parallax start --mode speed --port 8010` makes one temporary override. Ctrl+C stops that server. `./parallax setup --reset` restores the default preferences and keeps credentials and separate benchmark results. The `--keys` prompt accepts a dash to forget an individual launcher key. An existing shell or dotenv key can still be present.

### Installation and diagnostics

**Rescan** refreshes the detected hardware and Auto recommendations without changing manual selections. The launcher uses the first visible GPU. On Linux it checks CPU affinity and container CPU and RAM limits. **Hardware & dependencies** shows the processor, driver or macOS version, available GPU memory when reported, package source, environment status and missing files. Free GPU memory is a snapshot. The scorer checks again before admitting additional camera workers.

- `./parallax install --dry-run` previews the selected recipe, environment status, host tools and missing model files. Native uses the repository pins for CUDA 12.8, CUDA 13.0 on ARM64, ROCm 7.1 or the Apple overrides. Docker uses the NVIDIA image's torch packages. Installation only requests the needed paths from Git LFS.
- `./parallax install` preserves existing environments. A launcher-managed environment marked **outdated** has a different requirements fingerprint. An **existing** environment has no launcher fingerprint. Use `./parallax install --repair` to reapply pins in the selected checkout-local environments. This can downgrade packages. For Docker, rebuild with `./parallax install --runtime docker`.
- `./parallax doctor` checks launch requirements, package versions, imports, GPU arithmetic and a torchvision kernel. Missing reader credentials still allow local checks. A launch blocker or failed check returns a nonzero exit code. Version differences are warnings, since working installations can use other builds. Add `--json` for structured results.
- `./parallax doctor --models` also tracks a generated object across two frames, runs the bumper detector and PARSeq, and exercises local Gemma when selected. It uses the selected CUDA, ROCm or Metal backend. No hosted reader calls are made. This checks inference paths and cannot establish accuracy on real matches.

### Benchmark and tuning

`./parallax benchmark` measures the local bumper detector, loads 16 generated JPEGs through SAM 3's frame loader and draws 12 radar and camera frames. It runs inside the selected native environment or Docker image. It needs the tracking environment and local bumper detector weights. No match video, paid reader, event database or gated model download is required.

After warm-up, the launcher compares median timings and verifies that parallel output matches the serial tensors and pixels. It chooses the smallest loader pool within 5% of the fastest tested time. It recommends parallel analysis if at least four CPUs per job are available and parallel HUD drawing saves at least 5%. The benchmark leaves camera count, match concurrency, quality, reader and tracking rate unchanged. HUD timing measures only part of analysis. Check full-match performance before using a new setup at an event.

| Action | CLI |
| --- | --- |
| Preview measurements and suggestions | `./parallax benchmark --json` |
| Run the benchmark and save the result | `./parallax benchmark --apply` |
| Inspect the active settings and environment | `./parallax config` |
| Override frame loading and analysis | `./parallax setup --frame-workers 4 --parallel-analysis off` |
| Let automatic settings use saved measurements | `./parallax setup --frame-workers auto --parallel-analysis auto` |
| Forget the saved result | `./parallax benchmark --clear` |

**Apply tuning** saves the displayed result in `benchmark.json` alongside your preferences. Only one result is saved at a time. It applies when the hardware, driver, runtime, profile, reader, camera and job limits, release and tracking dependency pins match. Manual overrides take precedence. If you switch runtimes or systems the profile defaults apply until the saved result matches again or you run and apply another benchmark.

### Automatic profiles

These are starting settings. See the [compatibility chart](../README.md#compatibility-chart) for the actual hardware tests. The launcher selects a profile from the operating system, architecture, first visible GPU, total GPU memory and Colab environment. It accounts for CPU quotas and available host capacity when recommending concurrency. The app retains its own free-memory checks.

| Profile | Selection and behavior |
| --- | --- |
| `nvidia-24gb`, `nvidia-32gb` | Linux x86-64 below 40 GiB, split at 29 GiB. Track one camera at a time. Local Gemma and SAM 3 take turns. Smaller cards may run out of memory. |
| `nvidia-48gb`, `nvidia-80gb` | 40–63 GiB and 64+ GiB. Keep Gemma loaded. At 56 GiB or more of host RAM, allow one camera worker per four available CPUs, capped at three. |
| `colab` | One camera at a time, phase-exclusive local Gemma. |
| `nvidia-spark` | Experimental Linux ARM64 GB10 support. One camera at a time with unified memory and phase-exclusive Gemma. |
| `apple-silicon`, `amd-rocm` | Apple Silicon Metal and Linux ROCm use serial tracking. Explicitly select hosted Jev and provide a token for judge calls. |
| `cpu` | Inspect hardware and configuration only. The launcher blocks SAM 3 on unsupported systems, including native Windows. |

**Speed**, **Balanced** and **Detail** use 5, 10 and 15 tracking frames per second. Actual speed and accuracy depend on your system and video. `--chunk` sets SAM 3 frames per chunk, default 200. Larger values can change output or exhaust GPU memory. `--port` accepts 1024–65535. Local Gemma reserves 8105.

### Parallel processing

The desktop and SSH web launcher show the recommendation beside **Auto** in each menu. You can override each setting separately. **Save** keeps your choices for the next launch. Existing preferences without these settings use Auto. The launcher recalculates Auto when the profile, hardware or job limit changes. Docker and Native use the same rules.

| Control | What it changes | CLI choices |
| --- | --- | --- |
| Camera limit | Maximum camera views tracked together within one match, subject to GPU limits | `--workers auto` (also `0`), or `1`–`3` |
| Parallel jobs | Maximum submitted matches active in one scorer. One match can track while another runs analysis. Additional matches wait in the queue. | `--jobs auto` (also `0`), or `1`–`4` |
| Parallel analysis | One extra CPU worker per match for floor tracking and radar drawing. Works even with one job and one camera. | `--parallel-analysis auto`, `on` or `off` |

**Automatic recommendations** for the 48 GB and 80 GB NVIDIA profiles require at least 40 GiB of detected dedicated GPU memory. The launcher recommends two jobs with at least 16 available CPUs and 56 GiB of system RAM. Otherwise it recommends one. It enables parallel analysis with at least eight available CPUs per configured job. For example, with 16 CPUs, raising the limit from two to three jobs turns automatic analysis off. Other profiles start with one job and parallel analysis off.

The scorer keeps SAM 3 tracking exclusive across jobs. Local Gemma must stay loaded to serve overlapping matches. If tracking unloads it, choose one job or explicitly opt in to hosted Jev. Forcing parallel analysis on requires at least four available CPUs. Extra jobs can increase memory use and slow individual matches. The [throughput measurements](../deploy/runpod/README.md#staggered-throughput-on-one-or-two-l40s-gpus) used two app processes. The launcher uses one process and one port, so check throughput and team labels on your own matches.

```bash
# Inspect recommendations, choices and environment without saving
./parallax config
# Keep one match at a time and use an extra analysis worker
./parallax setup --jobs 1 --parallel-analysis on
# Try two jobs on a machine that keeps the reader available
./parallax start --jobs 2 --parallel-analysis auto
# Return both controls to hardware recommendations
./parallax setup --jobs auto --parallel-analysis auto
```

In `./parallax config`, `settings` holds the selected options, `recommendations` gives the Auto values and `env` shows the resolved `MAX_CONCURRENT_JOBS`, `SAM_PHASE_EXCLUSIVE` and `PARALLEL_ANALYSIS`. Check `issues` for anything blocking launch.

### Configuration and privacy

- Defaults, saved preferences and one-time CLI or desktop selections are applied in that order. The resolved values shown under **Advanced settings** take precedence over the same settings in the shell or `.env`. The launcher passes them to the child before any ML imports. For Docker the internal address is `0.0.0.0` and the published port stays on host loopback.
- `--reader auto` chooses local Gemma on NVIDIA. It never enables hosted calls, even if an old `.env` contains an empty `JEV_URL`. Use `--reader hosted` to explicitly send crops to TypeSafe, which may incur charges. PARSeq reads post-match digits locally. The existing shell scripts remain available for custom endpoints and vLLM.
- The CLI and launcher share `~/.config/parallax/`. Set `PARALLAX_CONFIG_DIR` to a different absolute directory to isolate installations. The files are `settings.json`, `credentials.json` and `launcher.log`. Saved keys are plaintext with owner-only permissions. Shell credentials override launcher keys, followed by repository `.env` values. Never share credentials or unreviewed logs.
- The launcher leaves `.env` and your global environment unchanged. The running app can still apply runtime and per-job overrides through [JobConfig](../web/job_config.py).
