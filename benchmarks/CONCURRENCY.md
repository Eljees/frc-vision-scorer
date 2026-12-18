# Choosing parallel settings

[Paired timings](RESULTS.md#real-footage) · [Raw trials](concurrency.csv) · [Launcher settings](../launcher/README.md#parallel-processing) · [Full-match evidence](../deploy/runpod/README.md#how-many-cpu-cores-for-one-gpu)

A camera worker tracks one view of a match. A second job lets another match start before the first has finished. Parallel analysis adds one CPU worker to an active match. These settings affect different parts of the pipeline. Increase one at a time and check the labeled replay.

## What to enable

**Parallel analysis** reduced combined loop time on all seven tested GPU and CPU configurations. On the RTX 3090 the reduction was 31% with 12 CPUs and 11% with four. On the 8-CPU A40 it was only 4%, and clip B alone was slightly slower. Auto allows it from four available CPUs per job, for one or two jobs, on dedicated NVIDIA profiles with at least 22 GiB VRAM and 28 GiB system RAM. Saved local tuning and explicit settings take precedence.

**Camera workers** helped most on clip A with the A40 (about 9% less tracking time) and A100 (7%). The RTX 3090 had only 17.3 GiB free after model loading and correctly fell back to one. Two fit on the RTX 5090, but saved only 3% on A and took slightly longer on B. Start with one on 24 GB and 32 GB cards. The 32 GB profile lets you try two. On the larger dedicated NVIDIA profiles Auto allows two from 8 CPUs and 44 GiB RAM. Three workers were slower than two on clip A on both the A100 and RTX PRO 6000. The L40S reduced requests for three to two with the resident reader.

On the **one-minute excerpt**, two workers reduced RTX PRO 6000 tracking time from 78.69 to 68.63 seconds. A third cut another 1.73 seconds and increased sampled peak memory from 32.5 to 37.7 GiB. Positions, score frames and events matched in all three runs. Identity fingerprints differed. Auto allows three workers from 16 CPUs and 56 GiB system RAM when there is at least 56 GiB dedicated VRAM or the larger profile uses a hosted reader. If memory is tight, cap it at two. These cutoffs leave room for longer jobs and are not measured failure points.

**Two jobs** finished the paired queue 14–33% sooner across the A40, L40S, A100 and RTX PRO 6000. With the L40S, the first result took 131 seconds instead of 112, while the pair finished in 198 instead of 231. Expect a trade-off between first-result latency and queue time. The A40 managed two short jobs with 8 CPUs and 47 GiB RAM. Its first sequential B took 297 seconds, well above other B trials, so the 33% saving may overstate the benefit. Auto uses the two-job setting from 14 CPUs, 56 GiB of system RAM and 40 GiB of dedicated VRAM on a resident-reader profile. The extra headroom is a planning choice for longer matches. Smaller machines can test two manually with an available reader.

The additional one-camera, two-job controls finished in 338 seconds on the A40, 192 on the L40S, 236 on the A100 and 81 on the RTX PRO 6000. That is within 4% of the multi-camera pairs with lower peaks. The clips ran in the opposite order, so this is weak evidence for stacking more workers on top of overlapping jobs. Prefer the smallest setting that keeps the queue on schedule.

With the higher camera limit and two jobs, turning analysis off produced batch times of 331 seconds on the A40, 201 on the L40S, 229 on the A100 and 83 on the RTX PRO 6000. This control also reversed the submission order. The small differences went both ways. The clearest evidence for parallel analysis comes from the paired single-job loops. Try `--parallel-analysis off` if two jobs saturate your CPUs.

## What to measure

- For faster analysis, compare `analysis_loop` with the extra worker off and on. Also check the total time to the final labels. The short HUD benchmark only measures drawing.
- For camera workers, compare the same footage and tracking rate. The log reports the admitted count after loading the first tracker. At 200-frame chunks the [memory check](../web/field/parallel_views.py) needed 19.5 GiB free for two and 30.2 GiB free for three. The [process limit](../web/field/process_views.py) also checks available host RAM and CPU quota.
- For more matches per hour, time the whole queue through the last set of labels. Keep SAM 3 exclusive across jobs. A second job can increase the wait for the first result. Use one job when a single result is urgent, or when the local reader unloads for tracking.

## Replay protocol

On December 18, 2026 we ran native Linux builds based on `f7e6bb9f6` with the launcher and startup fixes. The RTX 3090 was local. Vast.ai hosted the RTX 5090 and RTX PRO 6000 Blackwell Workstation Edition. RunPod hosted the A40, L40S and A100. CPU counts refer to the effective quota, including affinity limits. Each row in the [CSV](concurrency.csv) is a completed job. Use GPU, CPUs and batch number together to identify a submission group.

These hosts ran the replay trials. Some single-camera preset tests used different hosts with the same GPU model.

| GPU | Detected VRAM (MiB) | CPU | Effective CPUs | RAM GiB | Driver |
|---|---:|---|---:|---:|---|
| RTX 3090 | 24576 | Ryzen 5 7600X | 12 or 4 | 30 | 620.73.04 |
| RTX 5090 | 32607 | Ryzen 7 9800X3D | 16 | 58 | 610.57.04 |
| RTX PRO 6000 | 97887 | Ryzen 9 9950X3D2 | 31 | 145 | 595.99.02 |
| A40 | 46068 | Xeon Gold 6342 | 8 | 47 | 595.112.07 |
| L40S | 46068 | EPYC 75F3 | 14 | 58 | 595.112.07 |
| A100 SXM4 | 81920 | EPYC 7742 | 14 | 233 | 595.112.07 |

For the short trials we cut two 15-second excerpts from the same 1920 × 1080, 60 fps recording of Curie qualification 8. A starts at 75 seconds, B at 94 seconds. The clips have no countdown. The timer skipped the first three seconds, leaving 120 samples at Balanced (10 fps) with three calibrated views. This exercises different robot positions and live identification. It misses late-match memory pressure and tracking across many chunks.

For the [longer comparison](RESULTS.md#one-minute-camera-test), we used seconds 60–120 of the same video as clip C, with 570 samples after the timer fallback. We ran two, one and three workers in that order on the same RTX PRO 6000. We reused A's roster and match key. The 200-frame chunk size forced multiple chunks on the main camera.

| Clip | SHA-256 of the test input |
|---|---|
| A | `2ed05cb57d13a65f569241e789828d1980f99e80d258de89e6804c3da3b8bb6f` |
| B | `a2813497f98cb25fde298e352cb2101ef0cb53dccfb2ef419f9aa2fbe2730f19` |
| C | `a530ddae2481718ebd3019839b2ddcab9b09318ae7f45b8998a951840ba2871d` |

Use a disposable checkout, its own database and a local event with both clips assigned the same roster under different match keys. Our copy used `2026cur_qm8` and a test-only `2026cur_qm8008`. Use a ready scorer with a cached SAM 3 checkpoint and the local bf16 Gemma judge. Disable the announcer and automatic event calibration. Keep other settings at the launcher's Balanced defaults. Use `--jobs 1` first. On resident-reader machines start the judge before timing. On the 3090 and 5090 the judge and tracker took turns.

For example, run the following in the checkout on the GPU host. Change the match key and video path for each input. Use a new output filename each time.

```bash
.venv/bin/python deploy/runpod/pod_job.py \
  --host 127.0.0.1:8004 --event 2026cur --match-key 2026cur_qm8 \
  --video "$PWD/75.mp4" --no-profile --out a-2-on.json \
  --config-json '{"announcer":false,"sam3_track_fps":10,"sam3_view_processes":true,"sam3_parallel_max":2,"parallel_analysis":true}'
```

1. Run A and B with one worker (`sam3_view_processes=false`, `sam3_parallel_max=1`). Toggle `parallel_analysis` for each clip. We reversed the on/off order for B. We also repeated the 3090 tests under a four-CPU affinity limit.
2. Keep analysis on. Try two and, where feasible, three camera workers on A. Repeat B then A sequentially at the highest requested limit. We ran the single-job trials in reverse order on the L40S.
3. On the larger GPUs restart the scorer with `--jobs 2` and the same reader. Submit B and A two seconds apart with `--allow-busy`. Measure elapsed wall time from the first submission through completion of both clients. We also submitted A then B with one worker and with parallel analysis off as additional controls.

## Reading the data

`requested` and `views` give requested and actual camera concurrency. `parallel` records whether a second analysis worker ran. `batch_s` includes client overhead and appears on both rows of a pair. Count it once. `job_s` is the time to final labels reported by the client. `tracking_s` uses `sam_views_wall` for concurrent views and `sam3_tracking` for sequential views. `peak_mib` samples total GPU usage roughly every two seconds, so it can miss short peaks. `available_gib` is the minimum available host memory sampled each second.

We excluded incomplete jobs, Kalman fallbacks, SAM retries and reader errors. A worker limit reduced before tracking is recorded. The camera table uses only jobs that admitted the requested count. `positions`, `ids`, `scores` and `events` are truncated SHA-256 fingerprints of ordered replay data. `named` counts robot observations with a team assignment. A higher count can include incorrect assignments. These are consistency checks. For accuracy use [hand-labeled tracks](../docs/pipeline.md#how-its-tested).

Within each hardware and CPU configuration, all short repeats of a given clip produced matching position and score fingerprints. Team assignments and some events varied, including between repeats with the same settings. Different GPUs did not always produce the same positions. Use these tests for throughput comparisons on this footage. They do not establish an accuracy ranking.

The repeated jobs shared a server. Startup, caches, background work, CPU speed, reader timing, lineup seeds and changing host load all affect short clips. The [older L40S core sweep](../deploy/runpod/README.md#how-many-cpu-cores-for-one-gpu) includes complete 1,707-frame jobs but changes CPU count along with camera count. The [older four-match batch](../deploy/runpod/README.md#staggered-throughput-on-one-or-two-l40s-gpus) used two app processes. The launcher uses one. Validate a representative queue before relying on a projected event rate.
