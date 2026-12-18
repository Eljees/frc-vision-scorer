---
name: parallax-experiment
description: Design a reproducible Parallax tracking, calibration, identity or performance experiment, check prior results and validate a proposed change.
---

Read the relevant row of docs/experiments.md and docs/code-map.md. Find the setting in docs/settings.md. Check the running scorer's /api/settings for effective values and their source.

1. Define the metric and choose a match from docs/development.md. Use the same recording, calibration, roster, reader and workload for both runs. Review any previously rejected approach and state what changed.
2. Record a named baseline, then change one variable via `./parallax dev run 2026cur_qm8 --name candidate --config-json '{"sam3_track_fps":5}'` or restart the scorer with the code change. Confirm the candidate differs from the baseline. Use fresh names for deliberate repeats.
3. Compare with `./parallax dev compare baseline candidate`. Check timing, correct labels, coverage, wrong labels and misidentifications. Inspect the affected robot and time interval in the replay. For default changes repeat across the four hand-labelled matches per docs/pipeline.md.
4. Run the stage-specific tests. Record the hypothesis, configuration, evidence, uncertainties and whether to revisit in docs/experiments.md. Historical Manta profiles require their own data and may now resolve identically.
