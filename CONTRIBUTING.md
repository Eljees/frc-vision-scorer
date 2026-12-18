# Contributing to Parallax

Start from a [model-ready installation](docs/installation.md) in your fork. Run the scorer and its client on the same host and in the same checkout. Keep development matches separate from a live scouting database.

| Goal | Start here |
|---|---|
| Run a known match | [Prepare footage, review calibration and run Curie QM8](docs/development.md#first-match) |
| Submit hardware results | [Benchmark protocol and report submission](benchmarks/README.md) |
| Find the code and relevant tests | [Code map](docs/code-map.md) |
| Try a change | [Prior experiments](docs/experiments.md) · [Job settings](docs/settings.md) · [Compare runs](docs/development.md#accuracy) |
| Troubleshoot | [Symptoms and evidence](docs/development.md#troubleshooting) |

## Working with a coding agent

Open the checkout root. [Codex](https://developers.openai.com/codex/skills/) uses `.agents/skills/` and [Claude Code](https://code.claude.com/docs/en/skills) uses `.claude/skills/`. Both copies ship with the repo. The shared [project guide](AGENTS.md) fits on one screen. Start a fresh session if the project was already open.

| Codex | Claude Code | Example request |
|---|---|---|
| `$parallax-setup` | `/parallax-setup` | Check that Docker can run the models on this GPU. |
| `$parallax-run` | `/parallax-run` | Run 2026cur_qm8 and show where the final labels landed. |
| `$parallax-benchmark` | `/parallax-benchmark` | Measure all three presets and save a report locally. |
| `$parallax-evaluate` | `/parallax-evaluate` | Compare baseline and candidate and flag regressions. |
| `$parallax-debug` | `/parallax-debug` | Find out why my completed match has no team numbers. |
| `$parallax-experiment` | `/parallax-experiment` | Has anyone tried changing the selective mask threshold? |

Edit the six `.agents/skills/parallax-*/SKILL.md` files as the source. Run `python -m scripts.contributor_docs` after changing a skill or job setting. Commit both skill copies and the generated reference where applicable. CI checks for drift. Keep your personal agent configuration local.

## What to include in a pull request

- Describe the problem, what changed and the tests you ran. Use the [CPU regression suite](docs/testing.md) and the relevant tests in the code map. Say which hardware checks you could run.
- For inference changes, include a reproducible match key, revision, runtime, GPU and CPU quota, reader, effective settings, calibration and baseline versus candidate results. Include regressions and repeat variation. A single match can demonstrate a bug fix. Changing a default warrants the [four-match check](docs/pipeline.md#how-its-tested).
- For performance changes, name the workload. Report time to final labels for one match or elapsed time until the last result for a batch. Include accuracy for the same inputs.
- For hardware-only submissions, use the [benchmark issue](https://github.com/Paradox2102/frc-vision-scorer/issues/new?template=benchmark.md) or a JSON and generated table PR. Review the report first. Omit credentials, launcher URLs, raw logs, team data and local recordings.
