# 2025 REEFSCAPE game-piece tracking: plan and resources (Dec 2026)

**Why 2025.** The 2027 game isn't out yet. 2025 is the closest rehearsal: two
distinct game pieces instead of 2026's sea of FUEL, scoring by level, and a lot
of public ground truth. Goals:

1. **Scored:** which robot scored which CORAL at which level and branch, plus
   ALGAE in the NET and the PROCESSOR.
2. **Ground:** CORAL and ALGAE on the carpet, tracked over time.

**The split.** TBA/FMS tells us **where**: which branches were full at the end
of AUTO and at the end of the match, and the NET/PROCESSOR counts. Human
scorekeepers enter that by hand during the match, so neither the score bar nor
the record says **when** a piece was scored. Our job is to work out **when**
and **by which robot** each of those known placements happened. The TBA end
state is a hard constraint the video answer must agree with. The score bar is
at most a loose, lag-tolerant hint, never a timestamp.

Field geometry, broadcast layout and what is still 2026-locked are in
`data/field/FIELD_REFERENCE_2025.md`.

## Resources

| What | Where | Notes |
|---|---|---|
| Game manual (V13) | `data/prior_years/2025_resources/2025GameManual.pdf` (git-ignored) | §5.3 REEF dimensions, §6.5 scoring rules, Figure 5-8 branch letters |
| Tag layouts, 2D field, 3D wireframe | `data/field/2025-reefscape-*.json`, `advantagescope/`, `wireframes/` | The wireframe's REEF has no branches (z ≤ 1.37 m). |
| REEF slot geometry | `web/field/reef_geometry.py` | 72 CORAL slots (2 REEFs × 12 branches × L2–L4) + 12 trough zones. Checked on 2025hop main + both REEF cameras (`scripts/reef_slot_overlay.py`). |
| TBA REEF ground truth | `web/field/reef_gt.py`; `data/prior_years/<event>/reef_gt.json` (git-ignored) | Per alliance, per branch, per level, end of AUTO and end of match; trough counts; NET/PROCESSOR ALGAE; LEAVE + endgame per station (`scripts/fetch_2025_resources.py`). |
| Match videos | `data/prior_years/<event>/<match_key>.mp4` (git-ignored) | 484 with TBA video: 2025gal 140, bcvi 96, casd 92, caph 91, cafr 65 (plus 2025hop_qm2). The offseasons (cabl, casnd, cafb) have no TBA video. |
| Manta Sim 2025 truth | `data/sonar/legacy2025/` (git-excluded) + `scripts/manta_sim_2025_truth.py` | Exact per-score robot / branch / level / time from 3128's headless engine. No images yet (see below). |
| Existing 2025 tracking | 58 `2025hop` replays, 2025hop calibrations, `2025hop_qm2` robot GT | Robot tracking already runs on 2025 footage. |
| 3128 match scouting | Their scouting API, **not open to our key for 2025 yet** (see below) | Per robot per match: `auto/tele_l1..l4` (+ `_miss`), `auto/tele_algae_processor/net`, `dealgae`, `climb_level`, `leave`, `defending_time` |

### TBA ground truth: "where", exact

Each 2025 breakdown has `autoReef` (end of AUTO) and `teleopReef` (end of
match): `topRow`/`midRow`/`botRow` = L4/L3/L2, `nodeA..nodeL` booleans.
Branch booleans are cumulative. `teleopReef.trough` counts TELEOP L1 only. A
CORAL scored in AUTO and knocked off in TELEOP loses its AUTO points (§6.5.1).
Under those rules the booleans reproduce the official coral points in
**1986/1992** alliance-matches across 10 events (`coral_points_consistent`
marks the rest).

### L1 trough timing and stress test

`scripts/reef_events.py run` tracks L1 at face level. The reader samples
the visible area above the rim, including a second layer of CORAL, and
excludes projected branches and banners. It groups pixels by when they
become persistently white. A second piece can add a small patch to a pile.
The reader requires some net growth to avoid counting a piece that rolls
sideways. Close-ups and their endgame crops have separate baselines.

The JSON stores raw observations under `l1_trough.faces`, merged steps and
the accepted subset under `l1_trough.by_alliance`, and low-confidence timed
placements in `events`. The same face can score repeatedly. Use the slot
and time together to identify a placement. The overlays add only the
untimed balance at each period boundary. An estimated time can lag the
release when a robot blocks the camera. Hidden pieces, pieces that move
again, and nearly simultaneous additions can be missed.

Run the following with the local Galileo videos and calibration export.

```sh
.venv/bin/python scripts/eval_l1_2025.py --jobs 3 --sheets
```

The benchmark selects alliances with 36 occupied branches at the end and
either 10+ or zero teleop L1. It writes `summary.json` and before/after
sheets to `data/prior_years/2025gal/l1_stress/`. On the nine high-volume
alliance results, the detector proposed times for 51 of 100 teleop L1
scores. Of those, 23 fell in the final 30 seconds. The three zero-L1
controls produced no teleop candidates before the TBA cap. These are
development-set coverage numbers. TBA does not label placement times,
faces, or scorers. The detector uses the entire match and does not assume
that scoring on L1 starts only once all branches fill.

#### Robot delivery experiment

```sh
.venv/bin/python scripts/eval_l1_2025.py --deliveries --score-hints --sheets
```

The optional pass uses the local det_v5 YOLO weights to link same-colour
bumpers at 6 Hz in the wide view. Tracks identify short visits to a face
without assigning a team. A robot near a scoring pose can corroborate a
smaller persistent patch or a close-up lacking wide-view confirmation.
The detector checks for motion toward or away from the face and rejects
visits with a strong simultaneous L2–L4 change. It keeps all direct times.
Only 33 of the original 51 have a matching visit, so requiring a visible
robot for every placement would lose coverage.

| Galileo teleop experiment | Proposals across 100 scores | Final 30 s | Raw extras on 3 zero-L1 controls |
| --- | ---: | ---: | ---: |
| Original trough changes | 51 | 23 | 0 |
| Trough changes plus delivery-supported patches | 55 | 25 | 0 |
| Including possible deliveries suggested by +2 updates | 68 | 30 | 0 |

The four new visual estimates are QM84 blue (IJ and GH), SF7M1 red (KL)
and SF10M1 red (IJ). The SF7M1 pile may have shifted. Relaxing the patch
threshold alone produced 71 raw candidates and one false alarm on QM114
blue. These thresholds were developed on the same footage.

`--score-hints` uses PARSeq on Galileo's 1080p scoreboard at 5 Hz. It
reserves +2 changes for visible placements first. An unclaimed change
near a stop with both approach and departure can suggest a hidden score.
Ten of the 13 suggestions were on AB, outside the usable trough masks.
The timestamp is closest approach. Delayed scorekeeping and simultaneous
robots can associate the wrong visit with a change.

`delivery_summary.json` stores the visit decisions, raw proposals,
accepted visual additions and separate `inferred` suggestions under
`delivery`. Only visual times count toward `timed_teleop`. Inspect
`visits_visual.jpg`, `visits_inferred.jpg` and the per-alliance
`*_delivery.jpg` trough crops in the stress directory. Omit `--score-hints`
for vision alone. Use `--reread` to regenerate cached video measurements
and detections. The experiment leaves the normal overlay unchanged.

#### Manipulator release experiment

After the delivery pass, run the following from the repository root.

```sh
.venv/bin/python scripts/eval_l1_releases_2025.py --jobs 4 --video
```

This Galileo-only pass examines the main camera at 29.97 fps around
tracked visits. It projects a search region in front of the bumper,
subtracts stationary white objects, and looks for a tube-sized patch
moving toward the rim faster than the chassis. It requires support in
at least five frames and three more observations after reaching the rim
region. Reversals, lifts and falls toward the floor are vetoed. A visible
downward trajectory is tagged `drop`. A flatter one is tagged `transfer`.
The point labelled `rim` is an estimated arrival time. The method does
not directly observe gripper state or verify where the piece settled.

For this full-reef test both projected L2 slots must already look filled.
The detector skips views with too little horizontal separation and uses
no score updates. Front-on releases, early L1 scores, brief tracks and
releases hidden by the robot or pile are likely to be missed.

The Galileo run produced five motion candidates. Three overlapped
existing times. Two new candidates were both on QM84 blue AB, around
145.0 and 154.5 video seconds. The first also had an earlier score hint.
Counting both brings visual proposals from 55 to 57 of 100 and the
final-30-second count from 25 to 27. All three controls had zero
proposals before the count cap. The same footage was used to tune the
filters. Review `release_summary.json`, `releases.jpg` and the optional
one-third-speed `release_review.mp4` in `l1_stress/` before using the
times. The experiment leaves the other reports and scoring events intact.

#### Trained CORAL possession detector

Run after the delivery and release passes. The detector uses local Galileo
video, cached bumper detections and the project's frozen DINOv3-S backbone.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/train_l1_possession_2025.py
.venv/bin/python scripts/eval_l1_possession_2025.py
```

The training pass normalizes each crop to 192 px square with the reef on
the right. The CSV in `scripts/l1_possession_labels.csv` identifies the
visit and video frame. Loaded examples include a point on the tube in
crop pixels. Empty examples supply negative patches. An initial classifier
using the whole crop achieved 54% accuracy on 384 preliminary labels.
After reviewing tube positions, I dropped 45 uncertain positives and
trained a logistic classifier on individual DINOv3 patches.

The patch model detected 86 of 120 loaded crops and classified 166 of 219
empty crops correctly (74.3% accuracy, 0.795 ROC AUC). Each match used a
model trained on the other ten videos. The same robots recur across
matches. I selected examples and tuned thresholds on this development
set, so these results do not measure performance on a new event.
The full-data head for future crops is `l1_stress/possession/classifier.npz`.
Use `classify` with the same backbone and crop orientation for inference.
Use `--reread` on the training script to regenerate crops and features.

An L1 proposal requires two nearby responses on the scoring side, white
pixels at both locations, sustained empty evidence and a retreat. The
detector also checks L2 occupancy and upper-branch changes. The estimated
time is the later of closest approach and the last supporting loaded
frame. Disappearance can precede the release. A missed delivery can also
leave the robot empty.

On the original 11 videos, nine of 12 transitions overlapped existing
times. The three extras brought proposed coverage from 57 to 60 of 100
and the final-30-second count from 27 to 29. All three controls had zero
raw proposals. The new times were F1M1 red AB at 146.98 s and SF13M1
blue AB at 128.96 s and 145.98 s. Only the last also had a prior +2
score hint. The pass does not require score updates. See
`l1_stress/possession_summary.json`, `possession.jpg` and
`possession_review.mp4`. These experimental proposals stay out of the
normal scoring overlay.

#### Cross-event possession training

I added 253 hand-reviewed robot crops from 20 other matches. Bumper
detections supplied crop candidates. Bright regions and an initial
patch classifier helped find possible tubes. The selection includes
horizontal grippers, vertical elevator intakes, bright rails and LEDs.
The sample is uneven across events and includes repeated robots.

| Event | Clear | Partially visible | Empty |
| --- | ---: | ---: | ---: |
| 2025bcvi | 15 | 20 | 43 |
| 2025cafr | 3 | 2 | 8 |
| 2025caph | 21 | 18 | 11 |
| 2025casd | 25 | 21 | 13 |
| 2025hop | 17 | 16 | 20 |

`scripts/l1_possession_external.csv` records zero-based frames and square
boxes in the original `data/prior_years/<event>/<match>.mp4` videos.
Mirror horizontally when `flip` is 1, then resize to 192 px square.
Points are in the resulting crop. A partial label means a visible piece
appears partly hidden by the mechanism or other clutter. The visibility
judgments are subjective. Completely hidden pieces cannot supply points.

Run after the delivery and release passes with the same cached backbone.

```sh
for variant in galileo clear expanded
do
    OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/train_l1_possession_2025.py --training "$variant"
    .venv/bin/python scripts/eval_l1_possession_2025.py --training "$variant"
done
```

Each fold held out an entire Galileo video, including both alliances.
All three variants used the same 11,630 evaluation crops and unchanged
release rules. The external crops were training data only. I marked 62
of the original 120 loaded Galileo crops as partial for analysis. All
variants still treat those as loaded whenever their video is in training.
The localized column requires the strongest response to clear the loaded
threshold and fall within two patch widths of the point.

| Training set | Total labels | Partial detected | Partial localized | Empty correct | L1 candidates | Final 30 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Galileo | 339 | 46/62 | 42/62 | 166/219 | 60/100 | 29 |
| Add clear and empty | 515 | 45/62 | 41/62 | 167/219 | 59/100 | 28 |
| Also add partial | 592 | 43/62 | 39/62 | 163/219 | 60/100 | 28 |

All three had zero raw proposals on the three zero-L1 controls. The
denominator of 100 is the official teleop total across nine high-volume
alliance results. There are no official timestamps to verify individual
placements. These are candidate counts on the same development matches.

The expanded model added two 4946 visits at 122.62 s in F1M1 red and
114.61 s in SF11M1 red. Both views are inconclusive at the reef. It
lost two 4476 visits in SF13M1 blue. At 128.96 s the strongest loaded
responses moved too far apart to form a consistent pair. At 145.98 s
the model saw the approach but responded to white features high on
departure, raising the median logit from 1.86 to 2.88 above the 2.5
empty cutoff. The original Galileo model remains the default.

Each new variant writes its model, metrics, held-out predictions,
`possession_summary.json`, review sheet and video under
`l1_stress/possession/<variant>/`. Editing the external CSV invalidates
its feature cache. Use `--reread` if replacing source videos.

#### CORAL motion relative to the manipulator

Run after generating the held-out predictions above. The first pass
decodes two additional main-camera frames per crop and caches them.

```sh
for variant in galileo clear expanded
do
    .venv/bin/python scripts/eval_l1_motion_2025.py --training "$variant" --review
done
```

The motion experiment tracks corners on the white component nearest
each plausible detector peak. It estimates local mechanism motion from
a separate group of nearby moving features outside the component.
The frames two video frames before and after each reading use the same
camera box, scale and orientation as the reading. Fixed reef pieces
therefore have near-zero displacement. Forward and backward optical
flow must agree on where the features started.

When the surrounding mechanism moves at least three crop pixels per
two frames, a nearly stationary tube can be discounted to a maximum
logit of 1.5. The relative motion pass also adds one logit for a moving
piece whose displacement differs from the mechanism's by less than
45% of the mechanism travel. Unresolved readings keep their original
scores. These adjustments are heuristics. The experiment reuses the
same loaded-to-empty rules, 57 earlier timestamps and count limits.

| Training | Original | Discount stationary only | Relative motion | Final 30 s before → after |
| --- | ---: | ---: | ---: | ---: |
| Galileo | 60 | 60 | 62 | 29 → 29 |
| Add clear and empty | 59 | 60 | 61 | 28 → 29 |
| Also add partial | 60 | 61 | 63 | 28 → 29 |

All counts are proposed timestamps against the same 100 official
teleop L1 scores. Every run produced zero raw proposals on the three
controls. The expanded model went from 85 to 89 correct loaded calls
out of 120, including 43 to 44 out of 62 partially visible crops.
Correct empty calls went from 163 to 165 out of 219.

On SF13M1 blue, suppressing a stationary white response during departure
recovered 4476's 145.98 s candidate. Matching motion on approach recovered
the 128.96 s candidate. The third gain, SF6M1 blue at 130.96 s, looks
unreliable. A reef pipe overlaps 971 and the next response occurs as it
backs away. Nearby moving features can belong to another object, and
the short tracks cannot establish that the same tube was visible through
occlusion. The Galileo-only model gained SF10M1 red at 127.46 s and
SF11M1 red at 114.61 s. There is no improvement over the original
Galileo model in the final 30 seconds. The default scorer stays unchanged.

Look under `l1_stress/possession/motion/<variant>/` for `metrics.json`,
`original.json`, `stationary.json` and `relative.json`. The last includes
the measured vectors and changed detector readings for each proposal.
In `possession.jpg` and `possession_review.mp4`, yellow arrows show
CORAL motion and blue arrows show the nearby mechanism estimate. Arrows
are drawn at twice the measured displacement for readability.

#### Following an individual CORAL through separation

Run after the matching relative motion experiment. The first run caches
about 5 GiB of 30 fps visit crops in `l1_stress/trajectories/`. Use
`--refresh` if the video, calibration or bumper detections change.

```sh
for variant in expanded galileo clear
do
    .venv/bin/python scripts/eval_l1_trajectories_2025.py --training "$variant" --review
done
```

The tracker masks existing white areas and links tube detections one
to one using predicted position and visible area. It allows up to two
missing frames. A held-out detector peak near the robot identifies a
possible carried piece. The tracker follows nearby corners that initially
move with that piece. Their median displacement estimates where the
piece would be if the mechanism kept holding it. This is a 2D estimate
from a fixed camera. Two overlapping tubes can still exchange identities.

The brief test requires the piece to move away from that estimate toward
the rim for three consecutive frames. The strict test requires five
further observations within six frames of the first separation with
enough visible area. Both reject paths that visibly rise, fall below the
trough or pull back out. The estimated time is the first frame of
sustained divergence near the rim. A path can support an existing event
or add one timestamp. The previous 1.8 s exclusion, same-visit check and
official count cap prevent duplicate additions.

| Training | Relative motion | With brief separation | With strict separation | Strict final 30 s |
| --- | ---: | ---: | ---: | ---: |
| Galileo | 62 | 63 | 62 | 29 |
| Add clear and empty | 61 | 62 | 61 | 29 |
| Also add partial | 63 | 64 | 63 | 29 |

With expanded training, 49 of the 140 visits passed the L2 occupancy
check. Of those, 16 had a detector peak linked to a track approaching
the rim, 13 showed initial motion with the mechanism, six showed brief
separation and four passed the stricter test. All four already had
timestamps. The only new brief candidate, SF9M1 blue at 126.426 s,
ended after two more frames with a small white patch against another
robot. It remains uncertain. Before the L2 check, three strict paths
appeared in zero-L1 controls. None survived the check.

The experiment supplements earlier candidates, so an unobservable
release does not erase an earlier timestamp. The tracker saw 4476 carry coral in
SF13M1 blue at 128.96 s and 145.98 s but lost clear separation evidence. The
971 visit in SF6M1 blue at 130.96 s lacked a linked carry. The 63
timestamps remain proposals against 100 official scores. No additional
score is established by this experiment.

Each training variant has its own subdirectory. `brief.json` and
`strict.json` list proposals and overlaps. In `tracks.json`, add
`first_frame` to each tube frame offset to recover video frames and
add `origin` to point coordinates for main-camera pixels. The annotated
`review.mp4` and `review.jpg` show the observed tube in yellow and its
expected position if still held in blue.

#### Combining main and corner views during a delivery

After the expanded relative motion run, use the same Galileo videos,
calibrations, bumper tracks and held-out predictions.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/eval_l1_multiview_2025.py --review
```

The baseline already used all three views for static trough changes.
This pass adds **corner-camera motion during main-camera robot visits**.
The left panel watches blue and the right watches red. Each visit uses
the wide view and the one relevant corner, paired by frame number in
the broadcast. No independent camera delay correction was applied.
The tracker splits at layout changes, skips six frames around each cut
and uses separate calibration transforms for the narrowed panels.

The main bumper track predicts the robot front in the corner view.
A moving tube must approach the projected trough near that robot.
EF, GH and IJ can show sustained separation from the mechanism or a
new tube staying at the rim for at least half a second after the visit.
On CD and KL the reef can hide the landing. The exploratory pass also
accepts an approach if the corner track agrees with the projection of
a simultaneous main-camera loaded detection over heights of 0.35–1 m.
An approach alone cannot establish release. AB is hidden from the
corner views, including 10 of the 13 earlier scoreboard hints.

Across 11 videos, 148 distinct visits produced 153 clips. Both L2 slots
had to look occupied before the visit in at least one view. This admitted
71 visits, compared with 56 using the main view alone. The pass allows
one-sided bumper tracks, retains the branch gain veto and uses no score
updates to accept a candidate. The fixed baseline, same-visit check and
1.8 s exclusion across faces prevent double counting but can suppress
simultaneous deliveries.

| Evidence added to expanded motion | Visits flagged | Overlaps | New times | Candidates / 100 | Final 30 s | Raw proposals on 3 zero-L1 controls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Separation or settling | 4 | 4 | 0 | 63 | 29 | 0 |
| Also allow paired approaches | 11 | 11 | 0 | 63 | 29 | 0 |

Three visits showed separation and two showed settling, with one in
common. QM84 blue illustrates why the distinction matters. Around
128.56 s the green robot obscures the main view, while the corner shows
a tube entering and remaining in the trough. Around 138.97 s the same
robot releases again, then a tube rolls onto the floor. Neither time
establishes an additional score. Overlap indicates timing or visit
proximity, not verified piece identity. Official totals give no
per-release ground truth.

The local `l1_stress/multiview/` directory contains `visible.json`,
`exploratory.json`, `tracks.json` and about 5.2 GiB of cached crops.
Use `--refresh` after changing videos, calibration or visit inputs.
Add `first` to a tracked frame to find the video frame, or `offset`
to find its index in the saved crop. The optional `review.mp4` and
`review.jpg` show synchronized views with tube candidates in yellow
and the expected position if held in blue. Black rectangles mask
broadcast graphics. This experiment leaves the scoring overlay unchanged.

### Full-match Galileo L1 review

After the expanded relative motion run, keep the Galileo videos, tracking
caches and models in place. With `ffmpeg` and `ffprobe` on the path, run
each match in a separate process.

```sh
.venv/bin/python scripts/render_l1_review_2025.py 2025gal_sf11m1
.venv/bin/python scripts/render_l1_review_2025.py 2025gal_f1m1
```

Open `data/prior_years/2025gal/unified_overlay/L1_review.html` alongside
the chaptered MP4s and timestamp CSVs. Including autonomous, the HUD flagged
16 L1 candidates against 25 official scores in SF11 and 15 against 22 in
Final 1. Final 1 blue was outside the original stress set, so the review
reconstructs its delivery baseline. The timestamps come from visual evidence.
Use the final counts for comparison only. Individual flags can be wrong.

### 3128's 2025 scouting: how to unlock it

3128 scouted 7 events in full: 2025gal, bcvi, casd, caph, cabl, casnd, cafr.
Their API serves 2026 to our key but not 2025 yet (our key gets no robots
for `2025gal` qual 8). **The ask to 3128: open 2025 (and 2024) to our key.**
Their per-robot rows are a TEST SET for "who scored": never a training or
tuning signal, and like all of their data they never go in this repo.

## Manta Sim for 2025

**What it can do now.** Their legacy engine simulates full 2025 matches. It is headless, seeded and deterministic, in
WPILib metres. A small dumper of ours (in git-excluded `data/sonar/`) runs
it. The dump has, at 10 Hz, robots (pose, carrying
CORAL/ALGAE), every active piece (floor CORAL/ALGAE, the staged REEF ALGAE),
and branch states. It also has every score and miss: time, robot, target,
branch, flight from/to. `scripts/manta_sim_2025_truth.py` maps the sim's
branch index `(level-2)*12 + face*2 + pipe` to FMS letters and rebuilds
TBA-style snapshots, so `reef_gt.py` reads sim and real matches the same way.

Checks on seeds 1–3:
- Every scored L2–L4 has a branch.
- Every scorer stands in front of the face of its letter (193/193).
- Pipe 1 = the counter-clockwise pipe, matching their renderer.

**What it can't do yet: images.** The broadcast-camera renderer with truth
export (which made our 2026 sim matches) is 2026-only: its field, camera rig and truth manifest are
REBUILT's. The legacy meshes only render through the interactive app
(driver/side/orbit cameras). Two routes to 2025 training video:

1. **Ask 3128 to add a 2025 mode to the broadcast preview.** Hand them our 2025
   camera poses (main + two REEF close-ups, from the 2025hop / 2025gal
   calibrations) and the truth fields we need: per frame, robots, pieces and
   branch states; per score, robot / branch / level / time. This is the
   cleanest route, and it's their code.
2. **A local harness of ours** (git-excluded, like the 2026 render chain):
   drive the legacy engine and legacy meshes from those camera poses in
   headless Chrome, and save frames next to the truth dump.

**Status (Dec 11): route 2 is built and is what we use until 3128 adds route 1.**
The harness films the legacy engine through our exact 2025hop calibrations
(main + both REEF cams, our measured k1 lens distortion applied) into the
real 1920x1080 composite layout, at 30 fps on the 3090 (about 8.6 min per
match). Next to each video it writes per-frame truth: 3D poses, per-piece ID
masks, branch states, and every score/miss with its robot, branch and time.
Checks: frame count = truth count; projected truth vs ID-mask centroid has a
median under 1.4 px (unoccluded coral marks 0.2-0.5 px); a sim frame blended
over real 2025hop footage lines up structure for structure.
Post-processing is ours: `scripts/sim2025_film_post.py` (cams / compose /
check). The harness that imports their code stays in git-excluded
`data/sonar/`, and its renders are never published.

**Sim limits to keep in mind:**
- AI robots line up exactly on a face's centre line, so which pipe they pick
  is arbitrary. Real robots align to a pipe, and the sim can't teach that cue.
- Scoring is a short "flight", not a mechanism placing the piece.
- Robots and pieces are stylised, so there is a domain gap.

The truth-only dumps are already useful without images: they can test the
when/who logic. Feed it the sim's robot paths and branch-fill times with
realistic noise, dropouts and hidden faces, then measure attribution.

## Appearance: colour does most of the work

On real 2025 frames (gal, casd, cafr), as Nick described:
- **ALGAE**, a large turquoise ball: a clean, round HSV blob with hue ≈ 90
  (OpenCV) at every event checked. The confounders are teal volunteer shirts
  at Champs, which are off the carpet and not round.
- **CORAL**, a bright white PVC tube (low saturation, high value): crisp on the
  REEF, and the purple branches don't trigger it. On the carpet, light glare
  (big patches at cafr), AprilTag borders and white robot parts trigger too.
  Floor CORAL needs size/shape gating from the calibration (a known tube size
  at that floor position) or a learned detector.

**Proof of concept** (`2025hop_qm2`): the white-pixel fraction inside each
projected slot box, with no training, scored against TBA:

| Snapshot | Camera | Slots right |
|---|---|---|
| End of AUTO (t = 25 s, robots disabled) | main | 36/36 |
| End of AUTO | blue REEF cam | 18/18 |
| End of AUTO | red REEF cam | 18/18 |
| End of match (t = 166 s) | main | 32/36 |

The 4 end-of-match misses are false "full" readings: L4 CORAL on neighbouring
or back faces stick up into a front slot's box from the elevated main camera.
Fixes: front-to-back occlusion order of slot boxes, a vote across cameras, and
a classifier trained on TBA labels.

## Camera coverage of the REEF (2025hop calibrations)

Faces seen head-on (facing > 0.25) by at least one camera: **8 of 12 (48/72
slots)**.

| REEF | A/B | C/D | E/F | G/H | I/J | K/L |
|---|---|---|---|---|---|---|
| blue | – | main | main + reef cam | main + reef cam | reef cam | – |
| red | – | – | reef cam | main + reef cam | main + reef cam | main |

## Pipeline plan

**0. Calibrate** each event: main + two REEF close-ups. Near the end of the match
the broadcast narrows the REEF panels and adds a climb (barge) camera between
them (about 0:15-0:19 left; 0:19 at Hopper). Detect that layout per frame
rather than assuming a clock time; the narrowed REEF panels are re-crops of
the same cameras, so a similarity registration to the normal view maps them
back onto the main calibration.

**1. When: per-branch fill times.** Read every visible slot every frame
(colour baseline now, classifier later) and smooth each branch with a
near-monotonic HMM (CORAL rarely leaves). The fill time is when the branch
turns full. TBA's two snapshots pin the answer: a branch full at the end must
fill once (twice if knocked off and re-scored), and a branch empty at the end
must not stay full. Training labels for the classifier come free from those
snapshots: ~70k crops across ~1000 matches.

**2. Who: the robot at that face at that time.** Use our robot tracking near
the face, the robot's position and dwell, and its lateral offset (which pipe it
lined up on). Hidden faces (A/B and one neighbour) aren't read directly. TBA
says which of their branches filled; assign those fills to the robots' visits
to that face, in order. The level comes from what is visible (L4 tubes over the
top) and from the set TBA leaves unexplained.

**3. ALGAE.**
- *Processor:* a robot at the PROCESSOR (blue on the scoring-table wall, red on
  the far wall), and a turquoise ball disappearing into the slot.
- *Net:* a turquoise ball arcing over the BARGE (adapt
  `airborne_ball_tracker`).
- *Removing ALGAE from the REEF:* the 12 staged REEF ALGAE sit at known slots
  between branch pairs, so a turquoise blob there can be tracked until it goes.
- TBA `netAlgaeCount` / `wallAlgaeCount` constrain the totals.

**4. Ground pieces.** Turquoise blobs (ALGAE) and gated white tubes (CORAL),
later a 2-class YOLO, feeding the existing `FieldPieceTracker`
(`web/field/piece_tracker.py`, already built detector-agnostic for 2027).
Project the box bottom-centre at z ≈ 0.06 m for lying CORAL and the ball
centre at z ≈ 0.21 m for ALGAE. Known starting positions are a free check:
3 CORAL-on-ALGAE marks per alliance, and 6 ALGAE staged per REEF.

**5. Evaluation.**
- Branch state at the two TBA snapshots.
- Fill times and robot attribution against Manta Sim truth (exact), once sim
  video exists.
- Per-robot level counts against 3128's rows (test only), once unlocked.

## Suggested order

1. Calibrate 2025gal (the same Champs feed as 2025hop).
2. Per-frame slot reads plus the TBA-constrained HMM on 2025hop_qm2 and
   2025gal, giving branch fill times.
3. Attribution to robots, tested on Manta Sim truth (noised) now, and on sim
   video once the 2025 broadcast render exists.
4. ALGAE scoring, then ground pieces.
