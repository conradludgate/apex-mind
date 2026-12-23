# Two timescales of play

The central experiment is whether a slow planner can improve a fast player's
decisions when observations are incomplete and execution is imperfect. Trackmania
gives us a concrete test. A driver can take the first corner of a sequence
quickly and still lose time by entering the next one on the wrong side.

## Learning to play a new game

The goal is a game-independent learner that can watch a few examples,
try things for itself and improve through experience. A01 is a test
of this learning process. Eventually a new environment should need
an observation and action interface, a way to start and end play,
and sparse encouragement such as occasional human feedback. A
particular game's rules, reference line and simulator internals
should stay outside the learning system.

System Two can try strategies, anticipate their consequences and
communicate intent while System One responds to immediate changes.
Both should learn from the same consequences. Over time frequently
successful actions should become intuitive, freeing System Two to
focus on unfamiliar situations. Delayed and imperfect observations
and actions are part of the intended experience. Measure how skills
survive mistakes, long gaps and changes of environment.

Distinguish working memory during play, episodic memories available
for replay and slower changes in network weights. Practise weaknesses
and revisit familiar skills. Use prediction and progress to explore
intrinsic motivation as explicit encouragement becomes scarce.
Allow temporary regressions. Save current learning state to survive
interruptions without reverting to earlier weights based on test scores.
The [A01 experiment](#continuous-joint-learning-on-a01) tests a subset
of this design. Transfer, intrinsic motivation and deliberate practice
chosen by System Two remain open questions.

## Information flow

```text
Environment ──► perception ──► timestamped observation history
     ▲                            │                    │
     │                            ▼                    ▼
     │                       System One ◄── plan ── System Two
     │                            │                    ▲
     │                            │                 experience
     │                            ▼
     └──── applied action ◄── motor model ◄── intended action
```

The engine owns the clock, scheduling, history, plan delivery and random streams.
An environment supplies observation, intention and action types, their units,
valid ranges and rules for checking whether a plan still applies. Rust dependencies
point from the adapter to the engine. Nothing in the engine needs to know what a
checkpoint, a drift or a steering axis is.

The adapter splits raw state into two paths. Perception produces the shared
observations available to both systems. A separate recorder can retain ground
truth for scoring and debugging. Neither system can read that recorder, even
between runs. Only the environment adapter controls the simulator. The planner
cannot step it, inspect hidden state, rewind, fork a run or request predicted
outcomes from another process.

## System One drives continuously

At each decision tick, the reactive policy uses the available observation
history, its own previous commands and any applicable plan. It can estimate the
current state from that history, correct a slide or drive without a plan.
In paired driving, only System One issues actions. It never waits for the
planner. During [teacher practice](#internalising-successful-system-two-actions),
System Two can take the keyboard for an entire attempt with System One absent.

### Simulation time and reaction latency

The engine advances a discrete event clock. Wall time may vary from tick to
tick. If rendering or inference takes longer than expected, pause the world
until the result is needed and ready. Hold early results until their scheduled
delivery. Never drop observations to catch up with a wall clock. Fix the
computation budget per decision so a slower host grants no extra deliberation.

| Stage | Proposed cadence | Nominal delay |
| --- | --- | --- |
| Physics and key application | 100 Hz | 10 ms tick boundaries |
| Frame capture and visual processing | 50 Hz | 40 ms |
| System One decision | 50 Hz | 30 ms |
| Motor execution | 100 Hz | 30 ms |
| System Two revision | 2–50 Hz in the [frequency sweep](#planner-frequency-at-fixed-latency) | 600 ms in the sweep |

The baseline from frame capture to a reactive action is **100 ms**. A frame
captured at 420 ms becomes available at 460 ms. System One issues an intention
at 490 ms and the motor model can apply it at 520 ms. At 360 km/h the car
covers 10 metres in that interval. A change just after capture can take up to
another frame period to be seen. The 100 ms budget includes all three stages.

At a physics boundary, publish due results, apply due key transitions and
sample the current world before advancing it with the new keys. A decision
sees only data available at its start. Break ties consistently and round
off-grid delivery times up to the next eligible tick. Record source and
delivery times separately. A planner that takes 15 seconds to compute a
one-second revision still publishes it 100 physics ticks after starting.

### From the screen to a decision

The first proposed observation is a 320 × 180 RGB chase-camera image. A
player-visible speedometer, timer and checkpoint splits can be drawn into
the image. Only the renderer and evaluation harness see exact transforms,
velocities, depth buffers, replay controls or route geometry. Both systems
learn motion from successive images and their own command history.

1. A small residual CNN with four stride-two stages maps the image to a
   12 × 20 grid of 256-channel features. Retain spatial position when
   flattening the grid into 240 tokens.
2. Cross-attention uses those tokens as keys and values. Queries come from
   visual salience, the driver's previous recurrent state and the most recent
   available strategy. Keep an independent reactive path so the planner
   cannot hide a sudden obstacle. Pool the outputs into 256 visual features.
3. Concatenate the visual features, a persistent 256-value strategy and four
   previous intended key states. A GRU with 512 hidden units consumes these
   516 values and proposes the next key states. Reset transient state on restart.

For a jump, System Two might direct attention to the landing while System One
keeps checking the ramp edges. Compare with unguided attention at the same
compute budget. Inspect attention maps alongside driving outcomes. A heatmap
alone cannot show which pixels caused a decision. A later experiment could
give the player a high-resolution crop and lower-resolution peripheral vision.

## System Two plans ahead

On an unfamiliar track the planner starts with skills learned elsewhere.
Before subsequent runs it can use what the player observed during practice.
During a run it consumes snapshots of the same delayed history as System One.
A missed checkpoint approach, unexpected landing or persistent departure from
the intended line can trigger a revision. Planning takes longer than a reactive
decision. Give it an explicit time budget and a configurable publication delay.

A candidate planner is a transformer over a compressed history of visual
features, recurrent states, intended actions, observed outcomes and memories
of earlier attempts. It shares a persistent strategy embedding with System One.
An initial split could allocate 128 values to driving intent, 64 to attention
guidance, 16 to risk preference and 48 to longer-term context. Compare this
with an unconstrained embedding of equal size. Before the first plan arrives
use a neutral vector. Only the published vector can guide attention.

Conceptually, a plan is a sequence of goals with tolerances. Each revision carries a run ID,
source observation time, revision number, availability time and validity conditions.
Publish complete revisions atomically. System One keeps the last applicable plan
while a replacement is pending. Reject results from previous runs, superseded
revisions and goals the player has already passed. Fall back to reactive driving
when no goal applies. Reset pending commands and transient state on restart.

### A Trackmania example

For a left turn leading onto a long straight, the planner might supply this goal.
The values illustrate the handoff and do not define a file format.

| Property | Target |
| --- | --- |
| Active region | From checkpoint 4 until the start of the straight |
| Entry | Right side, near 320 km/h |
| Apex | Within 0.3 m of the chosen inside line |
| Exit | Near the centre, aiming for at least 245 km/h |
| Priority | Preserve exit speed |

System One chooses steering, braking and throttle. If a poor landing makes the
apex unreachable, it can abandon the line and stabilise the car. A late plan for
that turn must never steer the car back towards it. The next useful revision
might instead aim to reach the following checkpoint from a slower exit.

## Future experiment — a read-only interpreter

An optional interpreter could describe System Two's published strategy in
English while watching a replay. Its subject is the message received by
System One. A message may predict an action without revealing why the
planner chose it. The commentary should distinguish those claims.

Give the interpreter an asynchronous copy of the published vector, its
revision, availability time and model version. Align commentary to the
instant the revision became available during play. A slow interpreter
can skip updates or process the log after the run. It cannot block the
motor queue, send instructions back, adjust rewards or propagate gradients
into either driving model. Keep the driving loop identical with logging off.

Start by freezing a matched planner and driver. Train small probes to
predict observable effects such as steering direction, braking duration
and change in speed. Collect paired trials from the same start and player
history, varying only the strategy at a chosen decision. Compare each
request with neutral across several approaches. A grounded description
might read “This request usually increases braking during a right turn.”
A claim about avoiding a specific barrier would require independent
evidence. Report uncertainty when the effect varies or evidence is sparse.

Use measured effects to generate initial template captions. Later, train
an adapter to project the vector into a short sequence of input embeddings
for a frozen language model. Compare a strategy-only interpreter with one
that also receives player-visible history up to publication. Future outcomes
can supervise training offline. Keep them out of the input at inference.

Evaluate on held-out tracks and approach states. Swap strategies under
fixed observations, mask or shuffle the vector, and compare the commentary
with actual changes in control and trajectory. Require improvements over
a vision-only baseline and check calibration on cases with no measurable
effect. Revalidate whenever the driving models change, since their shared
representation can change too.

## Imperfect perception and execution

Start with small perturbations during both training and evaluation. Keep a
noise-free profile for controlled comparisons. The following values are
experimental starting points. Human driving traces would be needed to calibrate them.

### Persistent keyboard control

Use four independent keys for accelerate, brake, left and right. Simultaneous
acceleration and braking are valid. Each output expresses a desired held
state. A change queues a press or release. Repeated requests for the same
state leave the key alone, so holding a turn does not require a fresh random
draw every tick. Restart and respawn can have separate policies later.

Track intended, pending and applied states independently. Preserve the order
of transitions per key and enforce configurable minimum press and release
durations. Delay short taps to respect these limits. Keep a held key down
through missing frames. Reset clears the queue and releases every key.
Only the recorder sees the applied commands directly.

| Source | Initial Trackmania experiment |
| --- | --- |
| Perception | Mild pixel noise, occasional blur and missing frames |
| Frame loss | 1% at 50 Hz |
| Total reaction time | Mean 100 ms, target standard deviation 12 ms |
| Key timing | 8 ms standard deviation within the total jitter budget |
| Motor persistence | Occasional late releases and correlated timing bias |

Preserve timestamps across gaps. Scale loss probability with elapsed time
when changing sample frequency. Keep deliveries causal and discard stale
arrivals. Measure the resulting latency distribution after tick rounding
and minimum holds. Calibrate against human input traces. An analog-control
experiment could use rate-limited steering with slowly drifting bias.

Give perception, motor control and planning independent random streams derived
from a run seed. Record the profile, model versions, initial state, observations,
plan publication events and commands. A seed alone cannot reproduce asynchronous
completion times. Replay recorded publication times when testing the driver.

## Experience and strategy

Practice uses the same environment, observation limits, reaction delay, motor
noise and restart rules as a scored run. A headless backend can run faster
than real time while preserving these constraints in game time. Each attempt
counts against the practice budget, including failed and abandoned runs.

For example, suppose System Two suspects that braking earlier for the first
corner would improve the exit from the second. On the next attempt it asks
System One to slow down sooner. It compares the next visible checkpoint split
with earlier splits and records whether the player made it through both turns.
Trying a second line costs another attempt. The planner can reason about a
line it has never driven, but only driving it produces new evidence.

Keep short-lived policy state separate from persistent track knowledge and
learned skills. Store plans, perceived observations, intended commands and
player-visible results in practice memory. Exclude exact trajectories and
post-noise commands known only to the recorder.

Evaluate candidate lines over multiple noisy attempts. For a race, a reliable
exit may minimise expected time including mistakes. For a record attempt, a
riskier line may maximise the chance of beating a target within a fixed number
of retries. Record the objective and reset cost alongside results.

## TrackMania Nations Forever

Start with the free game's Stadium campaign. At 100 Hz each physics tick
lasts 10 ms, so System One's baseline delay is ten ticks. Keep the engine's
delay in units of time and let the adapter handle tick boundaries.

The headless replay harness uses [TMNF-C](https://github.com/adonis-singh/TMNF-C).
Its C simulator can step independent races on the CPU from local snapshots.
The [asset preparation guide](https://github.com/adonis-singh/TMNF-C/blob/main/docs/LOCAL_ASSETS.md)
requires installed game packs and a running game under Wine with TMInterface
to capture track, vehicle and route data. Reuse those snapshots for headless
runs. Keep captures, extracted assets and binaries containing game data out
of the repository.

The [A01 harness](../crates/trackmania/smoke/A01.md) compares both splits
and the finish for each of four campaign ghosts. The [wgpu example](../crates/trackmania/examples/a01/)
uses the fastest ghost to render the exported collision mesh and a simplified
car into an offscreen texture. Frame zero uses the spawn pose. The final pose
is at 24,540 ms. At 50 Hz this yields 1,228 images including both endpoints.

This checks camera geometry and pixel readback. The prototype uses synthetic
materials and has no HUD or original decorative meshes.

### Closed-loop System One baseline

In `--drive` mode the Rust example loads only the track from the scene.
A local TMNF-C process sends a pose to the renderer and checkpoint times
to the evaluator, then waits for one keyboard mask per 10 ms physics step.
The policy receives only the current RGBA pixels. It has no clock, pose,
route, reference lap, speed or checkpoint input.

The live camera sits 17 m behind and 24 m above the car to show upcoming
turns. Every 20 ms the driver follows grey road spans from near to far,
weights distant rows more heavily and estimates how fast the road centre
is moving across the image. It extrapolates the smoothed offset to release
steering earlier. A fractional accumulator converts steering demand to
left or right key taps while holding accelerate.

A ten-tick queue models the combined 100 ms delay. Start with all keys
released and hold each delivered mask for two physics ticks. Recording PNGs
may slow the host without changing the tick schedule. This deterministic
baseline leaves the individual delay stages, human noise and System Two
for later comparisons.

[ForeverValidator](https://github.com/Skycrafter-dev/ForeverValidator) also
supports stepping and rewinding Stadium simulations. Its documented setup
requires a complete United Forever installation, so it cannot serve as the
baseline for players with only Nations Forever.

## First experiments

1. Build a scripted Rust environment with a sudden disturbance and a deliberately
   slow planner. Verify the 100 ms boundary, uninterrupted decisions, stale plan
   rejection, restart isolation and reproducible noise before connecting a game.
2. Replay Trackmania telemetry to check units, observation loss and action timing.
   A recorded trace cannot measure how a different input would change the car.
   Use a closed-loop environment for driving comparisons.
3. Compare reactive driving alone, a fixed pre-run plan and live replanning on
   matched tracks and seeds. Repeat with noise disabled. Compare first attempts
   with runs after equal practice budgets. Include a forced deviation.
   Replay identical player histories while varying hidden recorder data.
   With fixed seeds and timing, plans and decisions must stay identical.
4. Report finish rate, median and best valid time, resets, recovery time and
   missed deadlines. Keep the attempt budget fixed so failed runs remain visible.

## Training sequence

The long-term goal is to learn a new game by watching a few examples,
then improve through self-directed practice. Count demonstrations per
game, including any used to learn the vocabulary. Count practice separately
in simulated time so hardware speed cannot change the budget.

For a future small-data test, give both systems the same few demonstrations
and then stop supplying human examples. System Two chooses a plan using
observation history and memories of previous attempts. System One acts
with the usual reaction delay. Use episode outcomes to improve the planner
and feedback from execution to improve the controller. Neither system can
query the simulator or branch from a saved state to try alternatives.
Compare learning curves with observation alone and practice from scratch,
including transfer to unseen levels. The replay studies below use a larger
dataset to test individual components. They do not test this goal yet.

The first training sequence teaches System One to drive an unfamiliar track
before introducing plans. An alternative is to teach System Two first and
let System One learn entirely from its successful attempts.

Use a 256-value zero vector for normal driving and initialise every run
with cleared history. The same interface can later carry published strategies.
Zero inputs give the strategy weights zero gradient, so the initial model
cannot be expected to interpret a nonzero plan.

1. **Imitate demonstrations.** Learn visual driving with a neutral strategy.
   Pair a frame at time t with keys applied at t + 100 ms. At deployment,
   queue the prediction for 100 ms. The label describes what should happen
   at delivery, so there is only one delay. Split by entire run and evaluate
   in the live loop. A small steering error changes the next observation.
2. **Practise without a plan.** Use reinforcement learning on multiple tracks
   with rewards for route progress, checkpoint acceptance and quick finishes.
   Penalise collisions and getting stuck. Keep privileged reward calculations
   in the evaluator. Include recoveries and test on unseen tracks. For a
   recurrent policy, try limiting history to 0.5–1 s and test whether it
   memorises tracks.
3. **Teach conditioning.** Sample synthetic requests for road position,
   speed versus stability, or early preparation for a bend. Reward following
   the request while still progressing. Mix in neutral runs to preserve
   independent driving and test on matched observations with different goals.
4. **Train System Two.** Freeze System One initially. Learn when and how to
   revise the strategy through ordinary practice runs, observing the player's
   experience with the planning delay. Only the environment steps the game.
5. **Fine-tune together.** Compare neutral, fixed-plan and replanning runs
   with the same practice budget. Check for regressions on unfamiliar tracks
   and with delayed, absent or stale plans.

### Line choice and drift execution

System Two chooses an approach line, apex and exit target from practice.
It can request a grip turn or a drift and identify a window for initiating
the manoeuvre relative to a visible landmark. Publish the request early
enough for planning lag and the 100 ms motor delay. A request can span
many control frames. It expires if the landmark has passed or the approach
has changed too much.

System One tracks the requested line and handles the exact steering,
brake tap, countersteer and release. It should abort a drift when the
entry is unsafe, avoid contact and recover towards a stable exit. With
no applicable request it should choose a conservative line. This division
keeps short corrections local even when a revised strategy is pending.

Before training the planner, collect paired approaches to the same bend
with different intended lines and turn styles. Label the intent separately
from the observed outcome. A brake tap during a turn alone cannot establish
that the car drifted. Review sustained sideways motion and exit control.
Train the strategy input on these examples alongside neutral recovery runs.
Compare matched starts with different requests, measuring contact, exit
speed, line adherence and successful recovery. Check expired requests too.
Only then train System Two through normal practice with the same delayed
player history, without simulator queries or access to evaluator telemetry.

### A01 imitation experiment

Use the same elevated camera as the scripted controller. Replay each ghost
with its original 10 ms controls and check all three splits before saving the
lap. At 50 Hz sample the pre-step image and look up the key mask ten physics
ticks later. Omit the tail without a target. Ghosts 0, 1 and 3 provide 4,408
examples. Use the 1,455 examples from ghost 2 for validation and tuning.
All four laps share a track, so this cannot measure transfer to a new track.

The small CNN uses a fixed asphalt colour filter on rendered pixels. Each
8 × 8 block in the upper 160 rows gives one road coverage fraction. Stack
the resulting 40 × 20 image with its difference from 100 ms ago, padding
history with the spawn image. A learned convolution with eight 4 × 4 filters
and stride two produces a 19 × 9 grid. Flatten it, append the neutral vector
and feed a 32-unit hidden layer and four key logits. Use ReLU activations
after convolution and the hidden layer. Train with Adam and independent
binary cross entropy. Mirror the images and swap left and right labels.

At inference, average logits from the original and mirrored views after
swapping steering outputs back. Threshold pedal probabilities at 0.5.
Accumulate the difference between
right and left probabilities to generate short digital taps. Offline exact
matches use independent 0.5 thresholds for all four keys. Report performance
on steering frames separately since straight driving dominates. Compare
with constant training frequencies and measure checkpoint and finish times
under closed-loop control.

The initial experiment uses 52,396 parameters, batch size 128, seed 42
and 12 epochs selected for closed-loop progress. A Radeon 890M run passed
both checkpoints at 22.390 s and 31.770 s, then hit the barrier before
the finish and timed out at 60 s. The model matched 91.5% of training
masks and 76.8% of validation masks (35.3% on validation turns). Constant
key frequencies matched 70.3% and 0% respectively on validation. Summed
binary cross entropy per validation frame was worse for the CNN (1.250
versus 1.025), indicating costly confident errors. These are tuning results
on A01. Use fresh tracks and recovery demonstrations for further evaluation.

### Expanded A01 experiment

The [TMNF Exchange sample](../crates/trackmania/smoke/a01-tmx.txt) spans
23.820–56.220 s. Sample by finish time to include slower laps despite the
concentration of fast submissions. Finish time is a rough proxy for skill.
A slow lap may include waiting or mistakes. The experiment gives each
frame equal weight, so longer laps contribute more frames.

Of 122 sampled files, 88 had compatible digital inputs and reproduced both
checkpoints and the finish in TMNF-C. Exclude 34 with unsupported controls.
Sort by time and reserve every fifth lap starting with the third for validation.
Keep campaign ghost 2 in validation. Reset visual history per run and mirror
only after splitting. This gives 99,106 training frames across 73 runs and
26,606 validation frames across 19 runs.

| Model | Exact mask | Exact on steering frames | Binary cross entropy per frame |
| --- | ---: | ---: | ---: |
| Constant training frequencies | 67.4% | 0.0% | 1.228 |
| Campaign CNN | 70.6% | 29.6% | 2.056 |
| Expanded CNN, epoch 6 | 75.7% | 52.5% | 1.173 |

All rows use the same validation laps. The CNN receives only the two visual
channels and neutral strategy. For digital execution, multiply right minus
left probability by a gain, clamp to [−1, 1] and accumulate as before.
This affects live decisions only. The ten-tick delay still applies.

Select the checkpoint and steering gain using closed-loop A01 runs.
At unit gain, epochs 8 and 12 finished in 27.810 s and 31.130 s. The other
ten checkpoints timed out. At epoch 6 a gain of 1.5 produced a 26.340 s
finish on Radeon 890M. These results describe tuning on one track. Repeating
a deterministic run checks reproducibility, not robustness to new starts,
rendering changes or other maps.

### Testing robustness and transfer

Freeze the A01 Exchange weights, steering gain and 100 ms reaction delay.
For each trial create a fresh world, CNN history, steering accumulator and
keyboard queue. Trial zero uses the original spawn. For the remaining trials
draw a uniform lateral offset from −0.75 to 0.75 m and a forward speed
from 0 to 5 m/s in the car's local frame. Larger offsets can intersect the
start structure. The perturbation changes body position and linear velocity
at tick zero, with the original orientation and wheel state. This tests small
disturbances. It does not simulate a fully settled rolling start.

Compare the same starts on the training track and on two unseen maps.
Campaign replays on the latter validate the simulator only. No A02 or A03
examples enter training. Use a separate camera test to distinguish sensitivity
to image geometry from changes in driving conditions.

| Map and policy view | Standard finish | Random starts reaching first gate | Random starts finishing | Median of finishes |
| --- | ---: | ---: | ---: | ---: |
| A01 elevated | 26.340 s | 14/16 | 5/16 | 34.480 s |
| A02 elevated | DNF | 0/16 | 0/16 | — |
| A03 elevated | 33.620 s | 16/16 | 15/16 | 28.490 s |
| A01 chase | DNF | 0/8 | 0/8 | — |

These Radeon 890M results use eight draws per seed (42 and 12345 for
elevated, 42 for chase). Medians exclude trial zero and timeouts. Twelve
randomized A01 runs reached the second checkpoint, so many failures occurred
late in the lap. A03 demonstrates some transfer. A02 includes dirt and the
CNN uses a fixed asphalt filter. The standard A02 recording shows a collision
with a barrier before the checkpoint. A controlled comparison would be needed
to attribute the failure to surface recognition. Keep these runs as evaluation
data and reserve new maps and seeds for testing if training changes.

### Three-map imitation

Combine the original A01 corpus with 53 digital TMNF Exchange runs apiece
on [A02](../crates/trackmania/smoke/a02-tmx.txt) (15.710–23.970 s) and
[A03](../crates/trackmania/smoke/a03-tmx.txt) (18.470–57.360 s). Sample
across leaderboard ranks and oversample the slower end. Verify every
original lap against its splits and finish before using it. Apply the A01
validation split independently on each map. Keep A04-Acrobatic and A05-Race
out of the dataset. Their campaign ghosts test the simulator.

Use seeds 101, 102 and 103 in map order. Draw one lateral offset within
±0.30 m and a forward speed in 0–0.50 m/s per training lap. Replay the
same keys from that state. Allow up to 500 ms extra with the final mask held
to detect a late finish. Stop labels at the earlier of the recording end and
the simulated finish, with the usual 100 ms lookahead. If the keys fail to
finish, use the original trajectory. This favours perturbations that need
little correction. It supplies no demonstration of recovery from a mistake.

Keep the camera fixed throughout each lap. Use pitch slopes 0.70, 0.74
or 0.78 (35.0°, 36.5° or 38.0° down), keeping position and field of view
fixed. The three views contributed 66, 57 and 40 training laps respectively.
Validation uses standard starts and the middle view.

| Map | Training laps | Perturbed starts kept | Training frames | Validation frames |
| --- | ---: | ---: | ---: | ---: |
| A01 | 73 | 8 | 99,106 | 26,606 |
| A02 | 45 | 8 | 37,899 | 10,346 |
| A03 | 45 | 15 | 42,991 | 13,301 |

Train the shared CNN from scratch with the A01 architecture, neutral
strategy, six epochs and steering gain 1.5. Use the final epoch for all
drives. The policy receives no track ID or spawn parameters.

On 50,253 validation frames the final model matched 77.0% of key masks
and 50.1% on steering frames. Validation cross entropy was lowest at epoch
two (0.865 versus 0.942 at epoch six). Training cross entropy ended at
0.470, suggesting some overfitting. These metrics measure imitation on
the three known tracks.

The following Radeon 890M runs use the same 16 random starts per map as
the A01 experiment (eight per seed, 42 and 12345). Each camera column
shows one standard start. Random starts use the middle pitch only.

| Map | 35° | 36.5° | 38° | Random starts finishing | Median of finishes |
| --- | ---: | ---: | ---: | ---: | ---: |
| A01 | DNF | DNF | DNF | 1/16 | 27.780 s |
| A02 | DNF | DNF | 16.500 s | 4/16 | 20.355 s |
| A03 | 25.590 s | 24.470 s | 23.350 s | 16/16 | 23.435 s |
| A04 | DNF | DNF | DNF | 0/16 | — |
| A05 | DNF | DNF | DNF | 0/16 | — |

The original A01 model also timed out on both unseen tracks for the
standard and 16 random starts at the middle pitch. The shared model
reached A05's first checkpoint once and never reached its second. A04
has no intermediate checkpoint. In the standard recordings the car left
the A04 platform and ran into a barrier on A05. On familiar tracks, A02
and A03 finish rates improved while A01 fell from five finishes to one.
The data mix and augmentations changed together, so these runs cannot
isolate their individual effects.

### Balanced campaign experiment

Use A01–A07 and A10–A12 for training. Reserve A13–A15 for evaluation.
The [fixture guide](../crates/trackmania/smoke/A01.md#transfer-fixtures)
explains why A08 and A09 are excluded. Use only the four bundled keyboard
ghosts per map. Reserve ghost 2 for validation. Rotate the three pitches
among the other ghosts so each map contributes one lap at each pitch.
Keep the same start perturbation and finish check as in the three-map
experiment. Seven of 30 training laps retained a perturbed start.

Build visual history before sampling. Each epoch, sample 1,082 frames
without replacement per map, the size of the smallest training set (A04).
Include their mirrors and shuffle. Train for six epochs from scratch.
This gives every track equal weight while limiting reuse on longer maps.
Keep the 100 ms reaction delay, neutral strategy and steering gain 1.5.

Compare the two frozen models on the middle view using the standard start
and four random starts per map (seed 2026). Use the same held-out campaign
ghosts on the ten training tracks for both offline scores.

| Model | Exact keys | Exact on turns | Finishes on pool maps | Finishes on A13–A15 |
| --- | ---: | ---: | ---: | ---: |
| Three-map | 62.5% | 19.8% | 8/50 | 0/15 |
| Ten-map | 64.1% | 19.2% | 1/50 | 1/15 |

On Radeon 890M the ten-map model finished A03 once in 22.870 s and A13
from the standard start in 54.130 s. It reached A13's checkpoint four
times. The three-map model finished A01 twice, A03 five times and A10
once. A single A13 finish is weak evidence of transfer. The reduced
training budget, removal of Exchange laps and change of tracks all affect
this comparison. Keep the three-map checkpoint as a baseline.

Only 384 of 33,325 original training frames combined braking and steering.
These are candidates for review, not verified drift labels. Collect
controlled entries, recoveries and exits before testing drift requests
from System Two.

### Manoeuvre conditioning experiment

Add five [TMNF Exchange keyboard laps per training map](../crates/trackmania/smoke/intent-tmx.txt)
to the four campaign demonstrations. Reuse the local Exchange corpus for
A01–A03, favouring runs with simultaneous braking and steering. Sample
leaderboard ranks for the other maps, including [A07](https://tmnf.exchange/trackshow/2251)
where several players brake into fast turns. Exclude analogue steering.
Verify every original split and finish in TMNF-C. Reserve the third
Exchange lap and ghost 2 per map. This gives 70 training laps and 20
validation laps. Keep A13–A15 outside both splits.

Use the same pitch rotation and start checks as the balanced experiment.
Eleven training laps retained perturbed starts. Infer goals from the actual
trajectory used to render each example. For a frame at time t, the keys
and pose used for labelling are from t + 100 ms. The CNN gets the current
image, its visual history and a coarse request. Only the offline labeller
can see the future trajectory and keys.

Group targets into non-overlapping 600 ms windows. Use the following
heuristic in the horizontal plane, with positive heading change to the right.

- A final fragment shorter than 300 ms gets no request.
- A net heading change under 9° in magnitude means straight. Otherwise
  its sign selects left or right.
- Flag a possible drift when the window also contains at least three
  20 ms samples braking and steering into the turn, and six consecutive
  samples with forward speed at least 25 m/s and outward slip of 6–40°.
  Estimate slip from the angle between car heading and travel direction.

Twelve TMX laps contributed 23 candidate windows. Across both sources
there were 29 in training and five in validation. All five validation
windows were right turns, four from the same A07 replay. Adjacent windows
can cover the same slide. The rule can mistake a crash or airborne rotation
for a drift and miss a slide without braking. It estimates demonstrated
behaviour. It cannot recover a driver's private intent or prove tyre slip.

Use four blocks of 16 entries at the start of the strategy vector for
straight, left, right and drift. Set active blocks to one. A drift also
activates its direction. Mirror the direction with the image and keys.
Keep all unused values zero. Drop requests on 40% of training examples
to preserve the neutral fallback. Train for six epochs with 2,230 frames
per map per epoch before mirroring. Use identical batches for the control.

| Validation input | Exact keys | Exact on steering frames |
| --- | ---: | ---: |
| Control model, neutral | 65.6% | 19.4% |
| Conditioned model, neutral | 65.1% | 16.4% |
| Conditioned model, inferred request | 69.7% | 45.2% |
| Conditioned model, reversed direction | 58.4% | 3.8% |
| Conditioned model, drift flag removed | 69.7% | 45.0% |

These are offline diagnostics on 20,314 frames. The inferred requests
encode future outcomes, including evidence from the brake targets.
On the 150 candidate drift frames, removing only the drift flag reduced
mean predicted brake probability from 43.8% to 6.2%. This tests response
to the request. It cannot score a planner or establish drift proficiency.

With no live requests, both models finished 5/50 runs on training maps
(standard plus four random starts, seed 2026). On the three unseen maps
the conditioned model finished A14 once in 42.570 s, versus no finishes
for the control across 15 trials. These small counts give little evidence
of an autonomous advantage.

On A03 a manual request at 3,000 ms affected keys from 3,100 to 3,700 ms.
The standard right-turn run finished in 23.480 s with no braking in that
interval. Drift-right added 180 ms of braking and finished in 28.660 s.
Neutral timed out. Across the standard start and eight random starts
(seed 73), neutral finished 7/9, left and right each 4/9, drift-left 1/9
and drift-right 2/9. A fixed time can hit a different part of the bend
after a start change. An A07 probe at 4,000 ms also failed for every
request tested. System Two still needs to learn timing from the player's
observations and practice. Keep these retrospective labels out of live play.

### Learned manoeuvre embeddings

Keep the five manoeuvre names and retrospective labels from the conditioning
experiment. Give each active request its own trainable 256-value row. The
neutral vector stays zero so silence and dropped requests remain identical.
Initialise entries from a normal distribution with standard deviation 0.25
using an independent seed of 101. This gives an initial root mean square
row norm of four, matching the fixed straight and ordinary turn vectors.

At the same point after the convolution, concatenate the selected row with
the visual features. Accumulate the loss gradient from every occurrence of
a request and update the table alongside the CNN with Adam. The embedding
has no ReLU. Negative entries can learn. For the mirrored view, swap the
request ID before lookup. The driver still has the same 100 ms delay.
This learns how to represent a given instruction. Learning which meanings
to communicate and when to send them remains a separate experiment.

Use the same 70 training laps, 20 validation laps, balanced frame sampling,
40% request dropout, steering gain and six epochs for both models. Vary
CNN initialisation and sample order together across seeds 42–45, keeping
dropout and embedding initialisation seeds fixed. Average the final epoch
metrics over the four paired runs.

| Validation measure | Fixed | Learned |
| --- | ---: | ---: |
| Exact keys with inferred requests | 69.67% | 69.53% |
| Exact on steering frames with inferred requests | 43.27% | 43.98% |
| Cross entropy per frame with inferred requests | 1.023 | 1.030 |
| Exact keys with neutral input | 65.17% | 64.98% |
| Exact on steering frames with neutral input | 18.37% | 18.33% |

Learned embeddings improved the steering score in three pairs and lost
in one. The small difference and mixed metrics give no clear overall
winner. These inferred requests use future motion. They measure imitation
given guidance and cannot establish planning ability.

Compare seed 42 in the simulator using the same starts as the fixed-vector
experiment. With no requests both drivers finished 6/65 trials. The fixed
model finished 5/50 on training maps and 1/15 on unseen maps. The learned
model finished 6/50 and 0/15 respectively.

| A03 request at 3 s for 600 ms | Fixed finishes | Learned finishes |
| --- | ---: | ---: |
| Neutral | 7/9 | 7/9 |
| Left | 4/9 | 3/9 |
| Right | 4/9 | 7/9 |
| Drift left | 1/9 | 5/9 |
| Drift right | 2/9 | 7/9 |

On the standard A03 start, drift-right produced 180 ms of braking with
fixed vectors and 80 ms with learned vectors. Both ordinary right requests
produced zero braking in the same delivery interval. The different policies
can already have different approaches before the request. Finishing after
a request does not establish that a controlled drift occurred. Test more
bends and training seeds before choosing a default representation.

### Discovered manoeuvre vocabulary

Can the keyboard imitation loss teach a demonstration encoder which
distinctions are useful to System One? Give it one of five discrete messages
per non-overlapping 600 ms window. That allows at most log₂(5) ≈ 2.32 bits
per full window, or 3.87 bits/s. Restart at each lap, encode a final partial
window of at least 300 ms and leave shorter tails silent.

The offline encoder sees motion at key delivery, starting 100 ms after
observation. Divide each window into thirds. In each third, measure heading
change, mean signed angle between travel and heading, and planar speed
change. Divide by 6°, 5° and 3 m/s respectively and clip to ±4. The encoder
receives no keys, map identity or named labels. A 9 → 32 → 5 network with
tanh hidden units averages its logits with the reflected prediction after
swapping slots 2 ↔ 3 and 4 ↔ 5. This imposes one symmetric slot and two
paired slots. Which motion each slot represents is learned.

Only the winning ID reaches the embedding lookup. The backward pass uses
a straight-through softmax gradient to train the encoder jointly with the
five 256-value embeddings and CNN. Keep the same 40% training dropout to
a fixed zero vector, mirrored batches, map balancing, six epochs and delay
as the named embedding experiment. The encoder sees future motion, so its
messages measure how useful guidance can be. The live driver has no access
to this encoder. System Two has yet to learn when to issue a message.

#### What the messages do

These are means across 679 held-out windows for seed 42. Positive heading
change means right. Interpretations come from the observed motion and keys.

| Token | Windows | Heading change | Speed change | Typical behaviour |
| --- | ---: | ---: | ---: | --- |
| 1 | 28 | −5.1° | −12.8 m/s | Rapid speed loss, throttle held only 55% of the time |
| 2 | 213 | +3.7° | +4.5 m/s | Accelerating, mostly straight with a right bias |
| 3 | 262 | −6.0° | +3.4 m/s | Accelerating, mostly straight with a left bias |
| 4 | 85 | +23.4° | −1.6 m/s | Strong right turn, right held 72% of the time |
| 5 | 91 | −25.2° | −1.9 m/s | Strong left turn, left held 68% of the time |

Holding all 20,314 validation observations fixed and forcing each ID
separately changes mean predicted right-key probability from 16.9% for
token 2 to 50.5% for 4. Left rises from 19.2% for 3 to 54.5% for 5.
Token 1 reduces predicted throttle from 94.8% under silence to 81.0%.
Swapping the paired IDs on the encoded demonstrations drops exact key
agreement on steering frames from 42.4% to 4.7%. Silence scores 14.9%.

Seed 45 found a similar grouping. Seeds 43 and 44 used slot 1 for straight
acceleration and split turning and higher-slip motion across the pairs.
Speed loss can include impacts and large slip can include spins. There is
no clear dedicated drift command. Keep any planner or interpreter paired
with the checkpoint whose messages it learned.

#### Matched comparison

Average over seeds 42–45 using the same 70 training and 20 validation laps
on ten maps. Exact requires matching all four keys. Steering restricts that
metric to frames with demonstrated steering. BCE sums binary cross entropy
over keys and averages over frames. Each guided score uses its own replay
labelling method.

| Vocabulary / vectors | Guided exact | Guided steering | Guided BCE ↓ | Silent exact | Silent steering |
| --- | ---: | ---: | ---: | ---: | ---: |
| Named / fixed | 69.67% | 43.27% | 1.023 | 65.17% | 18.37% |
| Named / learned | 69.53% | 43.98% | 1.030 | 64.98% | 18.33% |
| Discovered / learned | 69.94% | 43.91% | 0.942 | 64.89% | 17.41% |

Guided BCE improved against both baselines on every seed. Exact steering
agreement was close and silent steering was weaker on average.

With seed 42, silence and the same five starts per map, the new policy
finished 7/65 runs (four A03 and three A10). Both named policies finished
6/65. On unseen A13–A15 the three scores were 0/15 discovered, 0/15 named
with learned vectors and 1/15 named with fixed vectors. On A03 with start
seed 73, a 600 ms pulse at 3 s gave 5, 7, 4, 6 and 4 finishes out of nine
for tokens 1–5 respectively. Silence gave 7/9. These trials show no clear
driving advantage. A next test would freeze the vocabulary and teach a
planner to predict messages from past observations and practice alone.

### Vocabulary size sweep

How many IDs does the encoder actually choose when it can assign either
direction to any slot? Train 5, 16, 32, 64 and 128 slots at seeds 42–45.
Keep the same 70 training laps, 20 held-out laps, six epochs, sampling,
message dropout, keyboard loss and 100 ms reaction delay. Each full
window still gets a single ID for 600 ms. Only the encoder output layer
and embedding table grow with the vocabulary. There is no usage reward.

Mirrored training examples have reflected heading change and slip, along
with flipped images and keys. The encoder chooses the ID independently.
Neither the encoder nor the driver averages mirrored predictions. This
also changes inference relative to the paired five-token experiment, so
use the independent five-token model as the baseline for this sweep.

#### How many messages are used?

Count one vote per non-silent window on original laps after training.
Each run has 679 validation windows. An ID is common if it appears in at
least 1% of them (seven windows). Effective size is 2 raised to the
Shannon entropy in bits of the ID frequencies. It gives the number of
equally frequent IDs with the same entropy. Compute each statistic per
checkpoint before averaging over four seeds.

| Slots | Used on training laps | Used on validation laps | Common | Effective | Most frequent share |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 5.00 | 5.00 | 5.00 | 3.69 | 50.1% |
| 16 | 14.00 | 13.75 | 10.75 | 5.80 | 46.3% |
| 32 | 20.00 | 18.75 | 13.00 | 7.10 | 44.1% |
| 64 | 26.00 | 22.25 | 13.75 | 8.53 | 39.0% |
| 128 | 31.75 | 26.50 | 13.50 | 9.13 | 37.5% |

The 128-slot models used 25–30 IDs on held-out laps. Adding slots above
32 mostly added rare IDs and spread usage across the frequent ones.
Unused slots could reflect the limited replay pool, training budget or
optimisation dynamics. These counts cannot establish a minimum vocabulary
for driving.

#### Exposure from a few examples

With the encoder frozen, choose three of the 20 validation laps and
collect all IDs seen in them. For each window on a remaining lap, check
whether its ID appeared in the three examples. Pool these windows across
all 1,140 possible subsets and average the resulting coverage over seeds.

| Slots | Mean IDs in three laps | Coverage of remaining windows |
| ---: | ---: | ---: |
| 5 | 4.91 | 99.5% |
| 16 | 10.23 | 95.1% |
| 32 | 12.65 | 93.5% |
| 64 | 13.82 | 92.7% |
| 128 | 15.18 | 91.6% |

The frequent messages recur quickly. Rare events such as reversing are
easy to miss. The analysis uses an encoder trained on all 70 training
laps, so it measures exposure only. A test of learning from three
examples must also limit encoder training to those examples and track
what the agent subsequently learns from its own attempts.

#### What distinctions emerged?

For the 64-slot model at seed 42, compare the motion within each ID's
windows with System One's responses when forced to use that ID on all
20,314 validation frames. The last two columns are mean predicted key
probabilities on identical images. Positive heading changes mean right.

| ID | Windows | Maps | Mean turn | Speed change | Interpretation | Forced left | Forced right |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 64 | 238 | 10 | +0.8° | +5.1 m/s | Straight acceleration | 5% | 7% |
| 41 | 50 | 10 | −5.7° | +4.8 m/s | Gentle left | 18% | 4% |
| 56 | 106 | 9 | −19.8° | +3.4 m/s | Accelerating left | 45% | 1% |
| 6 | 42 | 8 | −37.8° | −7.5 m/s | Sharp left with substantial slip | 62% | 4% |
| 62 | 71 | 10 | +21.0° | +4.6 m/s | Accelerating right | 1% | 41% |
| 63 | 38 | 7 | +27.0° | −5.8 m/s | Slower right with less throttle | 3% | 67% |
| 7 | 18 | 8 | +0.8° | −8.8 m/s | Losing speed on a straight | 7% | 7% |
| 17 | 19 | 6 | −8.0° | −2.5 m/s | Possible steering correction | 17% | 21% |

Left/right pairs partly emerged without a rule tying the IDs together.
Reflecting each motion window and running the same encoder again sends
97 of 106 ID 56 windows to ID 62. In the other direction, 65 of 71 go
to ID 56. For the sharper pair, 35 of 42 ID 6 windows become ID 63 and
31 of 38 go the other way. Gentle left is asymmetric. Of 50 ID 41
windows, 47 become ID 64, the most common straight acceleration ID.

ID 17 contains nine windows where the dominant steering key opposed
the direction of rotation, spread across six maps. This could include
countersteering or preparation for another turn. ID 6 has mean absolute
slip of 24.9°, which can also occur during loss of control. Neither
pattern establishes that the driver can initiate and recover a drift.

ID 58 covers eight consecutive windows from one A02 validation lap.
Travel points about 172° away from the car's heading and the human holds
the brake throughout, consistent with reversing. The 128-slot model at
the same seed assigns exactly those windows to ID 93. A repeated sequence
in a single lap is weak evidence for a reusable command.

#### Does the extra capacity help?

Use exact agreement on all four keys and the same metric restricted to
frames with steering. For the shuffled control, permute the validation
windows' messages once with seed 77, preserving the frequency of each
ID and leaving short silent tails alone.

| Slots | Guided exact | Guided steering | Guided BCE ↓ | Shuffled steering | Silent steering |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 68.96% | 47.20% | 0.961 | 17.38% | 18.31% |
| 16 | 70.42% | 46.47% | 0.904 | 16.33% | 17.40% |
| 32 | 70.87% | 47.34% | 0.879 | 16.15% | 17.51% |
| 64 | 71.34% | 47.72% | 0.868 | 16.22% | 17.87% |
| 128 | 71.09% | 47.83% | 0.867 | 16.69% | 18.14% |

The guided policies depend heavily on messages inferred with hindsight.
The improvement from 64 to 128 slots is small relative to variation
between training seeds. For a planner experiment, compare 32 and 64
slots on how well System Two can predict useful requests from past
observations and improve lap outcomes within a fixed practice budget.

In the simulator, use seed 42 with no messages, one standard start and
four matched random starts per map (seed 2026). In order of increasing
vocabulary size, the policies finished 5, 5, 4, 6 and 4 of 65 trials.
Every finish was on A03 or A10. Each scored 0/15 on unseen A13–A15.
This tests driving in silence. It gives little evidence for choosing
a vocabulary size and leaves the value of a learned planner open.

### Predicting messages with System Two

Can a planner infer the next 64-slot request from the same screen history
available during driving? Freeze the seed 42 System One model, token table
and demonstration encoder. The planner learns to predict one ID ahead.
This is a first test of delayed guidance. It has no route memory or
reinforcement learning yet.

Every 600 ms, take the current 40 × 20 road mask and masks from 300 and
600 ms earlier. Repeat the initial mask for missing history. Flatten the
three masks and use a 2,400 → 64 → 64 network with a ReLU hidden layer
and categorical cross entropy. Train for 20 epochs using Adam at 0.001
with batches of 64, including mirrored images labelled by the encoder on
reflected motion. Use the same 70 training and 20 validation laps as the
vocabulary sweep. There are 2,256 eligible training windows before
reflection and 659 validation windows. Omit the initial window and
unlabelled final fragments shorter than 300 ms from token scoring.

At 0 ms, System One starts silent and System Two predicts the message for
600–1,200 ms. At 600 ms the planner publishes that ID and starts the next
prediction. System One first applies keys influenced by the message at
700 ms. Each lap resets the snapshots, pending ID and published ID.
The planner uses no poses, map identity, human keys or future observations
at inference. Replay motion supplies the offline targets only. In both
replay key evaluation and live driving the planner keeps publishing on
schedule even if the lap ends partway through the last window.

#### Held-out demonstrations

Across planner seeds 42–45, top-one accuracy averaged 41.73% (39.30–42.94%).
Always choosing the most frequent training ID, 64, scored 33.38%. The
planner recognised 68% of ID 64 windows but only 29% of the remaining
windows. Recall was 48% and 50% for accelerating left and right (56 and
62), and 21% and 12% for sharper left and right (6 and 63).

Compare predictions on all 20,314 held-out frames. Exact requires all four
keys to match. Steering restricts that score to frames with demonstrated
steering. False steering counts frames where the model predicted either
direction when the demonstrator held neither. These measures threshold
raw key probabilities at 0.5 before live steering tap conversion.

| Guidance | Exact | Steering | False steering ↓ | Key BCE ↓ |
| --- | ---: | ---: | ---: | ---: |
| System One alone | 64.61% | 16.30% | 3.88% | 1.237 |
| Constant ID 64 after startup | 62.62% | 3.30% | 0.20% | 1.780 |
| System Two, four-seed mean | 62.96% | 31.24% | 15.53% | 1.572 |

The planner improves agreement during turns but asks for too much
steering elsewhere. To test whether selective guidance helps, train a
silence decision on training laps and compare with continuous requests
under the same planning and motor delays.

#### Matched live driving

Run planner seed 42 against the identical frozen driver with silence on
one standard and four random starts per map (start seed 2026, elevated
camera, 60 s limit). The solo driver finished 6/65, three on A03 and
three on A10. With System Two it finished 3/65, all on A03. Only one
start finished in both conditions. Two finishes were unique to the
planner and five were unique to the solo driver. Both scored 0/15 on
unseen A13–A15. With one live planner seed and few finishes, these
results favour keeping the planner experimental.

### Working memory and learned silence

Keep System One and its independent 64-slot vocabulary frozen at seed 42.
At each 600 ms decision, give the planner the same three road masks as
the MLP. Project them to 64 values and append one position to a causal
transformer. Its two blocks each have four 16-dimensional attention
heads and a 128-unit ReLU feed-forward layer, with residual connections
and root mean square normalisation. Subtract 0.02, 0.08, 0.25 or 1.0 per
position of age from attention scores in the respective heads. This gives
each head a different preference for recent observations.

The Rust driver caches keys and values from all decisions in the current
lap (at most 100 positions in a 60 s run). It clears the cache on restart
and keeps updating it during silence. At load time, check five consecutive
predictions and their estimated gains against the Python trainer. The
planner still waits 600 ms to publish and the driver still takes 100 ms
to apply keys. Only the screen history reaches the planner at runtime.

Train on the same 70 demonstration laps and their reflections for 20 epochs
with batches of eight sequences, Adam at 0.0005 and categorical loss on
the next window's teacher ID. Mask future positions and ignore padding and
unlabelled tails in the loss. No validation lap supplies a training target.

#### Learning when to speak

The planner proposes its most likely ID. To learn the value of sending it,
divide the training laps into two groups by alternating lap index. Train
an auxiliary transformer on each half with its reflections and use it to
propose messages on the other half. This avoids using a proposer's own
training predictions to decide when to speak.

On each original training window, compare the frozen driver's mean key
loss under the proposal and under silence on identical replay frames.
The target gain is silent loss minus proposed loss. Fit ridge regression
with unit penalty to the probabilities, a one-hot proposal, its confidence
in the proposed slot and an intercept. Send the proposal only for positive
predicted gain. Otherwise publish the zero vector for the entire window,
replacing any earlier request. This estimates imitation benefit on human
trajectories. It has no reward for finishing a lap.

#### Replay comparison

Average over planner seeds 42–45 on the same 659 labelled decisions and
20,314 frames as the MLP. The token score measures the proposal before
the silence decision. Steering and false steering use the definitions
from the MLP experiment.

| Planner | Token accuracy | Exact keys | Steering | False steering ↓ | Key BCE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| System One alone | — | 64.61% | 16.30% | 3.88% | 1.237 |
| MLP | 41.73% | 62.96% | 31.24% | 15.53% | 1.572 |
| Transformer | 41.46% | 63.42% | 31.41% | 14.50% | 1.571 |
| Transformer with silence | 41.46% | 64.58% | 19.41% | 5.73% | 1.249 |
| Transformer with memory reset at each decision | 28.95% | 57.79% | 18.27% | 15.42% | 1.699 |

Removing earlier positions from the trained transformer changed 52.5%
of its proposals. It uses working memory, though it scored similarly to
the MLP trained for short histories. The reset test changes the context
at inference only.

The silence rule suppressed 89.83% of proposals. It reduced false steering
at the cost of much of the improvement during turns. Across the four
seeds it suppressed all 389 proposals for ID 62 and all 74 for ID 63,
the two main right-turn messages. It passed 67 of 434 for ID 56 and
63 of 92 for ID 6, both associated with left turns. This asymmetry is a
reason to examine the learned rule before relying on it for driving.

#### Matched driving comparison

Run both transformer modes with planner seed 42 on the same 13 maps
and five starts per map as the MLP test. Reuse the recorded solo and MLP
results after checking the frozen driver weights and all start parameters.
Both transformer modes share a checkpoint and differ only in whether
the predicted gain can veto a request.

| Planner | A03 | A10 | Unseen A13–A15 | Total finishes |
| --- | ---: | ---: | ---: | ---: |
| System One alone | 3/5 | 3/5 | 0/15 | 6/65 |
| MLP | 3/5 | 0/5 | 0/15 | 3/65 |
| Transformer | 2/5 | 0/5 | 0/15 | 2/65 |
| Transformer with silence | 1/5 | 1/5 | 0/15 | 2/65 |

The two transformer modes finished different starts. Neither improved
the finish count over the solo driver. This is one live seed with few
finishes. A follow-up could use paired practice runs to train the
decision to speak against route progress and recovery instead of replay
key loss, while checking for directional bias.

### Continuous influence

Can System Two make a proposal every window and let System One use a
fraction of it? Freeze the seed 42 causal transformer, the 64-token
teacher's assignments and the embedding table. Disable the learned
silence decision. Retrain only the System One CNN and dense layers from
scratch on the same 70 training laps, including their reflected examples.
Use six map-balanced epochs, Adam, the existing key loss and driver
seeds 42–45. Training uses teacher requests. Evaluation uses the causal
planner, with 600 ms publication delay and 100 ms motor delay.

For each training frame with a teacher message, draw the strength
independently. Use zero with probability 40%, full strength with
probability 20% and a uniform value between zero and one otherwise.
Keep the demonstrated keyboard target at every strength. A separate
binary control uses the same initial weights, batches and dropout masks
but sends all surviving requests at full strength. Both conditions
leave the zero row and every learned embedding unchanged.

#### Where to apply influence

Let `z(x, e)` be the four raw key logits for screen history `x` and
embedding `e`. For each fixed influence α, compare two ways of combining
the same visual features and the same published token.

- **Embedding scaling** computes `z(x, αe)`. Scaling changes which hidden
  units are active after the ReLU.
- **Logit blending** computes `(1 − α) z(x, 0) + α z(x, e)`. Run the
  dense layers twice, sharing one convolution and one history update.

Both then apply the same sigmoid and live steering tap conversion. The
endpoints coincide. At 0% the live driver skips planning and uses silence.
At 100% it always uses the published token. The influence setting stays
fixed for a whole lap. It is a multiplier on the learned vectors, whose
lengths can differ. No confidence prediction is trained here.

#### Matched replay frames

Average each metric over four retrained drivers on 20,314 held-out
frames. The frozen planner sees the same screen sequence in every
condition. Exact requires agreement on all four keys. Steering restricts
that score to frames with a human steering input. False steering counts
predicted steering on frames with neither direction held. Key BCE is
the sum of binary cross entropies per frame.

| Method | Influence | Exact | Steering | False steering ↓ | Key BCE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Solo | 0% | 64.00% | 18.83% | 6.25% | 1.209 |
| Embedding | 10% | 65.08% | 21.69% | 6.22% | 1.200 |
| Logits | 10% | 64.61% | 18.59% | 5.23% | 1.212 |
| Embedding | 25% | 65.30% | 27.58% | 9.21% | 1.251 |
| Logits | 25% | 65.08% | 18.84% | 4.67% | 1.248 |
| Embedding | 50% | 64.52% | 29.96% | 11.92% | 1.399 |
| Logits | 50% | 65.27% | 21.89% | 6.09% | 1.367 |
| Embedding | 75% | 63.69% | 30.40% | 13.54% | 1.569 |
| Logits | 75% | 64.66% | 27.40% | 10.26% | 1.539 |
| Full | 100% | 63.06% | 30.53% | 14.69% | 1.750 |

With 25% embedding scaling, training on variable magnitudes raised
steering-frame agreement from the binary control's 20.35% to 27.58% and
false steering from 5.55% to 9.21%. The highest exact scores across
settings were close (65.25% binary and 65.30% variable). Training with
weak requests can teach the driver to respond strongly even to a small
vector. Blending provides linear control of logits, while probabilities
and keyboard decisions still vary nonlinearly.

#### Matched driving and fresh starts

Use the variable-strength driver at seed 42 on one standard and four
random starts per map (start seed 2026, elevated camera). Every setting
uses the same 65 starts. The 0% comparison is the same retrained CNN
driving alone. Once trajectories diverge, the frozen transformer sees
different screens and can choose different requests on subsequent turns.

| Influence | Embedding finishes | Logit finishes |
| ---: | ---: | ---: |
| 0% | 3/65 | 3/65 |
| 10% | 4/65 | 4/65 |
| 25% | 5/65 | 7/65 |
| 50% | 3/65 | 5/65 |
| 75% | 1/65 | 5/65 |
| 100% | 1/65 | 1/65 |

All finishes were on A03 and A10. At 25% logit blending the driver
finished five starts missed by solo and lost one solo finish. The
earlier 64-slot driver finished 6/65 alone. Part of the apparent headroom
comes from the weaker solo performance of the retrained checkpoint.
All settings scored 0/15 on unseen maps.

Both 25% methods finished all five A03 starts while solo finished two.
To check that result, repeat just these conditions on 20 fresh random
A03 starts (seed 73191, exclude the standard start). Solo finished 18/20
and each method finished 16/20. Both gained two finishes and lost four.
On the 14 starts each shared with solo, embedding scaling averaged
1.881 s slower and logit blending averaged 0.039 s faster than solo.
Those time comparisons exclude failures. The fresh starts do not
confirm a finish advantage. Test additional maps and driver seeds before
adopting a default strength.

### Learning influence through practice

Freeze the variable-strength System One driver and the 64-token causal
transformer at seed 42. Give System Two a small policy that chooses how
strongly each proposed manoeuvre should affect the action logits. This
is a first reinforcement learning experiment with episodic rewards and
policy search. Only the influence policy learns during practice.

#### Decisions and timing

At each decision the policy receives the transformer's 64 probabilities
and its confidence (twice the largest probability minus one). Apply a
linear function with a bias, a sigmoid and rounding to a whole percentage.
The initial bias is log(1/3) and the remaining weights start at zero,
so the first unperturbed policy always selects 25%. Publish the token
and percentage together after 600 ms. Blend the solo and conditioned
logits at this strength until the next publication. System One still has
its 100 ms motor delay. Each restart clears pending requests and memory.

Neither the map nor the simulator state is a policy input. Practice uses
ordinary starts, the same renderer, delayed controls and the same 60 s
timeout. There are no saved-state branches. The policy cannot inspect
the reward or the route during a race.

#### Practice reward

For each training map, the evaluator measures distance along one existing
training ghost's path. It matches the car to a nearby point within 20 m
and keeps the furthest progress reached. Limit the forward search along
the route to twice the displacement from the last match plus 3 m. This
lets a car rejoin after a wide line and limits shortcuts across nearby
sections. The resulting fraction is an approximation. It can miss a
different line or reach one even if the car misses the finish gate.

Score a run with the following terms.

- Route fraction from 0 to 1, set to 1 on an official finish.
- 0.25 per accepted intermediate checkpoint.
- Only on an official finish, 2 minus elapsed time divided by 60 seconds.

No new human key labels enter this stage. The scoring rule still depends
on a reference path for each training map.

#### Policy search

Use 12 batches of ten pairs. For each training map in a batch, draw a
fresh starting offset and speed, then two policies displaced by plus and
minus 0.45 times the same standard Gaussian vector. Run both from the
same start. For each pair multiply the vector by the reward difference
(positive perturbation minus negative). Add 0.3 times the mean of these
products to the policy weights, divided by the larger of 0.1 and the
root mean square difference across the batch. Use random seed 31337
and evaluate the final weights without exploration. This assigns credit
to the whole episode. It does not identify which decision caused a crash.

#### Results

The 240 exploratory attempts produced 22 finishes (18 A03, two A10,
one A02 and one A12). Repeating the A02 and A12 attempts with the same
perturbations and starts reproduced both finishes. Those results belong
to exploratory policies. Average exploratory reward fell from 0.593 in
the first three batches to 0.503 in the last three. Both the perturbations
and starting conditions vary between batches.

Compare the final policy with the same solo driver and fixed 25% blend.
Use five fresh randomized starts per map (seed 90210, excluding the
standard spawn) and report the original influence sweep separately.
The original set reuses its recorded baseline runs. Checkpoint totals
exclude finishes and count each accepted intermediate gate.

| Starts | Policy | Checkpoints | Finishes |
| --- | --- | ---: | ---: |
| Fresh | Solo | 12 | 6/65 |
| Fresh | Fixed 25% | 14 | 3/65 |
| Fresh | Adaptive | 12 | 4/65 |
| Original | Solo | 16 | 3/65 |
| Original | Fixed 25% | 15 | 7/65 |
| Original | Adaptive | 16 | 3/65 |

On fresh starts the adaptive policy gained two finishes over fixed
blending and lost one. On original starts it lost four and gained none.
All adaptive finishes were on A03. All three policies scored 0/15 on
unseen A13–A15 in each set.

Across 6,205 published messages on fresh starts, the mean influence was
25.49% with a range of 17–53%. ID 62 (accelerating right) averaged
31.1% and ID 6 (sharp left) averaged 20.5%. Longer attempts contribute
more messages, including time spent stuck. The policy varies its
influence, but one training seed and these finish counts give no clear
driving advantage. A next test could assign credit over shorter windows
and measure recovery after leaving the route.

### Internalising successful System Two actions

Can a fast reflex emerge by imitating slower, deliberate play? Give the
keyboard to one policy for a whole run. This lets us test whether System
One can later repeat a skill without a plan, even when nobody has shown
it a human replay. The two policies share the visual representation and
key interface. Each starts with independent randomly initialised weights.

1. **Teach System Two to drive.** Train a causal transformer on the 70
   training demonstrations from the manoeuvre split, including mirrored
   views (20 epochs, seed 42). Every 600 ms it sees the current 40 × 20
   road mask and masks from 300 and 600 ms ago. Attention retains earlier
   decisions within this attempt. Replace token selection with 15 sets of
   four key logits covering the next plan. Mask the four spare outputs
   and incomplete tails. Each 40 ms slot minimises binary cross entropy
   over its two 20 ms key samples.
2. **Practise in the game.** A decision at time t publishes at t + 600 ms.
   Its first keys reach the game at t + 700 ms and its last at t + 1,280 ms.
   The keyboard starts released. Both policies threshold the pedals and
   turn the difference in steering probabilities into digital taps at
   gain 1.5. Only the environment steps physics. The teacher observes
   rendered screens, with no map ID, pose, route oracle or simulation
   queries. Its weights stay fixed throughout collection.
3. **Keep successful experience.** The evaluator saves a lap only when
   the game registers a finish within 60 seconds. Pair each screen with
   the actual key intention issued on that tick. Discard the first 600 ms
   and keys still queued at the finish. The teacher has already waited
   for its plan, so shifting the labels again would teach the wrong timing.
   Checkpoints and lap time never enter the student's loss.
4. **Internalise the actions.** Train a fresh System One CNN for 12 epochs
   (seed 42) on those pairs and their reflections. Predict four key bits
   with binary cross entropy from the mask and its change over 100 ms,
   padding the start of each saved sequence with its first mask. Keep
   strategy input zero. No teacher weights, logits, human labels or
   failed attempts enter this step. Run the student alone at 50 Hz with
   the usual 100 ms reaction delay.

This is imitation with success filtering. The filter assigns credit to
an entire lap, including mistakes the teacher recovered from. The student
also has to infer from local motion what the teacher decided using longer
history. Compare finishes and checkpoint counts in closed-loop driving.
A high key match can come from holding the accelerator on straight sections.

#### First run

With 18 random starts on each of ten training maps (seed 48155), the
teacher finished 3/180 attempts. A03 took 37.57 and 59.67 seconds and
A12 took 49.26 seconds. Those laps supplied 7,221 intentions before
mirroring. Separate students trained on two laps at a time matched all
four thresholded keys on 81.5%, 68.1% and 71.8% of the respective
held-out laps. On frames with a steering key down the corresponding
rates were 3.0%, 0.5% and 1.5%. These scores precede conversion to taps.

The live student trained on all three laps. Each group has five starts
per map across 13 maps. Fresh uses five random starts (90210), original
uses the standard spawn plus four random starts (2026). The earlier solo
model saw human demonstrations directly and used a different training
recipe. Its archived runs provide context on the same starts.

| Driver | Fresh checkpoints | Fresh finishes | Original checkpoints | Original finishes |
| --- | ---: | ---: | ---: | ---: |
| Direct System Two | 9 | 0/65 | 10 | 0/65 |
| Internalised System One | 11 | 3/65 | 9 | 0/65 |
| Earlier solo System One | 12 | 6/65 | 16 | 3/65 |

All three scored zero finishes on A13–A15. The student finished fresh
A03 trials 3 and 5 in 58.79 and 58.93 seconds, reproduced on a second
run. It also finished fresh A10 trial 5 in 16.63 seconds. Only the
teacher had seen A10 demonstrations. As a sanity check, holding accelerate
from 100 ms onward with no steering finished 6/10 A03 starts (different
starts from the student's two finishes) and 0/10 A10 starts.

This establishes that the student can finish independently. One model
seed, three source laps and weak held-out steering leave the advantage
over the teacher uncertain. Next, try extracting successful checkpoint
approaches from incomplete practice attempts. Compare against whole laps
at the same practice budget, keeping human demonstrations confined to
System Two and evaluating steering and finishes separately.

### Visual prediction and recovery

System Two always proposes a manoeuvre once its first plan arrives.
It also predicts how the road should look as that manoeuvre unfolds.
System One can respond to a discrepancy on the next 20 ms decision
tick while System Two is still preparing the next plan. It retains
keyboard control and the 100 ms reaction delay.

**Forecast.** Freeze the direct keyboard transformer. At time t, use
its 60 planned key logits and three recent masks pooled to 10 × 5
cells. Fit a linear ridge regression (penalty 5) to predict asphalt
coverage in each cell at t + 600, 900 and 1,200 ms. Train on the 70
human training laps and reflections. Clip predictions to [0, 1] and
interpolate between adjacent predictions. At t + 600 ms publish both
the keyboard plan and forecasts together. Replace them every 600 ms.
The teacher sees only rendered history during driving. It has no access
to the simulator or to the student's future actions.

**Reaction.** Every 20 ms subtract expected coverage from the current
pooled mask. Positive error means more visible road than anticipated.
Feed the 50 signed differences alongside the four current planned key
values (twice the probability minus one) into the CNN's strategy input.
All other entries stay zero. Before the first publication the entire
input is zero. The mirrored CNN pass has its own mirrored planner history.
The signs and locations let the CNN distinguish a shift to the left
from a shift to the right. It learns the response without named
contingencies or hard-coded corrections.

**Training.** Recompute the causal signals starting with empty memory
at the first saved screen of each of the three successful teacher laps.
Train a fresh CNN for 12 epochs with seed 42 using the same 7,221
intentions and reflections. Mask only the error on 40% of examples
so we can switch it off at evaluation while retaining the plan.
The student's action labels come exclusively from successful practice.
No explicit recovery targets or interventions are in its loss.

**Forecast check.** On the 20 held-out human laps and their reflections,
root mean square error in road coverage was 0.228, 0.262 and 0.277 at
the three horizons. Repeating the most recent view gave 0.293, 0.335
and 0.359. This measures prediction on demonstrations. During practice
a mismatch can come from an unexpected slide, a different choice by
System One or an inaccurate forecast.

**Recovery test.** On each of 13 maps, take six random starts (63218).
Run an undisturbed plan-only reference and two pairs of independent
attempts from each start. Force left or right steering from 4,000 to
4,240 ms, preserving the pedals. The override reaches the game 100 ms
later. At 4,340 ms verify identical positions within each disturbed
pair and enable error feedback for one member. Its first correction
can take effect at 4,440 ms. Only the evaluator uses poses. Measure
3D distance from the reference at matching times one and two seconds
after release. Smaller distance means closer to the undisturbed path,
which may itself be a poor line. This also counts speed changes.

#### First prediction experiment

| Mean distance from undisturbed run | Plan only | Plan and error |
| --- | ---: | ---: |
| After 1 s, 156 disturbances | 5.11 m | 5.23 m |
| After 2 s, 156 disturbances | 10.39 m | 10.72 m |
| After 2 s, 36 disturbances on A13–A15 | 3.65 m | 4.69 m |

At two seconds feedback put the car at least a metre closer in 14
cases and at least a metre farther away in 18. The other 124 changed
by less than a metre. The median paired change was +0.001 m.

For normal driving use the standard start plus three random starts per
map (71328), with feedback either available from the first publication
or always masked. Each mode finished 2/52, all on A03. The controller
with feedback passed nine intermediate checkpoints versus ten with
only the plan. It gained one finish and lost one. On the shared finish
it took 37.96 s versus 50.37 s.

We saw no consistent recovery benefit with one training seed and one
disturbance time. The teacher's successful actions came from plans
committed before the discrepancy appeared. Copying those actions gives
the student little reason to change course when it sees an error.
A next experiment could perturb teacher practice, keep segments where
a subsequent correction restores progress, and test on different
perturbation times. Keep failed recoveries for evaluation and compare
against the same controller with its error input masked.

### Planner frequency at fixed latency

Separate how often System Two starts a new decision from how long that
decision takes to reach System One. Overlapping requests let the player
use a fresher plan without giving the planner a faster reaction time.

| System Two rate | Request interval | Maximum pending | Mean age of source frame at System One |
| ---: | ---: | ---: | ---: |
| 2 Hz | 500 ms | 2 | 840 ms |
| 5 Hz | 200 ms | 3 | 690 ms |
| 10 Hz | 100 ms | 6 | 640 ms |
| 20 Hz | 50 ms | 12 | 624 ms |
| 50 Hz | 20 ms | 30 | 600 ms |

A request at t uses the latest available masks at t, t − 300 ms and
t − 600 ms. The transformer processes them in chronological request
order. Each request queues a complete plan for t + 600 ms. System One
takes the newest due plan on each 20 ms decision tick, indexing both
the key slots and the interpolated visual expectation by time since
publication. It reacts to the signed difference between the current and
expected masks. Its keys take another 100 ms to reach the game.
A single thread can simulate all pending requests in order. Wall-clock
inference speed has no effect on those timestamps.

At 20 Hz the request at 50 ms uses the 40 ms frame, publishes at 650 ms
and first affects the 660 ms decision. The next request at 100 ms uses
the 100 ms frame and first affects the 700 ms decision. Source frame
ages above average across the steady 50 Hz consumption ticks. During
the initial 600 ms System One drives with zero strategy input.

#### Training and controls

Fine-tune five copies of the same direct teacher on the same 70 human
laps and reflections. Each copy trains at its own request rate for four
epochs with Adam at 0.0001. Every request predicts the full 600 ms
keyboard sequence beginning at publication, even when the next request
will supersede it early. The first key label is the first 20 ms decision
at or after publication. Only future visual targets use interpolation
between frames. No future observation enters a planner input.

To bound attention cost, split each lap into six-second blocks in both
training and inference. Scale the attention age penalty by the request
interval divided by 600 ms. At each block boundary clear only the
attention cache. Keep queued plans, the active plan and recent screens.
These resets are an experimental constraint. The earlier 600 ms cadence
model retains attention for the full lap.

Refit the three-horizon visual readout for each rate, scaling the ridge
penalty with examples per second. Train one fresh System One per rate
on the same three successful teacher laps, seed 42, 12 epochs and 40%
error masking. Only the conditioning signals vary across the five
student training sets. This compares systems trained for each rate.
Both learned weights and request cadence can affect the results.

Use the same 13 maps, standard spawn and two random starts per map
(seed 71328). Run with feedback throughout. Separately, repeat the
[forced steering test](#visual-prediction-and-recovery) in both directions
at three random starts per map (63218). Within each rate the reference
is its own undisturbed plan-only run. Both perturbed runs use the plan
until release, when one starts receiving prediction error. Compare
distance after one and two seconds and the change relative to keeping
the error masked. The rates can choose different lines before the
disturbance. A slow or stuck car can also stay close to its reference.

#### Frequency sweep results

For the offline comparison, score the message actually available to
System One at each of the same 19,714 decision ticks on 20 held-out
human laps. Road error is the root mean square difference across all
50 cells. Key loss sums binary cross entropy for the four intentions
per tick. These measure the planner's predictions before System One
chooses its own actions.

| Rate | Road error | Key loss | Campaign finishes | Additional A03 finishes |
| ---: | ---: | ---: | ---: | ---: |
| 2 Hz | 0.2594 | 1.309 | 1/39 | 5/10 |
| 5 Hz | 0.2515 | 1.310 | 1/39 | 4/10 |
| 10 Hz | 0.2462 | 1.313 | 3/39 | 5/10 |
| 20 Hz | 0.2449 | 1.312 | 1/39 | 3/10 |
| 50 Hz | 0.2422 | 1.308 | 1/39 | 6/10 |

The apparent advantage at 10 Hz prompted a separate A03 check with
ten additional random starts (66391), excluding the repeated standard
spawn. Holding accelerate from 100 ms onward with steering released
finished 1/39 campaign runs and 3/10 additional starts. A03 is weak
evidence of steering skill. Faster updates reduced road error by 6.6%
from 2 to 50 Hz while the key loss barely moved.

Each rate had 78 forced steering cases. Distances are means in metres
from that rate's reference. Change is feedback minus plan only at two
seconds. Negative values indicate that enabling feedback moved the car
closer on average.

| Rate | Checkpoints | Feedback at 1 s | Plan only at 2 s | Feedback at 2 s | Change at 2 s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 Hz | 7 | 5.45 | 10.75 | 11.35 | +0.60 |
| 5 Hz | 6 | 4.72 | 11.09 | 10.52 | −0.58 |
| 10 Hz | 7 | 6.13 | 12.77 | 12.66 | −0.11 |
| 20 Hz | 6 | 4.73 | 11.28 | 10.79 | −0.49 |
| 50 Hz | 7 | 3.84 | 8.81 | 8.94 | +0.13 |

All campaign finishes were on A03. The 50 Hz driver stayed closest
on average, but it also had the smallest initial displacement (0.15 m
versus 0.24 m at 10 Hz). Its plan-only result was slightly better.
The largest paired benefit was at 5 Hz. On unseen A13–A15, feedback
increased mean two-second distance at every rate. With one training
seed and a single intervention time, no rate consistently improved
both driving and recovery. Repeat with matched speeds at intervention
and multiple training seeds before selecting a default.

### Continual practice

Separate working memory during an attempt from what survives it.
Keep both systems running at 50 Hz, with 600 ms publication latency
and 100 ms motor delay. Start each attempt with empty attention, plan
and motor queues. Keep the learned weights and successful experiences.
Update after every attempt so the next one uses the latest complete
version. This timing lets us wait for a confirmed outcome before
teaching an action and keeps in-flight predictions internally consistent.

Start with the 50 Hz sweep checkpoint and the original three successful
System Two laps. Alternate between two kinds of practice on each map,
using a fresh random start for each. System Two drives solo using its
newest published key slot with steering gain sampled uniformly from
0.6 to 2.4. This varies the strength of its steering taps. On the
following attempt System One drives with the current plans and visual
prediction errors. The models only observe rendered masks. The evaluator
uses the official finish to decide which actions enter replay.

| Experience | System Two | System One |
| --- | --- | --- |
| Solo teacher finish | Imitate the successful key sequence and update road forecasts | Learn immediately from the new lap |
| Solo timeout | Update road forecasts | Rehearse a saved teacher success |
| Paired run, any outcome | Update road forecasts | Rehearse a saved teacher success |

For a new teacher success, preserve the time origin for the transformer's
overlapping labels, excluding undelivered keys. Fine-tune for one epoch
with Adam at 0.00001, resetting its moments for each successful lap.
Store screen and intention pairs after the 600 ms warm-up. Keep the
original successes plus the four latest new teacher finishes. Neither a
failed run nor a paired driver's own output supplies student action labels.

On every attempt, fit the visual readout to observed masks 600, 900 and
1,200 ms after each request. Take one squared-error gradient step scaled
by 0.5 divided by the sum of squared input features across the attempt.
This also learns from time spent stuck. For student rehearsal, recompute
the current planner's signals on a saved lap, optionally mirror the lap,
mask 40% of the errors and take four 128-example SGD steps at 0.001.
The student updates its existing CNN weights. No further human
demonstrations are read by the practice loop.

One trainer holds a writer lock. Each update stages the three models,
successful samples, step counter and latest 100 records together. An
atomic link replacement publishes them, retaining the previous snapshot.
The step counter seeds starts, exploration and minibatch sampling. An
interrupted update leaves the previous published state available.
Evaluation reads a snapshot per attempt and never updates it. Test maps
are excluded from collection.

#### First continual run

Run eight attempts on A03, resume for 20 on the default rotation,
then 20 on A03 and 20 alternating map pairs between A03 and A12.
All 68 published steps matched the session logs. The solo teacher
finished 0/34. Its keyboard weights stayed unchanged. Its forecasts
and the student's CNN both changed. The paired driver finished 7/34
practice attempts. None of those supplied a new action label. The
student still had only the three original successful laps to rehearse.

Evaluate the original and updated models on the same 39 starts
(standard plus two random per map, seed 39712). The intermediate
comparison prompted the final block, so these are development results.

| Attempts | Checkpoints | Finishes | Held-out road RMSE |
| ---: | ---: | ---: | ---: |
| 0 | 6 | 0/39 | 0.2422 |
| 48 | 7 | 1/39 | 0.2477 |
| 68 | 6 | 2/39 | 0.2471 |

Both final finishes were on A03 (58.93 and 45.95 seconds). The increase
in finishes is too small to establish improvement, and prediction on
held-out demonstrations worsened. The gate for new student experience
remains a bottleneck. A future experiment could compare whole-lap
selection with successful sections ending at accepted checkpoints.

### Sparse praise and personal improvement

The transferable question is how to learn from a rare indication that
something went well. A person might say “well done” when a child takes
a first step. That tells the learner which behaviour mattered without
specifying joint angles, balance corrections or a desired walking speed.

The training-side interface in `feedback.py` accepts a timestamp and a
positive value. An optional goal identifier lets the learner recognise
repeat achievements. An optional lower-is-better cost lets it compare
its performance with its own history. Anonymous praise works without
either field. This module has no dependencies on Trackmania, keyboard
controls, images or simulation. Human input and learning to recognise
a praised behaviour from observations remain future work.

**First adapter.** Trackmania supplies the official time of each accepted
checkpoint and finish. Award 0.2 for a gate and 1 for finishing. Count
each named goal once per attempt. Even with both gates and maximum
bonuses, an incomplete run earns at most 0.5 on these maps. No credit
comes from raw speed, throttle, staying alive or proximity to a ghost.
An attempt without an achievement still teaches the road forecast.

**Personal improvement.** Keep the fastest elapsed time to each named
goal separately for solo and paired runs. First success establishes a
baseline. A subsequent 5% improvement adds 12.5% of the base reward,
and a 10% or larger improvement adds 25%. Slower successes retain the
base reward. This is a designed incentive for getting faster. A future
learner could discover what to practise by tracking improvement in
skills it has learned to recognise, even after external praise stops.

**What gets reinforced.** Put the award on actions delivered in the
four seconds immediately before the event. Account for the 100 ms
motor queue. Sum overlapping credit, skip uncredited training targets
and preserve earlier screens for causal context. Train the solo teacher
with weighted keyboard imitation. Sample student examples in proportion
to their credit. Scale both update rates by the peak credit on that
experience. Only solo System Two actions enter this replay buffer.
Paired outcomes track their own records and supply visual training.
Reserve four replay slots for partial successes separately from the
four latest finishes and the three original laps. Forecast training
still sees the entire attempt, including the part after a mistake.

This experiment reinforces observed successes. It cannot tell which
individual action caused them. The four-second window can include
mistakes or miss useful preparation. The adapter provides the goal
identities and elapsed time, so the experiment tests sparse supervision
and self-comparison, leaving autonomous goal discovery open.

#### Sparse reward comparison

Start two independent practice sessions from continuous step 68.
Match maps, start seeds and exploration gains. Run 20 attempts on the
default rotation, then 12 on A01, A03 and A12. At this point neither
solo teacher had finished. Checkpoint praise supplied five new teacher
sections. On the standard spawn and two random starts per map (90741),
the original driver finished 1/39, finish-only 3/39 and rewarded 2/39.

No solo personal best bonus had fired, so continue for 16 attempts on
A03 and A12. In total each version had 24 solo and 24 paired attempts.
Neither teacher finished. The rewarded teacher supplied 12 partial
successes. Its A12 gate time improved from 9.46 to 8.90 and then
8.87 seconds, triggering two bonuses. Random starting speeds and offsets
can contribute to these records. The records alone cannot establish
that the teacher learned to drive faster.

The final comparison used the standard spawn and two new random starts
per map (197493). Both trained drivers finished 2/39 and passed six
intermediate gates. They shared one finish and each had one unique
finish, all on A03. The original driver finished 1/39. Held-out road
error was 0.253 with praise, 0.249 with finish-only practice and
0.247 at the start. The rewarded teacher's keyboard weights changed
while the control's stayed fixed. Partial credit supplied new training
examples without a demonstrable driving advantage on this small run.

### Learning an opening strategy

Can System Two recognise a familiar start and recall a steering plan
that has worked in practice? Use the sparse reward model at step 116
as a fixed controller. Fit an additional memory for System Two using
the seven existing training demonstrations on each of A01, A03, A04
and A10. No new human runs or student action labels enter this test.

For each 100 ms bin fit mean signed steering (right minus left) across
demonstrations. Stop when fewer than three have a complete bin. Try
equal weights and two alternatives that favour shorter laps, raising
the ratio of fastest duration to each duration to powers 12 or 40.
Retain the opening road masks as visual cues. At runtime the nearest
cue within 0.14 root mean square mask error selects a strategy once.
The controller receives no map identifier, simulator state or replay
poses. It uses elapsed time to index the selected strategy.

The memory first affects intentions at 600 ms. System One combines the
recalled steering with its current reactive steering and produces digital
taps. Its pedal predictions, the 100 ms motor delay and both 50 Hz
policies stay intact. The reactive controller drives alone if there is
no matching cue or the plan has ended. A fixed time schedule can go
out of sync after a crash or a different approach speed.

**Practice.** Search over gain, playback speed and influence. Score a
finish as 1 plus up to 0.25 for time saved relative to 60 seconds.
Otherwise score 0.2 per gate plus up to 0.05 per gate for time saved.
Use the same starts for competing strategies. Start with 16 candidates
per map on two starts and give the best four another four starts.
The first round limits A01, A03, A04 and A10 to 40, 36, 12 and 20 seconds
respectively. A03 reached gates but missed the finish, so extend its
second round to 60 seconds and include weaker steering guidance.

Keep the two leading candidates per map and generate ten variations
including delays of up to 400 ms. Score this generation on three fresh
starts, then give the best three five more. Retain the winner only if it
finished at least twice in this generation. This selected A03 and A04.
A10 had isolated finishes in practice. A01 missed its first gate.
The search trained the recall policy while keeping the transformer
and CNN weights fixed.

**Matched evaluation.** Allow 60 seconds on every map. The campaign
includes standard spawn and four random starts per map (256197). The
additional sample uses 12 random starts per map (586023), excluding
the repeated standard spawn.

| Sample | Rewarded controller | With recall |
| --- | ---: | ---: |
| Campaign, 13 maps | 2/65 | 4/65 |
| Additional A03 | 5/12 | 7/12 |
| Additional A04 | 0/12 | 7/12 |
| Additional A10 | 0/12 | 0/12 |

The campaign gained three finishes and lost one. The added sample
gained twelve and lost three. All recorded splits outside A03 and A04
were unchanged. Of the 17 distinct starts per targeted map, A03 improved
from 7 to 10 finishes and A04 from zero to eight. The fastest A04 finish
was 6.48 seconds. Neither controller finished on unseen A13–A15.
The gains are specific to familiar tracks. The additional sample
overrepresents those tracks, so keep it separate from the campaign.

### Internalising opening-assisted finishes

Freezing both networks during the opening tournament gives each candidate
the same underlying driver. That comparison alone teaches the CNN nothing.
The distillation experiment replays the winning strategies' successful
practice seeds with the original pair, verifying every official split.
This produced six A03 and four A04 finishes. The targets are the combined
controller's intended keys, including the student's own pedal decisions.
No evaluation attempts or human key labels enter this update.

Start with the opening checkpoint's CNN. Store the latest 16 successful
drives. Keep initial frames for the 100 ms visual difference. Supervise
intentions from 600 ms onward whose 100 ms motor delay expired before
the finish. At each attempt, perform 32 Adam steps at 0.0002 with fresh
moments, sampling one stored lap uniformly per step and 64 frames with
their mirrors. Train on four binary key losses with a zero strategy vector.
Even after a failed attempt the student rehearses earlier successes.
Publish the updated weights and replay buffer atomically. Additional live
practice pairs this student with the same System Two and opening memory.

**Solo transfer test.** Measure the student after the ten imports with
both System Two paths disabled and the usual 100 ms reaction time.
Compare identical starts within each map, allowing 60 seconds. Use
standard spawn plus four random starts (836127) everywhere and 12 more
random starts (976251) on A03, A04 and A13–A15, excluding duplicate spawns.

| Maps | Starts | Checkpoint crossings before → after | Finishes before → after |
| --- | ---: | ---: | ---: |
| A03 | 17 | 15 → 17 | 5 → 5 |
| A04 (no checkpoints) | 17 | — | 0 → 0 |
| Eight other familiar maps | 40 | 7 → 9 | 0 → 0 |
| A13 (unseen) | 17 | 0 → 5 | 0 → 0 |
| A14 and A15 (unseen) | 34 | 0 → 0 | 0 → 0 |

On A04 practice frames with steering, exact four-key agreement at a
zero logit threshold rose from 1.7% to 44.8%. This measures fit to the
training examples. Live driving accumulates steering taps and changes
which frames appear next. The student still failed every solo A04 start.
A13 shows some transfer to an intermediate objective on one unseen map.
The experiment gives no evidence of an improvement in solo finish rate.

**Paired regression check.** On the opening experiment's original 17
starts per track (256197 and 586023), enabling the same System Two
with the updated student reduced A03 finishes from 10 to 8 and A04
from 8 to 7. The fastest successful A03 time improved from 40.95 to
34.61 seconds. Keep the original pair available for reliability.
A next experiment could mix solo and conditioned updates, checking both
drivers on validation starts before replacing the pair.

### Continuous joint practice

The planner needs to learn which delayed messages help the current
student reproduce successful behaviour. Each paired attempt updates
the visual forecast from observed frames, including failures. It also
supplies two action updates. Rehearse the current rewarded attempt
and a random buffer entry. If there was no reward, draw both from
the buffer. Keep the imported finishes and separate rotating sets
of eight new finishes and eight partial successes.

Sample 256 intentions per update with probability proportional to the
four-second retrospective credit. Imported finishes use uniform credit.
Randomly mirror the sequence and drop the strategy on a quarter of
sampled frames for solo practice. For the remaining frames, propagate
the CNN's key loss through the four delivered intent values into
the transformer that produced them 600 ms earlier. Replay each causal
six-second memory block from its boundary. The prediction residual has
its own visual objective. Gradients stop at the residual, the discrete
keyboard, the recalled opening and the environment. This is imitation
of rewarded joint actions. It can also reinforce incidental mistakes.

The Trackmania adapter cycles through clean, forced left, clean and
forced right rounds. Override steering intentions from 4.00 to 4.24 s,
preserving pedals. Exclude those frames from action training. Keep the
100 ms motor delay and 50 Hz decision rate. Award normal checkpoint
and finish praise with personal bests separated by disturbance. Add
0.3 praise for the first objective within 12 seconds after steering
control returns at 4.34 s. This measures continued progress after a
disturbance. A car can earn it while still far from its original line.

**First experiment.** Start from the ten-import apprentice and run
eight attempts each on A03, A04 and A12. Seven finishes and eight
partial attempts earned credit, including six recovery bonuses.
The 24 updates changed both networks and the visual prediction head.
Compare the resulting pair against the initial apprentice with standard
spawn and four random starts per map (370943). Repeat those starts with
each steering disturbance on A03 and A04. Evaluation never updates
the models.

| Matched sample | Apprentice | Joint |
| --- | ---: | ---: |
| Campaign finishes | 6/65 | 6/65 |
| Campaign checkpoint crossings | 19 | 15 |
| Forced A03 finishes | 3/10 | 5/10 |
| Forced A04 finishes | 3/10 | 3/10 |
| Unseen A13–A15 finishes | 0/15 | 0/15 |
| Earlier A03 starts, finishes | 8/17 | 7/17 |
| Earlier A04 starts, finishes | 7/17 | 4/17 |

Both extra forced finishes were on A03. All six prior forced finishes
survived. A13 checkpoint crossings rose from two to three, while A01
lost all three. On the earlier sample (256197 and 586023, counting
standard spawn once per track), the fastest A03 finish improved from
34.61 to 30.79 seconds. Fewer starts succeeded overall. These small
samples suggest a recovery benefit on A03, with no reliable improvement
in general driving. Keep the apprentice checkpoint for comparison.

### System One capacity and memory

Does better recovery need a wider image encoder, persistent state, or
both? Test these as separate factors with the same planner. Start from
joint practice step 24 and keep the transformer, visual forecast head
and opening strategies fixed. The small CNN has eight convolutional
filters and 32 hidden units. The wide CNN has 16 filters and 64 hidden
units. Copy the small network into the wide one and initialise the
new connections into existing units and the output to zero. All four
variants begin with equivalent key logits, including the new recurrent
paths whose output projection starts at zero.

The optional 128-unit GRU reads the CNN hidden features, which include
the current visual evidence and delayed System Two message. It adds
a correction to the four key logits. No variant gets an extra action
history or simulator state. Each view of the mirrored ensemble has its
own memory, initialised to zero at spawn. The 50 Hz update rate, 100 ms
motor delay and 600 ms planner latency are unchanged.

Use 25 training recordings (ten imported successes, seven paired finishes
and eight rewarded sections), including mirrored views. Each model gets
the same 128 Adam updates at 0.00005. Each update uses eight sequences
of 32 frames sampled around credited intentions. Backpropagate through
the 640 ms sequence with the same credit mask in all four conditions.
Zero-weight frames can supply visual context. The live GRU carries state
throughout the attempt. This short training horizon and single training
seed limit conclusions about longer-term memory.

Test standard spawn and four random starts (370943) on all 13 maps.
A13–A15 remain outside training. Repeat the A03 and A04 starts with a
240 ms forced left or right input at four seconds. A forced finish can
mean either recovery or a helpful push. Check the corresponding clean
runs and repeat A03 with 12 new random starts (642981), excluding the
duplicate standard spawn. This second sample was chosen after seeing
the initial A03 results.

| System One | Parameters | Campaign finishes | Checkpoint crossings | Forced finishes | Unseen finishes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 52,396 | 5/65 | 18 | 7/20 | 0/15 |
| Wide | 192,340 | 4/65 | 17 | 8/20 | 0/15 |
| Small + GRU | 114,732 | 4/65 | 20 | 9/20 | 0/15 |
| Wide + GRU | 266,964 | 3/65 | 17 | 11/20 | 0/15 |

All clean finishes were on A03 or A04. On unseen A13 the small GRU
reached the checkpoint four times and each other student three times.
None reached a checkpoint on A14 or A15. For context, the original
joint pair before the matched fine-tuning finished 6/65 clean and 8/20
forced runs. The four-way comparison measures the effect of architecture
under the same additional training budget.

| Additional A03 sample | Clean | Forced left | Forced right | Both directions combined |
| --- | ---: | ---: | ---: | ---: |
| Small | 5/12 | 6/12 | 7/12 | 13/24 |
| Wide | 6/12 | 8/12 | 4/12 | 12/24 |
| Small + GRU | 7/12 | 5/12 | 5/12 | 10/24 |
| Wide + GRU | 4/12 | 4/12 | 8/12 | 12/24 |

The wide GRU led the first forced sample but lost that advantage on
fresh starts. Of its 11 initial forced finishes, eight were on starts
it failed cleanly. A steering intervention can improve the line. The
small GRU finished all three conditions on three of the 17 A03 starts,
compared with two for small and one each for wide and wide GRU.
These samples give no clear reason to replace the joint driver.

### Action-conditioned visual prediction

Add a training-only prediction task to the small GRU. A linear head
reads its 128 hidden values plus the next ten recorded four-key intentions
starting at the current frame. Given the 100 ms motor delay, these are
the new commands that can take effect before the 300 ms target. Predict
the change in the 5 × 10 pooled road mask over this interval. Add half
the mean squared prediction error to the credited key loss. The first
17 frames of each 32-frame sequence have targets. The policy never
gets future keys or frames as input. Discard the prediction head after
training.

On the same joint step 24 replay windows and 128 updates as the small
GRU, the additional objective produced seven clean finishes in 65 runs
(up from four), including one A10. Both policies finished nine of 20
forced runs. Checkpoint crossings fell from 20 to 19 on clean starts.
These are exploratory results on the previously used seed 370943.

### Visually corrected strategies

A clock alone cannot tell whether the car is early, late or off line.
System Two can recall a sequence of expected road masks alongside
the steering prior. Keep one view and the mean signed steering request
per 100 ms of a training demonstration. The initial mask selects a
memory, which becomes available after 600 ms. At each 20 ms decision,
System One compares the current mask with up to nine nearby reference
views. A penalty for timing differences and a limit on each timing
adjustment keep progress local. Compare the horizontal road centroids
row by row against the best match. Smooth the displacement and add a
steering correction based on the displacement and its rate of change.
The student supplies pedals and any remaining steering contribution.
All keys still incur 100 ms of motor delay. The controller receives
no map name, pose, simulator access or live ghost.

This is a Trackmania-specific feedback rule. The correction gains,
timing and steering blend are selected in practice. The GRU and
transformer are held fixed during this search and evaluation. The
original joint learning checkpoint remains independent.

**Selection.** An exploratory screen used mixed camera views. The
reproducible search uses 114 central-camera trials and 180 parameter
trials. The reference laps and ten finalists were chosen manually from
training data. Replay the finalists on eight independent validation
seeds each. Prefer more finishes, then lower total finish time. Keep
the A03 opening and use selected references for A04, A05 and A10.
The winners finished 8/8, 1/8 and 4/8 respectively. Disabling the
visual corrections on the same steering sequences yielded zero of
24 finishes. Those starts were used in selection, so this is a
diagnostic check.

**Fresh starts.** Compare the step 24 joint driver with the small GRU
trained for visual prediction and equipped with the selected strategies.
Use 12 random starts per map (943752), excluding the standard spawn.
Repeat A03, A04, A05 and A10 with forced left and right steering for
240 ms at four seconds. Allow 60 seconds per drive.

| Matched outcomes | Joint | Visual tracking |
| --- | ---: | ---: |
| Clean finishes | 14/156 | 18/156 |
| Clean checkpoint crossings | 39 | 53 |
| Finishes after disturbance | 15/96 | 27/96 |
| Checkpoint crossings after disturbance | 28 | 49 |
| Unseen A13–A15 finishes | 0/36 | 0/36 |

A04 improved from six to ten clean finishes, with a best of 5.95 s.
A10 went from zero to two. A03 fell from eight to six. A05 reached
the first checkpoint on all 12 starts but never finished. The two
drivers each passed six checkpoints on the unseen maps. Among starts
where the respective driver finished cleanly, the joint driver retained
10 of 28 disturbed finishes and tracking retained 18 of 36. These
subsets differ between controllers.

The same anticipation GRU without the new strategies finished four
of 12 clean A04 attempts and none on A05 or A10. The improvement
is concentrated on familiar starts with a matching visual reference.
There is no measured gain on unseen maps.

### Learned steering corrections

Can a small network replace both phase alignment and horizontal feedback?
Keep the anticipation GRU, System Two forecast, opening recognition and
nominal steering plans fixed. At 50 Hz, after the 600 ms planning delay,
add a learned correction to the blended steering before keyboard conversion.
The 100 ms motor delay still applies. The network has no simulator inputs.

The 653 inputs are three 20 × 10 images (road mask, change over 100 ms
and difference from the planned view at nominal time), 50 forecast errors,
reactive steering, planned steering and plan influence. A shared MLP with
64 and 32 ReLU units predicts a scalar. Take half the difference between
predictions on the original and mirrored inputs for left/right symmetry.
There is no persistent phase estimate. For unknown openings, zero the
planned view difference, steering target and influence and apply the
correction to reactive steering. Recognised plans without reference
images retain their timed commands. The correction stops when a recognised
plan runs out.

Collect 144 teacher drives on A04, A05 and A10 with 16 random starts per
map, each clean and with forced left and right steering. On frames with
a reference, imitate the tracker's intended steering minus the nominal
blend, including failed drives. Record the target before forcing keys.
Hide the reference inputs on a quarter of training examples, retaining
the same label. This teaches imitation of an existing controller. It
provides no direct supervision about how to recover on a new course.

Hold out three entire start seeds across maps and disturbances. With
55,772 training and 12,877 validation frames, epoch 9 of 40 minimised
the weighted validation loss. Mean squared steering error was 0.064
with the reference and 0.203 with it hidden. Always predicting zero
correction scored 0.231. These errors measure agreement on teacher
trajectories, where the teacher controls which views the learner sees.

Use the same random starts as visual tracking (seed 943752, 12 per map,
standard spawn excluded). Reuse its saved clean and familiar disturbance
controls. Run both drivers on unseen disturbances. Force left and right
for 240 ms at four seconds and allow 60 seconds per attempt.

| Matched outcomes | Hand tracker | Learned correction |
| --- | ---: | ---: |
| Campaign clean finishes | 18/156 | 12/156 |
| Familiar disturbed finishes including A03 | 27/96 | 19/96 |
| A04, A05, A10 clean finishes | 12/36 | 6/36 |
| A04, A05, A10 disturbed finishes | 14/72 | 6/72 |
| Disturbed finishes on shared clean successes on these maps | 5/10 | 5/10 |
| A03 control disturbed finishes | 13/24 | 13/24 |
| A13–A15 clean checkpoints | 6 | 7 |
| A13–A15 disturbed checkpoints | 13 | 14 |
| A13–A15 finishes, clean and disturbed | 0/108 | 0/108 |

On A04 the learned driver finished six disturbed runs against ten for
the tracker. A10 fell from four to zero and A05 stayed at zero. Across
the three maps the learner gained one disturbed finish and lost nine.
Both drivers recovered on exactly the same five disturbances among the
five starts both completed cleanly. The small shared subset gives little
evidence about recovery in isolation. A03 has a timed plan and recorded
no correction frames.

Each unseen map recorded 106,920 frames using the forecast without
a recalled view. A13 accounts for all extra checkpoints, with one lost
on disturbed A14. No unseen start finished cleanly, so we cannot measure
retention there. Keep the hand tracker for driving. A useful next test
is to ask the teacher for labels on states reached by the learner, then
compare a recurrent correction with this memoryless one on fresh starts.

### Learning from the driver's own mistakes

The first correction network only trained on views reached by the
tracker. One round of dataset aggregation (DAgger) lets that learner
drive while the tracker labels its actual views. The tracker keeps
its own alignment and error history. Only the learner chooses keys
outside the forced steering interval. Both see the same rendered frames.
No teacher runs during evaluation of the learned policies.

Collect 117 learner drives on A04, A05 and A10 using 13 fresh starts
per map (generator seed 734911), clean and with each disturbance.
Combine the resulting 55,724 frames with the original 55,772 teacher
training frames and retrain the same MLP from scratch. Keep the same
12,877 teacher validation frames. This comparison also increases the
amount of training data and number of optimiser steps, so it cannot
isolate the value of learner views from the value of extra training.

For the memory variant, freeze that MLP and train a 32-unit GRU
on its first 64 hidden activations to predict the remaining steering
error. Use separate states and shared weights for the two mirrored
views. Each update samples 32 windows of 48 consecutive observations
(960 ms), hiding the reference every fourth update. Score full
validation sequences with state reset at the start of each drive.
The original System One GRU, System Two, delays and keyboard conversion
stay fixed for all four drivers.

| Steering validation MSE | Original learner | DAgger | DAgger + GRU |
| --- | ---: | ---: | ---: |
| Recalled plan | 0.0640 | 0.0623 | 0.0608 |
| Reference hidden | 0.2025 | 0.2073 | 0.2083 |

Use seed 754391 for 12 fresh random starts per map. Exclude standard
spawn. Repeat each start with forced left and right steering for
240 ms at four seconds. Compare finishes over 60 seconds and check
the intervention separately in short paired drives. The scorer counts
how many of the 12 forced key decisions differ from the driver's intent.
It measures 3D distance to that driver's own undisturbed position at
4.34 and 5.34 seconds. The first sample is when the override ends
after the motor delay. The second precedes the earliest A04 finish.
Only the scorer reads poses. Closeness to a failed clean path can
still score well, so interpret distances alongside course progress.

| A04, A05, A10 | Tracker | Original learner | DAgger | DAgger + GRU |
| --- | ---: | ---: | ---: | ---: |
| Clean finishes / 36 | 20 | 6 | 15 | 17 |
| Forced left finishes / 36 | 0 | 2 | 1 | 1 |
| Forced right finishes / 36 | 13 | 7 | 16 | 13 |
| All disturbed finishes / 72 | 13 | 9 | 17 | 14 |
| At least one changed decision for every driver / 67 | 8 | 9 | 12 | 9 |
| At least six changed decisions for every driver / 54 | 0 | 4 | 2 | 2 |
| Mean distance after 1 s on those 54 (m) | 15.51 | 14.55 | 16.78 | 14.45 |

A04 accounts for seven of the nine additional clean finishes from
DAgger. Both new models finished all 12 random starts there but missed
the stationary spawn, which the tracker finished. On A05 each learned
model finished once cleanly. On A10 the GRU improved clean finishes
from two to four while disturbed finishes fell from four to one.

All four drivers finished the same five of ten disturbed drives on
the five starts they all completed cleanly. On A04 forcing right
changed just one decision on average for both new models. Forcing
left changed all 12 and put them roughly 30 m off their clean paths
a second later. The changed-decision thresholds are exploratory
checks prompted by this asymmetry. Even the stricter subset has
different initial displacements and clean paths between drivers.
These results show better clean driving on familiar starts with
little evidence of improved recovery.

| Unseen A13–A15 | Tracker | Original learner | DAgger | DAgger + GRU |
| --- | ---: | ---: | ---: | ---: |
| Clean checkpoint crossings in 36 drives | 8 | 6 | 6 | 8 |
| Disturbed checkpoint crossings in 72 drives | 19 | 17 | 14 | 14 |
| Finishes / 108 | 0 | 0 | 0 | 0 |
| Mean initial distance on 43 stronger interventions (m) | 0.203 | 0.189 | 0.145 | 0.146 |
| Mean distance after 1 s on those 43 (m) | 4.118 | 2.712 | 2.219 | 2.066 |

Here the stronger interventions again changed at least six decisions
for every driver. The GRU stayed closest to its clean trajectory on
average, but all four drivers diverged from their own paths over that
second. Neither new model improved progress after a disturbance.
All learned drivers ran with forecast feedback and no recalled view
on every unseen start. Keep the new models opt-in. A next experiment
could reward progress after an unexpected intervention directly,
including situations where the tracker also fails.

### Rewarding progress after random steering disturbances

Start from the recurrent DAgger driver. Use an evolution strategy
to optimise the 32 weights that convert the correction GRU state to
a steering adjustment. The shared weights affect both mirrored views
from the first correction onward. Keep all other weights fixed.
The driver sees the normal visual inputs and delayed plans. It has
no access to the intervention schedule, position, reward or simulator.
System One still has a 100 ms motor delay and System Two publishes
at 50 Hz with 600 ms latency.

Run 12 updates with generator seed 671302. Each update tries 12
independent perturbations, four per practice map (A04, A05, A10).
For each, add and subtract the same Gaussian vector with component
standard deviation 0.04 in two fresh drives with identical starts
and disturbances. Force left or right while preserving the pedals
for 120, 200 or 280 ms, starting at a random 200 ms interval from
1.8 to 4.8 seconds. The environment scores official checkpoints
(0.2 each) and finishes (1.0) after the first free command can reach
the game. Discount these values linearly by up to 20% by the end
of the 18-second practice window. A05 finishes typically take longer,
so progress there relies heavily on checkpoints.

Weight each standard normal direction by the difference in returns
and sum. Limit each step to 0.055 and total displacement from the
original weights to 0.25 in Euclidean norm. Use the last update
without selecting on the evaluation maps. No teacher labels are
collected during this experiment.

Evaluate each model on eight fresh starts per map (seed 803941).
Repeat each clean start with forced left and right steering. Shift
the onset grid by 100 ms and use 180 and 260 ms pulses. Allow
36 seconds per drive. These results use a different schedule and
time limit from the fixed four-second comparison above. The parent
and updated model can take different lines before a disturbance.
Count how many 20 ms decisions the override actually changes for
each, and separately check starts both complete cleanly.

Of 144 practice pairs, 77 produced different returns (25 on A04,
48 on A05 and four on A10). Replaying the logged paired returns
reproduced the final steering weights. The table uses the same
starts for every driver. The last three rows select starts using
only the recurrent parent and its reward-trained descendant.

| Familiar finishes | DAgger | DAgger + GRU | Reward-trained GRU |
| --- | ---: | ---: | ---: |
| Clean / 24 | 10 | 11 | 9 |
| Disturbed / 48 | 10 | 15 | 12 |
| At least half the decisions changed for both / 36 | 4 | 9 | 6 |
| Both finished cleanly / 18 disturbances | 9 | 11 | 10 |
| Both conditions / 12 disturbances | 4 | 6 | 5 |

Compared with the recurrent parent, training gained one disturbed
finish on A10 and lost four across A04 and A10. Neither finished
a disturbed A05 drive. Mean return on fresh disturbed starts fell
from 0.366 to 0.298, so the training objective also regressed.

On unseen A13–A15, all three drivers finished zero of 72 attempts
each. The reward-trained driver passed five checkpoints cleanly
and eight after disturbances, against three and four for its parent.
DAgger without correction memory passed four and nine respectively.
This small sample gives no clear evidence of transferable recovery.
Keep the reward-trained driver opt-in. A more targeted follow-up
would compare proposals from identical approach trajectories during
practice and give credit for incremental progress on failed runs.

### Learning to recognise progress from experience

Sparse praise can teach an agent that certain observations tend to
precede good outcomes. The game-independent value model in
`crates/trackmania/value.py` accepts sequences of timestamped observation
vectors and scalar feedback events. It learns the expected sum of future
feedback, with each reward discounted by exp(−delay / τ). Observations
at or after an event receive no credit for that event. This is learned
anticipation of an external reward. Discovering new goals or developing
intrinsic motivation remains a separate problem.

The Trackmania adapter samples a pooled 20 × 10 road mask every 100 ms
and appends the change since the previous sample. Neither the map ID,
timestamp, intervention, simulator state nor checkpoint counters enter
the network. The adapter supplies the existing checkpoint and finish
rewards of 0.2 and 1.0 for training. A 64-unit ReLU layer predicts a
scalar return with τ = 4 seconds. The 18-second practice cutoff counts
as terminal, so later rewards cannot be learned from those episodes.

#### One map before three

Start the value models from scratch on 128 A04 episodes. The underlying
driver is the existing recurrent DAgger checkpoint with prior experience
on all three practice maps. A04 gives frequent positive feedback. Add
64 episodes each from A05 and A10, retaining all A04 episodes and
continuing from the first stage's value weights. Train 20 epochs per
stage with a fresh Adam optimiser. A04 supplies half the second-stage
episodes. This tests a curriculum for value learning and steering
adaptation. It does not train the entire driver from scratch or compare
with a simultaneous three-map start.

For each random start and steering disturbance, collect two drives
with opposite perturbations of the parent's 32 steering output weights.
Use the same exploration data for the control and value-guided arms.
Keep both members of a pair in the same fold across both stages.
Train a separate value model on each half and use it to score the
other half. This prevents a critic from grading a drive it memorised.

The reward-only control scores actual discounted feedback beginning
at the first observation after control returns. The other arm averages
that score with four estimates of the same return. Each estimate counts
rewards up to a cutoff and adds the discounted value of the observation
there. Use cutoffs of 0.5, 1, 1.5 and 2 seconds and zero continuation
after termination. This gives a learning signal even for pairs with
identical sparse outcomes. A value prediction can also introduce error.

Weight each perturbation direction by the difference in the two scores,
sum and take a step of length 0.08 for each arm. Stage two adds a second
step using the combined data. This is an offline update from fixed
parent trajectories. No model sees a practice reward or queries the
simulator while driving. The critic influences steering through the
learned weights. System One and System Two retain their 100 ms and
600 ms delays.

| Training stage | Pairs | Different sparse scores | Different blended scores | Held-out value MSE | Training mean predictor MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| A04 | 64 | 42 | 64 | 0.01890 | 0.07039 |
| A04, A05, A10 | 128 | 75 | 128 | 0.01011 | 0.03364 |

The table counts paired differences above 0.000001. Each row measures
error on its own mix of observations. Use identical parent trajectories
to compare prediction quality between stages.

#### Driving and prediction checks

Use eight fresh starts per map (seed 306229). Repeat each start with
left and right overrides of 180 or 260 ms at random times on the
held-out grid. Allow 36 seconds per attempt. Count a strong disturbance
only if it changes at least half of the intended steering decisions
for every driver. Shared successes are starts all five finish cleanly.
The parent is recurrent DAgger. Each sparse column uses the same data
and steering step size as the adjacent value column.

| Finishes on A04, A05 and A10 | Parent | Sparse, one | Value, one | Sparse, three | Value, three |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean / 24 | 10 | 8 | 10 | 11 | 9 |
| Disturbed / 48 | 11 | 13 | 15 | 13 | 10 |
| Strong disturbances / 31 | 5 | 7 | 7 | 6 | 3 |
| Disturbed on shared successes / 16 | 11 | 11 | 12 | 12 | 9 |
| Strong on shared successes / 9 | 5 | 5 | 5 | 5 | 3 |

A04-only value guidance gained three disturbed finishes and lost one
against its control. Its advantage disappeared on stronger disturbances.
The three-map value update gained one and lost four against its control.
On A04, all five finished every clean start, but the value-guided
driver dropped from 12 disturbed finishes to nine when the curriculum
expanded. The strong shared subset covers A04 alone and is too small
to establish a general recovery advantage.

| A13–A15 | Parent | Sparse, one | Value, one | Sparse, three | Value, three |
| --- | ---: | ---: | ---: | ---: | ---: |
| Checkpoints in 24 clean drives | 3 | 2 | 4 | 6 | 4 |
| Checkpoints in 48 disturbed drives | 8 | 5 | 6 | 10 | 9 |
| Checkpoints in 26 strong disturbances | 5 | 3 | 4 | 6 | 4 |
| Finishes / 72 | 0 | 0 | 0 | 0 | 0 |

All but one crossing occurred on A13. Value guidance after three maps
reached one A14 checkpoint under disturbance. There were no A15
crossings. No driver demonstrated reliable transfer to unseen maps.

Replay the parent trajectories with observation logging and check
that starts and official splits agree. Average the two critics at
each stage and score their predictions over the full 36-second window.
A short 18-second check missed every unseen reward. Also score the
subset of observations with positive future return, since long
unsuccessful drives favour a predictor that always outputs zero.

| Return MSE | Zero prediction | A04 only | Three maps |
| --- | ---: | ---: | ---: |
| Familiar, 19,852 observations | 0.02120 | 0.07575 | 0.00716 |
| Familiar before feedback, 3,416 | 0.12319 | 0.05377 | 0.02159 |
| Unseen, 25,920 observations | 0.00034 | 0.05031 | 0.00548 |
| Unseen before feedback, 2,970 | 0.00296 | 0.16100 | 0.01483 |

Adding maps improved prediction accuracy, but the zero predictor still
won on unseen maps even before feedback. At the first observation
after release the held-out critic correctly ranked the better practice
drive in 23 of 42 unequal pairs on A04 and 43 of 75 across three maps.
Lower prediction error alone did not reliably identify better steering.
Keep both policies experimental. A useful next comparison would keep
the approach identical until release, then train on the relative
outcomes of different actions from that shared situation.

### Continuous practice on A01

Keep the curriculum on one map until a driver can both finish and
recover. A repeated start can hide brittle steering, so pair a clean
drive with left and right disturbances on every new start. Lateral
offset spans ±0.75 m and forward speed spans 0–5 m/s. The environment
forces one steering direction without announcing the start or release
to the driver. Score official crossings within 36 seconds.

This experiment isolates a small learnable controller. Early trials
following the CNN's own fast laps often lost alignment. We selected
TMX 9141003 from the existing A01 training examples in exploratory
drives. Render it once, verify its splits and store a sequence of
80 × 45 road masks and intended keys aligned to the 100 ms
motor delay. This gives the driver a human route in advance. It is
specific to A01 and uses neither the CNN nor a live System Two planner.

At 50 Hz the controller aligns visible asphalt to the reference by
fitting lateral displacement, heading and position in the sequence
with three regularised least-squares steps. It assumes a locally flat
road. Exclude the area around the car and its shadow because these
stay centred even when the driving line changes. Jumps and collisions
can break the ground plane assumption. For the first
600 ms it accelerates while estimating alignment. Then it adjusts
reference steering, follows the matched pedal inputs and converts turns
into keyboard taps. Only rendered frames and the clock enter live
inference. Simulator poses stay in the renderer.

Rounds one to eight each test the current weights and two pairs of
opposing perturbations on three new starts. The five weights control lateral
correction, heading correction, turn damping, steering timing and
clearance from the edge. The clearance signal averages left/right road
coverage over the next 900 ms of the stored drive. Each checkpoint
earns 0.12 and a finish earns 1, discounted linearly by up to 10% for
elapsed time. The highest total wins, retaining the incumbent on a
tie. Save all attempts and atomically replace the checkpoint after
each round. Only the driver's own practice outcomes select updates.
Three starts give a noisy estimate and a winning update can regress.
After the first four rounds, scale the perturbations to 40% of their
original size to explore closer to the current weights.

Practice uses 120, 200 or 280 ms pulses starting at 1.8–4.8 s.
Tests use separate seeds and 180 or 260 ms pulses starting at
1.9–4.9 s. Report all finishes and separately count recoveries where
the clean drive finished and the override changed at least one key.
The provisional threshold requires at least 20 starts, 90% clean
finishes and 80% finishes in each direction. In each direction at
least 80% of starts must qualify for paired recovery and at least
80% of those must finish. Test the same starts with pulses shifted
ten seconds later to probe recovery outside the practice window.
Repeat on fresh panels before expanding the curriculum.

The first implementation always accelerated and included the car
and its shadow in the alignment. Four rounds gave 5/20 clean finishes
and 2/20 left and 1/20 right on panel 1. Masking the car and using
the stored pedals together improved the incumbent policies from 9
to 26 finishes in 36 repeated practice attempts. Their individual
contributions are unknown. Restart learning with both changes and
reserve fresh panels for scoring.

Each of the first two blocks uses 180 attempts on 12 random starts.
Each test panel has 20 new starts. Paired columns show successful
recoveries among starts with a clean finish and changed steering.

| Panel | Rounds | Clean | Left | Right | Paired left | Paired right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0 | 13 | 12 | 12 | 9/13 | 7/13 |
| 2 | 4 | 16 | 16 | 14 | 14/16 | 10/16 |
| 3 | 0 | 14 | 14 | 12 | 8/14 | 10/14 |
| 3 | 4 | 15 | 18 | 15 | 15/15 | 10/15 |
| 3 | 8 | 18 | 16 | 10 | 14/18 | 9/18 |
| 3 late | 8 | 18 | 13 | 5 | 7/13 | 5/18 |

The eighth checkpoint completed the default stationary start in
25.21 s and reached both checkpoints on every clean start on panel 3.
It finished only 6 of 20 starts in all three early conditions, down
from 10 at round four. Five late left overrides changed no keys.
Late right overrides changed keys on every attempt. Even among the
18 clean finishers only five finished after that disturbance.

Keep A02 out. The clean target on one small sample does not establish
reliability. A total reward can hide a regression in one direction.

#### Checking proposed updates on fresh practice starts

From round nine, try five settings on four new starts each. Each
start gets one clean attempt and left and right disturbances at
both timings. Rank by the lowest finish count across these five
conditions, then the number of starts finished under all five,
then total finishes. A tie keeps the incumbent. Lap times and
partial crossings no longer decide which weights to keep.

Test the winning challenger and incumbent on six further practice
starts. Require a strictly better ranking there, with no drop in
clean finishes, total finishes or the smaller of the two timing
counts for either direction. Individual conditions can still regress.
Record the comparison even when the candidate is rejected. Each
round gets new seeds, including after a rejection. The mixed test
compares with round eight on separate matched starts. Late pulses
are now part of practice. Test durations and onset grids remain
held out. Training counts all finishes, while paired recovery
reporting still excludes overrides that changed no keys.

Round nine improved from 18 to 24 finishes in 30 validation attempts.
The weakest condition rose from one to three finishes out of six.
Round ten improved from 19 to 22 and the weakest condition rose
from one to two. Both proposals passed. The two rounds used 320
attempts in total.

Panel 4 used 20 fresh starts and 100 attempts per checkpoint.
The final column counts starts that finished in all five conditions.

| Round | Clean | Early left | Early right | Late left | Late right | All five |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 19 | 18 | 13 | 15 | 5 | 1 |
| 10 | 19 | 17 | 17 | 16 | 4 | 2 |

Round ten passed the provisional early test. On clean finishers it
recovered from 16/19 effective overrides in each early direction.
Late recovery was 13/16 left and 4/19 right. Late right remained
the weakest condition, with 12 first checkpoints, eight second
checkpoints and four finishes. The default start finished in 25.17 s.
This small comparison changes practice timing and selection together,
so it cannot isolate the benefit of validation alone. Stay on A01.

### Scheduling practice by experience

A practice scheduler chooses experiences to revisit. The driver
still chooses actions. An arm is a group of similar observation
sequences. Its ID has no fixed meaning within or across games.
The scheduler accepts observations, success estimates and learning
feedback. Only the adapter knows how to reproduce situations and
measure success. No simulator state enters the scheduler.

The long-term design uses representations learned from observation
history, recent actions, System Two memory and prediction errors.
As the representation changes we could split or merge arms and
revisit forgotten skills. Estimate the value of a practice decision
from local improvement, transfer to other arms, forgetting and
practice cost. Discount old evidence as the agent learns. A skill
that is difficult but currently impossible should lose priority
when attempts repeatedly produce no improvement. Longer-term effects
such as one skill unlocking another may require a sequential model.

#### A01 pilot

Hold the controller family fixed. Start with checkpoint ten and its
four round-eleven perturbations. Run all five on 12 new starts under
four disturbances each, giving 240 measured practice outcomes.
Cache this table so each scheduling decision can reveal the result
of trying each setting on the selected example. This supports many
matched scheduling trials at a fixed simulation cost. It cannot
estimate the effect of training an unrestricted neural policy.

For the initial driver, log eight 20 × 10 pooled asphalt masks 100 ms
apart beginning on the first sample after the last forced action has
cleared the motor delay. Concatenate the mean mask and last minus
first mask. Fit eight principal components and four k-means clusters
with 20 initialisations on the 48 windows. We chose the cluster count.
There are no direction, time, reward or map labels in the clustering.
The groups stay fixed throughout each schedule.

Use the first eight starts (32 examples) for selection. Reserve the
last four starts (16 examples) as feedback for the scheduler. Both
sets are practice data. Each run draws 12 different examples. Random
practice samples uniformly from the remaining examples. The bandit
samples a linear reward model with one coefficient per arm and a
shared coefficient for the fraction of remaining examples in that
arm the initial driver failed. Give difficulty a weak positive prior
of 0.1. Use unit prior precision, Thompson sampling with noise scale
0.1 and a discount of 0.9 on accumulated evidence. Draw uniformly
within the selected arm.

After every draw, propose the controller with highest summed
checkpoint and finish score over examples selected so far. Reward
the bandit with the change in finish rate from the previous proposal
on the feedback set, averaging overall and same-arm changes equally.
Use overall change alone for arms missing from feedback. Negative
changes penalise forgetting and every pull has the same nominal cost.
At the end keep the proposal only if it beats the initial driver on
feedback finishes. This simpler acceptance rule replaces the five
condition check for this offline comparison because the practice
table contains only disturbances. Both schedulers use the same rule.
The feedback set is reused and can itself be overfit.

#### What the clusters captured

| Arm | Early L/R | Late L/R | Initial finishes | Random draws | Bandit draws |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 7/5 | 1/0 | 7/13 | 338 | 405 |
| 1 | 5/5 | 3/2 | 12/15 | 536 | 346 |
| 2 | 0/1 | 4/5 | 7/10 | 282 | 389 |
| 3 | 0/1 | 4/5 | 5/10 | 380 | 396 |

Across 24 matched left/right pairs, 20 shared a cluster. Arms 0 and
1 mostly represented early views with visible road concentrated on
opposite sides of the lower image. Arm 2 had a diffuse average mask.
Arm 3 contained nine late disturbances around 12.6–13 seconds.
Two overrides in arm 3 changed no keys. These are visual groupings.
There is little evidence here for distinct left and right recovery
skills. Cluster numbering can permute across numerical libraries.

Use 128 scheduler seeds per method and a separate test panel (seed 5)
with 20 new starts, one clean drive and four disturbances apiece.
All five settings run the same panel, giving 500 test drives.
Average their results according to the settings chosen by each
scheduler. Repeated draws from the same table measure scheduling
variability. They do not create 128 independent test panels.

| Selection | Clean finish | Disturbed finish | Paired recovery | Late right finish |
| --- | ---: | ---: | ---: | ---: |
| Checkpoint 10 | 80.0% | 61.3% | 62.3% | 20.0% |
| Random | 77.7% | 60.1% | 59.3% | 24.5% |
| Bandit | 77.3% | 59.9% | 58.6% | 25.3% |

Paired recovery divides total recovered attempts by total effective
overrides with a matching clean finish, pooled across schedules.
Late right finish counts all late right attempts. Both methods
averaged 1.03 out of 20 starts finished under all five conditions.
Before the feedback check, paired recovery was 57.1% for random
selection and 56.8% for the bandit.

The bandit spent fewer draws on arm 1 and more on arms 0 and 2.
It chose the second perturbation 66 times after validation compared
with 55 for random practice. That setting gained two late right
finishes relative to checkpoint ten but lost five early left finishes.
Neither scheduler improved overall recovery. Keep checkpoint ten
active. A useful next test would include action history and visual
prediction errors in the embeddings, then check whether opposite
mistakes at the same location separate on multiple fresh panels.

#### Experience embeddings for practice

Can a scheduler recognise the same mistake in different places?
Repeat the pilot with its original 48 discovery attempts, 128 seeds,
five steering settings and 500 test drives. Verify that re-rendering
the initial driver reproduces the starts, actual intervention counts,
visual windows and splits. Keep the steering policy fixed across
methods. The base System One CNN has a convolution with eight filters,
a 32-unit dense layer and a four-output projection. Its recurrent
variant adds a 128-unit GRU with a residual projection. This pilot
uses the map-specific visual tracker, so train a separate observer
to supply recurrent features. No System Two planner runs here.

Fit a 32-unit GRU for 100 full-batch Adam updates on 32 separate
A01 drives from eight other starts. At 10 Hz it receives a pooled
road mask and the fraction of the preceding 100 ms spent holding
each key. Reconstruct applied commands after the steering override
and 100 ms motor delay. Predict the next mask change and future
discounted return with a four-second time constant. Each checkpoint
pays 0.12 and a finish pays 1. Mask padding and missing terminal
transitions. Reset state on each attempt.

Use the original eight-frame windows. Add four blocks to the mean
and change in the mask. These contain the applied key history
including 400 ms before the window, the recurrent states, signed
errors against the preceding visual forecast and successive changes
in predicted return. Only past and current observations and actions
enter these features. Centre each block and normalise its total
variance across examples before the same eight-component PCA and
four-cluster fit. Reuse the bandit, selection budget and acceptance
rule. Removing a block only affects clustering. For example, the
forecast still comes from a recurrent model when memory is omitted.

On discovery windows the visual forecast had mean squared error
0.0387 versus 0.0717 for repeating the previous mask. Return error
was 0.00116 versus 0.00953 for predicting zero. For each window find
its nearest recurrent state sequence from a different start. The
median gap in disturbance onset was 200 ms, the same as for visual
features alone. This suggests memory encodes course position.

| Full embedding arm | Early left / right | Late left / right | Initial finishes |
| --- | ---: | ---: | ---: |
| 0 | 7 / 5 | 1 / 1 | 7/14 |
| 1 | 0 / 0 | 3 / 2 | 4/5 |
| 2 | 5 / 6 | 3 / 4 | 14/18 |
| 3 | 0 / 1 | 5 / 5 | 6/11 |

Arm 1 isolates mistakes at 14.0–14.8 seconds. Arm 3 concentrates
around 12.8–13 seconds and includes two overrides that changed no
keys. Arm 2 mixes both timings. None of these groups consistently
separates steering direction.

| Selection | Opposite pairs together (of 24) | Paired recovery | Late right finish |
| --- | ---: | ---: | ---: |
| Random | — | 59.3% | 24.5% |
| Visual only | 20 | 58.6% | 25.3% |
| All five blocks | 21 | 58.6% | 25.2% |
| Omit visual block | 8 | 59.4% | 24.2% |
| Omit actions | 22 | 59.0% | 24.8% |
| Omit memory | 5 | 60.4% | 23.0% |
| Omit forecast errors | 21 | 58.6% | 25.2% |
| Omit value changes | 14 | 58.8% | 25.1% |
| Difference from matched clean attempt | 11 | 59.4% | 24.1% |

The memory omission produced one arm with 19 right disturbances
and another with 16 left and one right. Its higher overall recovery
mostly reflects retaining the initial driver 88 times out of 128,
compared with 69 for random selection. Checkpoint ten alone scored
62.3%. These comparisons share a single test panel. Treat the
omissions as exploratory and keep the initial driver.

A second diagnostic used 12 additional clean replays. Subtract
each clean feature block at the same elapsed time and start before
normalising. This requires reproducible starts. One group contained
seven right disturbances, one eight left disturbances and one 30
mixed cases. The remaining three all forced right for 280 ms at
12.8 seconds. All three finished cleanly. All five settings failed
all three disturbed starts. The bandit sampled that group 363 times
versus 135 under uniform practice across the schedules. More practice
on a weakness cannot help if every available response fails. A useful
follow-up is to expand the available actions and measure recovery
at neighbouring timings on fresh starts.

### Direct reinforcement learning for recurrent System One

Give each practice scheduler the same trainable driver. Both start
from the A01 TMX imitation checkpoint. The new layers initially
preserve its function. After initialisation, official crossings
provide the learning signal. The driver has no reference trajectory,
planner, pose input or intervention flag. The strategy stays neutral.
The separate observer only helps group practice opportunities.

The 50 Hz policy takes the current 40 × 20 road mask and its change
over 100 ms. Follow the original eight-filter convolution with a
horizontal and a vertical depthwise convolution, each with three
taps per channel, zero padding, ReLU and identity initialisation.
The dense layer has 32 units. A 128-unit GRU adds a residual to the
four keyboard logits through an initially zero projection. Average
the original and reflected predictions after swapping left and right.
Maintain separate recurrent state for each view and reset on spawn.
Use the existing tap accumulator and 100 ms motor delay.

#### Updating the policy from its own drives

Run four attempts on each selected start and disturbance. During
practice add independent Gaussian noise with standard deviation 0.35
to each averaged logit on each frame. The noisy logits are the
continuous policy sample. The environment converts them into keys
and occasionally overrides steering. REINFORCE only needs the
log probability of the sample. There is no gradient through the
keyboard, renderer or simulator.

Each checkpoint pays 0.2 and finishing pays 1. At each intention
discount future crossings exponentially with a six-second time
constant, starting after the motor delay. Exclude crossings at or
before the earliest possible effect. Subtract the average of the
other three attempts' returns at the same time. Multiply this
advantage by the sampled noise divided by its variance to obtain
the ascent direction for each mean logit. Replay the actual masks
through both views and backpropagate through the entire episode.
Normalise the combined gradient to unit norm before an Adam update
at learning rate 0.0001. Zero gradients skip the update. The
recurrent projection must first move away from zero for the gates
to receive a gradient.

#### Comparing schedules

Collect 32 disturbed drives from the initial CNN on eight practice
starts. Use the existing observer with the visual, action, prediction
error and value change blocks. Omit the raw recurrent state from
clustering based on the earlier direction separation experiment.
The driving network still uses its own recurrent state. Fit four
arms once and use initial finishes as competence estimates.

Each scheduler draws 12 distinct situations without replacement.
Random practice is uniform across situations. The discounted
Thompson scheduler observes the change in time-weighted crossing
score on a separate random start with the selected pulse before
and after each update. Each new pulse probe uses a fresh start.
Both methods run the same probes and use matched exploration noise
by update number. The probe score only updates the bandit. There
is no checkpoint selection on the test set.

| Arm | Discovery finishes | Random draws | Bandit draws |
| --- | ---: | ---: | ---: |
| 0 | 3/14 | 7 | 1 |
| 1 | 1/3 | 1 | 0 |
| 2 | 2/13 | 4 | 11 |
| 3 | 1/2 | 0 | 0 |

Arm 2 contained 12 left disturbances and one right disturbance.
The bandit practised seven early left, four late left and one late
right. Random practice drew three early left, four early right,
one late left and four late right. Exploration yielded 8/48 and
23/48 finishes respectively. Those figures reflect different
practice situations. Both policies performed 12 nonzero updates.

Freeze the three checkpoints and disable exploration for panel 6.
Each of 20 new starts gets a clean drive plus early and late steering
overrides in each direction. Count paired recovery only where the
clean drive finished and the override changed at least one key.

| Policy | Clean | Early left | Early right | Late left | Late right | Paired recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 7 | 7 | 6 | 7 | 6 | 9/24 |
| Random | 7 | 3 | 5 | 6 | 7 | 4/25 |
| Bandit | 4 | 5 | 3 | 4 | 9 | 4/15 |

No policy finished all five conditions on any start. The two trained
policies finished disjoint sets of clean starts. Their paired recovery
rates therefore describe different situations. The bandit finished
21 of 80 disturbances, random practice 21 and the initial policy 26.

#### Isolating the approach to a mistake

Run both learners on the 24 effective interventions where the initial
driver finished the corresponding clean start. Let that initial
driver control the car through the intervention while the learner
updates its recurrent state on the actual frames. Hand over at the
first unforced intention. The last 100 ms of commands already in the
queue still apply. Verify identical starts and intervention counts.
Repeat the handoff without an intervention at the same time to test
whether the learner can continue an undisturbed drive. These 96
additional attempts use the same test panel and do not update weights.

The bandit learner finished 3/24 disturbed handoffs and the random
learner 2/24. The initial driver finished 9/24 on those same pulses.
Both learners finished 7/24 clean handoffs. Neither finished both
members of any handoff pair. A single training seed, seven distinct
cleanly finishable starts and weak clean continuation give little
evidence of a scheduler advantage. The initial driver defines this
subset, so it is especially favourable to that driver.

Keep all three neural drivers experimental and the separate A01
school checkpoint unchanged. The bandit timed out after one checkpoint
on start 6673369883302832487. The README uses a verified 29.04 s
finish on start 11675483645396738861. A future comparison should
reserve some practice for clean driving and constrain how much an
update can move the policy away from successful behaviour.

### Clipped actor-critic practice

Keep the recurrent CNN, 100 ms motor delay, crossing rewards,
exploration noise, training starts and evaluation panel from the
REINFORCE experiment. Restart both policies from the same A01
imitation weights. Test a combined change to the learning rule,
practice mix and scheduler. This comparison cannot attribute any
gain to one component alone.

* A separate 64-unit value network predicts discounted return from
  the pooled road mask and its change over 100 ms. Compute Monte
  Carlo advantages against the critic before fitting it on the
  current four attempts. Align return targets with the earliest time
  a command can affect the game. Fit for three epochs per update.
* Standardise advantages over the batch. Run two full-batch Adam
  steps at 0.00002 using the PPO clipped objective. Compute the joint
  Gaussian likelihood ratio for all four sampled logits, keeping the
  original means and noise fixed across epochs. Clip the surrogate
  ratio at 0.8 and 1.2. This limits the incentive for large changes
  without imposing a hard bound on the resulting policy.
* Keep the last 12 successful trajectories in memory. On each update
  with previous successes, replay one sequence and penalise deviation
  from its original mean logits with a quarter-weight Gaussian KL
  penalty. Backpropagate through the full sequence. Replay examples
  never enter the on-policy advantage or importance ratio.
* Reserve one of four exploratory drives per update for an undisturbed
  start. The remaining three share the chosen pulse. Each scheduler
  gets 12 updates and the same before/after probe budget. The bandit
  samples among unvisited arms until it has practised each cluster
  once, then samples normally. The random control draws situations
  uniformly without replacement throughout.

Reuse the 32 initial discovery results and the 100 baseline evaluation
drives. Each training schedule uses 48 exploratory drives and 24
probe drives. Score the two final policies independently from spawn
and using the shared approach above. For an additional check on
policy changes, rerun the first four discovery situations with the
initial network. Feed the same recorded frames to all five policies
and compare the mean absolute change in requested steering before
conversion to keyboard taps.

Both schedules used replay on 11 of 12 updates. The bandit drew
from the four arms 1, 2, 7 and 2 times. It still missed early right
pulses, since arm membership does not uniquely determine direction
or timing. The random schedule drew 7, 1, 4 and 0 times. On 6,627
matched frames, mean absolute steering changes from initialisation
were 0.00150 for PPO bandit and 0.00092 for PPO random. REINFORCE
changed steering by 0.00864 and 0.01398 respectively.

| Driver | Clean | Early left | Early right | Late left | Late right | Paired recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 7 | 7 | 6 | 7 | 6 | 9/24 |
| REINFORCE random | 7 | 3 | 5 | 6 | 7 | 4/25 |
| REINFORCE bandit | 4 | 5 | 3 | 4 | 9 | 4/15 |
| PPO random | 4 | 6 | 4 | 4 | 5 | 4/14 |
| PPO bandit | 6 | 3 | 2 | 6 | 5 | 6/21 |

Each finish column has 20 starts. Paired recovery requires an
effective override and a clean finish on the same start. Both PPO
drivers scored 28.6% on this measure, but only one start was
cleanly finishable by both. All six paired recoveries for the
PPO bandit came from late pulses.

Use the same 24 effective interventions on seven starts that the
initial driver finished cleanly. Hand over control at the first
unforced intention. Repeat each switch without a disturbance.

| Receiving driver | Clean handoffs | Disturbed handoffs | Finished both |
| --- | ---: | ---: | ---: |
| Initial driver continues | 24 | 9 | 9 |
| REINFORCE random | 7 | 2 | 0 |
| REINFORCE bandit | 7 | 3 | 0 |
| PPO random | 13 | 9 | 4 |
| PPO bandit | 0 | 5 | 0 |

Random PPO matched the starting network on disturbed handoffs, yet
finished only four paired controls and disturbances. The bandit
driver failed every undisturbed handoff. Small average changes in
steering on fixed frames did not preserve closed-loop performance.
Neither schedule beat the initial policy across full drives. Keep
both opt-in. These results cover one training seed and one reused
panel. A useful follow-up would check candidate updates on clean
continuations and disturbed starts before accepting them, reserving
a fresh panel for scoring.

### Continuous joint learning on A01

Start both systems from random weights and sample 90 whole laps
with replacement from the three A01 training demonstrations (ghosts
0, 1 and 3). Use both views of the same lap in the mirror ensemble.
Learn keyboard intentions by binary cross entropy and road occupancy
600 ms ahead by fractional binary cross entropy. This is repeated
study of three examples. There are no TMX weights, manoeuvre labels,
additional teachers or stored driving lines.

System Two runs a two-block causal transformer at 10 Hz. Each request
contains the current 40 × 20 asphalt mask and the masks 100 and 200 ms
earlier. At spawn repeat the earliest available mask. Both attention
histories reset on each drive. The planner emits 32 bounded continuous
values and predicts a 4 × 8 pooled mask. The environment queues every
message for 600 ms, so several requests can be in flight. When a
message arrives, append its learned values and the current mask minus
the prediction to the CNN features before the dense layer. Recompute
the discrepancy at 50 Hz while holding the message until the next
delivery. The channel starts at zero. The recurrent driver issues
keyboard commands with a further 100 ms motor delay.

Motor loss propagates through every use of a delivered message and
the prediction error into the transformer. A separate visual loss
compares forecasts with the actual mask at delivery. Only the loss
computation sees future frames. Gradient tests probe both channel
halves with the visual loss disabled.

#### Autonomous practice

Each round draws two fresh random starts and tries a clean and
disturbed drive from each. Alternate left and right across early and
late pulses. This fixed mix isolates joint learning and needs no
pretrained scheduler or observer. Use the clipped actor-critic
objective above with a shared crossing return for the entire policy.
Fit the critic to the agent's own drives. Keep visual prediction as
an auxiliary loss with weight 0.05 averaged over the four attempts.
Only self-driven finishes can enter replay. There is no demonstration
replay after initialisation, and no score threshold for accepting
updates.

Persist both models, actor Adam moments, critic parameters and random
state, replay contents and round number. The critic restarts its Adam
moments on each fit. Practice starts and exploration noise are seeded
by round. An interrupted run resumes from the last complete round.
Only training state persists between drives. The driver never gets
a live copy of a simulator, future outcome, pulse schedule or pose.

#### First joint practice results

One run of 12 rounds gave one first checkpoint crossing in 48
attempts and no finishes. The first round provided no external
reward and the critic initially predicted zero. The motor policy
changed in 11 rounds and the planner in all 12. Later motor updates
can come from critic estimates and optimizer momentum even on
rewardless rounds. No finish entered the replay buffer.

Panel 7 uses 20 new starts, each clean and with early and late
overrides in both directions. Each row covers the same 100 drives.
Muting zeros both the message and the prediction error while keeping
the practised motor network and its recurrent memory.

| Policy | First checkpoint | Second checkpoint | Finish |
| --- | ---: | ---: | ---: |
| After three demonstrations | 11 | 1 | 0 |
| After autonomous practice | 3 | 0 | 0 |
| After practice, System Two muted | 15 | 2 | 0 |

No clean drive finished, so conditional recovery is undefined.
Removing the channel helped on these starts. The comparison cannot
separate the learned message from forecast error or establish what
a separately trained solo policy would do.

Score the 600 ms forecasts on the same five initial-driver trajectories
from the first panel start. Mean squared error fell from 0.2679 to
0.2544. Repeating the current view scored 0.0317. Stationary failure
can favour this simple baseline. Better prediction during practice
did not translate into better driving. Before adding maps, investigate
denser feedback that can be obtained from the agent's own experience
and test whether System One can learn when to discount an unreliable
forecast.

#### Intrinsic motivation and learned trust

Continue from the three-demonstration learner with no further examples.
Carry forward both networks, actor optimizer history, critic, replay and
round counter. Add a progress recognizer and a trainable gate in System
One. Persist their state with the learner. Every attempt starts at the
beginning with a randomized position and speed. A virtual checkpoint
only awards feedback. It never saves or restores a driving state.

**Temporary feedback.** The A01 scorer awards 0.01 on first entry into
each of 16 circles around the first official checkpoint. Radii decrease
from 800 m to 50 m at 50 m intervals. This measures approach and can
reward off-road shortcuts. The first six continuation rounds receive
full credit, followed by three rounds at 75%, 50% and 25%. Starting in
the tenth round, crossings serve only as evaluation labels. Official
rewards stay at 0.2, 0.2 and 1 for the two checkpoints and finish.
Only the environment sees position. Neither network gets gate counts,
route information or simulator access.

**Recognizing progress.** Every 200 ms, pool the rendered road mask
to 20 × 10 and append its change over 100 ms. A separate 64-unit MLP
learns to predict the fraction of virtual gates already reached from
these observations. The critic still estimates future discounted reward.
Score all four drives with the previous recognizer before fitting it on
the batch. Stop fitting when the temporary rewards expire. Clip estimates
to [0, 1] and pay 0.05 times each increase over the episode's best estimate,
using the first estimate as the starting point. Revisiting a score earns
nothing. Recognition errors can still generate false rewards.

**Curiosity.** Remember the initial pooled image and any later image
whose mean squared pixel difference from every remembered image exceeds
0.01 on the unit scale. Each new image earns 0.001 up to 0.02 per drive.
This rewards visual exploration even without external feedback. It
cannot distinguish useful discovery from a novel crash. Both intrinsic
bonuses enter the same delayed return calculation as official rewards.

**Trust.** System Two keeps sending a plan and forecast at 10 Hz with
600 ms latency. Every 20 ms, System One applies a sigmoid to a learned
linear combination of the 32 message components and 32 current forecast
residuals plus a bias. This scalar scales both halves of the input to
the motor policy. The two mirror views share weights and compute their
own gates. The gate begins at 0.5 and learns from action returns through
PPO, with a separate Adam rate of 0.01. Policy gradients also flow
through the gate into the planner. The auxiliary forecast loss remains
active even if advice is discounted. Motor latency remains 100 ms.
The gate measures influence, without a calibrated probability of success.

#### A01 continuation results

Rounds 13–24 added 48 autonomous drives. The motor network, planner
and trust weights all changed in every round. During the 36 attempts
with temporary feedback the car reached the first official checkpoint
five times and the second once. None of the final 12 attempts reached
the first checkpoint. No practice drive finished. The starts and
exploration noise changed each round, so this does not isolate the
effect of fading rewards.

All 48 drives earned the maximum novelty bonus. Estimated progress
added 0.0252 on average. On the final 12 drives the recognizer had
mean squared error 0.0248 against actual fractions reached. Predicting
the average fraction at each elapsed time from the first 36 drives
scored 0.0163. A single short view can look similar at different points
on the road. Test a recurrent recognizer and novelty relative to
previous drives before expanding the curriculum.

On the five reference trajectories from the previous experiment, the
mean gate after delivery was 46.6% with the middle 90% between 34.3%
and 56.3% across both views. Panel 7 below compares the same round 24
policy at different influence settings on 20 clean and 80 disturbed
drives per setting. The round 12 rows use the earlier panel results.

| Round and influence | First checkpoint | Second checkpoint | Finish |
| --- | ---: | ---: | ---: |
| 12 full | 3 | 0 | 0 |
| 12 muted | 15 | 2 | 0 |
| 24 learned | 14 | 0 | 0 |
| 24 full | 2 | 2 | 0 |
| 24 fixed half | 9 | 1 | 0 |
| 24 muted | 15 | 3 | 0 |

Learned trust reached checkpoint one on 2/20 clean and 12/80 disturbed
drives. Muting reached it on 3/20 and 12/80 respectively. Learned
scaling helped early progress compared with full and half influence.
The muted policy still reached further. With zero clean finishes,
conditional recovery remains undefined. This single run changes
multiple training signals together and cannot attribute improvements
to curiosity or progress recognition individually.

#### Episodic planning and a learned world model

System One can react to an unexpected slide with its 100 ms motor
delay. System Two should learn to anticipate situations that require
an earlier choice, such as slowing down to improve a later exit.
On a short familiar track, a reactive policy may already handle most
decisions. A curriculum with different surfaces, longer sequences
and visually similar situations gives us a way to test the value of
planning. Keep the two timescales and the learned trust gate.

**Working memory** stays within the causal transformer for one attempt.
Every 100 ms it proposes an intention and predicts the road mask at
delivery. The 600 ms queue still allows multiple messages in flight.

**Episodic memory** holds up to 1,024 transitions across attempts,
including mistakes. Each contains a 4 × 8 pooled road view, the
32-component intention sent, the view 1.6 seconds after the request
and discounted feedback. Credit starts strictly after the 600 ms
planner and 100 ms motor delays. Store up to ten evenly spaced
transitions per drive per mirror view, discarding the oldest when
full. The separate PPO replay buffer still retains successful drives.
The live planner retrieves by squared distance between views and
receives only the old view and intention. It has no map ID, coordinates,
future observations or access to a simulator. Similar corners can be
confused because the retrieval key lacks history.

**Imagination** uses one learned transition. Ridge regression predicts
the change in road view from the current view, proposed intention,
their elementwise product and a bias. Clip the predicted view to the
unit interval. A second regression scores the predicted view against
discounted feedback, including intrinsic rewards. Compare the original
proposal with a mixture of 65% current proposal and 35% nearest recalled
intention. Send the mixture only if its predicted score improves by
more than 0.0001. The short forecast used by System One remains separate.

The model learns associations from the learner's own attempts. Later
commands also influence each future observation, so a high score does
not establish that the proposed intention caused the outcome. Both PPO
epochs use the same memory as the rollout. Gradients follow the selected
branch into the current proposal, treating retrieval and discrete choice
as fixed. Only after updating the policies do we append transitions and
refit the two regressions. Persist transitions with the joint learner
and reconstruct the regressions on resume. Evaluation cannot write to
either memory.

**Curriculum.** Start from round 24 without further demonstrations.
Keep the existing visual progress recognizer fixed, with no virtual
checkpoint feedback on any map. Continue curiosity and official rewards.
Each round uses two randomized starts, each clean and disturbed.
Spend three rounds on A01. For three more rounds pair A01 with A02.
Then alternate A03 and A02 alongside A01, rotating which map receives
the early disturbance. Every attempt begins at the start. The schedule
advances by practice count, so A01 can remain unsolved.

**Longer-term tests.** Compare retrieval using recent motion or
transformer history with the single-view key. Test longer horizons
against the one-step model, including a separately held-out track.
E02 is a candidate for a future demonstration experiment. First measure
unassisted attempts and then compare equal practice budgets with and
without one example. Keep E02 outside this curriculum. A demonstration
would also need a way to infer intentions from observations and actions,
since a human replay contains no System Two messages.

#### First episodic curriculum results

Rounds 25–36 updated both networks and the trust gate in every round.
The learner retained 960 transitions and five successful drives. The
table uses practice data scored before each update. MSE compares the
1.6 second prediction with the actual future mask. Persistence repeats
the current view. Recall is the mean fraction of proposals replaced by
a blend in the training reconstruction.

| Map | Practice finishes | Prediction MSE | Persistence MSE | Recall |
| --- | ---: | ---: | ---: | ---: |
| A01 | 0/30 | 0.1006 | 0.1248 | 35% |
| A02 | 0/12 | 0.0151 | 0.0101 | 41% |
| A03 | 5/6 | 0.1071 | 0.1554 | 51% |

The first four starts of panel 7 each have a clean drive and early
and late disturbances in both directions. The A03 follow-up uses
12 new starts from seed 495037, each clean and with early left and
right disturbances. Disabling recall also removes the world model's
candidate comparison while retaining the trained transformer and gate.

| Policy | A01 CP1 | A02 CP1 | A03 finishes | Fresh A03 clean | Fresh A03 disturbed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Round 24 | 1/20 | 0/20 | 12/20 | 8/12 | 15/24 |
| Round 36 planning | 6/20 | 0/20 | 13/20 | 8/12 | 13/24 |
| Round 36 recall disabled | 4/20 | 0/20 | 14/20 | 7/12 | 21/24 |

Only the planning policy reached A01 CP2, once. No policy finished
A01 or A02. Mean road occupancy in stored views was 7% on A02, 25%
on A01 and 29% on A03. Check whether the asphalt mask drops useful
surface cues before attributing A02 failures to planning.

On fresh A03 starts the initial policy already finished 23/36 drives.
The trained policy finished 21/36 with planning and 28/36 with recall
disabled. Better prediction than persistence did not imply better
choices. The intervention compares inference settings after shared
training. It cannot tell us whether training without episodic memory
would do better. These samples share starts and use one training seed.

#### Learning a visual encoder

Hold the round 36 driver fixed to test how much its behaviour depends
on the asphalt filter. Collect five autonomous ten-second starts per
map with the original driver and no demonstrations. Sample colours at
5 Hz in a central strip ahead of the vehicle and two side strips at
the same height. Fit one encoder across the first four starts per map,
holding back the fifth. No poses, map labels, renderer materials or
future outcomes enter the encoder.

The proxy task asks whether a pixel came from the centre. It assumes
the driver usually faces usable road. Wide roads also occupy the sides,
and a crashed car can face a wall. An RGB classifier cannot tell two
identically coloured surfaces apart by shape. On the held-out starts,
mean predicted centre probabilities for centre and edge pixels were
0.93 and 0.11 on A01, 0.67 and 0.28 on A02, 0.86 and 0.11 on A03.
These measure the sampling task, not road segmentation accuracy.

Quantize each channel to five bits. A pointwise MLP with 96 one-hot
inputs, 32 tanh units and one sigmoid output learns by cross entropy
on the colour counts. Compile all 32,768 predictions to a lookup table.
Pool scores over 8 × 8 pixels into the existing 40 × 20 input for both
systems. After seeing the soft mask results, also try thresholding each
pixel at 58/64 before pooling. This second comparison is exploratory.
The driving networks, progress model and stored visual memories receive
no adaptation to the new representation.

| Input | A01 CP1 | A02 CP1 | A03 finishes | Additional A03 finishes |
| --- | ---: | ---: | ---: | ---: |
| Asphalt filter | 6/20 | 0/20 | 13/20 | 21/36 |
| Learned probability | 0/20 | 0/20 | 1/20 | 6/36 |
| Learned binary | 0/20 | 0/20 | 0/20 | 1/36 |

All three reached A03 CP1 on every drive in the first panel. On the
additional starts, both the original and binary policies reached CP1
35 times. This localizes much of the regression to later driving.
Keep the asphalt filter as the default. A follow-up could introduce
a learned spatial feature channel alongside the original observations,
train the policy to use it through practice and rebuild memory keys
before removing the original channel.

#### Continuing practice with learned vision

A fixed-policy input swap measures immediate compatibility. To measure
adaptation, resume two independent learners from the complete round 36
state. Give each the same 16 rounds of randomized starts, exploration
noise and forced steering. Each learner drives A01 32 times and A02
and A03 16 times apiece. No further demonstrations enter either run.

The reference keeps the asphalt filter. The other learner starts with
the RGB network reconstructed from the previous autonomous samples,
including its Adam moments. Its initial lookup table exactly matches
the soft mask experiment. Blend the pooled RGB score into the original
input at 25%, 50%, 75% and 100% over four rounds. From round 40 onward
only RGB scores feed the live driver. The shared 40 × 20 input keeps
the original motor and planner weights usable during the transition.

After each four-drive batch update System One, System Two and trust
through PPO and the auxiliary forecast objective. Refit the world
model as new transitions replace old ones. The RGB network gets eight
Adam steps at 0.001 on centre versus edge samples from the current
drives. Driving rewards train the downstream CNN. They do not directly
supervise the RGB classifier. The progress recognizer remains fixed.
Persist both optimizers, the critic and both memories separately for
each learner. Historical observations retain their original encoding
until evicted. By round 52 all 1,024 world transitions in the adapted
learner come from fully RGB-driven attempts. The RGB network still
changes during that period.

On A03 the reference finished 13/16 practice drives and the RGB
learner finished 7/16. Neither finished A01 or A02 during practice.
Both systems and the trust gate changed in every round in both runs.
The RGB lookup table changed in all 16 rounds.

| Matched evaluation | A01 CP1 | A02 CP1 | A03 finishes | Additional A03 finishes |
| --- | ---: | ---: | ---: | ---: |
| Round 36 asphalt | 6/20 | 0/20 | 13/20 | 21/36 |
| Round 52 asphalt | 3/20 | 0/20 | 10/20 | 28/36 |
| Round 36 RGB | 0/20 | 0/20 | 1/20 | 6/36 |
| Round 52 RGB | 0/20 | 0/20 | 2/20 | 4/36 |

On the additional panel both round 52 learners reached A03 CP1 on
36/36 drives. With the original RGB network and the adapted driver,
6/36 finished. With the updated RGB network and original driver,
5/36 finished. Swapping one component back did little to close the
gap. These are the same 12 starts and two disturbances per start as
in the input swap experiment. One training seed and 16 rounds cannot
establish a learning ceiling. Test reward gradients into a spatial
encoder next. Colour and region classification alone may discard
information about boundaries or the approach to a turn.

#### Shared RGB CNN

Learn visual features directly from the same RGB frames for reflexes
and planning. A turn may require a fast correction now while a landmark
can predict what comes next. Let both tasks update a single spatial
encoder. Neither task needs a colour classifier or a road label.

The renderer produces 320 × 180 pixels. Keep the same top 160 rows
and average each 8 × 8 block per colour channel. Centre the resulting
40 × 20 RGB image around zero. A 2 × 2 convolution at stride two
produces 16 ReLU channels. A 1 × 1 convolution with a sigmoid produces
four bounded features at each of 20 × 10 locations. This small encoder
has 276 trainable parameters. Pack each quartet into a 2 × 2 tile,
round to the existing 0–64 scale and share the resulting 800 values.

Packing preserves the input shape of the round 36 networks and lets
both use exactly the same computed features. It costs spatial resolution.
The existing mirror ensemble flips packed tiles and reverses the
horizontal order of features within them. The original RGB frame is
encoded once per observation for the two live systems.

* System One consumes the latest features and their change over 100 ms.
  Differentiate the action loss through the recurrent controller,
  overlapping convolution windows, mirror views and the temporal
  difference, including repeated observations at the start.
* System Two receives three feature frames every 100 ms. Backpropagate
  through its causal attention, delayed intentions, trust gate and live
  forecast residuals. For the auxiliary 600 ms forecast objective, hold
  future feature targets fixed during each backward pass. Future frames
  never enter the policy before their observation time.
* Sum both gradients at the shared features. Treat rounding as identity
  on the unit scale for backpropagation. Use Adam at 0.002 for the new
  encoder and retain the existing optimizer history for both systems
  and trust. Episodic retrieval and candidate selection stay discrete.

Store downsampled RGB on successful new attempts so replay can pass
through the current encoder. Earlier successes have only historical
features and can train the downstream policy. World memory still
replaces old transitions over time. Its visual keys can drift as the
encoder changes. The previous progress recognizer remains fixed and
its calibration on these features is unknown.

**Comparison.** Start with the round 36 world learner, adding a randomly
initialized shared encoder. Use RGB from the first drive. Both previous
controls retain the same round 36 starting policy and practice schedule.
The pointwise RGB control had an existing colour classifier and a
four-round transition. This comparison measures the complete approaches,
including those initialization differences. Evaluate the new encoder
with the original driver before training and with the updated driver
after practice. All runs use the same two A03 panels. The second panel
uses 12 additional starts, each clean and with early left and right
disturbances. These starts have been used in earlier experiments.

#### Shared CNN results

Rounds 37–52 added 64 autonomous drives without further demonstrations.
The driver finished 5/16 A03 practice drives and missed checkpoint one
on all 32 A01 and 16 A02 drives. The shared CNN, motor network, planner
and trust gate all changed in all 16 rounds. Mean feature gradient norms
were 0.0561 from the motor path and 0.0035 from the planner path. These
are gradients at the shared representation before the encoder backward
pass. Their relative sizes do not measure the usefulness of each task.

| Driver | A01 CP1 | A02 CP1 | A03 finishes | Additional A03 CP1 | Additional A03 finishes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Round 36 with initial shared CNN | 0/20 | 0/20 | 6/20 | 30/36 | 11/36 |
| Round 52 shared CNN | 0/20 | 0/20 | 6/20 | 35/36 | 9/36 |
| Round 52 pointwise RGB | 0/20 | 0/20 | 2/20 | 36/36 | 4/36 |
| Round 52 asphalt | 3/20 | 0/20 | 10/20 | 36/36 | 28/36 |

The shared CNN outperformed the pointwise classifier on both A03
finish counts, but the initial shared CNN already did so. Joint
practice improved first checkpoint crossings on A03 without improving
finishes. On the additional panel clean finishes fell from 5/12 to
2/12 and disturbed finishes rose from 6/24 to 7/24. No policy finished
A01 or A02. With one initialization and a small number of independent
starts, this is evidence that the training path works and leaves the
benefit of continued learning unresolved. A useful next comparison
would preserve explicit channel axes and more spatial detail in both
downstream networks, with the same practice budget and multiple seeds.

#### Explicit visual channels

The small CNN packs four features into each tile. This makes horizontal
reflection exchange adjacent feature identities and leaves only 20 × 10
distinct locations. The larger version operates on the same downsampled
40 × 20 RGB grid with stride one throughout. The shared encoder has
2,084 parameters, up from 276.

| Layer | Output at each location | Activation |
| --- | ---: | --- |
| 3 × 3 RGB convolution with zero padding after centring | 32 | ReLU |
| 1 × 1 convolution | 32 | ReLU |
| 1 × 1 convolution | 4 | Sigmoid |

System One receives four current feature planes and four changes over
100 ms. Its 4 × 4 filters now read 128 inputs at each stride. System
Two projects three frames of four planes into its 64-wide transformer,
giving each request 9,600 inputs. Reflect each plane independently.
Both systems send gradients back to the shared encoder. The input
layers can give each feature a different weight at every kernel tap
or transformer input location. Keep the delays and learning rates of
the small CNN experiment.

To retain the earlier critic, episodic keys and 32-value forecast
interface, use a rounded channel mean for those auxiliary inputs.
The two policy paths receive all four planes. The mean also feeds
the existing progress and novelty estimators, whose usefulness on
learned features remains uncertain.

**Initialization and controls.** Start from the same round 36 state.
Replicate each existing motor and transformer input weight over four
channels and divide it by four. Copy the corresponding Adam moments.
With a repeated single-plane observation the initial projections agree
with the old model. This lets the driver replay its own earlier successes
without reconstructing RGB. New successes retain RGB for training the
entire encoder. No new demonstrations are used.

This initialization starts the two readers with equal channel weights.
To measure how far they separate, subtract the channel mean at each
input weight and divide the norm of the differences by the norm of the
full input matrix. As an exploratory test, replace each weight by that
mean in an evaluation copy. This removes channel preferences while
preserving the shared CNN, the two trained networks' other weights
and both memories. It tests the effect of those preferences at inference.

#### Explicit channel results

The policy grew from 338,353 to 801,729 parameters. Most of the increase
came from the transformer's wider input projection. Rounds 37–52 used
the same starts, interventions and noise schedule as the other 64-drive
runs. Both systems, the gate and the encoder changed in every round.
The driver finished 1/16 A03 practice drives and missed the first
checkpoint on all 32 A01 and 16 A02 practice drives.

| Policy | A01 CP1 | A02 CP1 | A03 finishes | Additional A03 finishes |
| --- | ---: | ---: | ---: | ---: |
| Larger CNN before practice | 0/20 | 3/20 | 2/20 | 3/36 |
| Larger CNN after practice | 0/20 | 2/20 | 5/20 | 2/36 |
| Larger CNN with averaged input weights | 0/20 | 5/20 | 3/20 | 2/36 |
| Small shared CNN after practice | 0/20 | 0/20 | 6/20 | 9/36 |
| Pointwise RGB after practice | 0/20 | 0/20 | 2/20 | 4/36 |
| Asphalt after practice | 3/20 | 0/20 | 10/20 | 28/36 |

None finished A01 or A02. A02 crossings occurred before practice too.
The larger trained CNN finished just one of the 16 clean A03 drives
across both panels. Its improvement on the first panel did not repeat
on the second.

The channel-specific fraction of the input weight norm was 0.0069%
for System One and 0.142% for System Two. Averaging affected some
outcomes in both directions. The small differences and mixed effect
suggest testing the initialization and update rates of the expanded
layers. A useful control would add independent perturbations that sum
to zero across channels. That preserves the response to repeated
legacy frames while allowing distinct responses to RGB features from
the first round. Repeat across seeds before attributing the results
to network size.

#### Longer practice with explicit visual channels

Resume from round 52. Keep the CNN, both expanded input layers, trust
gate, optimizer state and memories intact. Use the same curriculum and
no additional demonstrations. Evaluate every 16 rounds on the same
starts and steering disturbances. Continue from each evaluated state
regardless of its score. Only practice drives update the learner.

Rounds 53–116 added 256 autonomous drives. Both systems, trust and the
CNN updated in every round. The driver missed checkpoint one on all
128 A01 attempts and reached it three times in 64 A02 attempts. It
crossed checkpoint one on every A03 attempt and finished 18/64.
A03 practice finishes in successive blocks were 3, 6, 3 and 6 of 16.

| Round | A01 CP1 | A02 CP1 | A03 finishes | Additional A03 finishes | Both A03 panels |
| --- | ---: | ---: | ---: | ---: | ---: |
| 52 | 0/20 | 2/20 | 5/20 | 2/36 | 7/56 |
| 68 | 0/20 | 1/20 | 2/20 | 6/36 | 8/56 |
| 84 | 0/20 | 2/20 | 3/20 | 8/36 | 11/56 |
| 100 | 0/20 | 2/20 | 3/20 | 7/36 | 10/56 |
| 116 | 0/20 | 0/20 | 4/20 | 4/36 | 8/56 |

No A01 or A02 test drive finished. On A03 the final policy reached
checkpoint one in 55/56 drives. It finished 0/16 clean attempts and
8/40 disturbed attempts. All eight overrides changed at least one
command. Each corresponding clean drive failed, so the steering
intervention may have helped. Conditional recovery given a clean
finish is undefined.

Only two of the seven A03 drives finished at round 52 also finished
at round 116. The final policy gained six other finishes and lost five.
Round 84 had the most finishes on these repeated starts, including
2/16 clean drives. This single run shows no sustained improvement in
reliable completion. Keep round 116 as the continuation state and
retain the earlier evaluations for comparison.

At round 116 channel-specific deviations accounted for 0.017% of
System One's input weight norm and 0.423% of System Two's. Averaging
the channel weights again produced 8/56 A03 finishes, including two
clean finishes. The learned preferences changed which attempts
succeeded without improving total finishes on these starts.

### Withdrawing virtual checkpoint rewards

Can the agent keep improving once a teacher stops pointing out small
successes? Separate encouragement from official outcomes. The environment
can initially mark milestones, the learner can infer progress from past
observations, and a separate signal can reward becoming better at predicting
what happens next. Official checkpoints and finishes remain available
throughout to ground those signals in the game's objective.

During ordinary teaching, reduce encouragement separately for each
milestone as competence and prediction accuracy improve. Restore it if
either deteriorates. A stricter withdrawal test ends all milestone
feedback on a fixed schedule, including labels for the reward model.
This lets us test whether the agent can learn independently even when
the teacher leaves early.

#### A01 pilot

Start from the round 116 spatial learner, including the optimizer,
critic, replay and System Two memory. Keep both systems, the shared RGB
encoder, trust and world model learning. Use no new demonstrations.
Each round has two randomized starts, each driven clean and with a
steering disturbance. Limit practice to 18 seconds to focus on the
opening. Keep the usual 100 ms motor and 600 ms planning delays.

* **Teaching.** For five rounds use the 16 nested A01 approach gates
  around the first official checkpoint. Each gate pays at most 0.01
  once per attempt. Use the preceding four drives to measure the fraction
  reaching each gate. Interpolate its reward linearly from full at 20%
  or below to zero at 95% or above. Keep full rewards until a complete
  batch has mean absolute prediction error at most half a gate. The
  accuracy check covers all sampled frames and can miss errors at rare
  milestones.
* **Learned progress.** Sample RGB every 200 ms, pool into 4 × 8 cells
  per colour and maintain two recurrent moving averages with decay
  factors 0.7 and 0.97. Fit a ridge regression readout to cumulative
  gate count across guided batches. The recurrent updates are fixed.
  Score each batch before fitting it. Pay 0.01 per unit increase in the
  running peak estimate, clipped to the range of gate counts. This
  estimate can be fooled by elapsed time or an unfamiliar view.
* **Learning progress.** Fit a second readout on each batch to predict
  the pooled view 600 ms ahead. Compare the last two predictors on the
  same incoming transitions. Reward positive relative reductions in
  squared error, averaging over the drive and scaling by 0.02. The
  initial predictor outputs zeros. Its first replacement can earn a
  large bonus simply by predicting average colour. Later improvements
  can also reflect changes in the practice distribution.
* **Withdrawal.** Freeze the progress readout and stop supplying gate
  bonuses and labels for eight rounds. Continue paying for predicted
  progress and improved forecasting. The scorer still records gate
  times for analysis. Neither policy receives gate times or coordinates.
* **Control.** Repeat those eight rounds from the same saved guided
  state with only official rewards. Match starts, disturbances and
  exploration noise. Both continuations retain earlier experience,
  prediction losses and the success replay penalty. The comparison
  tests the combined effect of the two internal bonuses.

Evaluate the original, guided and two final drivers without updates
or exploration noise. Each map has four held-out starts with clean,
left and right steering conditions, up to 36 seconds each. Compare
official checkpoint crossings and finishes, plus approach gates on
A01. The three conditions per start are correlated. A02 measures
transfer of changes in driving after A01 practice. The starting driver
has seen A02, and this test does not train a reward model there.

#### Withdrawal results

All 20 guided drives reached exactly one virtual gate. The first eight
earned its bonus. The next 12 received no virtual payments because the
success and accuracy criteria had already been met. They still supplied
labels. After round 121 both continuations ran 32 more A01 drives each.
The saved progress weights, regression statistics and teaching history
were identical before and after withdrawal. No practice drive earned
an official reward.

| Held-out driver | A01 reached gate 2 | A01 best gate | A01 official CP1 | A02 official CP1 |
| --- | ---: | ---: | ---: | ---: |
| Initial, round 116 | 1/12 | 4 | 0/12 | 1/12 |
| Guided, round 121 | 0/12 | 1 | 0/12 | 1/12 |
| Internal bonuses, round 129 | 1/12 | 8 | 0/12 | 0/12 |
| Official only, round 129 | 2/12 | 8 | 0/12 | 1/12 |

No test drive finished. Every drive that got beyond gate one on A01
or crossed CP1 on A02 had a steering intervention. In each case the
corresponding clean attempt missed that milestone. The intervention
may have helped the driver.

During practice after withdrawal, both groups passed the first gate
and reached the second on just 2/32 attempts each. The internal model
paid the equivalent of 1.75 and 1.18 gates for reaching five and three
respectively, compared with a mean 1.06 for reaching one. It had never
seen a teaching target above one. Its low average error on the opening
gave little assurance about its ability to recognise further progress.

This pilot provides no clear evidence of sustained improvement or
positive A02 transfer. With four starts, losing one disturbed crossing
also gives little evidence of harm. A stronger withdrawal test would
keep collecting judgements on unfamiliar states until the model can
distinguish successive milestones on held-out attempts. Compare it
with a clock-only predictor and repeat across independent seeds.
