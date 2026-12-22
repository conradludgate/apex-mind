# Two timescales of play

The central experiment is whether a slow planner can improve a fast player's
decisions when observations are incomplete and execution is imperfect. Trackmania
gives us a concrete test. A driver can take the first corner of a sequence
quickly and still lose time by entering the next one on the wrong side.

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
truth for scoring, debugging and training. A planner running during a race cannot
consult that recorder. Past experience and advance knowledge must be declared
as part of each experiment.

## System One drives continuously

At each decision tick, the reactive policy uses the available observation
history, its own previous commands and any applicable plan. It can estimate the
current state from that history, correct a slide or drive without a plan.
Only System One issues actions. It never waits for the planner.

The baseline delay from observing an event to the first action influenced by
that event is **100 ms**. Decision frequency is independent of this delay.
For a first simulation, delay observations by 100 ms and apply the resulting
command on the next eligible tick. At 100 Hz, an event sampled at 420 ms can
influence the command at 520 ms. Decisions continue every 10 ms in between.
At 360 km/h the car travels 10 metres in that reaction window.

Use simulation time for replay. Record capture, delivery, decision and application
times separately. If a profile splits the delay across perception and motor
execution, the nominal components must still sum to 100 ms. Track extra jitter,
tick rounding and live computation overruns separately. Previously scheduled
actions can still occur during the delay.

## System Two plans ahead

Before a run, the planner can study permitted track information and earlier runs.
During a run it consumes snapshots of the same delayed history as System One.
A missed checkpoint approach, unexpected landing or persistent departure from
the intended line can trigger a revision. Planning takes longer than a reactive
decision. Give it an explicit time budget and a configurable publication delay.

A plan is a sequence of goals with tolerances. Each revision carries a run ID,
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

## Imperfect perception and execution

Start with small perturbations during both training and evaluation. Keep a
noise-free profile for controlled comparisons. The following values are
experimental starting points. Human driving traces would be needed to calibrate them.

| Source | Initial Trackmania profile |
| --- | --- |
| Position, speed and heading error | Standard deviations of 0.10 m, 0.5 km/h and 0.3° |
| Observation loss | 0.5% of samples at 100 Hz |
| Reaction time | Mean 100 ms, standard deviation 12 ms |
| Steering error | Standard deviation 0.015 on a −1 to 1 axis, correlation time 150 ms |
| Steering bias | Standard deviation 0.005, sampled once per run |
| Button timing error | Standard deviation 8 ms |

A dropped sample leaves a gap. Preserve the timestamp of the last good reading
so the policy knows its age. Scale loss rates with elapsed time when changing
sample frequency. Keep deliveries causal and discard stale arrivals.

Use smoothly varying errors for steering. For elapsed time Δt and correlation
time τ, set ρ = exp(−Δt/τ) and update the error with
`e = ρ e + σ sqrt(1 − ρ²) z`, drawing a fresh standard normal z.
Add the run bias, enforce a steering rate limit and clamp to the legal range.
For digital controls, perturb edge timing while preserving press and release order.
Record the intended and applied commands separately.

Give perception, motor control and planning independent random streams derived
from a run seed. Record the profile, model versions, initial state, observations,
plan publication events and commands. A seed alone cannot reproduce asynchronous
completion times. Replay recorded publication times when testing the driver.

## Experience and strategy

Keep short-lived policy state separate from persistent track knowledge, recorded
attempts and learned skills. Between runs, compare intended lines with actual
outcomes and identify where deviations cost time. Repeated recovery techniques
could eventually become learned reactive skills.

Evaluate candidate lines over multiple noisy attempts. For a race, a reliable
exit may minimise expected time including mistakes. For a record attempt, a
riskier line may maximise the chance of beating a target within a fixed number
of retries. Record the objective and reset cost alongside results.

## TrackMania Nations Forever

Start with the free game's Stadium campaign. At 100 Hz each physics tick
lasts 10 ms, so System One's baseline delay is ten ticks. Keep the engine's
delay in units of time and let the adapter handle tick boundaries.

The first headless simulator to evaluate is [TMNF-C](https://github.com/adonis-singh/TMNF-C).
Its C simulator can step independent races on the CPU from local snapshots.
The [asset preparation guide](https://github.com/adonis-singh/TMNF-C/blob/main/docs/LOCAL_ASSETS.md)
requires installed game packs and a running game under Wine with TMInterface
to capture track, vehicle and route data. Reuse those snapshots for headless
runs. Keep captures, extracted assets and binaries containing game data out
of the repository.

Before choosing a Rust integration, replay recorded inputs on A01-Race from
a fixed start. Compare position, velocity, checkpoint times and finish time
against a game recording. Repeat from a saved state, then change one steering
input and check that the trajectories diverge. Record simulator and game
versions alongside any mismatch. Keep exact state and rewind confined to
the experiment harness.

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
   matched tracks and seeds. Repeat with noise disabled. Separate blind runs,
   advance study and repeated practice. Include a forced deviation.
4. Report finish rate, median and best valid time, resets, recovery time and
   missed deadlines. Keep the attempt budget fixed so failed runs remain visible.

The simulator integration, available prior track information,
planner budget and learning algorithms remain open. Start with scripted policies
to test the timing contract before choosing a model or training stack.
