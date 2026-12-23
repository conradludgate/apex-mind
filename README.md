# Apex Mind

A Rust project exploring how an AI player can plan ahead and react under
human-like constraints. [TrackMania Nations Forever](docs/design.md#trackmania-nations-forever)
is the first environment.

**System One** drives continuously with a nominal 100 ms reaction time.
**System Two** develops a strategy through practice runs and revises it
while driving. It tests ideas by asking System One to try them on the track.
In a separate [training experiment](#learn-from-system-twos-successful-attempts),
System Two drives alone and teaches a new System One through its successful laps.
Neither system can query the simulator. Both work from imperfect observations.
Even a well-chosen action can lose precision on its way to the game.

For example, the planner might ask for a wide entry to preserve speed through
two linked corners. If the car lands sideways, the driver can recover immediately
within its reaction budget while the planner works out a different line.

## Project status

The workspace contains two library scaffolds, native smoke tests, an offscreen renderer and an [initial design](docs/design.md).
The Rust harness can replay recorded controls or drive A01 headlessly with either a scripted or imitation-trained visual System One policy.

| Crate | Intended responsibility |
| --- | --- |
| [apex-inference](crates/inference/) | Game-independent timing, information flow, policy and planner interfaces, noise and replay |
| [apex-trackmania](crates/trackmania/) | Trackmania telemetry, driving goals, control mapping and evaluation |

With a Rust toolchain supporting edition 2024, check the workspace from the repository root.

```sh
cargo check --workspace --locked
cargo test --workspace --locked
```

## Headless physics smoke test

On Linux with Rust, a C11 compiler, CMake, Make, Python 3, curl, sha256sum
and tar, run this separately from Cargo.

```sh
./crates/trackmania/smoke/run.sh
```

The script downloads a [pinned TMNF-C source archive](https://github.com/adonis-singh/TMNF-C/tree/eb6be045970e1f490aa02b92b2b39c560782503a)
and verifies its checksum. Pass the downloaded tarball as the first argument
to run offline. The temporary build is removed on exit.

Rust calls a small C fixture linked to the CPU physics library. The test checks
free fall from rest at each 10 ms interval through 100 ms and checks repeated
runs for identical final velocity. This exercises the native physics step
without game assets. Vehicle handling and track accuracy still require
[separate validation](docs/design.md#trackmania-nations-forever).

## Headless A01-Race replay

The optional x86-64 Linux test runs all four ghosts from the Nations campaign
replay through TMNF-C. Rust turns button changes into 10 ms inputs and compares
both checkpoint splits and the finish time with the recording. Each ghost runs
twice in fresh worlds. A separate idle run checks for spurious checkpoint hits.
No game process, display, GPU or network is needed to run the built test.

From the repository root with [local fixtures](crates/trackmania/smoke/A01.md)
prepared, build and run the test once. An optional second argument supplies
the same source tarball as the gravity test.

```sh
./crates/trackmania/smoke/run.sh --a01
```

Repeat offline with `./local/a01/a01-test --nocapture`. The binary contains
game-derived data. Keep it and all fixtures in the ignored `local/` directory.

## Render A01 without a window

With the A01 fixtures and original campaign challenge in place, export the
fastest ghost and the collision mesh once. The export uses the same native
build prerequisites and optional tarball as the replay test.

```sh
./crates/trackmania/smoke/run.sh --scene
cargo run --locked --example a01
```

The Rust example needs a Vulkan loader and driver. On NixOS, enter `nix-shell`
from the repository root before the commands above to expose the loader and
native build tools alongside your Rust toolchain. Mesa lavapipe works on
CPU-only Linux hosts. The example reads `local/a01/scene.json` and writes
320 × 180 RGBA PNGs into `local/a01/frames/`. Filenames give simulated
milliseconds from spawn. These are diagnostic chase-camera views with
simplified surfaces and a proxy car. There is no game HUD.

By default the example saves five views. Request individual times on the
10 ms physics grid or the entire lap at 50 Hz, including the finish.

```sh
cargo run --locked --example a01 -- 0 9000 24540
cargo run --locked --example a01 -- --lap
```

Each frame uses the replay pose for its timestamp regardless of rendering
speed. The example reuses the scene and GPU resources across frames.

## Drive A01 from pixels

After exporting the scene above, build the local TMNF-C helper once and run
the reactive driver. The helper contains game-derived data and stays under
`local/a01/`. Both commands use the same environment as the renderer.

```sh
./crates/trackmania/smoke/run.sh --live
cargo run --locked --example a01 -- --drive
```

The driver holds accelerate and taps left or right to follow the visible
road. It sees a 320 × 180 elevated chase view every 20 ms. Each decision
takes effect exactly 100 ms later in simulation time. The run prints two
checkpoint times and the finish in milliseconds. It fails after 60 simulated
seconds if the car misses the finish. Steering is tuned to this camera and
palette. Small rendering differences can change the trajectory.

Add `--record` after `--drive` to save policy frames and `keys.csv` in a
new `local/a01/drive/` directory. Move any previous recording aside first.
The CSV gives simulation time and the intended and applied key masks every
10 ms. Mask values 1, 2, 4 and 8 mean accelerate, brake, left and right respectively.
The applied column starts with ten zeroes and then trails intentions by ten rows.

## Train System One on A01

Prepare the scene and live helper above. The trainer uses Python 3 with
NumPy on CPU (included in `nix-shell`). Rendering and inference run in Rust.

```sh
cargo run --locked --release --example a01 -- --dataset
python3 crates/trackmania/train.py
cargo run --locked --release --example a01 -- --drive --cnn
```

The first command verifies all four ghost laps and caches aligned examples
in `local/a01/ghost-*.samples`. Regenerate them after changing the camera,
pixel preprocessing, timing or ghosts. The trainer uses ghosts 0, 1 and 3,
reports validation metrics on ghost 2 and writes `local/a01/cnn.json`.
The Rust loader checks its predictions against a training example before
starting. All samples, weights and recordings stay under ignored `local/`.
Add `--record` after `--cnn` for a new `local/a01/cnn-drive/` recording.
Run `python3 -B crates/trackmania/test_train.py` to check the trainer without
game fixtures.

The CNN is experimental. It can reach both checkpoints and still time out
at 60 simulated seconds. A timeout returns a nonzero exit status. See the
[training design](docs/design.md#training-sequence) for the neutral strategy,
100 ms alignment and limits of single-track validation.

### Add TMNF Exchange keyboard demonstrations

Start with the campaign dataset above. Use the replay parser dependencies
from the [fixture guide](crates/trackmania/smoke/A01.md) for extraction
(tested with `pygbx==0.3` and `python-lzo==1.17`). The extractor fetches
missing public replays from [A01 on TMNF Exchange](https://tmnf.exchange/trackshow/2233)
one at a time. The [manifest](crates/trackmania/smoke/a01-tmx.txt) lists
replay IDs and finish times in milliseconds. Availability can change.

```sh
python3 crates/trackmania/smoke/extract.py tmx
cargo run --locked --release --example a01 -- --dataset --tmx
python3 crates/trackmania/train.py --tmx
cargo run --locked --release --example a01 -- --drive --tmx
```

The exporter checks both splits and the finish in TMNF-C for each lap.
The trainer uses 70 Exchange laps and three campaign ghosts, with 19 other
laps reserved for validation. It writes one checkpoint per epoch under
`local/a01/tmx/` and the final model to `local/a01/tmx.json`. The defaults
are `--epochs 6 --steering-gain 1.5`. Steering gain changes the frequency
of digital taps during driving. It does not affect the training loss.
Add `--record` to the drive command to create `local/a01/tmx-drive/`.
The campaign-only model and recordings use separate paths.

## Test starts, cameras and unseen tracks

Use the A01 Exchange model above. Rebuild the native helper with
`./crates/trackmania/smoke/run.sh --live` for A01 alone. For all 13 verified campaign
maps, use `--transfer` instead. It needs the A01 fixtures, the original game
packs, .NET 10 SDK, and Python with pygbx and python-lzo. The build restores
the pinned GBX helper, prepares the twelve extra maps and verifies all 52
campaign ghosts. See [fixture limitations](crates/trackmania/smoke/A01.md#transfer-fixtures).

```sh
./crates/trackmania/smoke/run.sh --transfer
cargo build --locked --release --example a01
target/release/examples/a01 --evaluate a01 8 42
target/release/examples/a01 --evaluate a02 8 42
target/release/examples/a01 --evaluate a03 8 42
target/release/examples/a01 --evaluate a01 8 42 --chase
```

The arguments after `--evaluate` are the map, number of random starts and
seed. Trial zero is an extra standard run. Use the same seed for matched
lateral offsets (±0.75 m) and forward speeds (0–5 m/s). CSV output includes
the actual start parameters and split times. A zero time means a missed
gate or finish within 60 simulated seconds. Blank checkpoint columns indicate
gates absent from that map. Timeouts count as evaluation results. Simulator and
renderer errors stop the batch.

Use `--chase` in evaluation to change what the CNN sees. For a lower
spectator camera that preserves the policy's elevated view, use `--watch`
in a single drive. Omit the map for A01. As with `--record`, move an
existing recording aside before repeating the command.

```sh
target/release/examples/a01 --drive --tmx a03 --watch
```

This writes 50 Hz frames and the key trace to `local/a03/tmx-drive.chase/`.
Use `--record` instead to save the policy frames in `local/a03/tmx-drive/`.

## Train on A01–A03 and test on A04–A05

Prepare the campaign scenes and live helper with `--transfer` above. Use the
same replay parser dependencies as for A01. The manifests include keyboard
runs from [A02](https://tmnf.exchange/trackshow/2236) and
[A03](https://tmnf.exchange/trackshow/2239) on TMNF Exchange.

```sh
cargo build --locked --release --example a01
for map in a01 a02 a03; do
    python3 crates/trackmania/smoke/extract.py tmx --map "$map"
    target/release/examples/a01 --dataset --multi "$map"
done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 crates/trackmania/train.py --multi
for map in a01 a02 a03 a04 a05; do
    target/release/examples/a01 --evaluate "$map" 8 42 --multi
    target/release/examples/a01 --evaluate "$map" 8 12345 --multi
done
```

Each export prints the map, replay ID, validation flag, actual lateral
offset and speed, camera index (0–2) and sample count as CSV. Samples live
in each map's `multi/` directory. Regenerate all three after changing a
manifest, the view, timing or augmentation. The trainer writes checkpoints
under `local/a01/multi/` and the shared model to `local/a01/multi.json`.
Omitting `--multi` from evaluation loads the original A01 Exchange model.

Add `--low` or `--high` after `--multi` in evaluation to use a slightly
shallower or steeper pitch. For a spectator recording run
`target/release/examples/a01 --drive --multi a05 --watch`. The policy
keeps its usual elevated view. See the [experiment](docs/design.md#three-map-imitation)
for how starts are selected and held-out maps are evaluated.

## Train a smaller sample across ten maps

Use the same `--transfer` build. This experiment needs only the bundled
keyboard ghosts. The [manifest](crates/trackmania/smoke/campaign.txt)
lists the map, challenge type, number of intermediate checkpoints, split
and challenge SHA-256. The exporter rejects test maps for training.

```sh
cargo build --locked --release --example a01
for map in $(awk '$4 == "train" {print $1}' crates/trackmania/smoke/campaign.txt); do
    target/release/examples/a01 --dataset --pool "$map"
done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 crates/trackmania/train.py --pool
for map in $(awk '{print $1}' crates/trackmania/smoke/campaign.txt); do
    target/release/examples/a01 --evaluate "$map" 4 2026 --pool
done
```

Each map gets three training runs, one per pitch, and one validation run.
The trainer samples equal frame counts per map each epoch. The samples
and checkpoints use separate `pool/` directories and the shared model is
`local/a01/pool.json`. Use `--drive --pool a13 --watch` for a chase recording.
Replace `--pool` with `--multi` in evaluation to compare the three-map model
on identical starts. See the [results](docs/design.md#balanced-campaign-experiment).

## Condition System One on inferred manoeuvres

Use the same `--transfer` fixtures and Exchange parser dependencies. The
[replay list](crates/trackmania/smoke/intent-tmx.txt) gives map, replay ID
and finish time in ms, with five TMNF Exchange laps per training map.
List order determines the validation split.

```sh
cargo build --locked --release --example a01
for map in $(awk '$4 == "train" {print $1}' crates/trackmania/smoke/campaign.txt); do
    python3 crates/trackmania/smoke/extract.py intent --map "$map"
    target/release/examples/a01 --dataset --intent "$map"
done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 crates/trackmania/train.py --intent
python3 crates/trackmania/train.py --control
target/release/examples/a01 --evaluate a03 8 73 --intent --request 3000 right
target/release/examples/a01 --drive --intent a03 --request 3000 drift-right --record
```

Each map's `intent/` cache contains samples and poses aligned to key delivery.
Training writes the estimates to `local/a01/intent/windows.csv` and the models
to `local/a01/intent.json` and `local/a01/control.json`. The control model
trains on the same demonstrations with no requests.

A request starts at a decision time in milliseconds on the 20 ms grid.
It lasts 600 ms, then reverts to neutral. Its first keys arrive 100 ms
after the request starts. Choose `neutral`, `straight`, `left`, `right`,
`drift-left` or `drift-right`. Omit the request for neutral driving.
Use `--control` instead of `--intent` without a request for the comparison.
The live driver never reads replay poses or inferred labels. See the
[conditioning experiment](docs/design.md#manoeuvre-conditioning-experiment).

### Compare learned and fixed manoeuvre vectors

Reuse the `--dataset --intent` samples above. The `--learned` model trains
the five manoeuvre vectors jointly with System One. It saves the named
vectors in `local/a01/learned.json`. The `--intent` model keeps the fixed
vectors. Both accept the same commands.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cargo build --locked --release --example a01
for model in intent learned; do
    python3 crates/trackmania/train.py --"$model"
    for map in $(awk '{print $1}' crates/trackmania/smoke/campaign.txt); do
        target/release/examples/a01 --evaluate "$map" 4 2026 --"$model"
    done
    for goal in neutral left right drift-left drift-right; do
        target/release/examples/a01 --evaluate a03 8 73 --"$model" --request 3000 "$goal"
    done
done
```

For additional offline comparisons, add `--seed 43`, `--seed 44` or
`--seed 45` to either training command. These write separate models under
`local/a01/<model>/seed-<number>.json`. The live commands use the default
seed 42 model. See the [paired results](docs/design.md#learned-manoeuvre-embeddings).

### Discover a manoeuvre vocabulary

Reuse the same `--dataset --intent` samples and release build. The encoder
learns from replay motion without reading the named manoeuvres. It chooses
a discrete message every 600 ms. Train one model and try a message three
seconds into A03, or omit the request for silence.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 crates/trackmania/vocabulary.py --size 64
target/release/examples/a01 --evaluate a03 8 73 --vocab-64 --request 3000 token-63
```

Use matching `--size N` and `--vocab-N` values. Rust loads the seed 42
policy from `local/a01/vocab-N.json` and accepts `neutral` or `token-1`
through `token-N`. IDs are specific to each checkpoint. Inspect
`local/a01/vocab-N/validation.csv` for motion and key use per replay window,
and `responses.csv` for predictions when changing only the message. The
directory also contains `train.csv`, offline encoder weights in `encoder.npz`
and subdirectories for other seeds. The separate `--vocabulary` flag loads
the original [five-token experiment with reflection pairs](docs/design.md#discovered-manoeuvre-vocabulary)
from `local/a01/vocabulary.json`.

To reproduce the [size sweep](docs/design.md#vocabulary-size-sweep), run
all 20 training jobs and generate an interactive report. The report and
per-seed and per-token CSVs go to `local/evaluation/sweep/`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for size in 5 16 32 64 128; do
    for seed in 42 43 44 45; do
        python3 crates/trackmania/vocabulary.py --size "$size" --seed "$seed"
    done
done
python3 crates/trackmania/vocabulary_report.py
for size in 5 16 32 64 128; do
    for map in $(awk '{print $1}' crates/trackmania/smoke/campaign.txt); do
        target/release/examples/a01 --evaluate "$map" 4 2026 --vocab-"$size" \
            > "local/evaluation/sweep/$size-$map.csv"
    done
done
```

### Train System Two from demonstrations

Use the seed 42 independent 64-token model and its window profiles from
the sweep. To train just this pair from cached `--dataset --intent`
samples and evaluate on matched starts, run the following.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 crates/trackmania/vocabulary.py --size 64 --seed 42
python3 crates/trackmania/planner.py
cargo build --locked --release --example a01
for map in $(awk '{print $1}' crates/trackmania/smoke/campaign.txt); do
    target/release/examples/a01 --evaluate "$map" 4 2026 --vocab-64 > "local/evaluation/planner/alone-$map.csv"
    target/release/examples/a01 --evaluate "$map" 4 2026 --system-two > "local/evaluation/planner/$map.csv"
done
```

The trainer fits four planners with the same frozen driver. Each seed's
`tokens.csv` and `keys.csv` under `local/evaluation/planner/` compare
predictions with held-out replays. Rust loads the seed 42 pair from
`local/a01/system-two.json`. Try `target/release/examples/a01 --drive
--system-two a03 --watch` to watch it. The planner supplies its own
messages, so omit `--request`. See the [planner results](docs/design.md#predicting-messages-with-system-two).

### Compare System Two with causal attention and learned silence

Reuse the 64-token driver, profiles, MLP and release build above.
Each seed trains one transformer and two auxiliary models for the
decision to stay silent. The seed 42 checkpoint in
`local/a01/transformer.json` serves both live modes. Use `--transformer`
to send every proposal or `--selective` to send only proposals predicted
to improve key imitation. Both also work with `--drive`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 43 44 45; do
    python3 crates/trackmania/transformer.py --seed "$seed"
done
for map in $(awk '{print $1}' crates/trackmania/smoke/campaign.txt); do
    for mode in transformer selective; do
        target/release/examples/a01 --evaluate "$map" 4 2026 --"$mode" \
            > "local/evaluation/transformer/$mode-$map.csv"
    done
done
```

Inspect `local/evaluation/transformer/seed-*/tokens.csv` for proposals,
estimated gains and the predictions with attention history cleared.
Each seed's `keys.csv` scores all three conditions on replay frames.
Compare with the solo and MLP outputs in `local/evaluation/planner/`.
See the [working memory experiment](docs/design.md#working-memory-and-learned-silence).

### Sweep System Two's influence

Use the seed 42 transformer and matching `vocab-64/train.csv` above.
Retrain System One with the vocabulary and planner frozen. The optional
`--binary` runs provide a matched replay control trained only with silence
and full requests. The report uses all four driver seeds for replay
scores and the seed 42 variable-strength driver for live results.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 43 44 45; do
    python3 crates/trackmania/influence.py --seed "$seed"
    python3 crates/trackmania/influence.py --seed "$seed" --binary
done
cargo build --locked --release --example a01
out=local/evaluation/influence
mkdir -p "$out/live"
for map in $(awk '{print $1}' crates/trackmania/smoke/campaign.txt); do
    for method in embedding logits; do
        for pct in 0 10 25 50 75 100; do
            if [ "$method" = logits ] && { [ "$pct" = 0 ] || [ "$pct" = 100 ]; }; then
                continue
            fi
            target/release/examples/a01 --evaluate "$map" 4 2026 --influence "$method" "$pct" \
                > "$out/live/$method-$pct-$map.csv"
        done
    done
done
# Repeat the two 25% settings and solo on fresh A03 starts.
mkdir -p "$out/a03-check"
for spec in embedding-0 embedding-25 logits-25; do
    target/release/examples/a01 --evaluate a03 20 73191 --influence "${spec%-*}" "${spec#*-}" \
        > "$out/a03-check/$spec.csv"
done
python3 crates/trackmania/influence_report.py
```

Open `local/evaluation/influence/report.html` or inspect `summary.csv`.
Both methods share the endpoints. To try an individual percentage,
run `target/release/examples/a01 --drive --influence logits 25 a03 --watch`.
Choose `embedding` to scale the request before the hidden layer or
`logits` to blend the two action predictions before the sigmoid.
Use 0 for the retrained solo driver and 100 for full guidance. Live runs
load `local/a01/influence.json`. The learned silence rule is disabled.
See the [influence comparison](docs/design.md#continuous-influence).

### Learn influence through practice

Start with `local/a01/influence.json` from the variable-strength driver
and the ten training maps' cached `intent/ghost-0.poses` files. Only the
practice evaluator uses the routes. The policy sees the transformer's
proposal probabilities. The trainer runs 240 real attempts through the
headless driver. Adjust `--workers` for the number of concurrent renderers.

```sh
cargo build --locked --release --example a01
python3 crates/trackmania/practice.py --workers 5
target/release/examples/a01 --drive --adaptive a03 --watch
```

Training writes the final weights to `local/a01/adaptive.json` and the
practice log to `local/evaluation/practice/history.jsonl`. Keep the weights
paired with the same `influence.json`. Compare against the original sweep
and a fresh set of random starts using the following commands. The report
expects the solo and 25% logit CSVs from the sweep above.

```sh
out=local/evaluation/practice
mkdir -p "$out/fresh" "$out/original"
for map in $(awk '{print $1}' crates/trackmania/smoke/campaign.txt); do
    for pct in 0 25; do
        target/release/examples/a01 --evaluate "$map" 5 90210 --influence logits "$pct" \
            > "$out/fresh/$pct-$map.csv"
    done
    target/release/examples/a01 --evaluate "$map" 5 90210 --adaptive > "$out/fresh/adaptive-$map.csv"
    target/release/examples/a01 --evaluate "$map" 4 2026 --adaptive > "$out/original/adaptive-$map.csv"
done
python3 crates/trackmania/practice_report.py
```

Open `local/evaluation/practice/report.html` for paired results, lap times
and influence by token. Each entry in the adaptive CSV's `messages` column
is a published `token@percent`, starting at 600 ms. See the
[practice experiment](docs/design.md#learning-influence-through-practice).

### Learn from System Two's successful attempts

Reuse the ten training maps' `--dataset --intent` samples, campaign scenes
and live helper. Only the teacher trainer needs the demonstration samples.
Choose a new collection seed and output directory for each experiment.
Collection skips the standard start and refuses to overwrite an existing
seed/map under `local/a01/internalise/`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cargo build --locked --release --example a01
python3 crates/trackmania/direct.py
out=local/evaluation/intuition
mkdir -p "$out/practice" "$out/fresh" "$out/original"
for map in $(awk '$4 == "train" {print $1}' crates/trackmania/smoke/campaign.txt); do
    target/release/examples/a01 --evaluate "$map" 18 48155 --direct --collect \
        > "$out/practice/$map.csv"
done
python3 crates/trackmania/internalise.py 48155 "$out/practice"
python3 crates/trackmania/internalise.py 48155 "$out/practice" --leave-one-out
for map in $(awk '{print $1}' crates/trackmania/smoke/campaign.txt); do
    for mode in direct student; do
        target/release/examples/a01 --evaluate "$map" 5 90210 --"$mode" > "$out/fresh/$mode-$map.csv"
        target/release/examples/a01 --evaluate "$map" 4 2026 --"$mode" > "$out/original/$mode-$map.csv"
    done
done
```

Exclude trial zero from the fresh results. Use `--drive --direct a03` or
`--drive --student a03` to run either checkpoint independently. Both
`direct.json` and `student.json` live under `local/a01/`. See the
[design and results](docs/design.md#internalising-successful-system-two-actions).

### Test visual prediction error

Start with the direct teacher, demonstration caches, successful collection
and practice CSVs from the preceding experiment. The student is trained
from scratch. Both modes load the same `predictive.json`, `forecast.json`
and `direct.json`. Use `--drive --predictive a03 --watch` for the full
controller or `--drive --plan-only a03 --watch` to mask the error signal.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cargo build --locked --release --example a01
out=local/evaluation/prediction
mkdir -p "$out"
python3 crates/trackmania/prediction.py 48155 local/evaluation/intuition/practice
for map in $(awk '{print $1}' crates/trackmania/smoke/campaign.txt); do
    for mode in plan-only predictive; do
        target/release/examples/a01 --evaluate "$map" 3 71328 --"$mode" > "$out/$mode-$map.csv"
    done
    target/release/examples/a01 --recovery "$map" 6 63218 > "$out/recovery-$map.csv"
done
python3 crates/trackmania/prediction_report.py
```

The report checks paired starts and counts finishes separately from
[recovery after forced steering](docs/design.md#visual-prediction-and-recovery).

### Sweep planner frequency at 600 ms latency

Reuse the original `direct.json`, practice collection and caches from
the visual prediction experiment. Each rate writes separate checkpoints
under `local/a01/frequency-N/`. The report reads those checkpoints,
held-out demonstrations and matched CSVs.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cargo build --locked --release --example a01
out=local/evaluation/frequency
mkdir -p "$out"
for hz in 2 5 10 20 50; do
    python3 crates/trackmania/prediction.py 48155 local/evaluation/intuition/practice --hz "$hz"
    for map in $(awk '{print $1}' crates/trackmania/smoke/campaign.txt); do
        target/release/examples/a01 --evaluate "$map" 2 71328 --frequency-"$hz" > "$out/evaluate-$hz-$map.csv"
        target/release/examples/a01 --recovery "$map" 3 63218 --frequency-"$hz" > "$out/recovery-$hz-$map.csv"
    done
    target/release/examples/a01 --evaluate a03 10 66391 --frequency-"$hz" > "$out/extra-$hz-a03.csv"
done
python3 crates/trackmania/frequency_report.py
```

Use `target/release/examples/a01 --drive --frequency-20 a03 --watch`
to record a drive. See [planner timing and results](docs/design.md#planner-frequency-at-fixed-latency).

### Keep learning across practice runs

Build the release example and prepare the 50 Hz model and successful
teacher collection above. The trainer starts from `local/a01/frequency-50/`
once. Subsequent invocations resume `local/a01/continuous/current`. Run
from the repository root on Linux with the live helper available.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cargo build --locked --release --example a01
python3 crates/trackmania/continuous.py --episodes 20
target/release/examples/a01 --drive --continuous a03 --watch
```

For ongoing practice run `python3 crates/trackmania/continuous.py --forever`.
Stop with Ctrl-C. Each completed update prints one JSON record. A restart
resumes the last published attempt and repeats any interrupted one.
Use `--maps a03 a12` to focus a session. The default cycles through the
ten training maps. The saved step determines whose turn comes next and
the index into the supplied map list. Keep the same list to continue a
particular schedule.

Only the practice command writes weights. Driving and evaluation load
the newest checkpoint at the start of each attempt. Pause practice to
evaluate one fixed version across a batch. The following comparison uses
the same starts with the original and updated systems.

```sh
out=local/evaluation/continuous
mkdir -p "$out"
for map in $(awk '{print $1}' crates/trackmania/smoke/campaign.txt); do
    for mode in frequency-50 continuous; do
        target/release/examples/a01 --evaluate "$map" 2 39712 --"$mode" > "$out/$mode-$map.csv"
    done
done
python3 crates/trackmania/continuous_report.py
```

See [continual practice](docs/design.md#continual-practice) for the
update rules, replay buffer and first results.

### Compare sparse rewards with finish-only practice

Use a saved continuous checkpoint. Pause the original trainer during
the comparison. Each mode takes an independent copy on first use,
then resumes its own state under `local/a01/`. The original checkpoint
and the frequency sweep models stay unchanged.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cargo build --locked --release --example a01
out=local/evaluation/reward
mkdir -p "$out"
for mode in finish-only rewarded; do
    python3 crates/trackmania/continuous.py --"$mode" --episodes 20 > "$out/$mode.jsonl"
    python3 crates/trackmania/continuous.py --"$mode" --episodes 12 --maps a01 a03 a12 >> "$out/$mode.jsonl"
    python3 crates/trackmania/continuous.py --"$mode" --episodes 16 --maps a03 a12 >> "$out/$mode.jsonl"
done
for mode in continuous finish-only rewarded; do
    for map in $(awk '{print $1}' crates/trackmania/smoke/campaign.txt); do
        target/release/examples/a01 --evaluate "$map" 2 197493 --"$mode" > "$out/$mode-$map.csv"
    done
done
python3 crates/trackmania/continuous_report.py --rewards
```

The report checks the parent checkpoint, training schedules and evaluation
starts. It requires the comparison to fit in the last 100 saved attempts.
Use `python3 crates/trackmania/continuous.py --rewarded --forever` for
ongoing [checkpoint-based practice](docs/design.md#sparse-praise-and-personal-improvement).

### Train and recall an opening strategy

Use the rewarded checkpoint and the original `--dataset --intent` cache.
The search runs 396 independent practice attempts and takes an exclusive
lock on the rewarded trainer. Keep that trainer paused through evaluation
to compare against the same starting model.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cargo build --locked --release --example a01
python3 crates/trackmania/openings.py --workers 6
out=local/evaluation/harder
for mode in rewarded opening; do
    for map in $(awk '{print $1}' crates/trackmania/smoke/campaign.txt); do
        target/release/examples/a01 --evaluate "$map" 4 256197 --"$mode" > "$out/$mode-$map.csv"
    done
    for map in a03 a04 a10; do
        target/release/examples/a01 --evaluate "$map" 12 586023 --"$mode" > "$out/extra-$mode-$map.csv"
    done
done
python3 crates/trackmania/opening_report.py
```

The selected strategies and matching controller weights live under
`local/a01/openings/current/`. Use `--start SEED TRIAL` to reproduce a
randomised evaluation start. Omit it for trial zero. For example, the
following records the 6.48 s finish from the first [opening strategy
experiment](docs/design.md#learning-an-opening-strategy).

```sh
target/release/examples/a01 --drive --opening a04 --start 586023 3 --watch
```

### Teach System One from opening-assisted finishes

After the opening search, replay successful practice starts and evaluate
the [solo CNN](docs/design.md#internalising-opening-assisted-finishes)
before and after training. Both solo modes disable forecasts and recall.
Keep the checkpoint fixed during evaluation.

```sh
cargo build --release --example a01
python3 crates/trackmania/distill.py
out=local/evaluation/transfer
mkdir -p "$out"
for mode in opening-solo distilled; do
    for map in $(awk '{print $1}' crates/trackmania/smoke/campaign.txt); do
        target/release/examples/a01 --evaluate "$map" 4 836127 --"$mode" > "$out/$mode-$map.csv"
    done
    for map in a03 a04 a13 a14 a15; do
        target/release/examples/a01 --evaluate "$map" 12 976251 --"$mode" > "$out/extra-$mode-$map.csv"
    done
done
python3 crates/trackmania/transfer_report.py
```

For further paired practice run
`python3 crates/trackmania/distill.py --episodes 20 --maps a03 a04`.
This resumes from `local/a01/apprentice/current`, updates the CNN after
each attempt and keeps System Two fixed. Use `--drive --apprentice a04`
to enable System Two with the updated student. The original `--opening`
and `--rewarded` snapshots remain independent.

### Continuous joint practice

After `distill.py` has finished importing practice runs, use the paired
student and planner as the starting point for [joint learning](docs/design.md#continuous-joint-practice).
Keep both snapshots fixed while comparing them.

```sh
cargo build --release --example a01
python3 crates/trackmania/joint.py --episodes 24 --maps a03 a04 a12
python3 crates/trackmania/joint_report.py --evaluate
target/release/examples/a01 --drive --joint a04
```

Use `joint.py --forever` to resume until interrupted. The trainer publishes
both controllers together under `local/a01/joint/current` after each attempt.
Only training maps are accepted. The report runs five matched starts per
campaign map plus left and right steering disturbances on A03 and A04.
Omit `--evaluate` to reread the saved CSVs in `local/evaluation/joint`.

### Compare System One capacity and memory

Use a joint practice snapshot with its replay buffer. The [four-way
comparison](docs/design.md#system-one-capacity-and-memory) copies the
same planner and openings into `local/a01/capacity/current` and fine-tunes
four students on identical sequences. The joint trainer can resume after
the copy and training finish.

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/capacity.py
python3 crates/trackmania/capacity_report.py --evaluate
target/release/examples/a01 --drive --wide-gru a03
```

The driver and evaluator accept `--small`, `--wide`, `--small-gru` and
`--wide-gru`. For example, `--evaluate a03 4 370943 --small-gru --force-left`
tests five starts after a forced steering input. Run `capacity_report.py`
without arguments to compare the saved CSVs under `local/evaluation/capacity`.

### Train the small GRU to anticipate visual change

Use the joint practice snapshot and replay buffer from the four-way
comparison. Run `python3 crates/trackmania/capacity.py --anticipation`
and drive with `target/release/examples/a01 --drive --anticipation a03`.
This [visual prediction experiment](docs/design.md#action-conditioned-visual-prediction)
writes a separate snapshot under `local/a01/anticipation/current`.

### Track the expected view through a manoeuvre

Start with the anticipation snapshot above. Keep joint practice paused
during this comparison so the baseline stays paired with its descendant.

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/tracking.py
python3 crates/trackmania/tracking_report.py --evaluate
target/release/examples/a01 --drive --tracking a04 --start 943752 4 --watch
```

The [visual tracking experiment](docs/design.md#visually-corrected-strategies)
keeps the selected controller in `local/a01/tracking/current`.
Rerun `tracking_report.py` without arguments for the saved comparisons.
The 5.95 s A04 example uses a randomised start. Omit `--start` for
standard spawn.

### Learn steering corrections from the tracker

Keep the tracking snapshot above fixed. The following commands collect
practice drives, train a [steering network](docs/design.md#learned-steering-corrections)
and compare both drivers on matched starts.

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/correction.py
python3 crates/trackmania/correction_report.py --evaluate
target/release/examples/a01 --drive --correction a04 --start 943752 4 --watch
```

The learned version is opt-in. Its checkpoint lives under
`local/a01/correction/current`. Run `correction_report.py` without arguments
to summarise the CSVs in `local/evaluation/correction`.

### Train on the learner's own driving mistakes

Start with the tracking and correction snapshots above. Run one
[DAgger round and a recurrent comparison](docs/design.md#learning-from-the-drivers-own-mistakes)
on the same practice data.

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/dagger.py
python3 crates/trackmania/dagger_report.py --evaluate
target/release/examples/a01 --drive --dagger-memory a04 --start 754391 3 --watch
```

Use `--dagger` for the version without correction memory. Run
`dagger_report.py` without arguments to summarise the saved driving
and recovery CSVs in `local/evaluation/dagger`. The models live in
`local/a01/dagger/current` and `local/a01/dagger-memory/current`.

### Reinforce progress after unexpected steering

Start with both DAgger snapshots above. Train the recurrent correction's
final steering weights using [rewards after random steering disturbances](docs/design.md#rewarding-progress-after-random-steering-disturbances).

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/rescue.py
python3 crates/trackmania/rescue_report.py --evaluate
target/release/examples/a01 --drive --rescue a04 --start 754391 3 --watch
```

The experimental driver and training history live in
`local/a01/rescue/current`. Run `rescue_report.py` without arguments to
compare the saved results in `local/evaluation/rescue` while the same
snapshots are current. Each training invocation starts from the
recurrent DAgger snapshot.

### Learn a value model from driving experience

Start with the recurrent DAgger checkpoint. The
[value experiment](docs/design.md#learning-to-recognise-progress-from-experience)
trains first on A04 and then adds A05 and A10. It compares two
steering updates at each stage on the same practice drives.

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/progress.py
python3 crates/trackmania/progress_report.py --evaluate
target/release/examples/a01 --drive --value-one a04 --start 754391 3 --watch
```

Use `--value-one` or `--value-multi` for the value-guided drivers.
The matching reward-only controls are `--sparse-one` and `--sparse-multi`.
The checkpoint in `local/a01/progress/current` holds the value models
and steering updates. Run `progress_report.py` without arguments to
summarise the saved runs in `local/evaluation/progress`.

## Continuous practice on A01

The [A01 practice experiment](docs/design.md#continuous-practice-on-a01)
learns visual steering corrections over repeated attempts. It needs
the A01 live fixtures and `local/a01/tmx/9141003.txt` from the Exchange
extraction above. It uses a separate map-specific driver.

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/school.py --rounds 4
python3 crates/trackmania/school.py --test 20 --seed 2
python3 crates/trackmania/school.py --rounds 4
python3 crates/trackmania/school.py --test 20 --seed 3
python3 crates/trackmania/school.py --test 20 --seed 3 --late
python3 crates/trackmania/school.py --rounds 2
python3 crates/trackmania/school.py --test 20 --seed 4 --mixed
target/release/examples/a01 --drive --school a01 --start 6673369883302832487 1
```

Practice resumes from `local/a01/school/state.json`. The first eight
rounds use 45 episodes each. Subsequent rounds use 100 attempts and
another 60 to validate a challenger when one wins. Use `--mixed` to
compare the current and eighth checkpoints across both timings with
a shared clean attempt per start.

The default test compares the initial and current weights on
matched starts, saves results in `local/evaluation/school` and leaves
the checkpoint unchanged. After four rounds, subsequent tests include
the fourth checkpoint too. Use `--late` to probe just the current driver
with the same starts and later steering mistakes. Choose a fresh test
seed for a new panel. Training and testing stay on A01 regardless of the score.

## Scheduling A01 practice

The [bandit experiment](docs/design.md#scheduling-practice-by-experience)
requires the A01 reference and round ten checkpoint from the sequence
above. Rebuild the example to enable observation logging for this driver.

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/bandit_a01.py --run
python3 crates/trackmania/bandit_a01.py
```

The first command after the build collects missing practice and test
drives. The last command replays the comparison from local results.
See `local/evaluation/bandit/clusters.svg` for the average views.
This experiment leaves the active school checkpoint untouched.

## Adding experience features to the A01 scheduler

After the bandit experiment, rebuild the Rust example and run the
[experience comparison](docs/design.md#experience-embeddings-for-practice).
The observer needs a separate sample of A01 practice, plus keyboard
logs from the discovery drives and matched clean controls.

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/experience_a01.py --run
python3 crates/trackmania/experience_a01.py
```

The final command repeats the fit and comparison from the saved drives.
See `local/evaluation/bandit/experience/` for the observer weights,
scheduler traces and mean views in `clusters.svg`, `without-memory.svg`
and `relative.svg`. The active driver stays unchanged.

## Recurrent System One reinforcement learning on A01

The [direct reinforcement learning comparison](docs/design.md#direct-reinforcement-learning-for-recurrent-system-one)
starts both policies from `local/a01/tmx.json` and uses the observer
from the experience experiment above for scheduling. The driver runs
from rendered frames alone with a neutral strategy.

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/deep.py --run
python3 crates/trackmania/deep.py
target/release/examples/a01 --drive --deep-bandit a01 --start 11675483645396738861 1
```

`--run` restarts the experiment and replaces the three experimental
checkpoints in `local/a01/deep-*.json`. Without arguments the script
reports matched results from `local/evaluation/deep`. Training logs
are in `local/a01/deep`. Use `--deep-base`, `--deep-random` or
`--deep-bandit` with the A01 drive and evaluation commands.

## Clipped actor-critic practice

Run the [PPO comparison](docs/design.md#clipped-actor-critic-practice)
after the recurrent System One experiment above. It reuses the
discovery pool, initial weights and evaluation panel from that run.

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/ppo.py --run
python3 crates/trackmania/ppo.py
```

The run replaces the two PPO checkpoints and their logs. Without
arguments the script verifies the saved schedules and reports both
experiments. Use `--deep-ppo-bandit` or `--deep-ppo-random` with
`--drive` or `--evaluate` on A01. The critics are training aids.
Driving needs only the corresponding policy checkpoint.

## Learning together from three demonstrations

The [joint learning experiment](docs/design.md#continuous-joint-learning-on-a01)
uses the A01 live fixtures and campaign `--dataset` above. It needs
only Python with NumPy and the Rust example. No Exchange data or
pretrained policies are required.

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/together.py --practice 12 --test
python3 crates/trackmania/together.py
```

On the first run, both networks learn from ghosts 0, 1 and 3. Each
`--practice N` adds N rounds of four autonomous drives, resuming the
latest learning state in `local/a01/together`. Testing is optional
and writes to `local/evaluation/together`. Use `--test` after additional
practice to refresh the report. Without arguments the script reads
the latest matching report. The Rust example accepts `--deep-seed`,
`--deep-together` and `--deep-muted` with `--drive` or `--evaluate` on A01.

## Continuing A01 without further demonstrations

With a completed joint practice round and the live A01 fixtures, run

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/motivation.py --practice 12 --test
python3 crates/trackmania/motivation.py
```

The first invocation continues from `local/a01/together/state.npz`.
Later runs resume `local/a01/motivation/state.npz`, including the
[temporary reward schedule](docs/design.md#intrinsic-motivation-and-learned-trust).
Each round adds four drives. No ghost samples are loaded. Use
`--test` to refresh the matched panel in `local/evaluation/motivation`
or omit arguments to read the report. For A01 `--drive` and `--evaluate`,
`--deep-curious` uses learned trust. The same weights also support
`--deep-full`, `--deep-half` and `--deep-quiet` for fixed planner influence.

## Episodic planning on A01–A03

Continue the intrinsic learner using the three maps' live fixtures and
scenes. This stage reads no demonstration data.

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/world.py --practice 12 --test
python3 crates/trackmania/world.py
```

The [world model experiment](docs/design.md#episodic-planning-and-a-learned-world-model)
starts from `local/a01/motivation/state.npz`. Subsequent practice resumes
`local/a01/world/state.npz` and adds four drives per round. Keep
`local/a01/deep-prior.json` for the starting policy comparison.
Use `--test` to refresh `local/evaluation/world` or omit arguments
to read the matching report. The Rust example accepts `--deep-world`
for planning, `--deep-local` to disable episodic planning with the
same trained weights and `--deep-prior` for the starting policy.

## Learning a visual encoder

After `world.py --test`, compare the [learned RGB encoders](docs/design.md#learning-a-visual-encoder)
against the same policy with the asphalt filter.

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/vision.py --run
python3 crates/trackmania/vision.py
```

The experiment uses 15 autonomous ten-second drives. It writes sampled
colours under `local/a01/vision` and results under `local/evaluation/vision`.
Use `--deep-vision` for probability masks or `--deep-sharp` for binary
pixel decisions with the A01–A03 live driver. The original policy and
its training state stay unchanged.

## Continuing practice with learned vision

After the world model and RGB experiments, run

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/adapt.py --practice 16 --test
python3 crates/trackmania/adapt.py
```

This runs two [matched training schedules](docs/design.md#continuing-practice-with-learned-vision)
using the existing world state and autonomous colour samples. Select
`--mode adapt` or `--mode reference` to run one schedule. Each invocation
of `--practice N` adds N rounds per selected learner. Both resume under
`local/a01/adapt`. Keep the original world export and RGB samples for
the encoder comparisons. Reports live under `local/evaluation/adapt`.
Use `--deep-adapt` or `--deep-reference` for live drives.

## Training a shared RGB CNN

With the saved world learner and live A01–A03 fixtures, run

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/shared.py --practice 16 --test
python3 crates/trackmania/shared.py
```

The [shared CNN](docs/design.md#shared-rgb-cnn) learns from both
systems on four autonomous drives per round. It requires no colour
samples or new demonstrations. Later rounds resume from
`local/a01/shared/state.npz`. Keep the source world state for the
initial CNN comparison. Testing writes `local/evaluation/shared`.
The report also checks and includes earlier asphalt and pointwise RGB
experiments with matching practice budgets and test starts. Select
`--deep-shared` for the trained driver or `--deep-shared-start` for
the initial driver in the Rust example.

## Training with explicit visual channels

Use the same saved world state and live fixtures as for the shared CNN.

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/spatial.py --practice 16 --test
python3 crates/trackmania/spatial.py
```

The [larger encoder](docs/design.md#explicit-visual-channels) sends
four 40 × 20 feature maps to each system. The first run widens the
existing input layers. Later practice resumes from
`local/a01/spatial/state.npz`. Each round adds four autonomous drives.
Use `--deep-spatial` for live driving. Tests in `local/evaluation/spatial`
include the starting driver and a copy of the trained driver with
averaged channel weights. Keep the original world state to repeat the
starting evaluation. The report includes earlier controls when their
practice schedules and evaluation panels match.

## Withdrawing virtual checkpoint rewards

Start with a saved spatial learner and the A01 and A02 fixtures. Run
the [withdrawal experiment](docs/design.md#withdrawing-virtual-checkpoint-rewards)
and inspect the saved comparison with these commands.

```sh
cargo build --release --locked --example a01
python3 crates/trackmania/growth.py --run
python3 crates/trackmania/growth.py
```

Each run replaces the experiment outputs under `local/a01/growth/` and
the two growth driver exports. It leaves the spatial learner intact.
Both continuations use the same guided policy and practice schedule.
Only A01 supplies practice drives. A02 measures transfer to a previously
practised map.
