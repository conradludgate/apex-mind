# Apex Mind

A Rust project exploring how an AI player can plan ahead and react under
human-like constraints. [TrackMania Nations Forever](docs/design.md#trackmania-nations-forever)
is the first environment.

**System One** drives continuously with a nominal 100 ms reaction time.
**System Two** develops a strategy through practice runs and revises it
while driving. It tests ideas by asking System One to try them on the track.
Neither system can query the simulator. Both work from imperfect observations.
Even a well-chosen action can lose precision on its way to the game.

For example, the planner might ask for a wide entry to preserve speed through
two linked corners. If the car lands sideways, the driver can recover immediately
within its reaction budget while the planner works out a different line.

## Project status

The workspace contains two library scaffolds, a native smoke test and an [initial design](docs/design.md).
There is no playable agent or game connection yet.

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
