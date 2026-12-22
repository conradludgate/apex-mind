use super::{RenderResult, mesh::Track, policy::Driver, renderer, save};
use std::{
    fs,
    io::{Read, Write},
    path::Path,
    process::{Command, Stdio},
};

const TICK_MS: usize = 10;
const FRAME_TICKS: usize = 2;
const DELAY_TICKS: usize = 100 / TICK_MS;

#[derive(Default)]
struct Keyboard {
    pending: [u8; DELAY_TICKS],
}

impl Keyboard {
    fn step(&mut self, tick: usize, intended: u8) -> u8 {
        std::mem::replace(&mut self.pending[tick % DELAY_TICKS], intended)
    }
}

// Ignore the recorded lap entirely.
#[derive(serde::Deserialize)]
struct Scenery {
    version: u32,
    track: Track,
}

pub fn drive(dir: &Path, args: &[String]) -> RenderResult<()> {
    let record = match args {
        [] => false,
        [arg] if arg == "--record" => true,
        _ => return Err("usage: a01 --drive [--record]".into()),
    };
    let scene: Scenery = serde_json::from_slice(&fs::read(dir.join("scene.json"))?)?;
    if scene.version != 3 {
        return Err("expected TMNF-C v3 scene".into());
    }
    let vertices = scene.track.vertices()?;
    let render = renderer(&vertices, true)?;
    let output = dir.join("drive");
    let trace = if record {
        fs::create_dir(&output)?;
        let mut file = fs::File::create(output.join("keys.csv"))?;
        writeln!(file, "ms,intended,applied")?;
        Some(file)
    } else {
        None
    };
    let mut child = Command::new(dir.join("a01-live"))
        .current_dir(dir.join("../.."))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{e}. Run crates/trackmania/smoke/run.sh --live first"))?;
    let result = run(
        child.stdin.take().unwrap(),
        child.stdout.take().unwrap(),
        render,
        trace,
        &output,
    );
    if !child.wait()?.success() {
        return Err("simulation failed".into());
    }
    result
}

fn run(
    mut actions: impl Write,
    mut states: impl Read,
    render: impl Fn(&[f32; 8]) -> RenderResult<Vec<u8>>,
    mut trace: Option<fs::File>,
    output: &Path,
) -> RenderResult<()> {
    let mut driver = Driver::default();
    let mut keyboard = Keyboard::default();
    let mut intended = 0;
    for tick in 0..=60000 / TICK_MS {
        // Native little-endian x86-64 protocol in smoke/a01.c.
        let mut bytes = [0u8; 44];
        states.read_exact(&mut bytes)?;
        let splits: [u32; 3] = std::array::from_fn(|i| {
            u32::from_le_bytes(bytes[32 + i * 4..][..4].try_into().unwrap())
        });
        let ms = tick * TICK_MS;
        if splits[2] != 0 || ms >= 60000 {
            println!("Checkpoint 1, checkpoint 2, finish (ms, zero if missed) {splits:?}");
            if splits[2] == 0 {
                break;
            }
            return Ok(());
        }
        if tick % FRAME_TICKS == 0 {
            let pose = std::array::from_fn(|i| {
                f32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap())
            });
            let pixels = render(&pose)?;
            if trace.is_some() {
                save(&output.join(format!("{ms:05}.png")), &pixels)?;
            }
            intended = driver.keys(&pixels);
        }
        let held = keyboard.step(tick, intended);
        if let Some(file) = &mut trace {
            writeln!(file, "{ms},{intended},{held}")?;
        }
        actions.write_all(&[held])?;
    }
    Err("60 s simulation timeout".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn loop_waits_for_delayed_pixels_and_stops_at_finish() {
        let mut states = vec![0u8; 44 * 14];
        states[13 * 44 + 40..].copy_from_slice(&130u32.to_le_bytes());
        let frames = std::cell::Cell::new(0);
        let render = |_: &[f32; 8]| {
            frames.set(frames.get() + 1);
            Ok(vec![
                0;
                (super::super::WIDTH * super::super::HEIGHT * 4)
                    as usize
            ])
        };
        let mut actions = Vec::new();
        run(
            &mut actions,
            states.as_slice(),
            render,
            None,
            Path::new("."),
        )
        .unwrap();
        assert_eq!(frames.get(), 7);
        assert_eq!(actions, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1]);
    }

    #[test]
    fn delays_presses_and_releases_by_ten_ticks() {
        let mut keyboard = Keyboard::default();
        let actual: Vec<_> = (0usize..18)
            .map(|tick| {
                let keys = match tick {
                    0 | 1 => 5,
                    2 | 3 => 1,
                    4 | 5 => 9,
                    _ => 0,
                };
                keyboard.step(tick, keys)
            })
            .collect();
        assert_eq!(
            actual,
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 1, 1, 9, 9, 0, 0]
        );
    }
}
