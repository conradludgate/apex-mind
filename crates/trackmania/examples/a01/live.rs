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
    let (name, rest) = match args.split_first() {
        Some((flag, rest)) if flag == "--cnn" => (Some("cnn"), rest),
        Some((flag, rest)) if flag == "--tmx" => (Some("tmx"), rest),
        _ => (None, args),
    };
    let record = match rest {
        [] => false,
        [arg] if arg == "--record" => true,
        _ => return Err("usage: a01 --drive [--cnn | --tmx] [--record]".into()),
    };
    let vertices = geometry(dir)?;
    let render = renderer(&vertices, true)?;
    let mut model = name
        .map(|n| super::imitation::Cnn::load(&dir.join(format!("{n}.json"))))
        .transpose()?;
    let mut driver = Driver::default();
    let output = dir.join(name.map_or_else(|| "drive".to_owned(), |n| format!("{n}-drive")));
    let trace = if record {
        fs::create_dir(&output)?;
        let mut file = fs::File::create(output.join("keys.csv"))?;
        writeln!(file, "ms,intended,applied")?;
        Some(file)
    } else {
        None
    };
    simulate(dir, |actions, states| {
        run(
            actions,
            states,
            render,
            trace,
            &output,
            |pixels| match &mut model {
                Some(cnn) => cnn.keys(pixels),
                None => driver.keys(pixels),
            },
        )
    })
}

fn geometry(dir: &Path) -> RenderResult<Vec<[f32; 4]>> {
    let scene: Scenery = serde_json::from_slice(&fs::read(dir.join("scene.json"))?)?;
    if scene.version != 3 {
        return Err("expected TMNF-C v3 scene".into());
    }
    let vertices = scene.track.vertices()?;
    Ok(vertices)
}

fn simulate(
    dir: &Path,
    drive: impl FnOnce(std::process::ChildStdin, std::process::ChildStdout) -> RenderResult<()>,
) -> RenderResult<()> {
    let mut child = Command::new(dir.join("a01-live"))
        .current_dir(dir.join("../.."))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{e}. Run crates/trackmania/smoke/run.sh --live first"))?;
    let result = drive(child.stdin.take().unwrap(), child.stdout.take().unwrap());
    if !child.wait()?.success() {
        return Err("simulation failed".into());
    }
    result
}

fn observe(states: &mut impl Read) -> RenderResult<([f32; 8], [u32; 3])> {
    // Native little-endian x86-64 protocol in smoke/a01.c.
    let mut bytes = [0u8; 44];
    states.read_exact(&mut bytes)?;
    let splits: [u32; 3] =
        std::array::from_fn(|i| u32::from_le_bytes(bytes[32 + i * 4..][..4].try_into().unwrap()));
    let pose = std::array::from_fn(|i| f32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap()));
    Ok((pose, splits))
}

fn run(
    mut actions: impl Write,
    mut states: impl Read,
    render: impl Fn(&[f32; 8]) -> RenderResult<Vec<u8>>,
    mut trace: Option<fs::File>,
    output: &Path,
    mut decide: impl FnMut(&[u8]) -> u8,
) -> RenderResult<()> {
    let mut keyboard = Keyboard::default();
    let mut intended = 0;
    for tick in 0..=60000 / TICK_MS {
        let (pose, splits) = observe(&mut states)?;
        let ms = tick * TICK_MS;
        if splits[2] != 0 || ms >= 60000 {
            println!("Checkpoint 1, checkpoint 2, finish (ms, zero if missed) {splits:?}");
            if splits[2] == 0 {
                break;
            }
            return Ok(());
        }
        if tick % FRAME_TICKS == 0 {
            let pixels = render(&pose)?;
            if trace.is_some() {
                save(&output.join(format!("{ms:05}.png")), &pixels)?;
            }
            intended = decide(&pixels);
        }
        let held = keyboard.step(tick, intended);
        if let Some(file) = &mut trace {
            writeln!(file, "{ms},{intended},{held}")?;
        }
        actions.write_all(&[held])?;
    }
    Err("60 s simulation timeout".into())
}

fn ghost(data: &str) -> RenderResult<([u32; 3], Vec<u8>)> {
    let mut lines = data.lines();
    let triple = |line: &str| -> RenderResult<[u32; 3]> {
        Ok(line
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| "expected three ghost fields")?)
    };
    let expected = triple(lines.next().ok_or("empty ghost")?)?;
    let mut keys = vec![0; expected[2] as usize / TICK_MS];
    for line in lines {
        let [ms, key, down] = triple(line)?;
        if ms == 0 || !matches!(key, 1 | 2 | 4 | 8) || down > 1 {
            return Err("invalid ghost event".into());
        }
        // A tick consumes events in (start, end].
        let start = (ms as usize - 1) / TICK_MS;
        for mask in keys.iter_mut().skip(start) {
            if down == 1 {
                *mask |= key as u8
            } else {
                *mask &= !(key as u8)
            }
        }
    }
    Ok((expected, keys))
}

pub fn dataset(dir: &Path, names: &[String]) -> RenderResult<()> {
    let vertices = geometry(dir)?;
    let render = renderer(&vertices, true)?;
    for name in names {
        let (expected, keys) = ghost(&fs::read_to_string(dir.join(format!("{name}.txt")))?)?;
        let mut samples = Vec::new();
        simulate(dir, |mut actions, mut states| {
            for (tick, &mask) in keys.iter().enumerate() {
                let (pose, _) = observe(&mut states)?;
                if tick % FRAME_TICKS == 0
                    && let Some(&label) = keys.get(tick + DELAY_TICKS)
                {
                    samples.push(label);
                    samples.extend_from_slice(&super::imitation::image(&render(&pose)?));
                }
                actions.write_all(&[mask])?;
            }
            let (_, actual) = observe(&mut states)?;
            if actual != expected {
                return Err(format!("{name} splits {actual:?} expected {expected:?}").into());
            }
            Ok(())
        })?;
        println!("{name} {expected:?} ms, {} examples", samples.len() / 801);
        fs::write(dir.join(format!("{name}.samples")), samples)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ghost_events_include_the_right_endpoint() {
        let (_, keys) = ghost("10 20 140\n10 1 1\n100 4 1\n101 4 0\n110 8 1\n130 8 0").unwrap();
        assert_eq!(keys[9], 5);
        assert_eq!(keys[DELAY_TICKS], 9);
        assert_eq!(keys[DELAY_TICKS + FRAME_TICKS], 1);
    }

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
            |_| 1,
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
