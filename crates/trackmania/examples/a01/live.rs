use super::{
    RenderResult,
    imitation::{Controller, Goal, Influence, image},
    mesh::Track,
    policy::Driver,
    renderer, save,
};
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

fn campaign(name: &str) -> Option<(usize, bool)> {
    include_str!("../../smoke/campaign.txt")
        .lines()
        .find_map(|line| {
            let mut fields = line.split_whitespace();
            if fields.next()? != name {
                return None;
            }
            let checkpoints = fields.nth(1)?.parse().ok()?;
            Some((checkpoints, fields.next()? == "train"))
        })
}

fn vocabulary_size(name: &str) -> Option<usize> {
    match name.strip_prefix("vocab-")? {
        n @ ("5" | "16" | "32" | "64" | "128") => n.parse().ok(),
        _ => None,
    }
}

fn token(name: &str, size: usize) -> RenderResult<usize> {
    if name == "neutral" {
        return Ok(0);
    }
    let id = name
        .strip_prefix("token-")
        .and_then(|n| n.parse().ok())
        .filter(|n| (1..=size).contains(n))
        .ok_or("token outside vocabulary")?;
    Ok(id)
}

fn model_option(args: &[String]) -> (Option<&str>, &[String]) {
    if let [flag, rest @ ..] = args
        && let Some(name) = flag.strip_prefix("--")
        && (matches!(
            name,
            "school"
                | "multi"
                | "pool"
                | "intent"
                | "learned"
                | "vocabulary"
                | "control"
                | "system-two"
                | "transformer"
                | "selective"
                | "direct"
                | "student"
                | "continuous"
                | "opening"
                | "opening-solo"
                | "distilled"
                | "apprentice"
                | "joint"
                | "small"
                | "wide"
                | "anticipation"
                | "tracking"
                | "correction"
                | "dagger"
                | "dagger-memory"
                | "rescue"
                | "small-gru"
                | "wide-gru"
                | "rewarded"
                | "finish-only"
                | "predictive"
                | "plan-only"
                | "adaptive"
                | "influence"
        ) || super::imitation::deep_mode(name)
            || super::imitation::progress_mode(name)
            || vocabulary_size(name).is_some()
            || super::imitation::frequency(name).is_some())
    {
        return (Some(name), rest);
    }
    (None, args)
}

fn parse_influence<'a>(
    model: Option<&str>,
    args: &'a [String],
) -> RenderResult<(Influence, &'a [String])> {
    if model != Some("influence") {
        return Ok((Influence::Embedding(100), args));
    }
    let [method, value, rest @ ..] = args else {
        return Err("expected --influence embedding|logits PERCENT".into());
    };
    let percent = value.parse::<u8>()?;
    if percent > 100 {
        return Err("influence must be between 0 and 100".into());
    }
    let influence = match method.as_str() {
        "embedding" => Influence::Embedding(percent),
        "logits" => Influence::Logits(percent),
        _ => return Err("expected embedding or logits".into()),
    };
    Ok((influence, rest))
}

pub fn drive(dir: &Path, args: &[String]) -> RenderResult<()> {
    let (name, rest) = match args.split_first() {
        Some((flag, rest)) if flag == "--cnn" => (Some("cnn"), rest),
        Some((flag, rest)) if flag == "--tmx" => (Some("tmx"), rest),
        _ => model_option(args),
    };
    let (influence, rest) = parse_influence(name, rest)?;
    let (map, rest) = match rest.split_first() {
        Some((flag, rest)) if campaign(flag).is_some() => (flag.as_str(), rest),
        _ => ("a01", rest),
    };
    if name.is_some_and(|n| !crate::imitation::supports_map(n, map)) {
        return Err("unsupported map for driver".into());
    }
    let assets = dir.join("..").join(map);
    let (request, rest) = parse_request(rest, name)?;
    let (spawn, rest) = match rest {
        [flag, seed, trial, tail @ ..] if flag == "--start" => {
            let seed = seed.parse::<u64>()?;
            let trial = trial.parse::<u32>()?;
            if trial == 0 {
                return Err("trial zero is the default spawn".into());
            }
            (Some((seed, trial)), tail)
        }
        _ => (None, rest),
    };
    let watch = rest == ["--watch"];
    let record = match rest {
        [] => false,
        [arg] if arg == "--record" || watch => true,
        _ => {
            return Err(
                "usage: a01 --drive [--cnn | --tmx | --school | --deep-seed | --deep-together | --deep-muted | --deep-reference | --deep-spatial | --deep-shared | --deep-adapt | --deep-vision | --deep-sharp | --deep-world | --deep-local | --deep-prior | --deep-curious | --deep-full | --deep-half | --deep-quiet | --deep-base | --deep-random | --deep-bandit | --deep-ppo-random | --deep-ppo-bandit | --multi | --pool | --intent | --learned | --vocabulary | --vocab-N | --system-two | --transformer | --selective | --influence METHOD PERCENT | --adaptive | --direct | --student | --predictive | --frequency-N | --continuous | --rewarded | --opening | --opening-solo | --distilled | --apprentice | --joint | --small | --wide | --anticipation | --tracking | --correction | --dagger | --dagger-memory | --rescue | --value-one | --value-multi | --sparse-one | --sparse-multi | --small-gru | --wide-gru | --finish-only | --plan-only | --control] [MAP] [--request MS GOAL] [--start SEED TRIAL] [--record | --watch]"
                    .into(),
            );
        }
    };
    let vertices = geometry(&assets)?;
    let render = renderer(&vertices, true)?;
    let spectator = if watch {
        Some(renderer(&vertices, false)?)
    } else {
        None
    };
    let mut model = name
        .map(|n| Controller::load(dir, n, vocabulary_size(n), influence))
        .transpose()?;
    let mut driver = Driver::default();
    let mut recording = name.map_or_else(|| "drive".to_owned(), |n| format!("{n}-drive"));
    if name == Some("influence") {
        recording.push_str(&format!("-{influence:?}"));
    }
    if let Some(Request { start, goal }) = request {
        if name == Some("vocabulary") || name.and_then(vocabulary_size).is_some() {
            recording.push_str(&format!("-{start}-token-{goal}"));
        } else {
            recording.push_str(&format!("-{start}-{:?}", Goal::SLOTS[goal]));
        }
    }
    let (x, v) = if let Some((mut seed, trial)) = spawn {
        recording.push_str(&format!("-{seed}-{trial}"));
        for _ in 1..trial {
            start(&mut seed);
        }
        start(&mut seed)
    } else {
        (0., 0.)
    };
    let output = assets.join(recording);
    let output = if watch {
        output.with_extension("chase")
    } else {
        output
    };
    let trace = if record {
        fs::create_dir(&output)?;
        let mut file = fs::File::create(output.join("keys.csv"))?;
        writeln!(file, "ms,intended,applied")?;
        Some(file)
    } else {
        None
    };
    let splits = simulate(
        dir,
        &[map, &x.to_string(), &v.to_string()],
        |actions, states| {
            run(
                actions,
                states,
                render,
                trace,
                |ms, pose, pixels| {
                    if let Some(view) = &spectator {
                        save(&output.join(format!("{ms:05}.png")), &view(pose)?)
                    } else {
                        save(&output.join(format!("{ms:05}.png")), pixels)
                    }
                },
                |ms, pixels| match &mut model {
                    Some(cnn) => cnn.keys(ms, pixels, active_goal(request, ms)),
                    None => driver.keys(pixels),
                },
            )
        },
    )?;
    let (checkpoints, _) = campaign(map).ok_or("invalid map")?;
    if checkpoints == 2 {
        println!("Checkpoint 1, checkpoint 2, finish (ms, zero if missed) {splits:?}");
    } else if checkpoints == 0 {
        println!("{map} finish (ms, zero if missed) {}", splits[2]);
    } else {
        println!(
            "{map} checkpoint and finish (ms, zero if missed) [{}, {}]",
            splits[0], splits[2]
        );
    }
    if splits[2] == 0 {
        return Err("60 s simulation timeout".into());
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Request {
    start: usize,
    goal: usize,
}

fn parse_request<'a>(
    args: &'a [String],
    model: Option<&str>,
) -> RenderResult<(Option<Request>, &'a [String])> {
    if let [flag, start, goal, rest @ ..] = args
        && flag == "--request"
        && (matches!(model, Some("intent" | "learned" | "vocabulary"))
            || model.and_then(vocabulary_size).is_some())
    {
        let start = start.parse::<usize>()?;
        if start >= 60000 || !start.is_multiple_of(FRAME_TICKS * TICK_MS) {
            return Err("request start must be on the 20 ms decision grid".into());
        }
        return Ok((
            Some(Request {
                start,
                goal: if model == Some("vocabulary") {
                    token(goal, 5)?
                } else if let Some(size) = model.and_then(vocabulary_size) {
                    token(goal, size)?
                } else {
                    Goal::parse(goal)? as usize
                },
            }),
            rest,
        ));
    }
    Ok((None, args))
}

fn active_goal(request: Option<Request>, ms: usize) -> usize {
    match request {
        Some(Request { start, goal }) if (start..start + 600).contains(&ms) => goal,
        _ => 0,
    }
}

// Draw a reproducible pair per trial, independent of the map and policy.
fn start(seed: &mut u64) -> (f32, f32) {
    let mut unit = || {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 40) as f32 / 16777216.
    };
    (1.5 * unit() - 0.75, 5. * unit())
}

mod recovery;
pub fn school_reference(dir: &Path) -> RenderResult<()> {
    let vertices = geometry(dir)?;
    let render = super::camera_renderer(&vertices, true, 0.)?;
    let (expected, keys) = ghost(&std::fs::read_to_string(dir.join("tmx/9141003.txt"))?)?;
    let (frames, actual) = replay(dir, "a01", &keys, (0., 0.))?;
    if expected != actual {
        return Err("unexpected splits".into());
    }
    let mut memory = Vec::new();
    for (pose, key) in frames
        .iter()
        .zip(keys.iter().skip(DELAY_TICKS).step_by(FRAME_TICKS))
    {
        memory.extend(crate::imitation::school::view(&render(pose)?));
        memory.push(*key);
    }
    std::fs::create_dir_all(dir.join("school"))?;
    std::fs::write(dir.join("school/guide.tmp"), memory)?;
    std::fs::rename(dir.join("school/guide.tmp"), dir.join("school/guide.bin"))?;
    Ok(())
}

pub use recovery::{challenge, recovery};
mod practice;
pub use practice::practice;

// Private training protocol. Three little-endian splits followed by
// intention-time key/mask pairs, including the planner warm-up. Coach
// mode instead writes 653 input floats and one pre-intervention steering
// target per available reference frame, all little-endian f32.
pub fn experience(dir: &Path, args: &[String]) -> RenderResult<()> {
    use super::imitation::{Cnn, Mentor};
    let [map, seed, mode, options @ ..] = args else {
        return Err(
            "usage: a01 --experience MAP SEED paired|TEACHER_GAIN [rewarded|finish-only|opening|apprentice|joint|coach|shadow] [--force-left|--force-right]".into(),
        );
    };
    if !matches!(campaign(map), Some((_, true))) {
        return Err("experience requires a training map".into());
    }
    let (direction, options) = recovery::intervention(options);
    let variant = match options {
        [] => "continuous",
        [name] if matches!(name.as_str(), "rewarded" | "finish-only") => name,
        [name]
            if mode == "paired"
                && matches!(
                    name.as_str(),
                    "opening" | "apprentice" | "joint" | "coach" | "shadow"
                ) =>
        {
            name
        }
        _ => return Err("invalid practice variant".into()),
    };
    if direction != 0 && !matches!(variant, "joint" | "coach" | "shadow") {
        return Err("forced practice requires joint, coach or shadow mode".into());
    }
    let (x, v) = start(&mut seed.parse()?);
    enum Player {
        Paired(Box<Cnn>),
        Teacher(Box<Mentor>),
    }
    let mut player = if mode == "paired" {
        Player::Paired(Box::new(Cnn::load(
            dir,
            variant,
            None,
            Influence::Embedding(100),
        )?))
    } else {
        let gain = mode.parse::<f32>()?;
        if !(0.5..=2.5).contains(&gain) {
            return Err("invalid teacher gain".into());
        }
        Player::Teacher(Box::new(Mentor::load(dir, variant, gain)?))
    };
    let vertices = geometry(&dir.join("..").join(map))?;
    let render = renderer(&vertices, true)?;
    let mut samples = Vec::new();
    let splits = simulate(
        dir,
        &[map, &x.to_string(), &v.to_string()],
        |actions, states| {
            run_until(
                actions,
                states,
                render,
                None,
                |_, _, _| Ok(()),
                |ms, pixels| {
                    if matches!(variant, "coach" | "shadow")
                        && let Player::Paired(model) = &mut player
                    {
                        let keys = model.keys(ms, pixels, 0);
                        if let Some(pair) = model.training_pair.take() {
                            for value in pair {
                                samples.extend_from_slice(&value.to_le_bytes());
                            }
                        }
                        return recovery::disturb(ms, keys, direction);
                    }
                    let mask = image(pixels);
                    let keys = match &mut player {
                        Player::Teacher(model) => model.keys(ms, &mask),
                        Player::Paired(model) => model.keys(ms, pixels, 0),
                    };
                    let keys = recovery::disturb(ms, keys, direction);
                    samples.push(keys);
                    samples.extend_from_slice(&mask);
                    keys
                },
                if matches!(variant, "coach" | "shadow") {
                    18000
                } else {
                    60000
                },
            )
        },
    )?;
    let mut out = std::io::stdout().lock();
    for split in splits {
        out.write_all(&split.to_le_bytes())?;
    }
    out.write_all(&samples)?;
    Ok(())
}

pub fn trial(dir: &Path, args: &[String]) -> RenderResult<()> {
    let [map, seed, candidate, limit, options @ ..] = args else {
        return Err("usage: a01 --trial MAP SEED CANDIDATE LIMIT_MS [--tracking]".into());
    };
    if !matches!(campaign(map), Some((_, true))) {
        return Err("trial requires a training map".into());
    }
    let limit = limit.parse::<usize>()?;
    if limit == 0 || limit > 60000 || !limit.is_multiple_of(TICK_MS) {
        return Err("invalid trial limit".into());
    }
    let candidate = candidate.parse::<usize>()?;
    let (x, v) = start(&mut seed.parse()?);
    let (driver, plans) = match options {
        [] => ("rewarded", "openings"),
        [s] if s == "--tracking" => ("anticipation", "tracking"),
        _ => return Err("invalid trial mode".into()),
    };
    let mut model = super::imitation::Cnn::load(dir, driver, None, Influence::Embedding(100))?;
    model.try_opening(&dir.join(format!("{plans}/{candidate}.json")))?;
    let vertices = geometry(&dir.join("..").join(map))?;
    let render = renderer(&vertices, true)?;
    let splits = simulate(
        dir,
        &[map, &x.to_string(), &v.to_string()],
        |actions, states| {
            run_until(
                actions,
                states,
                render,
                None,
                |_, _, _| Ok(()),
                |ms, pixels| model.keys(ms, pixels, 0),
                limit,
            )
        },
    )?;
    println!("{}", serde_json::json!({"start":[x,v],"splits":splits}));
    Ok(())
}

pub fn evaluate(dir: &Path, args: &[String]) -> RenderResult<()> {
    let [map, count, seed, options @ ..] = args else {
        return Err(
            "usage: a01 --evaluate MAP COUNT SEED [--school | --deep-seed | --deep-together | --deep-muted | --deep-reference | --deep-spatial | --deep-shared | --deep-adapt | --deep-vision | --deep-sharp | --deep-world | --deep-local | --deep-prior | --deep-curious | --deep-full | --deep-half | --deep-quiet | --deep-base | --deep-random | --deep-bandit | --deep-ppo-random | --deep-ppo-bandit | --multi | --pool | --intent | --learned | --vocabulary | --vocab-N | --system-two | --transformer | --selective | --influence METHOD PERCENT | --adaptive | --direct [--collect] | --student | --predictive | --frequency-N | --continuous | --rewarded | --opening | --opening-solo | --distilled | --apprentice | --joint | --small | --wide | --anticipation | --tracking | --correction | --dagger | --dagger-memory | --rescue | --value-one | --value-multi | --sparse-one | --sparse-multi | --small-gru | --wide-gru | --finish-only | --plan-only | --control] [--request MS GOAL] [--chase | --low | --high] [--force-left|--force-right]"
                .into(),
        );
    };
    let (model, options) = model_option(options);
    let (influence, options) = parse_influence(model, options)?;
    let name = model.unwrap_or("tmx");
    if !crate::imitation::supports_map(name, map) {
        return Err("unsupported map for driver".into());
    }
    let (request, options) = parse_request(options, Some(name))?;
    let collect = name == "direct" && options == ["--collect"];
    let options = if collect { &[][..] } else { options };
    let (direction, options) = recovery::intervention(options);
    let (camera, pitch) = match options {
        [] => ("elevated", 0.),
        [s] if s == "--chase" => ("chase", 0.),
        [s] if s == "--low" => ("low", -0.04),
        [s] if s == "--high" => ("high", 0.04),
        _ => return Err("invalid camera".into()),
    };
    let (checkpoints, training) = campaign(map).ok_or("invalid map")?;
    let count = count.parse::<u32>()?;
    let mut seed = seed.parse::<u64>()?;
    let collection = dir.join("internalise").join(seed.to_string()).join(map);
    if collect {
        if !training {
            return Err("collection requires a training map".into());
        }
        fs::create_dir_all(collection.parent().unwrap())?;
        fs::create_dir(&collection)?;
    }
    let vertices = geometry(&dir.join("..").join(map))?;
    let render = super::camera_renderer(&vertices, camera != "chase", pitch)?;
    let adaptive = name == "adaptive";
    let counted = super::imitation::progress_mode(name)
        || matches!(name, "correction" | "dagger" | "dagger-memory" | "rescue");
    let extra = if adaptive {
        ",messages"
    } else if counted {
        ",reference_frames,forecast_frames"
    } else {
        ""
    };
    println!("map,camera,trial,lateral_m,forward_mps,cp1_ms,cp2_ms,finish_ms{extra}");
    for trial in u32::from(collect)..=count {
        let (x, v) = if trial == 0 {
            (0., 0.)
        } else {
            start(&mut seed)
        };
        let mut model = Controller::load(dir, name, vocabulary_size(name), influence)?;
        let mut messages = Vec::new();
        let mut examples = Vec::new();
        let [first, second, finish] = simulate(
            dir,
            &[map, &x.to_string(), &v.to_string()],
            |actions, states| {
                run(
                    actions,
                    states,
                    &render,
                    None,
                    |_, _, _| Ok(()),
                    |ms, pixels| {
                        let keys = model.keys(ms, pixels, active_goal(request, ms));
                        let keys = recovery::disturb(ms, keys, direction);
                        if collect {
                            examples.push(keys);
                            examples.extend_from_slice(&image(pixels));
                        }
                        if adaptive
                            && ms > 0
                            && ms.is_multiple_of(600)
                            && let Controller::Reactive(cnn) = &model
                        {
                            let (token, percent) = cnn.published();
                            messages.push(format!("{token}@{percent}"));
                        }
                        keys
                    },
                )
            },
        )?;
        if collect && let Some(samples) = successful_samples(&examples, finish) {
            fs::write(collection.join(format!("{trial}.samples")), samples)?;
        }
        let first = if checkpoints == 0 {
            String::new()
        } else {
            first.to_string()
        };
        let cp2 = if checkpoints == 2 {
            second.to_string()
        } else {
            String::new()
        };
        let extra = if adaptive {
            format!(",{}", messages.join(" "))
        } else if counted && let Controller::Reactive(cnn) = &model {
            format!(",{},{}", cnn.counts[0], cnn.counts[1])
        } else {
            String::new()
        };
        println!("{map},{camera},{trial},{x},{v},{first},{cp2},{finish}{extra}");
    }
    Ok(())
}

// Keep the screen at intention time with its own keys. They arrive 100 ms
// later, so exclude commands still queued at the official finish.
fn successful_samples(examples: &[u8], finish: u32) -> Option<&[u8]> {
    const PERIOD: usize = FRAME_TICKS * TICK_MS;
    let start = 600 / PERIOD;
    let end = (finish as usize)
        .saturating_sub(DELAY_TICKS * TICK_MS)
        .div_ceil(PERIOD);
    (end > start).then(|| &examples[start * 801..end * 801])
}

fn geometry(dir: &Path) -> RenderResult<Vec<[f32; 4]>> {
    let scene: Scenery = serde_json::from_slice(&fs::read(dir.join("scene.json"))?)?;
    if scene.version != 3 {
        return Err("expected TMNF-C v3 scene".into());
    }
    let vertices = scene.track.vertices()?;
    Ok(vertices)
}

fn simulate<T>(
    dir: &Path,
    args: &[&str],
    drive: impl FnOnce(std::process::ChildStdin, std::process::ChildStdout) -> RenderResult<T>,
) -> RenderResult<T> {
    let mut child = Command::new(dir.join("a01-live"))
        .args(args)
        .current_dir(dir.join("../.."))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{e}. Run crates/trackmania/smoke/run.sh --live first"))?;
    let mut states = child.stdout.take().unwrap();
    let actions = child.stdin.take().unwrap();
    let result = (|| {
        if let Some(map) = args.first() {
            // An older A01-only helper ignores arguments and sends pose bytes.
            let mut reply = [0; 3];
            states.read_exact(&mut reply)?;
            if reply != map.as_bytes() {
                return Err("unexpected simulator map, rebuild with smoke/run.sh --live".into());
            }
        }
        drive(actions, states)
    })();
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
    actions: impl Write,
    states: impl Read,
    render: impl Fn(&[f32; 8]) -> RenderResult<Vec<u8>>,
    trace: Option<fs::File>,
    record: impl Fn(usize, &[f32; 8], &[u8]) -> RenderResult<()>,
    decide: impl FnMut(usize, &[u8]) -> u8,
) -> RenderResult<[u32; 3]> {
    let recording = trace.is_some();
    run_until(
        actions,
        states,
        render,
        trace,
        |ms, pose, pixels| {
            if recording {
                record(ms, pose, pixels)?;
            }
            Ok(())
        },
        decide,
        60000,
    )
}

fn run_until(
    mut actions: impl Write,
    mut states: impl Read,
    render: impl Fn(&[f32; 8]) -> RenderResult<Vec<u8>>,
    mut trace: Option<fs::File>,
    mut record: impl FnMut(usize, &[f32; 8], &[u8]) -> RenderResult<()>,
    mut decide: impl FnMut(usize, &[u8]) -> u8,
    limit_ms: usize,
) -> RenderResult<[u32; 3]> {
    let mut keyboard = Keyboard::default();
    let mut intended = 0;
    for tick in 0..=limit_ms / TICK_MS {
        let (pose, splits) = observe(&mut states)?;
        let ms = tick * TICK_MS;
        if splits[2] != 0 || ms >= limit_ms {
            return Ok(splits);
        }
        if tick % FRAME_TICKS == 0 {
            let pixels = render(&pose)?;
            record(ms, &pose, &pixels)?;
            intended = decide(ms, &pixels);
        }
        let held = keyboard.step(tick, intended);
        if let Some(file) = &mut trace {
            writeln!(file, "{ms},{intended},{held}")?;
        }
        actions.write_all(&[held])?;
    }
    unreachable!()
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
    let header = lines.next().ok_or("empty ghost")?;
    let expected = match header.split_whitespace().collect::<Vec<_>>().as_slice() {
        [finish] => [0, 0, finish.parse()?],
        [cp, finish] => [cp.parse()?, 0, finish.parse()?],
        _ => triple(header)?,
    };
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

// Collect poses before rendering so failed perturbations never become labels.
fn replay(
    dir: &Path,
    map: &str,
    keys: &[u8],
    offset: (f32, f32),
) -> RenderResult<(Vec<[f32; 8]>, [u32; 3])> {
    let (x, v) = offset;
    simulate(
        dir,
        &[map, &x.to_string(), &v.to_string()],
        |mut actions, mut states| {
            let mut frames = Vec::new();
            for (tick, &mask) in keys.iter().enumerate() {
                let (pose, splits) = observe(&mut states)?;
                if splits[2] != 0 {
                    return Ok((frames, splits));
                }
                if tick % FRAME_TICKS == 0 {
                    frames.push(pose);
                }
                actions.write_all(&[mask])?;
            }
            Ok((frames, observe(&mut states)?.1))
        },
    )
}

fn samples(
    frames: &[[f32; 8]],
    keys: &[u8],
    finish_ms: u32,
    render: &impl Fn(&[f32; 8]) -> RenderResult<Vec<u8>>,
) -> RenderResult<Vec<u8>> {
    let end = keys.len().min(finish_ms as usize / TICK_MS);
    let labels = keys[..end].iter().skip(DELAY_TICKS).step_by(FRAME_TICKS);
    let mut data = Vec::with_capacity(labels.len() * 801);
    for (pose, label) in frames.iter().zip(labels) {
        data.push(*label);
        data.extend_from_slice(&super::imitation::image(&render(pose)?));
    }
    Ok(data)
}

pub fn multi(dir: &Path, map: &str, mode: &str) -> RenderResult<()> {
    if !matches!(campaign(map), Some((_, true))) {
        return Err("expected a training map".into());
    }
    let mut seed = 100 + map[1..].parse::<u64>()?;
    let pool = mode == "--pool";
    let intent = mode == "--intent";
    let manifest = if intent {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("smoke/intent-tmx.txt");
        let rows: Vec<_> = fs::read_to_string(path)?
            .lines()
            .filter_map(|row| row.strip_prefix(&format!("{map} ")).map(str::to_owned))
            .collect();
        if rows.len() < 3 {
            return Err("missing intent demonstrations".into());
        }
        rows.join("\n")
    } else if pool {
        String::new()
    } else if matches!(map, "a01" | "a02" | "a03") {
        fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("smoke/{map}-tmx.txt")),
        )?
    } else {
        return Err("Exchange training maps are a01, a02 and a03".into());
    };
    let assets = dir.join("..").join(map);
    let output = assets.join(mode.trim_start_matches("--"));
    fs::create_dir_all(&output)?;
    let vertices = geometry(&assets)?;
    let views = [-0.04, 0., 0.04]
        .map(|pitch| super::camera_renderer(&vertices, true, pitch))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let ghosts = (0..4).map(|i| (format!("ghost-{i}"), i == 2));
    let exchange = manifest.lines().enumerate().map(|(i, line)| {
        let (id, _) = line.split_once(' ').expect("replay id and time");
        (format!("tmx/{id}"), i % 5 == 2)
    });
    let mut camera_index = seed as usize % 3;
    for (name, held_out) in ghosts.chain(exchange) {
        let (expected, keys) = ghost(&fs::read_to_string(assets.join(format!("{name}.txt")))?)?;
        let (mut frames, actual) = replay(dir, map, &keys, (0., 0.))?;
        if actual != expected {
            return Err(format!("{name}: {actual:?} expected {expected:?}").into());
        }
        let mut finish = actual[2];
        let mut offset = (0., 0.);
        let mut view = 1;
        if !held_out {
            let (x, v) = start(&mut seed);
            // Cover all three pitches even with just three training ghosts.
            view = if pool || intent {
                camera_index = (camera_index + 1) % 3;
                camera_index
            } else {
                ((seed >> 32) % 3) as usize
            };
            let attempt = (x * 0.4, v * 0.1);
            // Allow a slightly later finish with the last keys held. The
            // labels below still stop at the end of the original recording.
            let mut extended = keys.clone();
            extended.resize(keys.len() + 500 / TICK_MS, *keys.last().ok_or("empty lap")?);
            let (poses, splits) = replay(dir, map, &extended, attempt)?;
            if splits[2] != 0 {
                frames = poses;
                finish = splits[2];
                offset = attempt;
            }
        }
        let samples = samples(&frames, &keys, finish, &views[view])?;
        let id = name.trim_start_matches("tmx/");
        if intent {
            // Offline only. Pair each target with the pose at key delivery.
            let first = DELAY_TICKS / FRAME_TICKS;
            let poses = &frames[first..first + samples.len() / 801];
            fs::write(
                output.join(format!("{id}.poses")),
                bytemuck::cast_slice(poses),
            )?;
        }
        fs::write(output.join(format!("{id}.samples")), &samples)?;
        println!(
            "{map},{id},{held_out},{},{},{view},{}",
            offset.0,
            offset.1,
            samples.len() / 801
        );
    }
    Ok(())
}

pub fn dataset(dir: &Path, names: &[String]) -> RenderResult<()> {
    let vertices = geometry(dir)?;
    let render = renderer(&vertices, true)?;
    for name in names {
        let (expected, keys) = ghost(&fs::read_to_string(dir.join(format!("{name}.txt")))?)?;
        let (frames, actual) = replay(dir, "a01", &keys, (0., 0.))?;
        if actual != expected {
            return Err(format!("{name} splits {actual:?} expected {expected:?}").into());
        }
        let samples = samples(&frames, &keys, actual[2], &render)?;
        println!("{name} {expected:?} ms, {} examples", samples.len() / 801);
        fs::write(dir.join(format!("{name}.samples")), samples)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn candidate_search_excludes_unseen_tracks() {
        let args = ["a13", "123", "0", "60000"].map(String::from);
        assert!(
            trial(Path::new("."), &args)
                .unwrap_err()
                .to_string()
                .contains("training map")
        );
    }

    #[test]
    fn experience_excludes_unseen_maps_before_opening_a_checkpoint() {
        for mode in ["paired", "1.5"] {
            let args = ["a13", "27", mode].map(String::from);
            assert!(
                experience(Path::new("."), &args)
                    .unwrap_err()
                    .to_string()
                    .contains("training map")
            );
        }
    }

    #[test]
    fn collect_only_effective_intentions_from_finished_laps() {
        let frames: Vec<_> = (0u8..40).flat_map(|i| [i; 801]).collect();
        assert!(successful_samples(&frames, 0).is_none());
        assert!(successful_samples(&frames, 700).is_none());
        assert_eq!(successful_samples(&frames, 720).unwrap(), &[30; 801]);
        let kept = successful_samples(&frames, 730).unwrap();
        assert_eq!(kept.len(), 1602);
        assert_eq!(kept[801], 31);
    }

    #[test]
    fn influence_requires_a_method_and_percentage() {
        let args = ["--influence", "logits", "25", "a03"].map(String::from);
        let (name, rest) = model_option(&args);
        let (mode, rest) = parse_influence(name, rest).unwrap();
        assert_eq!(mode, Influence::Logits(25));
        assert_eq!(rest, ["a03"]);
        assert!(parse_influence(name, &[]).is_err());
        for pair in [["embedding", "101"], ["logits", "-1"], ["other", "50"]] {
            assert!(parse_influence(name, &pair.map(String::from)).is_err());
        }
    }

    #[test]
    fn campaign_separates_test_maps_and_parses_finish_only_ghosts() {
        assert_eq!(campaign("a06"), Some((2, true)));
        assert_eq!(campaign("a10"), Some((0, true)));
        assert_eq!(ghost("120").unwrap().0, [0, 0, 120]);
        for map in ["a13", "a14", "a15"] {
            assert_eq!(campaign(map), Some((1, false)));
            assert!(multi(Path::new("."), map, "--pool").is_err());
        }
        for map in ["a08", "a09", "../a01"] {
            assert!(campaign(map).is_none());
        }
    }

    #[test]
    fn anonymous_tokens_and_named_goals_are_separate() {
        let args = ["--request", "0", "token-4"].map(String::from);
        assert!(parse_request(&args, Some("learned")).is_err());
        let (request, _) = parse_request(&args, Some("vocabulary")).unwrap();
        assert_eq!(active_goal(request, 0), 4);
        assert_eq!(active_goal(request, 600), 0);
        assert!(token("drift-left", 5).is_err());
        assert!(token("token-6", 5).is_err());
        let flags = ["--vocab-128", "--request", "0", "token-128"].map(String::from);
        let (model, args) = model_option(&flags);
        assert_eq!(model, Some("vocab-128"));
        assert!(model_option(&["--vocab-129".into()]).0.is_none());
        assert!(parse_request(args, Some("vocab-64")).is_err());
        let (request, _) = parse_request(args, model).unwrap();
        assert_eq!(active_goal(request, 0), 128);
        assert_eq!(active_goal(request, 600), 0);
    }

    #[test]
    fn requests_expire_and_actions_keep_the_motor_delay() {
        let args = ["--request", "40", "drift-right"].map(String::from);
        let (request, rest) = parse_request(&args, Some("intent")).unwrap();
        assert!(rest.is_empty());
        assert!(parse_request(&args, None).unwrap().0.is_none());
        let mut keyboard = Keyboard::default();
        for tick in 0..80 {
            let goal = active_goal(request, tick * TICK_MS);
            let key = u8::from(goal == Goal::DriftRight as usize);
            assert_eq!(keyboard.step(tick, key), u8::from((14..74).contains(&tick)));
        }
        let off_grid = ["--request", "10", "left"].map(String::from);
        assert!(parse_request(&off_grid, Some("intent")).is_err());
    }

    #[test]
    fn starts_are_seeded_and_inside_the_start_lane() {
        let mut a = 42;
        let mut b = 42;
        let first = start(&mut a);
        assert_eq!(first, start(&mut b));
        assert_ne!(first, start(&mut a));
        for _ in 0..1000 {
            let (lateral, speed) = start(&mut b);
            assert!((-0.75..0.75).contains(&lateral));
            assert!((0.0..5.0).contains(&speed));
        }
    }

    #[test]
    fn single_checkpoint_and_augmented_finish_alignment() {
        let (expected, keys) = ghost("80 160\n101 1 1\n121 4 1\n141 8 1").unwrap();
        assert_eq!(expected, [80, 0, 160]);
        let frames = [[0.; 8]; 10];
        let labels = |finish| {
            samples(&frames, &keys, finish, &|_| Ok(Vec::new()))
                .unwrap()
                .into_iter()
                .step_by(801)
                .collect::<Vec<_>>()
        };
        assert!(labels(100).is_empty());
        assert_eq!(labels(130), [1, 5]);
        assert_eq!(labels(200), [1, 5, 13]);
    }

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
            |_, _, _| Ok(()),
            |_, _| 1,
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
