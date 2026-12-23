//! Both ghost collection and live inference use the same pixel reduction.
mod correction;
mod forecast;
mod gru;
mod opening;
pub mod school;
pub mod shared;
mod spatial;
mod together;
mod transformer;
pub mod vision;
mod world;
use super::{RenderResult, WIDTH, policy::asphalt};
use std::{
    collections::{BTreeMap, VecDeque},
    fs,
    path::Path,
};

pub fn image(pixels: &[u8]) -> [u8; 800] {
    let mut mask = [0; 800];
    for (y, row) in pixels
        .as_chunks::<{ WIDTH as usize * 4 }>()
        .0
        .iter()
        .take(160)
        .enumerate()
    {
        for (x, pixel) in row.as_chunks::<4>().0.iter().enumerate() {
            mask[y / 8 * 40 + x / 8] += u8::from(asphalt(pixel));
        }
    }
    mask
}

#[derive(serde::Deserialize)]
struct Model {
    world: Option<world::World>,
    vision: Option<Vec<u8>>,
    shared: Option<shared::Encoder>,
    spatial: Option<Box<spatial::Encoder>>,
    learned_percent: Option<u8>,
    trust: Option<Vec<f32>>,
    thought: Option<transformer::Transformer>,
    depth: Option<[Vec<f32>; 2]>,
    gru: Option<gru::Gru>,
    weights: [Vec<f32>; 6],
    check: Vec<u8>,
    logits: [f32; 4],
    steering_gain: Option<f32>,
    drift_check: Option<[f32; 4]>,
    embeddings: Option<BTreeMap<Goal, Vec<f32>>>,
    tokens: Option<Vec<Vec<f32>>>,
    #[serde(default)]
    independent_tokens: bool,
    planner: Option<Planner>,
    transformer: Option<transformer::Transformer>,
}

fn linear<const N: usize>(x: &[f32], weights: &[f32], bias: &[f32]) -> [f32; N] {
    let mut out = [0.; N];
    out.copy_from_slice(bias);
    for (&input, row) in x.iter().zip(weights.as_chunks::<N>().0) {
        if input != 0. {
            for (value, w) in out.iter_mut().zip(row) {
                *value += input * w;
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Influence {
    Embedding(u8),
    Logits(u8),
}

impl Influence {
    fn apply(
        self,
        strategy: &[f32; 256],
        mut predict: impl FnMut(&[f32; 256]) -> [f32; 4],
    ) -> [f32; 4] {
        match self {
            Self::Embedding(0) | Self::Logits(0) => predict(&[0.; 256]),
            Self::Embedding(100) | Self::Logits(100) => predict(strategy),
            Self::Embedding(percent) => {
                let alpha = f32::from(percent) / 100.;
                predict(&strategy.map(|v| v * alpha))
            }
            Self::Logits(percent) => {
                let alpha = f32::from(percent) / 100.;
                let solo = predict(&[0.; 256]);
                let full = predict(strategy);
                std::array::from_fn(|i| (1. - alpha) * solo[i] + alpha * full[i])
            }
        }
    }
}

fn adapting(name: &str) -> bool {
    matches!(name, "deep-adapt" | "deep-old-rgb" | "deep-old-driver")
}

pub fn world_mode(name: &str) -> bool {
    adapting(name)
        || matches!(
            name,
            "deep-world"
                | "deep-spatial"
                | "deep-growth"
                | "deep-growth-control"
                | "deep-spatial-start"
                | "deep-spatial-mean"
                | "deep-shared"
                | "deep-shared-start"
                | "deep-reference"
                | "deep-sharp"
                | "deep-vision"
                | "deep-local"
                | "deep-prior"
        )
}

pub fn supports_map(name: &str, map: &str) -> bool {
    map == "a01"
        || (world_mode(name) && matches!(map, "a02" | "a03"))
        || (!deep_mode(name) && name != "school")
}

pub fn deep_mode(name: &str) -> bool {
    world_mode(name)
        || matches!(
            name,
            "deep-seed"
                | "deep-together"
                | "deep-muted"
                | "deep-full"
                | "deep-half"
                | "deep-quiet"
                | "deep-curious"
                | "deep-base"
                | "deep-random"
                | "deep-bandit"
                | "deep-ppo-random"
                | "deep-ppo-bandit"
        )
}

// Two zero-padded depthwise convolutions on the 9 x 19 feature map.
// The central tap starts at one to preserve the pretrained function.
fn deepen(features: &mut [f32], depth: &[Vec<f32>; 2]) {
    let mut temp = [0.; 171 * 8];
    for (kernel, stride, size) in [(&depth[0], 8, 19), (&depth[1], 19 * 8, 9)] {
        for (i, out) in temp.iter_mut().enumerate() {
            let position = i / stride % size;
            let c = i % 8;
            let mut value = features[i] * kernel[8 + c];
            if position > 0 {
                value += features[i - stride] * kernel[c];
            }
            if position + 1 < size {
                value += features[i + stride] * kernel[16 + c];
            }
            *out = value.max(0.);
        }
        features.copy_from_slice(&temp);
    }
}

impl Model {
    fn predict(&self, now: &[u8], previous: &[u8], strategy: &[f32; 256]) -> [f32; 4] {
        self.influenced(now, previous, strategy, Influence::Embedding(100))
    }

    fn influenced(
        &self,
        now: &[u8],
        previous: &[u8],
        strategy: &[f32; 256],
        influence: Influence,
    ) -> [f32; 4] {
        self.run(now, previous, strategy, influence, None)
    }

    fn run(
        &self,
        now: &[u8],
        previous: &[u8],
        strategy: &[f32; 256],
        influence: Influence,
        state: Option<&mut [f32; 128]>,
    ) -> [f32; 4] {
        if self.weights[1].len() == 16 {
            self.network::<16, 64>(now, previous, strategy, influence, state)
        } else {
            self.network::<8, 32>(now, previous, strategy, influence, state)
        }
    }

    fn network<const F: usize, const H: usize>(
        &self,
        now: &[u8],
        previous: &[u8],
        strategy: &[f32; 256],
        influence: Influence,
        mut state: Option<&mut [f32; 128]>,
    ) -> [f32; 4] {
        let [conv, b, dense, c, out, d] = &self.weights;
        let mut features = Vec::with_capacity(171 * F + 256);
        for y in (0..=16).step_by(2) {
            for x in (0..=36).step_by(2) {
                let mut patch = [0.; 128];
                let planes = now.len() / 800;
                for c in 0..planes {
                    for k in 0..16 {
                        let i = c * 800 + (y + k / 4) * 40 + x + k % 4;
                        let j = c * 16 + k;
                        patch[j] = now[i] as f32 / 64.;
                        patch[j + 16 * planes] = patch[j] - previous[i] as f32 / 64.;
                    }
                }
                features.extend(linear::<F>(&patch[..32 * planes], conv, b).map(|v| v.max(0.)));
            }
        }
        if let Some(depth) = &self.depth {
            deepen(&mut features, depth);
        }
        // Both logit passes see exactly the same visual features and history.
        let visual = features.len();
        influence.apply(strategy, |vector| {
            features.truncate(visual);
            features.extend_from_slice(vector);
            let hidden = linear::<H>(&features, dense, c).map(|v| v.max(0.));
            let logits = linear::<4>(&hidden, out, d);
            if let (Some(gru), Some(h)) = (&self.gru, state.as_deref_mut()) {
                let correction = gru.step(&hidden, h);
                std::array::from_fn(|i| logits[i] + correction[i])
            } else {
                logits
            }
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Goal {
    Neutral,
    Straight,
    Left,
    Right,
    DriftLeft,
    DriftRight,
}

impl Goal {
    // These slots share reflection rules, not meanings, across vocabularies.
    pub const SLOTS: [Self; 6] = [
        Self::Neutral,
        Self::Straight,
        Self::Left,
        Self::Right,
        Self::DriftLeft,
        Self::DriftRight,
    ];

    pub fn parse(name: &str) -> RenderResult<Self> {
        Ok(match name {
            "neutral" => Self::Neutral,
            "straight" => Self::Straight,
            "left" => Self::Left,
            "right" => Self::Right,
            "drift-left" => Self::DriftLeft,
            "drift-right" => Self::DriftRight,
            _ => return Err("unknown manoeuvre".into()),
        })
    }

    fn mirrored(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
            Self::DriftLeft => Self::DriftRight,
            Self::DriftRight => Self::DriftLeft,
            _ => self,
        }
    }

    fn fixed(self) -> [f32; 256] {
        let mut values = [0.; 256];
        match self {
            Self::Neutral => (),
            Self::Straight => values[..16].fill(1.),
            _ => {
                let left = matches!(self, Self::Left | Self::DriftLeft);
                let offset = if left { 16 } else { 32 };
                values[offset..offset + 16].fill(1.);
                if matches!(self, Self::DriftLeft | Self::DriftRight) {
                    values[48..64].fill(1.);
                }
            }
        }
        values
    }
}

type Strategies = [[f32; 256]; 6];

fn strategies(table: Option<&BTreeMap<Goal, Vec<f32>>>) -> RenderResult<Strategies> {
    let goals = Goal::SLOTS;
    let Some(table) = table else {
        return Ok(goals.map(Goal::fixed));
    };
    let mut rows = [[0.; 256]; 6];
    for goal in goals {
        let row = table.get(&goal).ok_or("missing manoeuvre embedding")?;
        if row.len() != 256 || !row.iter().all(|v| v.is_finite()) {
            return Err("invalid manoeuvre embedding".into());
        }
        rows[goal as usize].copy_from_slice(row);
    }
    if rows[Goal::Neutral as usize] != [0.; 256] {
        return Err("expected zero neutral embedding".into());
    }
    Ok(rows)
}

fn token_rows(tokens: Vec<Vec<f32>>, size: usize) -> RenderResult<Vec<[f32; 256]>> {
    if tokens.len() != size + 1 || tokens[0] != [0.; 256] {
        return Err("invalid token count or silence row".into());
    }
    tokens
        .into_iter()
        .map(|row| {
            if !row.iter().all(|x| x.is_finite()) {
                return Err("non-finite token embedding".into());
            }
            row.try_into().map_err(|_| "invalid token width".into())
        })
        .collect()
}

// Every 600 ms publish the pending message and start the next prediction.
// Only this screen history is available to the planner.
#[derive(serde::Deserialize)]
struct Planner {
    weights: [Vec<f32>; 4],
    check: Vec<u8>,
    logits: Vec<f32>,
}

impl Planner {
    fn predict(&self, input: &[f32]) -> [f32; 64] {
        let [a, b, c, d] = &self.weights;
        let hidden = linear::<64>(input, a, b).map(|v| v.max(0.));
        linear(&hidden, c, d)
    }

    fn validate(&self) -> RenderResult<()> {
        if self.weights.each_ref().map(Vec::len) != [2400 * 64, 64, 64 * 64, 64]
            || self.check.len() != 2400
            || self.logits.len() != 64
        {
            return Err("unexpected planner shape".into());
        }
        let input: Vec<_> = self.check.iter().map(|&x| x as f32 / 64.).collect();
        if self
            .predict(&input)
            .iter()
            .zip(&self.logits)
            .any(|(a, b)| !a.is_finite() || (a - b).abs() > 0.001)
        {
            return Err("planner prediction disagrees with trainer".into());
        }
        Ok(())
    }
}

fn winner(logits: &[f32; 64]) -> usize {
    (1..64).fold(0, |best, i| if logits[i] > logits[best] { i } else { best })
}

// A logistic policy over the transformer's distribution and confidence.
// Both the message and its strength wait for the publication deadline.
pub struct Policy([f32; 66]);

impl Policy {
    pub fn parse(bytes: &[u8]) -> RenderResult<Self> {
        let weights: Vec<f32> = serde_json::from_slice(bytes)?;
        if weights.iter().any(|w| !w.is_finite()) {
            return Err("invalid policy coefficient".into());
        }
        Ok(Self(
            weights
                .try_into()
                .map_err(|_| "expected 66 policy coefficients")?,
        ))
    }

    fn percent(&self, probs: &[f32; 64]) -> u8 {
        let confidence = probs[winner(probs)];
        let score = self.0[0]
            + self.0[1] * (2. * confidence - 1.)
            + probs
                .iter()
                .zip(&self.0[2..])
                .map(|(p, w)| p * w)
                .sum::<f32>();
        (100. / (1. + (-score).exp())).round() as u8
    }
}

#[derive(Default)]
struct Planning<T> {
    previous: Option<[u8; 800]>,
    older: Option<[u8; 800]>,
    pending: T,
    active: T,
}

impl<T: Copy> Planning<T> {
    fn update(&mut self, ms: usize, now: &[u8; 800], predict: impl FnOnce(&[f32]) -> T) -> T {
        if ms.is_multiple_of(300) {
            if ms.is_multiple_of(600) {
                self.active = self.pending;
                let input: Vec<_> = [
                    now,
                    self.previous.as_ref().unwrap_or(now),
                    self.older.as_ref().unwrap_or(now),
                ]
                .into_iter()
                .flatten()
                .map(|&x| x as f32 / 64.)
                .collect();
                self.pending = predict(&input);
            }
            self.older = self.previous.replace(*now);
        }
        self.active
    }
}

pub struct Cnn {
    spatial_history: VecDeque<[u8; 3200]>,
    channels: Option<Box<[together::Channel; 2]>>,
    pub exploration: Vec<[f32; 4]>,
    pub training_pair: Option<Vec<f32>>,
    collecting: bool,
    correction: Option<correction::Network>,
    pub counts: [usize; 2],
    recurrent: [[f32; 128]; 2],
    opening: Option<opening::Opening>,
    forecast: Option<forecast::Forecast>,
    strategies: Vec<[f32; 256]>,
    model: Model,
    planning: Planning<(usize, u8)>,
    policy: Option<Policy>,
    memory: transformer::Memory,
    selective: bool,
    influence: Influence,
    history: VecDeque<[u8; 800]>,
    residual: f32,
}

pub fn frequency(name: &str) -> Option<usize> {
    match name {
        "frequency-2" => Some(2),
        "frequency-5" => Some(5),
        "frequency-10" => Some(10),
        "frequency-20" => Some(20),
        "frequency-50" => Some(50),
        _ => None,
    }
}

pub fn progress_mode(name: &str) -> bool {
    matches!(
        name,
        "value-one" | "value-multi" | "sparse-one" | "sparse-multi"
    )
}

impl Cnn {
    pub fn load(
        dir: &Path,
        name: &str,
        size: Option<usize>,
        influence: Influence,
    ) -> RenderResult<Self> {
        let folder;
        let mut opening = None;
        let capacity = match name {
            "small" | "wide" | "small-gru" | "wide-gru" => Some(name),
            _ => None,
        };
        let collecting = matches!(name, "coach" | "shadow");
        let name = match name {
            "coach" => "tracking",
            "shadow" => "correction",
            other => other,
        };
        let progress = progress_mode(name);
        let readout = if progress {
            Some(format!("{name}.json"))
        } else if name == "rescue" {
            Some("rescue.json".to_owned())
        } else {
            None
        };
        let name = if progress { "progress" } else { name };
        let learned_correction =
            progress || matches!(name, "correction" | "dagger" | "dagger-memory" | "rescue");
        let correction_memory = name == "dagger-memory" || readout.is_some();
        let needs_gru = deep_mode(name)
            || learned_correction
            || matches!(name, "anticipation" | "tracking")
            || name.ends_with("-gru");
        let solo = matches!(name, "opening-solo" | "distilled");
        let (dir, name, period) = if capacity.is_some() {
            folder = dir.join("capacity/current").canonicalize()?;
            opening = Some(opening::Opening::load(&folder.join("model.json"))?);
            (folder.as_path(), "predictive", 20)
        } else if matches!(
            name,
            "continuous"
                | "rewarded"
                | "finish-only"
                | "opening"
                | "opening-solo"
                | "distilled"
                | "apprentice"
                | "joint"
                | "anticipation"
                | "tracking"
                | "correction"
                | "dagger"
                | "dagger-memory"
                | "rescue"
                | "progress"
        ) {
            let root = match name {
                "opening" | "opening-solo" => "openings",
                "distilled" => "apprentice",
                _ => name,
            };
            folder = dir.join(root).join("current").canonicalize()?;
            if matches!(
                name,
                "opening"
                    | "apprentice"
                    | "joint"
                    | "anticipation"
                    | "tracking"
                    | "correction"
                    | "dagger"
                    | "dagger-memory"
                    | "rescue"
                    | "progress"
            ) {
                opening = Some(opening::Opening::load(&folder.join("model.json"))?);
            }
            (folder.as_path(), "predictive", 20)
        } else if let Some(hz) = frequency(name) {
            folder = dir.join(name);
            (folder.as_path(), "predictive", 1000 / hz)
        } else {
            (dir, name, 600)
        };
        let selective = name == "selective";
        let policy = if name == "adaptive" {
            Some(Policy::parse(&fs::read(dir.join("adaptive.json"))?)?)
        } else {
            None
        };
        let file = match name {
            "deep-local" => "deep-world",
            "deep-full" | "deep-half" | "deep-quiet" => "deep-curious",
            "deep-muted" => "deep-together",
            "adaptive" => "influence",
            "plan-only" => "predictive",
            "selective" => "transformer",
            _ => name,
        };
        let file = capacity.unwrap_or(file);
        let path = dir.join(format!("{file}.json"));
        let mut model: Model = serde_json::from_slice(&fs::read(path)?)?;
        if matches!(
            file,
            "deep-growth"
                | "deep-growth-control"
                | "deep-spatial"
                | "deep-spatial-start"
                | "deep-spatial-mean"
        ) != model.spatial.is_some()
        {
            return Err("unexpected spatial encoder".into());
        }
        let planes = if let Some(net) = &model.spatial {
            net.validate()?;
            4
        } else {
            1
        };
        if matches!(file, "deep-shared" | "deep-shared-start") != model.shared.is_some() {
            return Err("unexpected shared CNN".into());
        }
        if let Some(encoder) = &model.shared {
            encoder.validate()?;
        }
        if adapting(file) != model.learned_percent.is_some()
            || model.learned_percent.is_some_and(|x| x > 100)
        {
            return Err("invalid visual mix".into());
        }
        if (adapting(file) || matches!(file, "deep-vision" | "deep-sharp"))
            != model.vision.is_some()
            || model
                .vision
                .as_ref()
                .is_some_and(|v| v.len() != 32768 || v.iter().any(|&x| x > 64))
        {
            return Err("invalid visual encoder".into());
        }
        if (world_mode(file) && file != "deep-prior") != model.world.is_some() {
            return Err("unexpected world model".into());
        }
        if let Some(world) = &model.world {
            world.validate()?;
        }
        if name == "deep-local" {
            model.world = None;
        }
        if (file == "deep-curious" || world_mode(file)) != model.trust.is_some()
            || model.trust.as_ref().is_some_and(|t| t.len() != 65)
        {
            return Err("unexpected trust weights".into());
        }
        if name == "deep-full" {
            model.trust = None;
        } else if name == "deep-half" {
            model.trust = Some(vec![0.; 65]);
        }
        if (world_mode(file) || matches!(file, "deep-seed" | "deep-together" | "deep-curious"))
            != model.thought.is_some()
        {
            return Err("unexpected continuous planner".into());
        }
        if let Some(net) = &model.thought {
            net.validate_planes(true, 1. / 6., planes)?;
        }
        let channels = (model.thought.is_some() && !matches!(name, "deep-quiet" | "deep-muted"))
            .then(Box::default);
        if (name == "system-two") != model.planner.is_some()
            || matches!(file, "transformer" | "influence") != model.transformer.is_some()
        {
            return Err("unexpected planner mode".into());
        }
        let size = if let Some(planner) = &model.planner {
            planner.validate()?;
            Some(64)
        } else if let Some(transformer) = &model.transformer {
            transformer.validate(false)?;
            Some(64)
        } else {
            size
        };
        if model.independent_tokens != size.is_some() {
            return Err("incompatible vocabulary mode".into());
        }
        let strategies = if let Some(tokens) = model.tokens.take() {
            if model.embeddings.is_some() || model.drift_check.is_none() {
                return Err("invalid vocabulary checkpoint".into());
            }
            token_rows(tokens, size.unwrap_or(5))?
        } else {
            if size.is_some() {
                return Err("missing token table".into());
            }
            strategies(model.embeddings.as_ref())?.to_vec()
        };
        let (filters, width) = if file.starts_with("wide") {
            (16, 64)
        } else {
            (8, 32)
        };
        if deep_mode(name) != model.depth.is_some()
            || model
                .depth
                .as_ref()
                .is_some_and(|d| d.iter().any(|k| k.len() != 24))
        {
            return Err("unexpected depthwise CNN shape".into());
        }
        if model.gru.is_some() != needs_gru {
            return Err("unexpected recurrent mode".into());
        }
        if let Some(gru) = &model.gru {
            gru.validate(width)?;
        }
        if model.weights.each_ref().map(Vec::len)
            != [
                32 * filters * planes,
                filters,
                (171 * filters + 256) * width,
                width,
                width * 4,
                4,
            ]
            || model.check.len() != 1600 * planes
        {
            return Err("unexpected CNN shape".into());
        }
        if model
            .steering_gain
            .is_some_and(|gain| !gain.is_finite() || gain <= 0.)
        {
            return Err("invalid steering gain".into());
        }
        let (previous, now) = model.check.split_at(800 * planes);
        let logits = model.predict(now, previous, &[0.; 256]);
        if logits
            .iter()
            .zip(model.logits)
            .any(|(a, b)| !a.is_finite() || (a - b).abs() > 0.001)
        {
            return Err("Rust CNN prediction disagrees with trainer".into());
        }
        if let Some(expected) = model.drift_check {
            let logits = model.predict(now, previous, &strategies[Goal::DriftLeft as usize]);
            if logits
                .iter()
                .zip(expected)
                .any(|(a, b)| !a.is_finite() || (a - b).abs() > 0.001)
            {
                return Err("conditioned prediction disagrees with trainer".into());
            }
        }
        let mut correction = if learned_correction {
            Some(correction::Network::load(
                &dir.join("correction.json"),
                correction_memory,
            )?)
        } else {
            None
        };
        if let Some(file) = readout {
            let net = correction.as_mut().ok_or("missing steering model")?;
            net.adapt(serde_json::from_slice(&fs::read(dir.join(file))?)?)?;
        }
        Ok(Self {
            channels,
            spatial_history: VecDeque::new(),
            exploration: Vec::new(),
            collecting,
            correction,
            counts: [0; 2],
            training_pair: None,
            recurrent: [[0.; 128]; 2],
            opening,
            forecast: match name {
                "predictive" if !solo => Some(forecast::Forecast::load(dir, 0, period)?),
                "plan-only" => Some(forecast::Forecast::load(dir, usize::MAX, period)?),
                _ => None,
            },
            strategies,
            model,
            planning: Planning::default(),
            policy,
            memory: transformer::Memory::default(),
            selective,
            influence,
            history: VecDeque::new(),
            residual: 0.,
        })
    }
    pub fn adapt(&mut self, delta: [f32; 32]) -> RenderResult<()> {
        self.correction
            .as_mut()
            .ok_or("missing correction")?
            .adapt(delta)
    }

    pub fn try_opening(&mut self, path: &Path) -> RenderResult<()> {
        self.opening = Some(opening::Opening::load(path)?);
        Ok(())
    }

    pub fn recovery(dir: &Path, name: &str, enable_at: usize) -> RenderResult<Self> {
        let mut cnn = Self::load(dir, name, None, Influence::Embedding(100))?;
        cnn.forecast.as_mut().unwrap().enable_at = enable_at;
        Ok(cnn)
    }

    pub fn practice(dir: &Path, policy: Policy) -> RenderResult<Self> {
        let mut model = Self::load(dir, "influence", None, Influence::Logits(100))?;
        model.policy = Some(policy);
        Ok(model)
    }

    pub fn published(&self) -> (usize, u8) {
        self.planning.active
    }

    // Record the same representation used for this decision, after keys().
    pub fn recorded_view(&self, pixels: &[u8]) -> [u8; 800] {
        if let Some(last) = self.spatial_history.back() {
            return spatial::summary(last);
        }
        self.history
            .back()
            .copied()
            .unwrap_or_else(|| self.observe(pixels))
    }

    fn observe(&self, pixels: &[u8]) -> [u8; 800] {
        if let Some(encoder) = &self.model.shared {
            return encoder.encode(&shared::rgb(pixels));
        }
        match &self.model.vision {
            Some(table) => {
                let learned = vision::encode(table, pixels);
                match self.model.learned_percent {
                    Some(percent) if percent < 100 => {
                        vision::blend(&image(pixels), &learned, percent)
                    }
                    _ => learned,
                }
            }
            None => image(pixels),
        }
    }

    pub fn keys(&mut self, ms: usize, pixels: &[u8], slot: usize) -> u8 {
        if let Some(encoder) = &self.model.spatial {
            let mut now = encoder.encode(&shared::rgb(pixels));
            let mut previous = self.spatial_history.front().copied().unwrap_or(now);
            if self.spatial_history.len() == 5 {
                self.spatial_history.pop_front();
            }
            self.spatial_history.push_back(now);
            let mut outputs = [[0.; 4]; 2];
            for (view, output) in outputs.iter_mut().enumerate() {
                if view == 1 {
                    spatial::flip(&mut now);
                    spatial::flip(&mut previous);
                }
                let signal = self.channels.as_mut().unwrap()[view].update(
                    self.model.thought.as_ref().unwrap(),
                    ms,
                    &now,
                    self.model.trust.as_deref(),
                    self.model.world.as_ref(),
                );
                *output = self.model.run(
                    &now,
                    &previous,
                    &signal,
                    Influence::Embedding(100),
                    Some(&mut self.recurrent[view]),
                );
            }
            let logits =
                std::array::from_fn(|i| (outputs[0][i] + outputs[1][[0, 1, 3, 2][i]]) * 0.5);
            return self.apply_logits(ms, logits);
        }
        let now = self.observe(pixels);
        let (slot, strength) = if matches!(
            self.influence,
            Influence::Embedding(0) | Influence::Logits(0)
        ) {
            (0, 0)
        } else if let Some(planner) = &self.model.planner {
            self.planning
                .update(ms, &now, |x| (winner(&planner.predict(x)) + 1, 100))
        } else if let Some(transformer) = &self.model.transformer {
            self.planning.update(ms, &now, |x| {
                if let Some(policy) = &self.policy {
                    transformer.adaptive(&mut self.memory, x, policy)
                } else {
                    (
                        transformer.message(&mut self.memory, x, self.selective),
                        100,
                    )
                }
            })
        } else {
            (slot, 100)
        };
        let influence = if self.policy.is_some() {
            Influence::Logits(strength)
        } else {
            self.influence
        };
        let previous = self.history.front().unwrap_or(&now);
        let mut signal = [0.; 256];
        let logits = if let Some(forecast) = &mut self.forecast {
            signal = forecast.signal(ms, &now, false);
            self.model.run(
                &now,
                previous,
                &signal,
                Influence::Embedding(100),
                Some(&mut self.recurrent[0]),
            )
        } else if self.model.depth.is_some() {
            if let (Some(channels), Some(net)) = (&mut self.channels, &self.model.thought) {
                signal = channels[0].update(
                    net,
                    ms,
                    &now,
                    self.model.trust.as_deref(),
                    self.model.world.as_ref(),
                );
            }
            self.model.run(
                &now,
                previous,
                &signal,
                influence,
                Some(&mut self.recurrent[0]),
            )
        } else if slot == 0 {
            self.model.predict(&now, previous, &self.strategies[0])
        } else {
            self.model
                .influenced(&now, previous, &self.strategies[slot], influence)
        };
        // Independent IDs have no defined mirror partner.
        let logits = if self.model.independent_tokens {
            logits
        } else {
            let flip = |frame: &[u8; 800]| {
                let mut frame = *frame;
                for row in frame.as_chunks_mut::<40>().0 {
                    row.reverse();
                }
                frame
            };
            let flipped = flip(&now);
            let strategy =
                if let (Some(channels), Some(net)) = (&mut self.channels, &self.model.thought) {
                    channels[1].update(
                        net,
                        ms,
                        &flipped,
                        self.model.trust.as_deref(),
                        self.model.world.as_ref(),
                    )
                } else if let Some(forecast) = &mut self.forecast {
                    forecast.signal(ms, &flipped, true)
                } else {
                    self.strategies[Goal::SLOTS[slot].mirrored() as usize]
                };
            let mirror = self.model.run(
                &flipped,
                &flip(previous),
                &strategy,
                Influence::Embedding(100),
                Some(&mut self.recurrent[1]),
            );
            std::array::from_fn(|i| (logits[i] + mirror[[0, 1, 3, 2][i]]) * 0.5)
        };
        let motion_start = *previous;
        if self.history.len() == 5 {
            self.history.pop_front();
        }
        self.history.push_back(now);
        if let (Some(net), Some(opening)) = (&mut self.correction, &mut self.opening) {
            // In shadow mode the tracker labels the learner's actual trajectory.
            // Its phase state is private and never affects nominal() or the keys.
            let teacher = if self.collecting {
                opening.update(ms, &now)
            } else {
                opening.observe(ms, &now);
                None
            };
            let [gas, brake, left, right] = logits.map(|v| 1. / (1. + (-v).exp()));
            let reactive = ((right - left) * self.model.steering_gain.unwrap_or(1.)).clamp(-1., 1.);
            let (base, reference) = match opening.nominal(ms) {
                Some((target, strength, view)) => (
                    reactive + strength * (target - reactive),
                    view.map(|m| (target, strength, m)),
                ),
                None => (reactive, None),
            };
            let mut steering = base;
            if ms >= 600 && (reference.is_some() || !opening.recognised()) {
                self.counts[usize::from(reference.is_none())] += 1;
                let features =
                    correction::features(&now, &motion_start, &signal, reactive, reference);
                if let Some((target, strength)) = teacher
                    && reference.is_some()
                {
                    let mut pair = features.clone();
                    pair.push(reactive + strength * (target - reactive));
                    self.training_pair = Some(pair);
                }
                steering += net.predict(features);
            }
            return taps([gas, brake, 0., steering], 1., &mut self.residual);
        }
        if let Some((target, strength)) =
            self.opening.as_mut().and_then(|plan| plan.update(ms, &now))
        {
            let [gas, brake, left, right] = logits.map(|v| 1. / (1. + (-v).exp()));
            let reactive = ((right - left) * self.model.steering_gain.unwrap_or(1.)).clamp(-1., 1.);
            let steering = reactive + strength * (target - reactive);
            if self.collecting
                && let Some((base, strength, Some(view))) =
                    self.opening.as_ref().and_then(|o| o.nominal(ms))
            {
                let mut pair = correction::features(
                    &now,
                    &motion_start,
                    &signal,
                    reactive,
                    Some((base, strength, view)),
                );
                pair.push(steering);
                self.training_pair = Some(pair);
            }
            return taps([gas, brake, 0., steering], 1., &mut self.residual);
        }
        self.apply_logits(ms, logits)
    }

    fn apply_logits(&mut self, ms: usize, logits: [f32; 4]) -> u8 {
        let logits = if let Some(noise) = self.exploration.get(ms / 20) {
            std::array::from_fn(|i| logits[i] + noise[i])
        } else {
            logits
        };
        keyboard(
            logits,
            self.model.steering_gain.unwrap_or(1.),
            &mut self.residual,
        )
    }
}

fn keyboard(logits: [f32; 4], gain: f32, residual: &mut f32) -> u8 {
    taps(logits.map(|v| 1. / (1. + (-v).exp())), gain, residual)
}

fn taps([gas, brake, left, right]: [f32; 4], gain: f32, residual: &mut f32) -> u8 {
    let pedals = u8::from(gas > 0.5) | (u8::from(brake > 0.5) << 1);
    // Preserve weak steering requests as a density of digital taps.
    *residual += ((right - left) * gain).clamp(-1., 1.);
    if *residual > 0.5 {
        *residual -= 1.;
        pedals | 8
    } else if *residual < -0.5 {
        *residual += 1.;
        pedals | 4
    } else {
        pedals
    }
}

// During teacher practice use the newest published key slot directly.
// The centred signal is 2 * sigmoid(logit) - 1 for each key.
pub struct Mentor {
    forecast: forecast::Forecast,
    residual: f32,
    gain: f32,
}

impl Mentor {
    pub fn load(dir: &Path, variant: &str, gain: f32) -> RenderResult<Self> {
        Ok(Self {
            forecast: forecast::Forecast::load(
                &dir.join(variant).join("current").canonicalize()?,
                0,
                20,
            )?,
            residual: 0.,
            gain,
        })
    }

    pub fn keys(&mut self, ms: usize, mask: &[u8; 800]) -> u8 {
        let signal = self.forecast.signal(ms, mask, false);
        let probabilities = std::array::from_fn(|i| (signal[i] + 1.) * 0.5);
        taps(probabilities, self.gain, &mut self.residual)
    }
}

pub struct Direct {
    model: transformer::Transformer,
    memory: transformer::Memory,
    planning: Planning<Option<[f32; 64]>>,
    residual: f32,
}

impl Direct {
    fn keys(&mut self, ms: usize, pixels: &[u8]) -> u8 {
        let plan = self.planning.update(ms, &image(pixels), |x| {
            Some(self.model.forward(&mut self.memory, x))
        });
        let Some(plan) = plan else { return 0 };
        // Fifteen 40 ms predictions. Keep the four unused outputs out of playback.
        let offset = (ms % 600) / 40 * 4;
        let logits = std::array::from_fn(|i| plan[offset + i]);
        keyboard(logits, 1.5, &mut self.residual)
    }
}

pub enum Controller {
    School(school::Guide),
    Reactive(Box<Cnn>),
    Direct(Box<Direct>),
}

impl Controller {
    pub fn load(
        dir: &Path,
        name: &str,
        size: Option<usize>,
        influence: Influence,
    ) -> RenderResult<Self> {
        if name == "school" {
            #[derive(serde::Deserialize)]
            struct State {
                weights: [f32; 5],
            }
            let state: State = serde_json::from_slice(&fs::read(dir.join("school/state.json"))?)?;
            Ok(Self::School(school::Guide::load(
                &dir.join("school/guide.bin"),
                state.weights,
            )?))
        } else if name == "direct" {
            let model: transformer::Transformer =
                serde_json::from_slice(&fs::read(dir.join("direct.json"))?)?;
            model.validate(true)?;
            Ok(Self::Direct(Box::new(Direct {
                model,
                memory: transformer::Memory::default(),
                planning: Planning::default(),
                residual: 0.,
            })))
        } else {
            Ok(Self::Reactive(Box::new(Cnn::load(
                dir, name, size, influence,
            )?)))
        }
    }

    pub fn keys(&mut self, ms: usize, pixels: &[u8], slot: usize) -> u8 {
        match self {
            Self::School(guide) => guide.keys(ms, pixels),
            Self::Reactive(cnn) => cnn.keys(ms, pixels, slot),
            Self::Direct(teacher) => teacher.keys(ms, pixels),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depthwise_filters_do_not_wrap_edges_or_mix_channels() {
        let mut features = vec![0.; 171 * 8];
        features[18 * 8] = 2.;
        features[1] = 3.;
        let mut horizontal = vec![0.; 24];
        let mut vertical = vec![0.; 24];
        horizontal[0] = 1.;
        horizontal[9] = 1.;
        vertical[8] = 1.;
        vertical[1] = 2.;
        deepen(&mut features, &[horizontal, vertical]);
        assert_eq!(features[19 * 8 + 1], 6.);
        assert_eq!(features.iter().sum::<f32>(), 6.);
    }

    #[test]
    fn adaptive_strength_is_published_with_the_message() {
        let mut state = Planning::default();
        let screen = [0; 800];
        assert_eq!(state.update(0, &screen, |_| (4, 25)), (0, 0));
        assert_eq!(state.update(600, &screen, |_| (6, 0)), (4, 25));
        assert_eq!(state.update(900, &screen, |_| unreachable!()), (4, 25));
        assert_eq!(state.update(1200, &screen, |_| (2, 50)), (6, 0));
    }

    #[test]
    fn policy_responds_to_confidence_and_identity() {
        let mut policy = Policy([0.; 66]);
        policy.0[0] = (1.0_f32 / 3.).ln();
        let mut p = [0.; 64];
        p[0] = 1.;
        assert_eq!(policy.percent(&p), 25);
        policy.0[1] = 1.;
        assert!(policy.percent(&p) > 25);
        policy.0[2] = -2.;
        assert!(policy.percent(&p) < 25);
        p.swap(0, 63);
        assert!(policy.percent(&p) > 25);
        assert!(Policy::parse(b"[1]").is_err());
    }

    #[test]
    fn scaling_precedes_relu_and_blending_follows_it() {
        let predict = |s: &[f32; 256]| [(s[0] - 0.5).max(0.); 4];
        let strategy = [1.; 256];
        for mode in [Influence::Embedding, Influence::Logits] {
            assert_eq!(mode(0).apply(&strategy, predict), [0.; 4]);
            assert_eq!(mode(100).apply(&strategy, predict), [0.5; 4]);
        }
        assert_eq!(Influence::Embedding(50).apply(&strategy, predict), [0.; 4]);
        assert_eq!(Influence::Logits(50).apply(&strategy, predict), [0.25; 4]);
    }

    #[test]
    fn planner_holds_each_prediction_until_the_next_window() {
        let mut state = Planning::default();
        let mut calls = 0;
        for ms in (0..1800).step_by(20) {
            let slot = state.update(ms, &[(ms / 300) as u8; 800], |x| {
                assert_eq!(ms, calls * 600);
                let expected = if calls == 0 {
                    [0, 0, 0]
                } else {
                    [calls * 2, calls * 2 - 1, calls * 2 - 2]
                };
                for (frame, value) in x.chunks_exact(800).zip(expected) {
                    assert_eq!(frame, [value as f32 / 64.; 800]);
                }
                let mut logits = [0.; 64];
                logits[63 - calls] = 1.;
                calls += 1;
                winner(&logits) + 1
            });
            assert_eq!(slot, [0, 64, 63][ms / 600]);
        }
        assert_eq!(calls, 3);
        assert_eq!(Planning::default().update(0, &[0; 800], |_| 1), 0);
    }

    #[test]
    fn independent_tables_include_silence_and_exactly_the_requested_slots() {
        let mut rows = vec![vec![0.; 256]; 129];
        rows[128][0] = 1.;
        assert_eq!(token_rows(rows.clone(), 128).unwrap()[128][0], 1.);
        assert!(token_rows(rows.clone(), 64).is_err());
        rows[128].pop();
        assert!(token_rows(rows, 128).is_err());
        assert!(token_rows(vec![vec![1.; 256]; 6], 5).is_err());
    }

    #[test]
    fn mirroring_keeps_style_and_reverses_direction() {
        assert_eq!(Goal::Neutral.mirrored().fixed(), [0.; 256]);
        assert_eq!(Goal::DriftLeft.mirrored().fixed(), Goal::DriftRight.fixed());
        assert_eq!(Goal::Right.mirrored().fixed(), Goal::Left.fixed());
        assert_ne!(Goal::Right.fixed(), Goal::DriftRight.fixed());
        assert!(Goal::parse("unknown").is_err());
    }

    #[test]
    fn learned_strategies_use_named_rows_and_reject_malformed_tables() {
        let mut rows = BTreeMap::new();
        for (i, name) in [
            "neutral",
            "straight",
            "left",
            "right",
            "drift-left",
            "drift-right",
        ]
        .iter()
        .enumerate()
        {
            rows.insert(Goal::parse(name).unwrap(), vec![-(i as f32); 256]);
        }
        let values = strategies(Some(&rows)).unwrap();
        assert_eq!(values[Goal::DriftLeft.mirrored() as usize], [-5.; 256]);
        rows.get_mut(&Goal::Neutral).unwrap()[0] = 1.;
        assert!(strategies(Some(&rows)).is_err());
        rows.insert(Goal::Neutral, vec![0.; 256]);
        rows.insert(Goal::Right, vec![0.; 255]);
        assert!(strategies(Some(&rows)).is_err());
        rows.remove(&Goal::Right);
        assert!(strategies(Some(&rows)).is_err());
    }

    #[test]
    fn coverage_counts_only_asphalt_in_each_block() {
        let mut pixels = vec![0; 320 * 180 * 4];
        for (x, y) in [(0, 0), (7, 7), (8, 0), (319, 159), (0, 160)] {
            let i = (y * 320 + x) * 4;
            pixels[i..i + 4].copy_from_slice(&[80, 87, 100, 255]);
        }
        let mask = image(&pixels);
        assert_eq!((mask[0], mask[1], mask[799]), (2, 1, 1));
        assert_eq!(mask.iter().sum::<u8>(), 4);
    }
}
