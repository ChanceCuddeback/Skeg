use std::{path::Path, time::Instant};

use anyhow::Context as _;
use burn::{
    grad_clipping::GradientClippingConfig,
    module::Module,
    optim::{AdamConfig, GradientsParams, ModuleOptimizer},
    tensor::{Device, Int, Tensor, TensorData},
};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use rand_distr::{Distribution, StandardNormal};

use crate::{
    Batch, Nets, Policy, Scale, Worlds,
    nets::{numbers, rows},
    policy::Layer,
};

/// How it learns. The numbers of [`Default`] are usual for robots that walk.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The sizes of the layers in between, for both networks.
    pub hidden: Vec<usize>,
    /// So many steps in each world, and then it learns from all of them.
    pub steps: usize,
    /// It goes over them so many times.
    pub rounds: usize,
    /// Each time in so many parts.
    pub parts: usize,
    /// How much a reward counts that comes one step later. (Discount.)
    pub later: f32,
    /// How much it believes in what really came out later, and not in its own guess. (The λ of generalized advantage estimation.)
    pub waits: f32,
    /// A part changes how likely an action is by no more than that. (Clipping.)
    pub most: f32,
    /// It learns faster or slower, so that each part changes what it does by about that much. (Kullback-Leibler divergence.)
    pub change: f32,
    /// How fast it learns at first.
    pub rate: f64,
    /// How far it tries around what it thinks is best, at first.
    pub tries: f32,
    /// What it gets for trying more. (Entropy bonus.)
    pub curious: f32,
    /// For so many rounds of steps, it learns how large the numbers are that it sees. Then that stays. Otherwise, robots that learned to rest would see smaller and smaller numbers, and forget what to do about large ones.
    pub settles: usize,
    /// The same seed gives the same result, at least on the CPU.
    pub seed: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            hidden: vec![256, 128, 64],
            steps: 24,
            rounds: 5,
            parts: 4,
            later: 0.99,
            waits: 0.95,
            most: 0.2,
            change: 0.01,
            rate: 1e-3,
            tries: 1.0,
            curious: 0.005,
            settles: 50,
            seed: 1,
        }
    }
}

/// How it went, and how fast.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Report {
    /// The reward of a step, on average.
    pub reward: f32,
    /// The sum of the rewards of a try, on average over those that ended in this time. Not a number if none did.
    pub total: f32,
    /// How many steps such a try lasted.
    pub long: f32,
    /// The part of those that failed.
    pub failed: f32,
    /// How far it still tries around what it thinks is best.
    pub tries: f32,
    /// How fast it learns now.
    pub rate: f64,
    /// How long the simulation took, in s.
    pub simulated: f64,
    /// How long it took to learn from it, in s.
    pub learned: f64,
}

/// What came out of a few steps in all worlds. Each list has all worlds of the first step, then all of the second one, and so on.
#[derive(Clone, Debug, Default)]
struct Past {
    seen: Vec<f32>,
    known: Vec<f32>,
    last: Vec<f32>,
    means: Vec<f32>,
    actions: Vec<f32>,
    rewards: Vec<f32>,
    ended: Vec<bool>,
    over: Vec<bool>,
}

/// Learns from many worlds at once. (Proximal policy optimization, [Schulman et al., 2017](https://arxiv.org/abs/1707.06347).)
pub struct Ppo {
    settings: Settings,
    nets: Nets,
    optimizer: ModuleOptimizer,
    scale: Scale,
    /// The same for what the teacher knows.
    truth: Scale,
    rate: f64,
    device: Device,
    rng: StdRng,
    /// So many times, it learned from some steps.
    age: usize,
    /// What the robots see now. Empty before the first step.
    seen: Vec<f32>,
    /// What the teacher knows now.
    known: Vec<f32>,
    /// The rewards of the try that runs in each world, and for how many steps it does.
    running: Vec<(f32, u32)>,
}

impl std::fmt::Debug for Ppo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ppo")
            .field("settings", &self.settings)
            .finish_non_exhaustive()
    }
}

/// How much better each step was than expected, with all that came of it. (Generalized advantage estimation, [Schulman et al., 2016](https://arxiv.org/abs/1506.02438).)
///
/// All lists have `count` worlds of the first step, then those of the second one, and so on. `expected` is what the critic expected before each step, and `after` what it expects of where the step ended. `ended` says that nothing comes
/// after that, and `over` that the next step belongs to another try.
///
/// # Panics
///
/// If the lists are not equally long.
#[must_use]
pub fn advantages(
    (rewards, expected, after): (&[f32], &[f32], &[f32]),
    (ended, over): (&[bool], &[bool]),
    count: usize,
    (later, waits): (f32, f32),
) -> Vec<f32> {
    let all = rewards.len();
    assert!(
        [expected.len(), after.len(), ended.len(), over.len()] == [all; 4],
        "each step needs all of it"
    );
    let mut better = vec![0.0; all];
    for i in (0..all).rev() {
        let comes = if ended[i] { 0.0 } else { later * after[i] };
        let surprise = rewards[i] + comes - expected[i];
        let next = if over[i] || i + count >= all {
            0.0
        } else {
            better[i + count]
        };
        better[i] = surprise + later * waits * next;
    }
    better
}

/// How large new numbers are that a robot did not see before. For heights of the ground, in m.
const MORE: f64 = 0.1;

impl Ppo {
    /// One that knows nothing, for the robots in these worlds.
    ///
    /// # Panics
    ///
    /// If a step, a round, a part or a hidden layer is missing.
    #[must_use]
    pub fn new(settings: Settings, worlds: &impl Worlds, device: &Device) -> Self {
        assert!(
            settings.steps > 0 && settings.rounds > 0 && settings.parts > 0,
            "it needs steps, rounds and parts"
        );
        device.seed(settings.seed);
        let device = device.clone();
        let [sees, knows, does] = [worlds.sees(), worlds.knows(), worlds.does()];
        let nets = Nets::new(
            [sees, knows, does],
            &settings.hidden,
            settings.tries,
            &device.clone().autodiff(),
        );
        let optimizer = AdamConfig::new()
            .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
            .init();
        Self {
            nets,
            optimizer,
            scale: Scale::new(sees),
            truth: Scale::new(knows),
            rate: settings.rate,
            age: 0,
            rng: StdRng::seed_from_u64(settings.seed),
            settings,
            device,
            seen: Vec::new(),
            known: Vec::new(),
            running: Vec::new(),
        }
    }

    /// Lets all robots go on for some steps, and learns from that.
    ///
    /// # Errors
    ///
    /// If the worlds are gone, or if something is no number any more.
    pub fn learn(&mut self, worlds: &mut impl Worlds) -> anyhow::Result<Report> {
        let begun = Instant::now();
        if self.seen.is_empty() {
            [self.seen, self.known] = worlds.start()?;
            self.scale.learn(&self.seen);
            self.truth.learn(&self.known);
            self.running = vec![(0.0, 0); worlds.count()];
        }
        let mut report = Report::default();
        let (past, raw) = self.live(worlds, &mut report)?;
        anyhow::ensure!(
            past.rewards
                .iter()
                .chain(&past.known)
                .all(|x| x.is_finite()),
            "a simulation went wrong: something is no number"
        );
        let simulated = begun.elapsed().as_secs_f64();
        self.update(&past, worlds.count())?;
        // Only now, because all of the past was seen with the old numbers.
        if self.age < self.settings.settles {
            self.scale.learn(&raw[0]);
            self.truth.learn(&raw[1]);
        }
        self.age += 1;
        report.tries = self.spread().iter().map(|x| x.exp()).sum::<f32>() / worlds.does() as f32;
        report.rate = self.rate;
        report.simulated = simulated;
        report.learned = begun.elapsed().as_secs_f64() - simulated;
        Ok(report)
    }

    /// The logarithm of how far it tries.
    fn spread(&self) -> Vec<f32> {
        numbers(self.nets.tries())
    }

    /// Some steps in all worlds. The second answer is all that they saw and what the teacher knew, before it was scaled.
    fn live(
        &mut self,
        worlds: &mut impl Worlds,
        report: &mut Report,
    ) -> anyhow::Result<(Past, [Vec<f32>; 2])> {
        let (mut past, mut raw) = (Past::default(), [vec![], vec![]]);
        let (actor, spread) = (self.nets.valid(), self.spread());
        let (mut out, mut done) = (Batch::default(), Vec::new());
        for _ in 0..self.settings.steps {
            raw[0].extend_from_slice(&self.seen);
            raw[1].extend_from_slice(&self.known);
            let (mut seen, mut known) = (self.seen.clone(), self.known.clone());
            self.scale.apply(&mut seen);
            self.truth.apply(&mut known);
            let means = numbers(actor.does(rows(seen.clone(), worlds.sees(), &self.device)));
            let actions: Vec<f32> = means
                .iter()
                .enumerate()
                .map(|(i, mean)| {
                    let try_: f32 = StandardNormal.sample(&mut self.rng);
                    mean + spread[i % spread.len()].exp() * try_
                })
                .collect();
            worlds.step(&actions, &mut out)?;
            let over: Vec<bool> = out.ended.iter().zip(&out.cut).map(|(a, b)| a | b).collect();
            for (i, run) in self.running.iter_mut().enumerate() {
                run.0 += out.rewards[i];
                run.1 += 1;
                if over[i] {
                    done.push((run.0, run.1, out.ended[i]));
                    *run = (0.0, 0);
                }
            }
            let mut last = out.last.clone();
            self.truth.apply(&mut last);
            past.seen.extend(seen);
            past.known.extend(known);
            past.last.extend(last);
            past.means.extend(means);
            past.actions.extend(actions);
            past.rewards.extend_from_slice(&out.rewards);
            past.ended.extend_from_slice(&out.ended);
            past.over.extend(over);
            self.seen.clone_from(&out.seen);
            self.known.clone_from(&out.known);
        }
        let of =
            |f: fn(&(f32, u32, bool)) -> f32| done.iter().map(f).sum::<f32>() / done.len() as f32;
        report.reward = past.rewards.iter().sum::<f32>() / past.rewards.len() as f32;
        report.total = of(|run| run.0);
        report.long = of(|run| run.1 as f32);
        report.failed = of(|run| if run.2 { 1.0 } else { 0.0 });
        Ok((past, raw))
    }

    /// Learns from the past.
    fn update(&mut self, past: &Past, count: usize) -> anyhow::Result<()> {
        let Settings {
            rounds,
            parts,
            later,
            waits,
            most,
            change,
            curious,
            ..
        } = self.settings;
        let all = past.rewards.len();
        let [sees, knows, does] =
            [&past.seen, &past.known, &past.means].map(|numbers| numbers.len() / all);
        let device = self.device.clone().autodiff();
        let critic = self.nets.valid();
        let expects =
            |known: &Vec<f32>| numbers(critic.expects(rows(known.clone(), knows, &self.device)));
        let (expected, after) = (expects(&past.known), expects(&past.last));
        let better = advantages(
            (&past.rewards, &expected, &after),
            (&past.ended, &past.over),
            count,
            (later, waits),
        );
        let goals = better.iter().zip(&expected).map(|(a, b)| a + b).collect();
        let mean = better.iter().sum::<f32>() / all as f32;
        let off = better.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / all as f32;
        let better = better
            .iter()
            .map(|x| (x - mean) / (off.sqrt() + 1e-8))
            .collect();

        let seen = rows(past.seen.clone(), sees, &device);
        let known = rows(past.known.clone(), knows, &device);
        let means = rows(past.means.clone(), does, &device);
        let actions = rows(past.actions.clone(), does, &device);
        let (better, goals) = (rows(better, 1, &device), rows(goals, 1, &device));
        let spread = rows(self.spread(), does, &device);
        let old = likely(&actions, &means, &spread);

        let size = all / parts;
        let mut order: Vec<i64> = (0..i64::try_from(all)?).collect();
        for _ in 0..rounds {
            order.shuffle(&mut self.rng);
            for part in order.chunks_exact(size) {
                let part = TensorData::new(part.to_vec(), [size]);
                let part = Tensor::<1, Int>::from_data(part, &device);
                let of = |x: &Tensor<2>| x.clone().select(0, part.clone());
                let seen = of(&seen);
                let (now, before) = (self.nets.does(seen), of(&means));
                let tries: Tensor<2> = self.nets.tries().unsqueeze();
                let changed = differs((&before, &spread), (&now, &tries));
                let changed = changed.mean();

                // It may only get more likely by a bit, so that one lucky try does not count for too much.
                let ratio = (likely(&of(&actions), &now, &tries) - of(&old)).exp();
                let better = of(&better);
                let free = ratio.clone() * better.clone();
                let held = ratio.clamp(1.0 - most, 1.0 + most) * better;
                let gain = free.min_pair(held).mean();
                let wrong = (self.nets.expects(of(&known)) - of(&goals))
                    .powi_scalar(2)
                    .mean();
                let loss = wrong - gain - tries.sum() * curious;

                let changed = numbers(changed)[0];
                anyhow::ensure!(
                    changed.is_finite(),
                    "it learned something that is no number"
                );
                if changed > 2.0 * change {
                    self.rate = (self.rate / 1.5).max(1e-5);
                } else if changed < 0.5 * change {
                    self.rate = (self.rate * 1.5).min(1e-2);
                }
                let slopes = GradientsParams::from_grads(loss.backward(), &self.nets);
                self.nets = self.optimizer.step(self.rate, self.nets.clone(), slopes);
            }
        }
        Ok(())
    }

    /// What it learned so far, for a robot: without the tries, and without Burn.
    #[must_use]
    pub fn policy(&self) -> Policy {
        let layers = self.nets.valid().actor.layers;
        let layers = layers.into_iter().map(|layer| {
            let [_, out] = layer.weight.dims();
            let weights = numbers(layer.weight.val());
            Layer {
                weights: (0..out)
                    .map(|o| weights.iter().skip(o).step_by(out).copied().collect())
                    .collect(),
                offsets: layer
                    .bias
                    .map_or_else(|| vec![0.0; out], |x| numbers(x.val())),
            }
        });
        Policy {
            scale: self.scale.numbers(),
            layers: layers.collect(),
        }
    }

    /// Writes all that it knows into a folder, so that it can go on later. Only its momentum is lost. (The state of Adam.)
    ///
    /// # Errors
    ///
    /// If nobody can write there.
    pub fn save(&self, folder: impl AsRef<Path>) -> anyhow::Result<()> {
        let folder = folder.as_ref();
        std::fs::create_dir_all(folder)?;
        self.nets.valid().save_file(folder.join("nets"))?;
        std::fs::write(
            folder.join("scale.txt"),
            format!(
                "{} {:?}\n{}",
                self.age,
                self.rate,
                self.scale.text() + &self.truth.text()
            ),
        )?;
        self.policy().save(folder.join("policy.txt"))?;
        Ok(())
    }

    /// Goes on from what [`save`](Self::save) wrote. If these robots see more than those did, and that comes after the rest, it does not know yet what to do about it.
    ///
    /// # Errors
    ///
    /// If nobody can read it, or if it is for another robot.
    pub fn load(mut self, folder: impl AsRef<Path>) -> anyhow::Result<Self> {
        let folder = folder.as_ref();
        let text = std::fs::read_to_string(folder.join("scale.txt"))?;
        let (first, scale) = text.split_once('\n').context("a line is missing")?;
        let (age, rate) = first.split_once(' ').context("a number is missing")?;
        (self.age, self.rate) = (age.parse()?, rate.parse()?);
        let mut lines = scale.lines();
        let [sees, knows] = [&self.scale, &self.truth].map(|scale| scale.numbers().len());
        self.scale = Scale::read(&mut lines)
            .filter(|scale| scale.numbers().len() <= sees)
            .context("it saw other things")?;
        self.truth = Scale::read(&mut lines)
            .filter(|scale| scale.numbers().len() == knows)
            .context("its teacher knew other things")?;
        let saw = self.scale.numbers().len();
        let (does, device) = (self.spread().len(), self.device.clone().autodiff());
        self.nets = Nets::new(
            [saw, knows, does],
            &self.settings.hidden,
            self.settings.tries,
            &device,
        )
        .load_file(folder.join("nets"));
        if saw < sees {
            self.scale.more(sees, MORE);
            self.nets = self.nets.more(sees - saw);
        }
        Ok(self)
    }
}

/// The logarithm of how likely each row of actions was, without what is always the same.
fn likely(actions: &Tensor<2>, means: &Tensor<2>, spread: &Tensor<2>) -> Tensor<2> {
    let off = (actions.clone() - means.clone()) / spread.clone().exp();
    (off.powi_scalar(2) * -0.5 - spread.clone()).sum_dim(1)
}

/// How much two ways to act differ, for each row. (Kullback-Leibler divergence of two normal distributions.)
fn differs(
    (mean, spread): (&Tensor<2>, &Tensor<2>),
    (other, its): (&Tensor<2>, &Tensor<2>),
) -> Tensor<2> {
    let off = (mean.clone() - other.clone()).powi_scalar(2);
    let wide = |spread: &Tensor<2>| (spread.clone() * 2.0).exp();
    ((off + wide(spread)) / (wide(its) * 2.0) + its.clone() - spread.clone() - 0.5).sum_dim(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Push, device};

    #[test]
    fn the_policy_in_plain_rust_does_what_the_network_does() {
        let mut ppo = Ppo::new(Settings::default(), &Push::new(64, 1), &device());
        ppo.learn(&mut Push::new(64, 1)).unwrap();
        let policy = ppo.policy();
        for seen in [[0.0, 0.0], [0.7, -0.3], [-5.0, 2.0], [1e3, 1e3]] {
            let mut scaled = seen.to_vec();
            ppo.scale.apply(&mut scaled);
            let right = numbers(ppo.nets.valid().does(rows(scaled, 2, &ppo.device)))[0];
            assert!((policy.does(&seen)[0] - right).abs() < 1e-5, "{seen:?}");
        }
    }

    /// Worlds where somebody who pushes also sees three more numbers.
    struct More(Push);

    fn more(seen: &[f32]) -> Vec<f32> {
        let rows = seen.chunks(2);
        rows.flat_map(|row| [row[0], row[1], 0.1, -0.2, row[0]])
            .collect()
    }

    impl Worlds for More {
        fn count(&self) -> usize {
            self.0.count()
        }

        fn sees(&self) -> usize {
            self.0.sees() + 3
        }

        fn knows(&self) -> usize {
            self.0.knows()
        }

        fn does(&self) -> usize {
            self.0.does()
        }

        fn start(&mut self) -> anyhow::Result<[Vec<f32>; 2]> {
            let [seen, known] = self.0.start()?;
            Ok([more(&seen), known])
        }

        fn step(&mut self, actions: &[f32], out: &mut Batch) -> anyhow::Result<()> {
            self.0.step(actions, out)?;
            out.seen = more(&out.seen);
            Ok(())
        }
    }

    #[test]
    fn who_gets_eyes_forgets_nothing() {
        let folder = std::env::temp_dir().join(format!("skeg-eyes-{}", std::process::id()));
        let settings = || Settings {
            hidden: vec![16],
            settles: 2,
            ..Settings::default()
        };
        let mut push = Push::new(64, 1);
        let mut old = Ppo::new(settings(), &push, &device());
        for _ in 0..3 {
            old.learn(&mut push).unwrap();
        }
        old.save(&folder).unwrap();
        let mut worlds = More(Push::new(64, 2));
        let mut new = Ppo::new(settings(), &worlds, &device())
            .load(&folder)
            .unwrap();
        let does = |new: &Ppo, eyes: f32| new.policy().does(&[0.7, -0.3, eyes, 0.1, -eyes])[0];
        let right = old.policy().does(&[0.7, -0.3])[0];
        for eyes in [0.3, -0.1] {
            assert!((does(&new, eyes) - right).abs() < 1e-6, "{right}");
        }
        // But it learns to use them.
        new.learn(&mut worlds).unwrap();
        // Burn only reads the file when it needs it.
        std::fs::remove_dir_all(&folder).unwrap();
        assert!((does(&new, 0.3) - does(&new, -0.1)).abs() > 1e-4);
    }

    #[test]
    fn two_normal_distributions_differ_as_much_as_the_textbook_says() {
        let device = device();
        let of = |x: f32| rows(vec![x], 1, &device);
        // From N(1, 0.5²) to N(0, 1): ln 2 + (0.25 + 1) / 2 − 1 / 2.
        let found = differs((&of(1.0), &of(0.5_f32.ln())), (&of(0.0), &of(0.0)));
        let right = 2.0_f32.ln() + 0.125;
        assert!((numbers(found)[0] - right).abs() < 1e-6);
        // How likely 2 is in N(1, 0.5²), without 1 / √2π: 2 exp(−2).
        let found = likely(&of(2.0), &of(1.0), &of(0.5_f32.ln()));
        assert!((numbers(found)[0] - (2.0_f32.ln() - 2.0)).abs() < 1e-6);
    }
}
