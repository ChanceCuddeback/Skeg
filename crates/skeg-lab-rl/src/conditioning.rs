//! Models of classical conditioning (S&B Ch. 14).
//!
//! In Pavlov's experiments an animal hears a tone (the conditioned stimulus, CS)
//! before food arrives (the unconditioned stimulus, US), and soon salivates at the
//! tone alone. Both models here read this as learning to predict the US, with an
//! error-driven update of the associative strengths `w` of the stimuli.
//!
//! * [`RescorlaWagner`] (§14.2.2) sees a trial as one event. All stimuli that are
//!   present share a single prediction `w · x`, and each moves along the common
//!   error. A stimulus that adds nothing new is therefore *blocked*: the others
//!   already predict the US, so there is no error left to learn from. The rule is
//!   the LMS (Widrow–Hoff) filter.
//! * [`TdModel`] (§14.2.3) looks inside the trial, step by step. Its error is
//!   the TD error, so a prediction that jumps up is as good a teacher as the US
//!   itself. This explains *second-order conditioning* (a stimulus gains strength by
//!   preceding another CS) and makes the order and spacing of the stimuli matter.
//!   The learning rule is linear TD(λ).
//!
//! What the TD model predicts in the middle of a trial depends on how a stimulus is
//! turned into features over time ([`Representation`]):
//!
//! | Representation | Features of one stimulus | Generalizes over time |
//! |---|---|---|
//! | complete serial compound | one per step since the onset | not at all |
//! | microstimuli | broad bumps on a fading memory of the onset | nearby times, more so late |
//! | presence | a single one, on while the stimulus is | over the whole stimulus |
//!
//! Time is counted in steps from the start of a trial. A US at step `t` is the reward
//! on arrival at step `t`, so the features of step `t − 1` are the last that can
//! predict it.

use std::f64::consts::PI;
use std::ops::Range;

/// The Rescorla–Wagner model: trial-level, error-driven learning (§14.2.2).
#[derive(Clone, Debug, PartialEq)]
pub struct RescorlaWagner {
    /// Associative strength of each stimulus.
    pub w: Vec<f64>,
    /// Step size (the product of the learning rates of the CS and the US).
    pub alpha: f64,
}

impl RescorlaWagner {
    /// No associations yet for `n_stimuli` stimuli.
    pub fn new(n_stimuli: usize, alpha: f64) -> Self {
        Self {
            w: vec![0.0; n_stimuli],
            alpha,
        }
    }

    /// The aggregate prediction `w · x`, where `x[i]` is 1 if stimulus `i` is
    /// present and 0 if not.
    pub fn predict(&self, x: &[f64]) -> f64 {
        self.w.iter().zip(x).map(|(w, x)| w * x).sum()
    }

    /// One trial with the stimuli `x` and a US of size `us` (0 for none):
    /// `w += α (us − w · x) x`. Returns the prediction error.
    ///
    /// # Panics
    ///
    /// If `x` does not have one entry per stimulus.
    pub fn trial(&mut self, x: &[f64], us: f64) -> f64 {
        assert_eq!(x.len(), self.w.len(), "one entry per stimulus");
        let error = us - self.predict(x);
        for (w, x) in self.w.iter_mut().zip(x) {
            *w += self.alpha * error * x;
        }
        error
    }
}

/// When one conditioned stimulus is on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stimulus {
    /// Which stimulus this is.
    pub id: usize,
    /// Steps at which it is on, from the onset to just before the offset.
    pub on: Range<usize>,
}

/// The timing of one trial: which stimuli are on when, and when the US comes.
#[derive(Clone, Debug, PartialEq)]
pub struct Trial {
    steps: usize,
    stimuli: Vec<Stimulus>,
    us: Range<usize>,
    magnitude: f64,
}

impl Trial {
    /// A trial of `steps` time steps in which nothing happens yet. The gap to the
    /// next trial is taken to be long: nothing is predicted across it, and no
    /// trace survives it.
    pub fn new(steps: usize) -> Self {
        Self {
            steps,
            stimuli: Vec::new(),
            us: 0..0,
            magnitude: 0.0,
        }
    }

    /// Switch stimulus `id` on at step `on.start` and off at step `on.end`.
    ///
    /// # Panics
    ///
    /// If the interval is empty or not inside the trial, or the stimulus is already used.
    #[must_use]
    pub fn cs(mut self, id: usize, on: Range<usize>) -> Self {
        assert!(
            !on.is_empty() && on.end <= self.steps,
            "bad interval {on:?}"
        );
        assert!(
            self.stimuli.iter().all(|s| s.id != id),
            "stimulus {id} appears twice"
        );
        self.stimuli.push(Stimulus { id, on });
        self
    }

    /// Deliver a US of size `magnitude` at each step of `on`.
    ///
    /// # Panics
    ///
    /// If the interval is empty, starts at step 0 (no step comes before it) or does
    /// not fit inside the trial.
    #[must_use]
    pub fn us(mut self, on: Range<usize>, magnitude: f64) -> Self {
        assert!(
            on.start > 0 && !on.is_empty() && on.end <= self.steps,
            "bad interval {on:?}"
        );
        self.us = on;
        self.magnitude = magnitude;
        self
    }

    /// Number of time steps.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// The stimuli and their timing.
    pub fn stimuli(&self) -> &[Stimulus] {
        &self.stimuli
    }

    /// The reward on arrival at step `t`.
    pub fn reward(&self, t: usize) -> f64 {
        if self.us.contains(&t) {
            self.magnitude
        } else {
            0.0
        }
    }
}

/// How a stimulus is represented over time (§14.2.3–14.2.4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Representation {
    /// Complete serial compound: a different feature for every step since the onset,
    /// as if a clock started with the stimulus. It goes on after the offset. Any time
    /// course can be learned, but nothing is shared between time steps. It is unrealistic,
    /// and useful as the reference with perfect timing.
    CompleteSerialCompound,
    /// The onset leaves a memory trace `y` that fades by the factor `decay` per step.
    /// Feature `i = 1..=count` is a bump over the *height* of the trace,
    ///
    /// ```text
    /// x_i = y · exp(−(y − i/count)² / 2 width²) / √(2π).
    /// ```
    ///
    /// The trace falls ever more slowly, so later bumps are wider in time and lower:
    /// timing gets coarser with the interval (Ludvig, Sutton & Kehoe, 2008).
    Microstimuli {
        /// Number of bumps per stimulus.
        count: usize,
        /// Factor by which the trace fades per step, in `(0, 1)`.
        decay: f64,
        /// Width `σ` of the bumps, in units of the trace height.
        width: f64,
    },
    /// One feature that is on exactly while the stimulus is.
    Presence,
}

impl Representation {
    /// Number of features of one stimulus in trials of up to `max_steps` steps.
    pub fn features_per_stimulus(&self, max_steps: usize) -> usize {
        match *self {
            Self::CompleteSerialCompound => max_steps,
            Self::Microstimuli { count, .. } => count,
            Self::Presence => 1,
        }
    }

    /// Add the features at step `t` of a stimulus that is on during `on` to `out`,
    /// the block of [`features_per_stimulus`](Self::features_per_stimulus) entries
    /// that belongs to the stimulus. Before the onset there are none.
    pub fn write(&self, on: &Range<usize>, t: usize, out: &mut [f64]) {
        let Some(elapsed) = t.checked_sub(on.start) else {
            return;
        };
        match *self {
            Self::CompleteSerialCompound => out[elapsed] += 1.0,
            Self::Microstimuli {
                count,
                decay,
                width,
            } => {
                let trace = decay.powf(elapsed as f64);
                for (i, x) in out.iter_mut().enumerate() {
                    let z = (trace - (i + 1) as f64 / count as f64) / width;
                    *x += trace * (-0.5 * z * z).exp() / (2.0 * PI).sqrt();
                }
            }
            Self::Presence => out[0] += f64::from(u8::from(on.contains(&t))),
        }
    }
}

/// Settings of [`TdModel`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TdModelConfig {
    /// Step size `α`.
    pub alpha: f64,
    /// Discount `γ` per time step.
    pub gamma: f64,
    /// Decay `λ` of the eligibility traces.
    pub lambda: f64,
}

/// The TD model of classical conditioning (§14.2.3): within a trial, at every step,
///
/// ```text
/// δ = r' + γ w · x' − w · x,     z ← γ λ z + x,     w += α δ z,
/// ```
///
/// where the prime marks the next step. The prediction `w · x` stands for the
/// animal's expectation of the (discounted) US from now on, which drives its
/// response. The model is taken as it is, without the floor at zero that some
/// versions put on the prediction.
#[derive(Clone, Debug, PartialEq)]
pub struct TdModel {
    /// The weights, one block per stimulus.
    pub w: Vec<f64>,
    /// Step size, discount and trace decay.
    pub config: TdModelConfig,
    representation: Representation,
    n_stimuli: usize,
    max_steps: usize,
}

impl TdModel {
    /// No associations yet for `n_stimuli` stimuli in trials of at most `max_steps` steps.
    pub fn new(
        representation: Representation,
        n_stimuli: usize,
        max_steps: usize,
        config: TdModelConfig,
    ) -> Self {
        let size = representation.features_per_stimulus(max_steps);
        Self {
            w: vec![0.0; n_stimuli * size],
            config,
            representation,
            n_stimuli,
            max_steps,
        }
    }

    /// The weights of stimulus `id`. With [`Representation::Presence`] this is a
    /// single number, the associative strength of the stimulus.
    pub fn weights(&self, id: usize) -> &[f64] {
        let size = self.w.len() / self.n_stimuli;
        &self.w[id * size..(id + 1) * size]
    }

    /// The features of step `t`. After the last step there are none.
    fn features(&self, trial: &Trial, t: usize) -> Vec<f64> {
        let mut x = vec![0.0; self.w.len()];
        if t < trial.steps {
            let size = self.w.len() / self.n_stimuli;
            for s in &trial.stimuli {
                let block = &mut x[s.id * size..(s.id + 1) * size];
                self.representation.write(&s.on, t, block);
            }
        }
        x
    }

    fn check(&self, trial: &Trial) {
        assert!(
            trial.steps <= self.max_steps && trial.stimuli.iter().all(|s| s.id < self.n_stimuli),
            "the model is too small for this trial"
        );
    }

    /// The prediction `w · x` at every step of `trial`, without learning.
    ///
    /// # Panics
    ///
    /// If the trial is longer or has more stimuli than the model was made for.
    pub fn predictions(&self, trial: &Trial) -> Vec<f64> {
        self.check(trial);
        (0..trial.steps)
            .map(|t| dot(&self.w, &self.features(trial, t)))
            .collect()
    }

    /// Learn from one trial. Returns the TD errors; entry `t` belongs to the
    /// transition from step `t` to `t + 1`.
    ///
    /// # Panics
    ///
    /// If the trial is longer or has more stimuli than the model was made for.
    pub fn trial(&mut self, trial: &Trial) -> Vec<f64> {
        self.check(trial);
        let TdModelConfig {
            alpha,
            gamma,
            lambda,
        } = self.config;
        let mut z = vec![0.0; self.w.len()];
        let mut x = self.features(trial, 0);
        (0..trial.steps)
            .map(|t| {
                let next = self.features(trial, t + 1);
                let target = trial.reward(t + 1) + gamma * dot(&self.w, &next);
                let delta = target - dot(&self.w, &x);
                for ((w, z), x) in self.w.iter_mut().zip(&mut z).zip(&x) {
                    *z = gamma * lambda * *z + x;
                    *w += alpha * delta * *z;
                }
                x = next;
                delta
            })
            .collect()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    use skeg_lab_core::{Mat, linalg};

    use super::*;

    const A: usize = 0;
    const B: usize = 1;

    const CONFIG: TdModelConfig = TdModelConfig {
        alpha: 0.05,
        gamma: 0.95,
        lambda: 0.9,
    };

    const REPRESENTATIONS: [Representation; 3] = [
        Representation::CompleteSerialCompound,
        Representation::Microstimuli {
            count: 6,
            decay: 0.9,
            width: 0.15,
        },
        Representation::Presence,
    ];

    /// The largest prediction when stimulus `id` comes alone during `on`.
    fn alone(model: &TdModel, id: usize, on: Range<usize>) -> f64 {
        let v = model.predictions(&Trial::new(20).cs(id, on));
        v.into_iter()
            .fold(0.0, |m, v| if v.abs() > m { v.abs() } else { m })
    }

    #[test]
    fn both_models_show_blocking() {
        let mut rw = RescorlaWagner::new(2, 0.1);
        for _ in 0..200 {
            rw.trial(&[1.0, 0.0], 1.0);
        }
        let mut control = RescorlaWagner::new(2, 0.1);
        for _ in 0..200 {
            rw.trial(&[1.0, 1.0], 1.0);
            control.trial(&[1.0, 1.0], 1.0);
        }
        assert!((rw.w[A] - 1.0).abs() < 1e-6 && rw.w[B].abs() < 1e-6);
        assert!((control.w[B] - 0.5).abs() < 1e-6);

        let single = Trial::new(20).cs(A, 2..10).us(10..11, 1.0);
        let compound = single.clone().cs(B, 2..10);
        for representation in REPRESENTATIONS {
            let mut blocked = TdModel::new(representation, 2, 20, CONFIG);
            for _ in 0..5000 {
                blocked.trial(&single);
            }
            let mut control = TdModel::new(representation, 2, 20, CONFIG);
            for _ in 0..2000 {
                blocked.trial(&compound);
                control.trial(&compound);
            }
            // The microstimuli overlap so much that A is still learning a little
            // after the first phase, which leaves B a little too.
            let (b, c) = (alone(&blocked, B, 2..10), alone(&control, B, 2..10));
            assert!(
                b < 0.05 * c && c > 0.3,
                "{representation:?}: {b:.4}, control {c:.3}"
            );
        }
    }

    #[test]
    fn rescorla_wagner_settles_at_the_least_squares_solution() {
        // Trial types that no set of strengths can fit, with their probabilities.
        let types = [
            (0.4, [1.0, 0.0, 0.0], 1.0),
            (0.3, [1.0, 1.0, 0.0], 0.2),
            (0.2, [0.0, 1.0, 1.0], 0.5),
            (0.1, [1.0, 1.0, 1.0], 1.0),
        ];
        let expect = |f: &dyn Fn(&[f64; 3], f64) -> f64| {
            types.iter().map(|(p, x, y)| p * f(x, *y)).sum::<f64>()
        };
        let gram = Mat::from_fn(3, 3, |i, j| expect(&|x, _| x[i] * x[j]));
        let rhs = Mat::from_fn(3, 1, |i, _| expect(&|x, y| x[i] * y));
        let best = linalg::solve(gram.as_ref(), rhs.as_ref());

        let mut model = RescorlaWagner::new(3, 0.01);
        let mut rng = StdRng::seed_from_u64(0);
        let mut mean = [0.0; 3];
        let trials = 200_000;
        for k in 0..2 * trials {
            let mut u: f64 = rng.random();
            let (_, x, y) = types
                .iter()
                .find(|(p, ..)| {
                    u -= p;
                    u < 0.0
                })
                .unwrap_or(&types[3]);
            model.trial(x, *y);
            if k >= trials {
                for (m, w) in mean.iter_mut().zip(&model.w) {
                    *m += w / f64::from(trials);
                }
            }
        }
        for (i, m) in mean.iter().enumerate() {
            let want = best[(i, 0)];
            assert!((m - want).abs() < 0.01, "stimulus {i}: {m:.4} vs {want:.4}");
        }
    }

    #[test]
    fn only_the_td_model_shows_second_order_conditioning() {
        let first = Trial::new(20).cs(B, 6..10).us(10..11, 1.0);
        let second = Trial::new(20).cs(A, 2..6).cs(B, 6..10);
        // Short traces: a long one also charges A for the US that fails to come
        // after B, which works against the gain from B's onset.
        let config = TdModelConfig {
            lambda: 0.5,
            ..CONFIG
        };
        for representation in REPRESENTATIONS {
            let mut td = TdModel::new(representation, 2, 20, config);
            for _ in 0..2000 {
                td.trial(&first);
            }
            let probe = Trial::new(20).cs(A, 2..6);
            assert!(td.predictions(&probe).iter().all(|v| *v == 0.0));
            let mut best = 0.0f64;
            for _ in 0..50 {
                td.trial(&second);
                best = td.predictions(&probe).into_iter().fold(best, f64::max);
            }
            assert!(best > 0.1, "{representation:?}: {best:.3}");
        }

        let mut rw = RescorlaWagner::new(2, 0.05);
        for _ in 0..2000 {
            rw.trial(&[0.0, 1.0], 1.0);
        }
        for _ in 0..500 {
            rw.trial(&[1.0, 1.0], 0.0);
            assert!(rw.w[A] < 0.0, "A must become an inhibitor");
        }
    }

    #[test]
    fn an_earlier_stimulus_takes_over_from_a_trained_one() {
        // B fully predicts the US; then A joins with an earlier onset.
        let b_alone = Trial::new(20).cs(B, 8..12).us(12..13, 1.0);
        let both = b_alone.clone().cs(A, 2..12);
        let mut td = TdModel::new(Representation::Presence, 2, 20, CONFIG);
        for _ in 0..2000 {
            td.trial(&b_alone);
        }
        let before = td.weights(B)[0];
        for _ in 0..5000 {
            td.trial(&both);
        }
        let (a, b) = (td.weights(A)[0], td.weights(B)[0]);
        assert!(
            before > 0.7 && a > 0.5 && b < 0.5 * before,
            "{before} {a} {b}"
        );

        // Rescorla–Wagner ignores the timing and blocks A.
        let mut rw = RescorlaWagner::new(2, 0.05);
        for _ in 0..2000 {
            rw.trial(&[0.0, 1.0], 1.0);
        }
        for _ in 0..5000 {
            rw.trial(&[1.0, 1.0], 1.0);
        }
        assert!(rw.w[A] < 1e-6 && rw.w[B] > 1.0 - 1e-6);
    }

    #[test]
    fn the_serial_compound_learns_the_exact_discounted_prediction() {
        let trial = Trial::new(20).cs(A, 3..8).us(12..13, 2.0);
        let mut td = TdModel::new(Representation::CompleteSerialCompound, 1, 20, CONFIG);
        for _ in 0..5000 {
            td.trial(&trial);
        }
        for (t, v) in td.predictions(&trial).into_iter().enumerate() {
            let want = match t {
                3..12 => 2.0 * 0.95f64.powf((11 - t) as f64),
                _ => 0.0,
            };
            assert!((v - want).abs() < 1e-6, "step {t}: {v} vs {want}");
        }
    }

    #[test]
    fn presence_strength_falls_with_the_interval_as_computed_by_hand() {
        // The CS lasts until the US. With z_t the trace, the update sums to zero over
        // a trial when w = z_last / (z_last + (1 − γ) Σ_{earlier} z_t).
        for interval in [1, 3, 10] {
            let trial = Trial::new(20)
                .cs(A, 2..2 + interval)
                .us(2 + interval..3 + interval, 1.0);
            let config = TdModelConfig {
                alpha: 0.001,
                ..CONFIG
            };
            let mut td = TdModel::new(Representation::Presence, 1, 20, config);
            for _ in 0..20_000 {
                td.trial(&trial);
            }
            let mut z = 0.0;
            let mut earlier = 0.0;
            for _ in 0..interval {
                earlier += z;
                z = CONFIG.gamma * CONFIG.lambda * z + 1.0;
            }
            let want = z / (z + (1.0 - CONFIG.gamma) * earlier);
            let got = td.weights(A)[0];
            assert!(
                (got - want).abs() < 0.01,
                "interval {interval}: {got} vs {want}"
            );
        }
    }
}
