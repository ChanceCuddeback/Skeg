//! The learner, on simulated worlds whose noise is known.
#![cfg(feature = "nalgebra")]

mod common;

use common::Rng;
use skeg::{
    health::{Condition, Health},
    kalman::{Estimate, LinearMotion, Motion, RootEstimate, Verdict},
    learn::NoiseLearner,
    nalgebra::{Matrix1, Matrix2, RowVector2, Vector1, Vector2, try_convert},
    real::{Real, real},
};

/// How much the acceleration scatters, and the standard deviations of two sensors for the position and one for the velocity.
const TRUTH: [f64; 4] = [0.6, 0.5, 3.0, 0.2];

/// Something that moves by itself, with three sensors that take turns, ten times per second.
struct World {
    rng: Rng,
    state: Vector2<f64>,
    truth: [f64; 4],
}

impl World {
    fn new(seed: u64) -> Self {
        Self {
            rng: Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1),
            state: Vector2::zeros(),
            truth: TRUTH,
        }
    }

    fn step(&mut self) {
        let motion = LinearMotion::constant_velocity(self.truth[0] * self.truth[0]);
        let step = motion.step(&self.state, 0.1);
        let root = step.noise.cholesky().unwrap().l();
        self.state = step.state + root * Vector2::new(self.rng.normal(), self.rng.normal());
    }

    fn read(&mut self, sensor: usize) -> f64 {
        self.state[sensor / 2] + self.truth[1 + sensor] * self.rng.normal()
    }
}

/// A filter that states the true noise times `wrong`.
struct Filter<T> {
    known: RootEstimate<T, 2>,
    learner: NoiseLearner<T, 2, 4>,
    stated: [f64; 4],
    learns: bool,
}

impl<T: Real> Filter<T> {
    fn new(wrong: f64) -> Self {
        let start = Estimate::new(Vector2::zeros(), Matrix2::identity());
        Self {
            known: RootEstimate::new(start),
            learner: NoiseLearner::new([real(10.0); 4]),
            stated: TRUTH.map(|sigma| sigma * wrong),
            learns: true,
        }
    }

    fn sigma(&self, source: usize) -> T {
        let scale = if self.learns {
            self.learner.scale(source)
        } else {
            T::one()
        };
        real::<T>(self.stated[source]) * scale
    }

    fn variance(&self, source: usize) -> T {
        self.sigma(source) * self.sigma(source)
    }

    fn step(&mut self) {
        let motion = LinearMotion::constant_velocity(self.variance(0));
        let step = motion.step(&self.known.estimate().mean, real(0.1));
        self.known = self.known.moved(&step);
        self.learner.moved(&step.transition, &[(0, step.noise)]);
    }

    fn read(&mut self, sensor: usize, reading: f64, gate: Option<T>) -> bool {
        let jacobian = [RowVector2::new(1.0, 0.0), RowVector2::new(0.0, 1.0)][sensor / 2];
        let jacobian = jacobian.map(real::<T>);
        let residual = Vector1::new(real::<T>(reading)) - jacobian * self.known.estimate().mean;
        let noises = [(1 + sensor, Matrix1::new(self.variance(1 + sensor)))];
        let mut unused = self.learner.clone();
        let learner = if self.learns {
            &mut self.learner
        } else {
            &mut unused
        };
        let learned = learner.correct(&self.known, gate, residual, jacobian, &noises);
        self.known = learned.known;
        learned.verdict.accepted
    }

    /// How far each learned noise is from the truth, as a factor.
    fn off(&self, truth: &[f64; 4]) -> [f64; 4] {
        core::array::from_fn(|i| nalgebra_to_f64(self.sigma(i)) / truth[i])
    }
}

fn nalgebra_to_f64<T: Real>(x: T) -> f64 {
    try_convert(x).unwrap()
}

/// Runs for `steps` readings, and gives the typical error of the position after the first 300.
fn run<T: Real>(world: &mut World, filter: &mut Filter<T>, steps: usize) -> f64 {
    let (mut sum, mut count) = (0.0, 0.0);
    for i in 0..steps {
        world.step();
        filter.step();
        let reading = world.read(i % 3);
        filter.read(i % 3, reading, None);
        if i >= 300 {
            let position = nalgebra_to_f64(filter.known.estimate().mean[0]);
            sum += (position - world.state[0]).powi(2);
            count += 1.0;
        }
    }
    f64::sqrt(sum / count)
}

fn typical(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut count) = (0.0, 0.0);
    for value in values {
        sum += value * value;
        count += 1.0;
    }
    f64::sqrt(sum / count)
}

#[test]
fn it_finds_four_kinds_of_noise_from_a_bad_guess() {
    fn check<T: Real>() {
        for wrong in [0.1, 1.0, 10.0, 100.0] {
            let mut all = vec![];
            for seed in 1..=10 {
                let mut filter = Filter::<T>::new(wrong);
                run(&mut World::new(seed), &mut filter, 2000);
                all.push(filter.off(&TRUTH));
            }
            for source in 0..4 {
                let off = typical(all.iter().map(|off| off[source].ln()));
                assert!(off < 0.25, "{wrong}, source {source}: off by {off}");
            }
        }
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn then_the_filter_is_as_good_as_one_that_knew() {
    let mean = |wrong: f64, learns: bool| {
        let errors = (1..=20).map(|seed| {
            // One sensor is worse than stated, and the other one is better.
            let mut filter = Filter::<f32>::new(1.0);
            filter.stated[1] *= wrong;
            filter.stated[2] /= wrong;
            filter.learns = learns;
            run(&mut World::new(seed), &mut filter, 2000)
        });
        typical(errors)
    };
    let best = mean(1.0, false);
    let (fixed, learned) = (mean(10.0, false), mean(10.0, true));
    println!("{best} {fixed} {learned}");
    assert!(
        fixed > 1.8 * best,
        "the guess has to matter: {fixed} {best}"
    );
    assert!(learned < 1.05 * best, "{learned} {best}");
}

#[test]
fn it_says_how_sure_it_is() {
    let mut squares = vec![];
    for seed in 1..=40 {
        let mut filter = Filter::<f64>::new(1.0);
        filter.learner = NoiseLearner::new([10.0; 4]).with_memory(1e6);
        run(&mut World::new(seed), &mut filter, 3000);
        for (source, off) in filter.off(&TRUTH).into_iter().enumerate() {
            squares.push(off.ln() / filter.learner.doubt(source).ln());
        }
    }
    let ratio = typical(squares.into_iter());
    // It forgets the first readings on purpose, so it is a bit less exact than it could be.
    assert!((0.7..1.4).contains(&ratio), "{ratio}");
}

#[test]
fn it_follows_when_the_noise_changes() {
    let mut world = World::new(5);
    let mut filter = Filter::<f32>::new(1.0);
    run(&mut world, &mut filter, 2000);
    world.truth[1] *= 6.0;
    run(&mut world, &mut filter, 900);
    let off = filter.off(&world.truth);
    assert!((0.7..1.3).contains(&off[1]), "{off:?}");
    // The others are what they were.
    assert!(off.iter().all(|off| (0.6..1.6).contains(off)), "{off:?}");
}

#[test]
fn glitches_do_not_make_a_sensor_look_bad() {
    let mut world = World::new(9);
    let mut filter = Filter::<f64>::new(1.0);
    for i in 0..3000 {
        world.step();
        filter.step();
        let glitch = if i % 150 == 0 { 100.0 } else { 0.0 };
        let reading = world.read(i % 3) + glitch;
        // A gate keeps them away from the state.
        let accepted = filter.read(i % 3, reading, Some(6.0));
        assert!(i < 300 || accepted == (glitch == 0.0), "{i}");
    }
    let off = filter.off(&TRUTH);
    assert!(off.iter().all(|off| (0.6..1.6).contains(off)), "{off:?}");
}

#[test]
fn a_gate_does_not_lock_out_a_sensor_that_is_worse_than_stated() {
    let mut world = World::new(11);
    let mut filter = Filter::<f64>::new(1.0);
    filter.stated[1] /= 30.0;
    filter.stated[0] /= 30.0;
    let mut accepted = 0;
    for i in 0..1500 {
        world.step();
        filter.step();
        let reading = world.read(i % 3);
        accepted += usize::from(filter.read(i % 3, reading, Some(4.0)) && i >= 1000);
    }
    assert!(accepted > 480, "{accepted}");
}

#[test]
fn what_no_reading_shows_stays_as_it_was_stated() {
    let mut learner = NoiseLearner::<f64, 1, 3>::new([10.0, 10.0, 1.0]);
    let mut known = RootEstimate::new(Estimate::new(Vector1::new(0.0), Matrix1::new(1.0)));
    let mut rng = Rng(77);
    for _ in 0..1000 {
        // Source 1 never does anything, and nobody doubts source 2, although it is wrong.
        let reading = Vector1::new(3.0 * rng.normal());
        let noise = Matrix1::new(learner.scale(0).powi(2));
        let certain = Matrix1::new(1e-6);
        let off = reading - known.estimate().mean;
        let one = Matrix1::new(1.0);
        let noises = [(0, noise), (2, certain)];
        known = learner.correct(&known, None, off, one, &noises).known;
    }
    assert!((learner.scale(0) - 3.0).abs() < 0.3);
    assert!((learner.scale(1) - 1.0).abs() < 1e-12);
    assert!((learner.doubt(1) - 10.0).abs() < 0.01);
    assert!((learner.scale(2) - 1.0).abs() < 1e-3);
}

#[test]
fn nonsense_changes_nothing() {
    let mut world = World::new(3);
    let mut filter = Filter::<f32>::new(1.0);
    run(&mut world, &mut filter, 400);
    let (known, learner) = (filter.known, filter.learner.clone());
    assert!(!filter.read(0, f64::NAN, None));
    assert!(!filter.read(0, f64::INFINITY, None));
    assert_eq!(filter.known, known);
    assert_eq!(filter.learner, learner);
}

#[test]
#[should_panic(expected = "a factor of at least 1")]
fn a_doubt_is_a_factor() {
    let _ = NoiseLearner::<f32, 1, 1>::new([0.1]);
}

#[test]
fn a_bad_guess_does_not_leave_it_sure_of_something_wrong() {
    // Something that never changes. All readings count the same, so it is known to `sigma / sqrt(readings)`.
    let mut ratios = vec![];
    for seed in 1..=60 {
        let mut rng = Rng(seed * 7_368_787);
        let mut learner = NoiseLearner::<f32, 1, 1>::new([10.0]);
        let mut known = RootEstimate::new(Estimate::new(Vector1::new(0.0), Matrix1::new(1e4)));
        for _ in 0..60 {
            // It is off by 1 and not by 0.05.
            let noise = Matrix1::new((0.05 * learner.scale(0)).powi(2));
            let off = Vector1::new(rng.normal() as f32) - known.estimate().mean;
            let learned = learner.correct(&known, None, off, Matrix1::new(1.0), &[(0, noise)]);
            known = learned.known;
        }
        ratios.push(f64::from(
            known.estimate().mean[0] / known.estimate().sigma(0),
        ));
    }
    let ratio = typical(ratios.into_iter());
    assert!((0.5..1.6).contains(&ratio), "{ratio}");
}

#[test]
fn it_learns_nothing_from_what_it_should_not() {
    // A second sensor that is off by 2 all the time, and claims so. The first one has a noise of 0.5.
    let mut world = World::new(21);
    let mut filter = Filter::<f64>::new(1.0);
    for i in 0..3000 {
        world.step();
        filter.step();
        let reading = world.read(0);
        filter.read(0, reading, None);
        if i % 2 == 0 {
            let jacobian = RowVector2::new(1.0, 0.0);
            let residual =
                Vector1::new(world.state[0] + 2.0) - jacobian * filter.known.estimate().mean;
            let before = filter.learner.clone();
            let learner = &mut filter.learner;
            let noise = Matrix1::new(4.0);
            filter.known = learner
                .correct_only(&filter.known, None, residual, jacobian, noise)
                .known;
            for source in 0..4 {
                let same = (filter.learner.scale(source) - before.scale(source)).abs();
                assert!(same < 1e-15);
            }
        }
    }
    let off = filter.off(&TRUTH);
    assert!((0.8..1.2).contains(&off[1]), "{off:?}");
}

#[test]
fn a_correction_without_learning_is_a_usual_one() {
    use skeg::kalman::{Offset, Prediction};
    let mut filter = Filter::<f64>::new(1.0);
    run(&mut World::new(4), &mut filter, 100);
    let (residual, jacobian) = (Vector1::new(0.7), RowVector2::new(0.4, -1.0));
    let noise = Matrix1::new(0.3);
    let usual = Prediction::from_root(&filter.known)
        .correct(residual, jacobian, noise, &mut Offset::default())
        .known();
    let known = filter.known;
    let learned = filter
        .learner
        .correct_only(&known, None, residual, jacobian, noise);
    assert_eq!(learned.known, usual);
}

#[test]
fn it_only_blames_what_it_may() {
    // The second sensor is off by as much as it says, but in the same way for about a second. The first one is there for every fifth step. One filter may learn about everything from the second, the
    // other only about this sensor.
    const SECOND: usize = 2;
    for seed in 33..38 {
        let (mut world, mut rng) = (World::new(seed), Rng(seed + 44));
        let (mut careful, mut trusting) = (Filter::<f64>::new(1.0), Filter::<f64>::new(1.0));
        let (mut lasting, mut squares) = (0.0, [0.0; 2]);
        for i in 0..6000 {
            world.step();
            let first = world.read(0);
            lasting = 0.9 * lasting + TRUTH[SECOND] * 0.19_f64.sqrt() * rng.normal();
            let second = world.state[0] + lasting;
            for filter in [&mut careful, &mut trusting] {
                filter.step();
                if i % 5 == 0 {
                    filter.read(0, first, None);
                }
            }
            trusting.read(1, second, None);

            let jacobian = RowVector2::new(1.0, 0.0);
            let residual = Vector1::new(second) - jacobian * careful.known.estimate().mean;
            let noises = [(SECOND, Matrix1::new(careful.variance(SECOND)))];
            let before = careful.learner.clone();
            let (known, about) = (careful.known, &[SECOND]);
            careful.known = careful
                .learner
                .correct_about(&known, None, residual, jacobian, &noises, about)
                .known;
            for source in [0, 1, 3] {
                let same = careful.learner.scale(source) - before.scale(source);
                assert!(same.abs() < 1e-15);
            }
            for (square, filter) in squares.iter_mut().zip([&careful, &trusting]) {
                *square += (filter.known.estimate().mean[0] - world.state[0]).powi(2);
            }
        }
        let (off, off_trusting) = (careful.off(&TRUTH), trusting.off(&TRUTH));
        println!("{off:?} {off_trusting:?} {squares:?}");
        assert!(off[0] < 2.0 && off_trusting[0] > 10.0);
        // The position is off by half as much.
        assert!(squares[0] < 0.25 * squares[1]);
    }
}

#[test]
fn about_everything_is_the_usual_correction() {
    let mut filter = Filter::<f64>::new(3.0);
    run(&mut World::new(4), &mut filter, 100);
    let (residual, jacobian) = (Vector1::new(0.7), RowVector2::new(0.4, -1.0));
    let noises = [(1, Matrix1::new(0.3))];
    let known = filter.known;
    let (mut usual, mut about) = (filter.learner.clone(), filter.learner);
    let one = usual.correct(&known, None, residual, jacobian, &noises);
    let other = about.correct_about(&known, None, residual, jacobian, &noises, &[3, 0, 2, 1]);
    assert_eq!(one.known, other.known);
    assert_eq!(usual, about);
}

/// A temperature that wanders, and two thermometers that scatter by 0.2 and 5 degrees. A filter follows them the way
/// that the example of [`skeg::learn`] does it.
struct Thermometers {
    /// The standard deviations that the learner starts with, for the motion and both sensors.
    guess: [f32; 3],
    gate: Option<f32>,
    /// That of [`Health`].
    window: usize,
    /// The step at which the better sensor freezes.
    freezes: usize,
    /// One in so many readings is 50 degrees too high.
    glitches: usize,
}

/// As the example is written: everything is guessed as 1, give or take a factor of 10.
const EXAMPLE: Thermometers = Thermometers {
    guess: [0.1, 1.0, 1.0],
    gate: Some(4.0),
    window: 50,
    freezes: usize::MAX,
    glitches: usize::MAX,
};

impl Thermometers {
    /// Runs for 9000 readings of 0.1 s. Gives the step at which each sensor was called quiet, and the squared error from
    /// step `from` on in units of what the filter claims, which is 1 if the claim is right.
    fn run(&self, seed: u64, from: usize) -> ([Option<usize>; 2], f64) {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut learner = NoiseLearner::<f32, 1, 3>::new([10.0; 3]);
        let mut health = Health::<f32, 2>::new(self.window, 4.0);
        let mut known = RootEstimate::new(Estimate::new(Vector1::new(20.0), Matrix1::new(100.0)));
        let (mut truth, mut frozen, mut quiet) = (20.0_f64, None, [None; 2]);
        let (mut sum, mut count) = (0.0, 0.0);
        for i in 0..9000 {
            truth += f64::sqrt(0.01 * 0.1) * rng.normal();
            let density = (self.guess[0] * learner.scale(0)).powi(2);
            let step = LinearMotion::random_walk(density).step(&known.estimate().mean, 0.1);
            known = known.moved(&step);
            learner.moved(&step.transition, &[(0, step.noise)]);

            let sensor = i % 2;
            let mut reading = truth + [0.2, 5.0][sensor] * rng.normal();
            if sensor == 0 && i >= self.freezes {
                reading = *frozen.get_or_insert(reading);
            } else if i % self.glitches == self.glitches / 2 {
                reading += 50.0;
            }
            // Nobody listens to a sensor that was called quiet.
            if quiet[sensor].is_none() {
                let source = 1 + sensor;
                let noise = Matrix1::new((self.guess[source] * learner.scale(source)).powi(2));
                let off = Vector1::new(reading as f32) - known.estimate().mean;
                let noises = [(source, noise)];
                let learned = learner.correct(&known, self.gate, off, Matrix1::new(1.0), &noises);
                known = learned.known;
                let verdict = Verdict {
                    sensor,
                    ..learned.verdict
                };
                if learner.doubt(source) < 1.2
                    && let Some(report) = health.judge(&verdict)
                    && report.status == Condition::Quiet
                {
                    quiet[sensor] = Some(i);
                }
            }
            if i >= from {
                let estimate = known.estimate();
                sum += (f64::from(estimate.mean[0]) - truth).powi(2)
                    / f64::from(estimate.covariance[(0, 0)]);
                count += 1.0;
            }
        }
        (quiet, sum / count)
    }
}

#[test]
fn a_sensor_that_freezes_is_noticed_and_the_filter_stays_honest() {
    for guess in [EXAMPLE.guess, [0.1, 0.2, 5.0]] {
        for window in [50, 200] {
            let world = Thermometers {
                guess,
                window,
                freezes: 3000,
                ..EXAMPLE
            };
            for seed in 1..=20 {
                let (quiet, error) = world.run(seed, 8000);
                // Not before it froze, and within two windows after. The sensor reports every second step.
                let in_time = 3000..=3000 + 4 * window;
                assert!(
                    quiet[0].is_some_and(|i| in_time.contains(&i)) && quiet[1].is_none(),
                    "{window} {seed}: {quiet:?}"
                );
                // Within two of its standard deviations, on average.
                assert!(error < 4.0, "{window} {seed}: {error}");
            }
        }
    }
}

#[test]
fn with_a_gate_a_few_glitches_spoil_nothing() {
    // An odd number, so that both sensors have some.
    let world = Thermometers {
        glitches: 201,
        ..EXAMPLE
    };
    for seed in 1..=20 {
        let (quiet, error) = world.run(seed, 1000);
        assert_eq!(quiet, [None; 2], "{seed}");
        assert!(error < 2.0, "{seed}: {error}");
    }
}
