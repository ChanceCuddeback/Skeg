//! Tunes a gain by trying, on a cart that somebody pushes at random. What each gain costs on average is
//! known exactly: see `py/underactuated/policy_search_reference.py`.
#![cfg(feature = "nalgebra")]

mod common;

use common::Rng;
use skeg::{
    Controller, Elapsed,
    feedback::StateFeedback,
    nalgebra::{RowVector2, SVector, Vector1, Vector2},
    tune::Tuner,
};

/// The only line with this name.
fn answer<const N: usize>(name: &str) -> SVector<f64, N> {
    let values = include_str!("reference/tune.txt")
        .lines()
        .find_map(|line| line.strip_prefix(name)?.strip_prefix(" = "))
        .unwrap();
    SVector::from_iterator(values.split(' ').map(|value| value.parse().unwrap()))
}

const DT: f64 = 0.1;
/// The scatter of the acceleration that nobody ordered.
const PUSH: f64 = 0.3;

/// What a trial of 6 s costs. `push` is the scatter of the acceleration that nobody ordered.
fn trial(gain: &Vector2<f64>, push: f64, rng: &mut Rng) -> f64 {
    let mut feedback = StateFeedback::new(RowVector2::new(gain[0], gain[1]));
    let (mut state, mut cost) = (Vector2::new(1.0, 0.0), 0.0);
    for _ in 0..60 {
        let command = feedback.step(&state, Elapsed::seconds(DT)).unwrap()[0];
        cost += DT * (state[0].powi(2) + 0.1 * state[1].powi(2) + 0.2 * command.powi(2));
        let pushed = command + push * rng.normal();
        state += Vector2::new(state[1] * DT + pushed * DT * DT / 2.0, pushed * DT);
    }
    cost
}

/// The mean of a trial is the exact one, so this is the same problem as in Python.
#[test]
fn trials_cost_what_the_theory_says() {
    let mut rng = Rng(5);
    for (gain, cost) in [("first", "first_cost"), ("best", "best_cost")] {
        let (gain, expected) = (answer::<2>(gain), answer::<1>(cost)[0]);
        let costs = [(); 4000].map(|()| trial(&gain, PUSH, &mut rng));
        let mean = costs.iter().sum::<f64>() / 4000.0;
        let scatter = (costs.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / 4000.0).sqrt();
        println!("{mean} {expected} ± {scatter}");
        assert!((mean - expected).abs() < 4.0 * scatter / 4000_f64.sqrt());
    }
}

/// From gains that cost 49 % more than the best ones to within 1 %, although a single trial scatters by 17 % of the
/// cost at first and by 4 % at the end. The gains themselves are less exact, because the cost is flat there: 10 % off
/// cost 0.5 %.
#[test]
fn it_finds_the_best_gain_from_noisy_trials() {
    let (first, best) = (answer::<2>("first"), answer::<2>("best"));
    let lowest = answer::<1>("best_cost")[0];
    for seed in 0..5 {
        let mut rng = Rng(100 + u64::from(seed));
        let mut tuner = Tuner::new(first.cast::<f32>(), Vector2::new(0.1, 0.1), 2.0)
            .within(Vector2::repeat(0.2), Vector2::repeat(4.0))
            .with_seed(seed);
        for _ in 0..3000 {
            let gain = tuner.trial();
            assert!(gain.iter().all(|gain| (0.2..=4.0).contains(gain)));
            tuner.learn(trial(&gain.cast(), PUSH, &mut rng) as f32);
        }
        let found = tuner.best().cast::<f64>();
        // Without pushes, the cost has no noise. They add about the same for all good gains.
        let more = trial(&found, 0.0, &mut rng) / trial(&best, 0.0, &mut rng) - 1.0;
        let off = (found - best).norm() / best.norm();
        println!(
            "{found:?}: {more:.4} more, gain {off:.3} off, {:?}",
            tuner.usual_cost()
        );
        assert!(more < 0.01, "{found} {best}");
        assert!(off < 0.2, "{found} {best}");
        assert!((f64::from(tuner.usual_cost().unwrap()) - lowest).abs() < 0.05);
        assert_eq!(tuner.trials(), 3000);
    }
}

/// Two numbers of a trial are enough to work out the next step by hand.
#[test]
fn a_step_is_that_of_weight_perturbation() {
    let (start, size) = (Vector2::new(1.0_f64, -2.0), Vector2::new(0.5, 0.1));
    let mut tuner = Tuner::new(start, size, 0.25).with_memory(5.0);
    assert_eq!(tuner.trial(), start);
    assert_eq!(tuner.usual_cost(), None);
    let second = tuner.learn(3.0).unwrap();
    assert_eq!((tuner.best(), tuner.usual_cost()), (start, Some(3.0)));
    // Each number moved by its size, up or down.
    let change = second - start;
    assert!((change.abs() - size).amax() < 1e-12);

    // It cost 2 less than usual, so go half of the change that way.
    let third = tuner.learn(1.0).unwrap();
    let best = start + change * 0.5;
    assert!((tuner.best() - best).amax() < 1e-12);
    assert!((tuner.usual_cost().unwrap() - 2.6).abs() < 1e-12);

    // A disaster counts as 4 more than usual, which moves it by one size. The average barely notices.
    let change = third - best;
    tuner.learn(1e9).unwrap();
    assert!((tuner.best() - (best - change)).amax() < 1e-12);
    assert!((tuner.usual_cost().unwrap() - 3.4).abs() < 1e-12);
}

#[test]
fn a_rate_of_zero_only_looks() {
    let mut tuner = Tuner::new(Vector1::new(1.0), Vector1::new(0.1), 0.0);
    for cost in [1.0, 5.0, -3.0, 1e6] {
        tuner.learn(cost).unwrap();
        assert_eq!(tuner.best(), Vector1::new(1.0));
    }
}

#[test]
fn nonsense_changes_nothing() {
    let mut tuner = Tuner::new(Vector2::new(1.0_f32, 1.0), Vector2::repeat(0.1), 1.0);
    tuner.learn(1.0).unwrap();
    let (state, trial) = (tuner.state(), tuner.trial());
    for cost in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(tuner.learn(cost), None);
        assert_eq!(tuner.step(&cost, Elapsed::START), None);
    }
    assert_eq!(tuner.step(&1.0, Elapsed::seconds(f32::NAN)), None);
    assert_eq!((tuner.state(), tuner.trial()), (state, trial));
    // The largest cost there is does not break it.
    tuner.learn(f32::MAX).unwrap();
    tuner.learn(f32::MIN).unwrap();
    assert!(tuner.best().iter().all(|x| x.is_finite()));
    assert!(tuner.usual_cost().unwrap().is_finite());

    // With a rate of 0, nothing limits what goes into the average. It must stay a number.
    let mut watching = Tuner::new(Vector1::new(1.0_f32), Vector1::new(0.1), 0.0);
    for cost in [f32::MAX, f32::MIN, f32::MIN, f32::MAX, 1.0] {
        watching.learn(cost);
        assert!(watching.best()[0].is_finite());
        assert!(watching.usual_cost().unwrap().is_finite());
    }
}

/// However wild the costs are, no trial leaves the limits, not even by a digit.
#[test]
fn no_trial_leaves_the_limits() {
    let (low, high) = (Vector2::new(0.1_f32, -3.0), Vector2::new(0.8, 1e-3));
    let mut tuner =
        Tuner::new(Vector2::new(9.0, -1.0), Vector2::new(0.3, 0.01), 0.7).within(low, high);
    let mut rng = Rng(8);
    for _ in 0..10_000 {
        let trial = tuner.trial();
        assert!(trial >= low && trial <= high, "{trial}");
        tuner.learn((rng.normal() * 100.0) as f32).unwrap();
    }

    // Also with limits that are narrower than when it was saved.
    let mut other = Tuner::new(Vector2::new(0.4, -1.0), Vector2::new(0.1, 0.01), 0.7)
        .within(Vector2::new(0.2, -1.1), Vector2::new(0.6, -0.9));
    other.restore(tuner.state());
    assert!((other.trial() - Vector2::new(0.4, -1.0)).abs() <= Vector2::new(0.20001, 0.10001));
}

/// After a power cut, it goes on as if nothing had happened.
#[test]
fn it_goes_on_from_a_saved_state() {
    let new = || {
        Tuner::new(Vector2::new(1.0_f32, 1.0), Vector2::repeat(0.1), 1.0)
            .within(Vector2::zeros(), Vector2::repeat(3.0))
    };
    let cost = |x: &Vector2<f32>| (x - Vector2::new(2.0, 0.5)).norm_squared();
    let mut tuner = new();
    for _ in 0..50 {
        tuner.learn(cost(&tuner.trial())).unwrap();
    }
    let mut resumed = new();
    resumed.restore(tuner.state());
    for _ in 0..50 {
        let next = tuner.learn(cost(&tuner.trial()));
        assert_eq!(resumed.learn(cost(&resumed.trial())), next);
    }
    assert_eq!(resumed.state(), tuner.state());
}

#[test]
#[should_panic = "room for a change"]
fn limits_that_are_too_close_are_refused() {
    let _ = Tuner::new(Vector1::new(1.0), Vector1::new(0.6), 1.0)
        .within(Vector1::new(0.5), Vector1::new(1.5));
}

#[cfg(feature = "serde")]
#[test]
fn a_saved_state_survives_and_a_damaged_one_is_refused() {
    use skeg::tune::TunerState;

    let mut tuner = Tuner::new(Vector2::new(1.0_f32, 1.0), Vector2::repeat(0.1), 1.0);
    tuner.learn(1.0).unwrap();
    tuner.learn(2.0).unwrap();
    let state = tuner.state();
    let mut space = [0; 64];
    let bytes = postcard::to_slice(&state, &mut space).unwrap();
    assert_eq!(postcard::from_bytes(bytes), Ok(state));
    // After the number of the format comes the first of the best ones.
    bytes[1..5].copy_from_slice(&f32::NAN.to_le_bytes());
    let damaged: TunerState<f32, 2> = postcard::from_bytes(bytes).unwrap();
    tuner.restore(damaged);
    assert_eq!(tuner.state(), state);
}
