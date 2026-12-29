//! Numbers that arrive while a program runs, such as gains over a cable, must not stop it.

use skeg::{
    Controller, Elapsed, Invalid,
    pid::{Gains, Pid, Tracking},
};

/// What no gain and no time can be.
const NONSENSE: [f32; 3] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];

const GOOD: Gains<f32> = Gains {
    proportional: 2.0,
    integral: 0.5,
    derivative: 0.1,
};

#[test]
fn a_pid_refuses_gains_and_limits_that_make_no_sense() {
    assert_eq!(Pid::try_new(GOOD, 0.0, 1.0), Ok(Pid::new(GOOD, 0.0, 1.0)));
    // An actuator without a limit is fine.
    assert!(Pid::try_new(GOOD, 0.0, f32::INFINITY).is_ok());
    for (low, high) in [(1.0, 0.0), (1.0, 1.0), (f32::NAN, 1.0), (0.0, f32::NAN)] {
        assert_eq!(Pid::try_new(GOOD, low, high), Err(Invalid::Range));
    }
    let mut pid = Pid::new(GOOD, 0.0, 10.0);
    let input = Tracking {
        target: 1.0,
        measured: 0.0,
    };
    pid.step(&input, Elapsed::seconds(0.1)).unwrap();
    let before = pid;
    for bad in NONSENSE {
        for gains in [
            Gains {
                proportional: bad,
                ..GOOD
            },
            Gains {
                integral: bad,
                ..GOOD
            },
            Gains {
                derivative: bad,
                ..GOOD
            },
        ] {
            assert_eq!(Pid::try_new(gains, 0.0, 1.0), Err(Invalid::Gain));
            // It goes on with those that it had.
            assert_eq!(pid.try_set_gains(gains), Err(Invalid::Gain));
            assert_eq!(pid, before);
        }
        assert_eq!(pid.try_with_smoothing(bad), Err(Invalid::Time));
    }
    assert_eq!(pid.try_with_smoothing(-0.1), Err(Invalid::Time));
    assert_eq!(pid.try_with_smoothing(0.1), Ok(pid.with_smoothing(0.1)));
    let other = Gains {
        integral: 1.0,
        ..GOOD
    };
    assert_eq!(pid.try_set_gains(other), Ok(()));
    assert_eq!(pid.gains(), &other);
}

#[cfg(feature = "nalgebra")]
mod with_matrices {
    use skeg::{
        Invalid,
        feedback::StateFeedback,
        filter::{Band, butterworth, try_butterworth},
        health::Health,
        nalgebra::{RowVector2, Vector1, Vector2},
        optimize::{
            Mpc, Number, Task,
            sets::{Range, Set},
        },
        real::Real,
        seek::{ExtremumSeeker, Wiggle},
    };

    use super::NONSENSE;

    #[test]
    fn a_feedback_refuses_a_limit_that_is_none() {
        let feedback = StateFeedback::new(RowVector2::new(1.0_f32, 2.0));
        for bad in [f32::NAN, f32::NEG_INFINITY, 0.0, -1.0] {
            assert_eq!(feedback.try_with_limit(bad), Err(Invalid::Limit));
        }
        for good in [0.5, f32::INFINITY] {
            assert_eq!(feedback.try_with_limit(good), Ok(feedback.with_limit(good)));
        }
    }

    #[test]
    fn a_filter_refuses_frequencies_that_do_not_fit() {
        let good = try_butterworth::<f32, 2>(Band::Low, 10.0, 100.0);
        assert_eq!(good, Ok(butterworth(Band::Low, 10.0, 100.0)));
        for (cutoff, rate) in [(0.0, 100.0), (-1.0, 100.0), (50.0, 100.0), (10.0, -100.0)] {
            let filter = try_butterworth::<f32, 2>(Band::High, cutoff, rate);
            assert_eq!(filter, Err(Invalid::Cutoff), "{cutoff} {rate}");
        }
        for bad in NONSENSE {
            for (cutoff, rate) in [(bad, 100.0), (10.0, bad)] {
                let filter = try_butterworth::<f32, 2>(Band::Low, cutoff, rate);
                assert_eq!(filter, Err(Invalid::Cutoff), "{cutoff} {rate}");
            }
        }
    }

    #[test]
    fn a_seeker_refuses_what_leads_nowhere() {
        let wiggle = |amplitude: f32, hertz: f32| Wiggle { amplitude, hertz };
        let seeker = |wiggle, gain: f32| ExtremumSeeker::try_new(wiggle, gain, 0.0, 1.0);
        let good = wiggle(0.1, 10.0);
        // A negative gain looks for the lowest score.
        for gain in [2.0, -2.0] {
            let same = ExtremumSeeker::new(good, gain, 0.0, 1.0);
            assert_eq!(seeker(good, gain), Ok(same));
        }
        for bad in NONSENSE.into_iter().chain([0.0, -1.0]) {
            assert_eq!(seeker(wiggle(bad, 10.0), 2.0), Err(Invalid::Wiggle));
            assert_eq!(seeker(wiggle(0.1, bad), 2.0), Err(Invalid::Wiggle));
        }
        for bad in NONSENSE {
            assert_eq!(seeker(good, bad), Err(Invalid::Gain));
        }
        for (low, high) in [(1.0, 0.0), (1.0, 1.0), (f32::NAN, 1.0), (0.0, f32::NAN)] {
            let seeker = ExtremumSeeker::try_new(good, 2.0, low, high);
            assert_eq!(seeker, Err(Invalid::Range));
        }
    }

    #[test]
    fn a_health_check_refuses_to_see_nothing() {
        assert!(Health::<f32, 2>::try_new(50, 4.0).is_ok());
        for window in [0, 1] {
            let health = Health::<f32, 2>::try_new(window, 4.0);
            assert_eq!(health.err(), Some(Invalid::Window));
        }
        // With NaN, it would call every sensor healthy forever.
        for bad in NONSENSE.into_iter().chain([0.0, -1.0]) {
            let health = Health::<f32, 2>::try_new(50, bad);
            assert_eq!(health.err(), Some(Invalid::Limit), "{bad}");
        }
    }

    /// Something that moves by its input.
    struct Slide;

    impl<S: Real> Task<S, 1, 1> for Slide {
        fn next<T: Number<S>>(&self, x: &Vector1<T>, u: &Vector1<T>) -> Vector1<T> {
            x + u
        }
        fn cost<T: Number<S>>(&self, _: usize, x: &Vector1<T>, u: &Vector1<T>) -> T {
            x[0].squared() + u[0].squared()
        }
        fn final_cost<T: Number<S>>(&self, x: &Vector1<T>) -> T {
            x[0].squared()
        }
        fn allowed(&self) -> impl Set<S, 1> {
            Range::within(S::one())
        }
    }

    #[test]
    fn a_planner_refuses_steps_without_time() {
        assert!(Mpc::<f32, _, 1, 1, 5>::try_new(Slide, 0.1).is_ok());
        for bad in NONSENSE.into_iter().chain([0.0, -0.1]) {
            let mpc = Mpc::<f32, _, 1, 1, 5>::try_new(Slide, bad);
            assert_eq!(mpc.err(), Some(Invalid::Time), "{bad}");
        }
    }

    #[test]
    fn it_says_what_was_wrong() {
        let feedback = StateFeedback::new(RowVector2::new(1.0_f32, 2.0));
        let error = feedback.try_with_limit(0.0).unwrap_err();
        assert_eq!(error.to_string(), "a limit must be above 0");
        assert!(feedback.command(&Vector2::zeros()).is_some());
    }
}
