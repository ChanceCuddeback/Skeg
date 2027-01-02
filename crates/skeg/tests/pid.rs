//! PID control against systems whose behavior follows from a formula.

use skeg::{
    Controller, Elapsed,
    pid::{Gains, Pid, Tracking},
};

fn gains(proportional: f64, integral: f64, derivative: f64) -> Gains<f64> {
    Gains {
        proportional,
        integral,
        derivative,
    }
}

fn at(target: f64, measured: f64) -> Tracking<f64> {
    Tracking { target, measured }
}

/// Runs a system with `dy/dt = (u - y) / tau + push` for `seconds`, in steps of 1 ms.
fn first_order(pid: &mut Pid<f64>, y: &mut f64, target: f64, push: f64, seconds: f64) -> f64 {
    let (dt, tau) = (1e-3, 0.5);
    let mut highest = *y;
    for _ in 0..(seconds / dt) as usize {
        let u = pid.step(&at(target, *y), Elapsed::seconds(dt)).unwrap();
        *y += ((u - *y) / tau + push) * dt;
        highest = highest.max(*y);
    }
    highest
}

#[test]
fn proportional_control_leaves_the_error_that_the_formula_says() {
    // At rest, u = y and u = kp (r - y), so y = r kp / (1 + kp).
    let mut pid = Pid::new(gains(4.0, 0.0, 0.0), -100.0, 100.0);
    let mut y = 0.0;
    first_order(&mut pid, &mut y, 10.0, 0.0, 10.0);
    assert!((y - 8.0).abs() < 1e-6, "{y}");
}

#[test]
fn the_integral_removes_the_error_in_spite_of_a_steady_push() {
    let mut pid = Pid::new(gains(4.0, 8.0, 0.0), -100.0, 100.0);
    let mut y = 0.0;
    first_order(&mut pid, &mut y, 10.0, 3.0, 20.0);
    assert!((y - 10.0).abs() < 1e-6, "{y}");
}

#[test]
fn a_limit_does_not_cause_a_long_overshoot() {
    // The actuator can only just reach the target, so it is at its limit for a long time.
    let mut pid = Pid::new(gains(2.0, 4.0, 0.0), 0.0, 10.5);
    let mut y = 0.0;
    let highest = first_order(&mut pid, &mut y, 10.0, 0.0, 10.0);
    assert!(highest < 10.3, "{highest}");
    // It leaves the limit at once when the target drops, instead of working off an integral first.
    let u = pid.step(&at(5.0, y), Elapsed::seconds(1e-3)).unwrap();
    assert!(u < 5.0, "{u}");
}

#[test]
fn the_output_never_leaves_its_limits() {
    let mut pid = Pid::new(gains(50.0, 100.0, 5.0), -1.0, 2.0);
    for i in 0..1000 {
        let measured = f64::from(i * 7919 % 101) - 50.0;
        let u = pid
            .step(&at(0.0, measured), Elapsed::seconds(0.01))
            .unwrap();
        assert!((-1.0..=2.0).contains(&u), "{u}");
    }
}

#[test]
fn a_new_target_does_not_kick_through_the_derivative() {
    let mut pid = Pid::new(gains(1.0, 0.0, 100.0), -1e6, 1e6);
    pid.step(&at(0.0, 3.0), Elapsed::seconds(0.0));
    let u = pid.step(&at(50.0, 3.0), Elapsed::seconds(0.001)).unwrap();
    assert!((u - 47.0).abs() < 1e-9, "{u}");
}

#[test]
fn the_derivative_brakes_as_the_measurement_rises() {
    let mut pid = Pid::new(gains(0.0, 0.0, 2.0), -1e6, 1e6);
    pid.step(&at(0.0, 0.0), Elapsed::seconds(0.0));
    // 3 per second.
    let u = pid.step(&at(0.0, 0.3), Elapsed::seconds(0.1)).unwrap();
    assert!((u + 6.0).abs() < 1e-9, "{u}");
}

#[test]
fn the_first_reading_causes_no_derivative() {
    let mut pid = Pid::new(gains(0.0, 0.0, 2.0), -1e6, 1e6);
    assert_eq!(pid.step(&at(0.0, 80.0), Elapsed::seconds(0.01)), Some(0.0));
}

#[test]
fn smoothing_follows_a_ramp_with_the_given_delay() {
    let tau = 0.1;
    let mut pid = Pid::new(gains(0.0, 0.0, 1.0), -1e6, 1e6).with_smoothing(tau);
    let dt = 1e-4;
    let mut u = 0.0;
    for i in 0..=1000 {
        let measured = f64::from(i) * dt;
        u = pid.step(&at(0.0, measured), Elapsed::seconds(dt)).unwrap();
    }
    // After one time constant, 1 - 1/e of the slope.
    let expected = -(1.0 - (-1.0_f64).exp());
    assert!((u - expected).abs() < 1e-3, "{u}");
}

#[test]
fn a_new_integral_gain_does_not_make_the_output_jump() {
    let mut pid = Pid::new(gains(0.0, 1.0, 0.0), -100.0, 100.0);
    for _ in 0..100 {
        pid.step(&at(1.0, 0.0), Elapsed::seconds(0.1));
    }
    let before = pid.step(&at(1.0, 1.0), Elapsed::seconds(0.1)).unwrap();
    pid.set_gains(gains(0.0, 50.0, 0.0));
    let after = pid.step(&at(1.0, 1.0), Elapsed::seconds(0.1)).unwrap();
    assert!((before - 10.0).abs() < 1e-9 && (after - before).abs() < 1e-9);
}

#[test]
fn nonsense_gives_no_output_and_does_no_harm() {
    let mut pid = Pid::new(gains(1.0, 1.0, 1.0), -100.0, 100.0);
    pid.step(&at(1.0, 0.0), Elapsed::seconds(0.1));
    let before = pid.state();
    for (target, measured, dt) in [
        (1.0, f64::NAN, 0.1),
        (f64::INFINITY, 0.0, 0.1),
        (1.0, 0.0, -0.1),
        (1.0, 0.0, f64::NAN),
        // The error itself overflows.
        (f64::MAX, -f64::MAX, 0.1),
    ] {
        assert_eq!(pid.step(&at(target, measured), Elapsed::seconds(dt)), None);
        assert_eq!(pid.state(), before);
    }
    assert!(pid.step(&at(1.0, 0.5), Elapsed::seconds(0.1)).is_some());
}

#[test]
fn it_goes_on_from_a_saved_state() {
    let new = || Pid::new(gains(2.0, 3.0, 0.1), -100.0, 100.0).with_smoothing(0.02);
    let mut one = new();
    for i in 0..50 {
        one.step(&at(1.0, f64::from(i).sin()), Elapsed::seconds(0.01));
    }
    let mut other = new();
    other.restore(one.state());
    for i in 0..50 {
        let input = at(-1.0, f64::from(i).cos());
        let time = Elapsed::seconds(0.01);
        assert_eq!(one.step(&input, time), other.step(&input, time));
    }
}

#[test]
#[should_panic(expected = "limit")]
fn limits_in_the_wrong_order_are_refused() {
    let _ = Pid::new(gains(1.0, 0.0, 0.0), 1.0, -1.0);
}

#[test]
#[should_panic(expected = "finite")]
fn gains_that_are_not_finite_are_refused() {
    let _ = Pid::new(gains(f64::NAN, 0.0, 0.0), -1.0, 1.0);
}

/// Somebody steers by hand for ten seconds. Then the controller takes over where they left off.
#[test]
fn it_takes_over_from_a_person_without_a_jump() {
    let new = || Pid::new(gains(4.0, 8.0, 0.1), 0.0, 100.0).with_smoothing(0.02);
    let (mut told, mut not_told) = (new(), new());
    let (dt, tau, target) = (0.01, 0.5, 30.0);
    let time = Elapsed::seconds(dt);
    let (mut y, mut by_hand, mut change) = (0.0, 0.0, 0.0);
    for i in 0..1000 {
        by_hand = 25.0 + 10.0 * (0.01 * f64::from(i)).sin();
        assert!(told.follow(&at(target, y), by_hand, time));
        not_told.step(&at(target, y), time).unwrap();
        change = (by_hand - y) / tau * dt;
        y += change;
    }
    // What the integral calls for in this one step, and what the other parts make of the new reading.
    let first = told.step(&at(target, y), time).unwrap();
    let called_for = 8.0 * (target - y).abs() * dt + (4.0 + 0.1 / dt) * f64::abs(change);
    assert!((first - by_hand).abs() < called_for, "{first} {by_hand}");
    let jump = not_told.step(&at(target, y), time).unwrap() - by_hand;
    assert!(jump.abs() > 10.0 * called_for, "{jump} {called_for}");
    // From there, it gets to the target.
    first_order(&mut told, &mut y, target, 0.0, 10.0);
    assert!((y - target).abs() < 1e-3, "{y}");
}

/// With exact numbers: what it follows, and then one step of the integral.
#[test]
fn what_it_follows_is_where_it_goes_on() {
    let mut pid = Pid::new(gains(2.0, 4.0, 0.5), -100.0, 100.0);
    pid.set_feedforward(3.0);
    let time = Elapsed::seconds(0.25);
    assert!(pid.follow(&at(5.0, 1.0), 20.0, time));
    assert_eq!(pid.step(&at(5.0, 1.0), Elapsed::seconds(0.0)), Some(20.0));
    // The error is 4 for a quarter of a second.
    assert_eq!(pid.step(&at(5.0, 1.0), time), Some(24.0));
    // What is applied after a step, such as by an actuator that is slower than it was told.
    assert!(pid.follow(&at(5.0, 1.0), 21.0, Elapsed::seconds(0.0)));
    assert_eq!(pid.step(&at(5.0, 1.0), Elapsed::seconds(0.0)), Some(21.0));
}

/// It cannot go on beyond its own limits, and does not have to work that off later.
#[test]
fn it_follows_only_up_to_its_limits() {
    let mut pid = Pid::new(gains(1.0, 1.0, 0.0), 0.0, 10.0);
    let (rest, time) = (at(0.0, 0.0), Elapsed::seconds(0.0));
    assert!(pid.follow(&rest, 50.0, time));
    assert_eq!(pid.step(&rest, time), Some(10.0));
    assert_eq!(pid.step(&at(0.0, 1.0), time), Some(9.0));
}

/// Nothing would ever remove an offset from a controller without an integral, so it does not get one.
#[test]
fn without_an_integral_there_is_nothing_to_go_on_with() {
    let mut pid = Pid::new(gains(2.0, 0.0, 0.0), -10.0, 10.0);
    let time = Elapsed::seconds(0.1);
    assert!(pid.follow(&at(1.0, 0.0), 7.0, time));
    assert_eq!(pid.step(&at(1.0, 0.0), time), Some(2.0));
}

/// The command that holds the target is known, so there is no error to begin with.
#[test]
fn what_is_known_in_advance_needs_no_error() {
    let run = |known: f64| {
        let mut pid = Pid::new(gains(4.0, 8.0, 0.0), -100.0, 100.0);
        pid.set_feedforward(known);
        let (mut y, mut worst) = (10.0, 0.0_f64);
        for _ in 0..5000 {
            first_order(&mut pid, &mut y, 10.0, 3.0, 1e-3);
            worst = worst.max((y - 10.0).abs());
        }
        worst
    };
    // At rest, u = y - push tau.
    assert!(run(10.0 - 3.0 * 0.5) < 1e-9);
    assert!(run(0.0) > 1.0);
}

#[test]
fn what_is_known_counts_towards_the_limits() {
    let mut pid = Pid::new(gains(0.0, 1.0, 0.0), 0.0, 10.0);
    pid.set_feedforward(9.0);
    let input = at(1.0, 0.0);
    for _ in 0..100 {
        let u = pid.step(&input, Elapsed::seconds(0.5)).unwrap();
        assert!(u <= 10.0, "{u}");
    }
    // The integral has stopped at the limit, so it is over as soon as the error is.
    let u = pid.step(&at(0.0, 1.0), Elapsed::seconds(1.0)).unwrap();
    assert!(u < 9.6, "{u}");
}

#[test]
fn nonsense_is_not_followed() {
    let mut pid = Pid::new(gains(1.0, 1.0, 1.0), -100.0, 100.0);
    pid.step(&at(1.0, 0.0), Elapsed::seconds(0.1));
    let before = pid.state();
    for (measured, applied, dt) in [
        (f64::NAN, 1.0, 0.1),
        (0.0, f64::NAN, 0.1),
        (0.0, f64::INFINITY, 0.1),
        (0.0, 1.0, -0.1),
        (f64::MAX, 1.0, 1e-300),
    ] {
        assert!(!pid.follow(&at(-f64::MAX, measured), applied, Elapsed::seconds(dt)));
        assert_eq!(pid.state(), before);
    }
    pid.set_feedforward(f64::NAN);
    let input = at(1.0, 0.5);
    assert_eq!(pid.step(&input, Elapsed::seconds(0.1)), None);
    assert_eq!(pid.state(), before);
}

/// Another part can hold the output down while the integral builds up. It must not build up beyond what the output can be.
#[test]
fn the_integral_does_not_grow_beyond_what_the_output_can_be() {
    let mut pid = Pid::new(gains(0.0, 1.0, 5.0), 0.0, 10.0);
    // The measurement climbs to the target at 10 per second, for 20 s. The derivative part is -50 all the time.
    let dt = 0.01;
    for i in 0..2000 {
        let measured = -200.0 + 0.1 * f64::from(i);
        pid.step(&at(0.0, measured), Elapsed::seconds(dt)).unwrap();
    }
    // It has arrived, and there is no derivative part any more.
    pid.set_gains(gains(0.0, 1.0, 0.0));
    let u = pid.step(&at(0.0, 0.0), Elapsed::seconds(dt)).unwrap();
    assert!(u >= 10.0, "{u}");
    // A bit too far. The output has to come down at once, and not after an integral of 60 has been worked off.
    let u = pid.step(&at(0.0, 0.5), Elapsed::seconds(dt)).unwrap();
    assert!(u < 10.0, "{u}");
}
