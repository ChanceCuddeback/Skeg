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
