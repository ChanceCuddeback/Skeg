//! Do the remaining findings hold in the real code, and does something that exists already help? Prints; asserts nothing.
use skeg::nalgebra::{Matrix1, Matrix2, SMatrix, Vector1, Vector2};
use skeg::optimize::{Mpc, Number, Task, ilqr::Ilqr, sets::{Range, Set}};
use skeg::pid::{Gains, Pid, Tracking};
use skeg::real::Real;
use skeg::safety::{Barriers, SafetyFilter, braking};
use skeg::{Controller, Elapsed, design::{self, Sampled}};

fn costs() {
    println!("== C1 design::lqr with costs that are not valid (docs: NoSolution)");
    let system = Sampled { transition: Matrix2::new(1.0, 0.1, 0.0, 1.0), input: Vector2::new(0.0, 0.1) };
    for (name, q) in [("diag(1, -0.5)", Matrix2::new(1.0, 0.0, 0.0, -0.5)), ("diag(1, -5)", Matrix2::new(1.0, 0.0, 0.0, -5.0)), ("not symmetric", Matrix2::new(1.0, 2.0, 0.0, 1.0)), ("fine", Matrix2::identity())] {
        println!("  error = {name:<14}: {:?}", design::lqr(&system, &q, &Matrix1::new(1.0)).map(|k| (k[0], k[1])));
    }
    let drift = Matrix2::new(1.0, 0.0, 0.0, -0.5);
    println!("  steady_kalman with drift = diag(1, -0.5): {:?}", design::steady_kalman(&system.transition, &skeg::nalgebra::RowVector2::new(1.0, 0.0), &drift, &Matrix1::new(1.0)).map(|s| (s.gain[0], s.gain[1])));
}

fn pid() {
    println!("== C2 Pid: output 0..10, the measurement climbs to the target at 10 per second for 100 s, with a strong derivative");
    let mut pid = Pid::new(Gains { proportional: 0.0_f64, integral: 1.0, derivative: 5.0 }, 0.0, 10.0);
    let (dt, mut measured) = (0.01, -1000.0);
    let mut low_steps = 0;
    for _ in 0..10_000 {
        let out = pid.step(&Tracking { target: 0.0, measured }, Elapsed::seconds(dt)).unwrap();
        if out <= 0.0 { low_steps += 1; }
        measured += 10.0 * dt;
    }
    println!("  at the target: output was at its lower limit for {low_steps} of 10000 steps; what it remembers: {:?}", pid.state());
    // Now it holds the target exactly. How long does the output stay at its upper limit?
    let mut pinned = 0;
    for _ in 0..2_000_000 {
        let out = pid.step(&Tracking { target: 0.0, measured: 0.0 }, Elapsed::seconds(dt)).unwrap();
        if out >= 10.0 { pinned += 1; } else { break; }
    }
    println!("  with the measurement on the target and the error 0 from then on: output stays at its upper limit for {pinned} steps ({} s)", pinned as f64 * dt);
    let mut overshoot = Pid::new(Gains { proportional: 0.0_f64, integral: 1.0, derivative: 5.0 }, 0.0, 10.0);
    let mut measured = -1000.0;
    for _ in 0..10_000 { overshoot.step(&Tracking { target: 0.0, measured }, Elapsed::seconds(dt)); measured += 10.0 * dt; }
    let mut steps = 0;
    // The same, but the measurement goes on past the target by 1 per second, so the error is negative and the integral shrinks.
    loop { measured += 1.0 * dt; let out = overshoot.step(&Tracking { target: 0.0, measured }, Elapsed::seconds(dt)).unwrap(); steps += 1; if out < 10.0 || steps > 2_000_000 { break; } }
    println!("  if it then overshoots by 1 more per second: at its upper limit for {steps} steps ({} s)", steps as f64 * dt);
}

#[derive(Clone, Copy)]
struct Cart;
impl<S: Real> Barriers<S, 2, 1, 1> for Cart {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let dt = T::constant(0.01);
        Vector2::new(x[0] + x[1] * dt + u[0] * dt * dt * T::constant(0.5), x[1] + u[0] * dt)
    }
    fn room<T: Number<S>>(&self, x: &Vector2<T>) -> Vector1<T> { Vector1::new(braking(T::one() - x[0], -x[1], T::constant(2.0))) }
}

fn late() {
    println!("== C3 SafetyFilter: its model steps 0.01 s, but each command really lasts longer. Pedal held, wall at 1 m, 60 s");
    for share in [0.1f32, 1.0] {
        for (name, margin) in [("no margin", 0.0f32), ("margin 0.001", 0.001), ("margin 0.01", 0.01)] {
            let mut line = format!("  share {share:<4} {name:<13}:");
            for hold in [1usize, 2, 3, 5, 10] {
                let filter = SafetyFilter::new(Cart, Range::within(2.0_f32)).with_shares(Vector1::new(share)).with_margin(Vector1::new(margin));
                let mut x = Vector2::<f32>::zeros();
                let mut worst = f32::MIN;
                for _ in 0..(6000 / hold) {
                    let Some(safe) = filter.check(&x, &Vector1::new(2.0)) else { break };
                    for _ in 0..hold { x = Barriers::<f32, 2, 1, 1>::next(&Cart, &x, &safe.input); worst = worst.max(x[0] - 1.0); }
                }
                line += &format!(" x{hold}: {:+.4} m |", worst);
            }
            println!("{line}");
        }
    }
}

#[derive(Clone, Copy)]
struct Pendulum;
impl<S: Real> Task<S, 2, 1> for Pendulum {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let c = T::constant;
        let speed = x[1] + (x[0].sin() * c(9.81) + u[0]) * c(0.05);
        Vector2::new(x[0] + speed * c(0.05), speed)
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T { T::one() - x[0].cos() + (x[1].squared() + u[0].squared()) * T::constant(0.01) }
    fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T { (T::one() - x[0].cos()) * T::constant(50.0) + x[1].squared() * T::constant(5.0) }
    fn allowed(&self) -> impl Set<S, 1> { Range::within(skeg::real::real(5.0)) }
}
const DT: f32 = 0.05;
fn plant(x: &Vector2<f32>, u: f32) -> Vector2<f32> { Task::<f32, 2, 1>::next(&Pendulum, x, &Vector1::new(u)) }
/// What a simple feedback would do from here for 50 steps: straight back to upright.
fn straight_back(from: &Vector2<f32>) -> SMatrix<f32, 1, 50> {
    let mut x = *from;
    SMatrix::from_fn(|_, _| { let turns = (x[0] / core::f32::consts::TAU).round() * core::f32::consts::TAU; let u = (-20.0 * (x[0] - turns) - 4.0 * x[1]).clamp(-5.0, 5.0); x = plant(&x, u); u })
}

fn planners() {
    println!("== C4 Mpc and Ilqr: upright, one reading of 5 rad/s, then right ones. What helps?");
    macro_rules! one { ($name:expr, $make:expr) => {{
        for way in ["nothing", "restore what it remembered before", "suggest zeros", "suggest a plan straight back"] {
            let mut a = $make;
            let mut x = Vector2::new(0.02_f32, 0.0);
            for _ in 0..100 { let d = a.step(&x, Elapsed::seconds(DT)).unwrap(); x = plant(&x, d.input[0]); }
            let stood = x;
            let before = a.state();
            let d = a.step(&Vector2::new(stood[0], 5.0), Elapsed::seconds(DT)).unwrap();
            x = plant(&x, d.input[0]);
            match way { "restore what it remembered before" => a.restore(before), "suggest zeros" => a.suggest(SMatrix::zeros()), "suggest a plan straight back" => a.suggest(straight_back(&x)), _ => {} }
            let (mut far, mut back) = (0.0f32, 0);
            for n in 0..300 { let d = a.step(&x, Elapsed::seconds(DT)).unwrap(); x = plant(&x, d.input[0]); far = far.max((x[0] - stood[0]).abs()); if (x[0] - stood[0]).abs() > 0.05 { back = n + 1; } }
            println!("  {:<6} {way:<34}: stood at {:+.3}; furthest from there {far:>6.3} rad; back within 0.05 rad after {back:>3} steps", $name, stood[0]);
        }
        for way in ["nothing", "suggest a plan straight back"] {
            let mut a = $make;
            let mut x = Vector2::new(0.3_f32, 0.0);
            if way != "nothing" { a.suggest(straight_back(&x)); }
            let mut far = 0.0f32;
            for _ in 0..200 { let d = a.step(&x, Elapsed::seconds(DT)).unwrap(); x = plant(&x, d.input[0]); far = far.max(x[0].abs()); }
            println!("  {:<6} first plan from 0.3 rad, {way:<28}: largest angle {far:.3} rad, ends at {:+.3}", $name, x[0]);
        }
    }}; }
    one!("Mpc", Mpc::<f32, Pendulum, 2, 1, 50>::new(Pendulum, DT));
    one!("Ilqr", Ilqr::<f32, Pendulum, 2, 1, 50>::new(Pendulum, DT));
}

fn why() {
    println!("== C5 why does a suggested first plan not help? pendulum, upright at 0, motor of 5");
    let open_loop = |from: &Vector2<f32>, inputs: &SMatrix<f32, 1, 50>, skip: usize| {
        let mut x = *from;
        let mut far = 0.0f32;
        for k in skip..50 { x = plant(&x, inputs[k]); far = far.max(x[0].abs()); }
        (far, x[0])
    };
    for start in [0.3f32, 0.02] {
        let x0 = Vector2::new(start, 0.0);
        let plan = straight_back(&x0);
        let (far, end) = open_loop(&x0, &plan, 0);
        let (far1, end1) = open_loop(&x0, &plan, 1);
        println!("  from {start} rad: the suggested inputs alone lead to {end:+.4} rad (largest {far:.3}). Without their first one, to {end1:+.3} rad (largest {far1:.3})");
        macro_rules! one { ($name:expr, $make:expr) => {{
            for (way, suggest, first) in [("no suggestion, first time 0.05", false, DT), ("no suggestion, first time 0", false, 0.0), ("suggestion, first time 0.05", true, DT), ("suggestion, first time 0", true, 0.0)] {
                let mut a = $make;
                if suggest { a.suggest(plan); }
                let mut x = x0;
                let mut far = 0.0f32;
                let mut first_u = 0.0;
                for n in 0..200 {
                    let d = a.step(&x, Elapsed::seconds(if n == 0 { first } else { DT })).unwrap();
                    if n == 0 { first_u = d.input[0]; }
                    x = plant(&x, d.input[0]);
                    far = far.max(x[0].abs());
                }
                println!("    {:<5} {way:<32}: first input {first_u:+.3} (the suggestion starts with {:+.3}); largest angle {far:.3}; ends at {:+.3}", $name, plan[0], x[0]);
            }
        }}; }
        one!("Ilqr", Ilqr::<f32, Pendulum, 2, 1, 50>::new(Pendulum, DT));
        one!("Mpc", Mpc::<f32, Pendulum, 2, 1, 50>::new(Pendulum, DT));
        one!("Mpc+f", Mpc::<f32, Pendulum, 2, 1, 50>::new(Pendulum, DT).with_feedback(Vector2::new(1.0, 0.01), Vector1::new(0.01)));
    }
}

fn main() {
    let which: Vec<String> = std::env::args().skip(1).collect();
    let on = |name: &str| which.is_empty() || which.iter().any(|w| w == name);
    if on("costs") { costs(); }
    if on("pid") { pid(); }
    if on("late") { late(); }
    if on("planners") { planners(); }
    if on("why") { why(); }
}
