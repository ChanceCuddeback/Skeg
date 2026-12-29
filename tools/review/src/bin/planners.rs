//! Adversarial experiments against skeg's Mpc, Ilqr and SamplingMpc on one task. Prints what happens; asserts nothing.
use skeg::nalgebra::{Vector1, Vector2};
use skeg::optimize::{Mpc, Number, Task, ilqr::Ilqr, sampling::{Combine, SamplingMpc}, sets::{Range, Set}};
use skeg::real::Real;
use skeg::{Controller, Elapsed, Policy};

struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((self.0 >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
    }
    fn range(&mut self, lo: f64, hi: f64) -> f32 { (lo + (hi - lo) * self.uniform()) as f32 }
}

/// The pendulum of the docs of `Ilqr`: upright at 0 rad, a motor of 5.
#[derive(Clone, Copy)]
struct Pendulum { effort: f64 }
impl<S: Real> Task<S, 2, 1> for Pendulum {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let c = T::constant;
        let speed = x[1] + (x[0].sin() * c(9.81) + u[0]) * c(0.05);
        Vector2::new(x[0] + speed * c(0.05), speed)
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
        T::one() - x[0].cos() + x[1].squared() * T::constant(0.01) + u[0].squared() * T::constant(self.effort)
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
        (T::one() - x[0].cos()) * T::constant(50.0) + x[1].squared() * T::constant(5.0)
    }
    fn allowed(&self) -> impl Set<S, 1> { Range::within(skeg::real::real(5.0)) }
}
const P: Pendulum = Pendulum { effort: 0.01 };
const DT: f32 = 0.05;
fn plant(x: &Vector2<f32>, u: f32) -> Vector2<f32> { Task::<f32, 2, 1>::next(&P, x, &Vector1::new(u)) }

type M = Mpc<f32, Pendulum, 2, 1, 50>;
type I = Ilqr<f32, Pendulum, 2, 1, 50>;
type Sm = SamplingMpc<f32, Pendulum, 2, 1, 50>;
fn mpc() -> M { Mpc::new(P, DT) }
fn mpc_fb() -> M { Mpc::new(P, DT).with_feedback(Vector2::new(1.0, 0.01), Vector1::new(0.01)) }
fn ilqr() -> I { Ilqr::new(P, DT) }
fn ilqr_rt() -> I { Ilqr::new(P, DT).in_real_time() }
fn sampling() -> Sm { SamplingMpc::new(P, DT, Combine::Weighted { temperature: 0.1 }).with_noise(Vector1::new(2.0), 3.0).with_samples(64, 1) }

macro_rules! each {
    ($f:ident) => {
        $f!("Mpc", mpc(), |d: skeg::optimize::Decision<f32, 1>| d.input[0]);
        $f!("Mpc with feedback", mpc_fb(), |d: skeg::optimize::Decision<f32, 1>| d.input[0]);
        $f!("Ilqr", ilqr(), |d: skeg::optimize::Decision<f32, 1>| d.input[0]);
        $f!("Ilqr in real time", ilqr_rt(), |d: skeg::optimize::Decision<f32, 1>| d.input[0]);
        if !std::env::args().any(|a| a == "glitch") { $f!("SamplingMpc", sampling(), |d: skeg::optimize::sampling::Choice<f32, 1>| d.input[0]); }
    };
}

fn replay() {
    println!("== P1 does a saved state give the same answer again? (20 steps of warm-up, then save, step, restore, step)");
    macro_rules! one { ($name:expr, $make:expr, $u:expr) => {{
        let mut a = $make;
        let mut x = Vector2::new(3.0_f32, 0.0);
        for _ in 0..20 { let d = a.step(&x, Elapsed::seconds(DT)).unwrap(); x = plant(&x, $u(d)); }
        let saved = a.state();
        let first = a.step(&x, Elapsed::seconds(DT)).map($u);
        a.restore(saved);
        let again = a.step(&x, Elapsed::seconds(DT)).map($u);
        let mut fresh = $make;
        fresh.restore(saved);
        let other = fresh.step(&x, Elapsed::seconds(DT)).map($u);
        println!("  {:<20} first {:?}, after restore {:?} (same bits: {}), a new one with that state {:?} (same bits: {})", $name, first, again,
            first.map(f32::to_bits) == again.map(f32::to_bits), other, first.map(f32::to_bits) == other.map(f32::to_bits));
    }}; }
    each!(one);
}

fn odd() {
    println!("== P3 readings that make no sense: None? Is everything as before? (after 20 good steps)");
    macro_rules! one { ($name:expr, $make:expr, $u:expr) => {{
        let mut a = $make;
        let mut x = Vector2::new(3.0_f32, 0.0);
        for _ in 0..20 { let d = a.step(&x, Elapsed::seconds(DT)).unwrap(); x = plant(&x, $u(d)); }
        let mut twin = a;
        let clean = twin.step(&x, Elapsed::seconds(DT)).map($u);
        let mut line = format!("  {:<20}", $name);
        for (what, bad, t) in [("NaN", Vector2::new(f32::NAN, 0.0), DT), ("inf", Vector2::new(0.0, f32::INFINITY), DT), ("time NaN", x, f32::NAN), ("time -1", x, -1.0), ("1e30", Vector2::new(1e30, 1e30), DT)] {
            let mut b = a;
            let before = format!("{:?}", b.state());
            let out = b.step(&bad, Elapsed::seconds(t)).map($u);
            let same = before == format!("{:?}", b.state());
            let next = b.step(&x, Elapsed::seconds(DT)).map($u);
            line += &format!(" | {what}: {:?}, state same {same}, next as clean {}", out.map(|u| (u * 1000.0).round() / 1000.0), next.map(f32::to_bits) == clean.map(f32::to_bits));
        }
        println!("{line}");
    }}; }
    each!(one);
}

fn glitch() {
    println!("== P2 balanced upright, then one absurd but finite reading, then good ones. Its command reaches the motor for one step.");
    println!("   Columns: largest angle afterwards in rad (the twin without the glitch), steps until it is back within 0.05 rad for good, steps with None");
    macro_rules! one { ($name:expr, $make:expr, $u:expr) => {{
        for (what, bad) in [("speed 5 rad/s", Vector2::new(0.0_f32, 5.0)), ("speed 100 rad/s", Vector2::new(0.0_f32, 100.0)), ("angle 1e6", Vector2::new(1e6, 0.0))] {
            let mut a = $make;
            let mut x = Vector2::new(0.3_f32, 0.0);
            for _ in 0..150 { let d = a.step(&x, Elapsed::seconds(DT)).unwrap(); x = plant(&x, $u(d)); }
            let settled = x;
            let (mut twin, mut xt) = (a, x);
            let u = a.step(&bad, Elapsed::seconds(DT)).map($u);
            x = plant(&x, u.unwrap_or(0.0));
            let dt = twin.step(&xt, Elapsed::seconds(DT)).map($u); xt = plant(&xt, dt.unwrap_or(0.0));
            let (mut worst, mut worst_twin, mut last_out, mut none) = (0.0f32, 0.0f32, 0, 0);
            for n in 0..400 {
                let d = a.step(&x, Elapsed::seconds(DT)).map($u);
                if d.is_none() { none += 1; }
                x = plant(&x, d.unwrap_or(0.0));
                let dt = twin.step(&xt, Elapsed::seconds(DT)).map($u); xt = plant(&xt, dt.unwrap_or(0.0));
                worst = worst.max((x[0] - settled[0]).abs()); worst_twin = worst_twin.max((xt[0] - settled[0]).abs());
                if x[0].cos() < 0.05f32.cos() { last_out = n + 1; }
            }
            println!("  {:<20} {what:<16}: settled at {:+.4}; command for the glitch {:?}; furthest from where it stood {worst:>8.3} rad (twin {worst_twin:.4}); back after {last_out:>3} steps; None {none}", $name, settled[0], u);
        }
    }}; }
    each!(one);
}

fn swing() {
    println!("== P5 swing up from 30 random states near hanging, 15 s each: how many stand at the end, and the mean cost of the run");
    macro_rules! one { ($name:expr, $make:expr, $u:expr) => {{
        let mut rng = Rng(9);
        let (mut up, mut cost, mut none, mut over) = (0, 0.0f64, 0, 0);
        for _ in 0..30 {
            let mut a = $make;
            let mut x = Vector2::new(3.14159 + rng.range(-0.5, 0.5), rng.range(-1.0, 1.0));
            for _ in 0..300 {
                let d = a.step(&x, Elapsed::seconds(DT)).map($u);
                if d.is_none() { none += 1; }
                let u = d.unwrap_or(0.0);
                if u.abs() > 5.0 { over += 1; }
                cost += (1.0 - x[0].cos() + 0.01 * x[1] * x[1] + 0.01 * u * u) as f64;
                x = plant(&x, u);
            }
            if x[0].cos() > 0.99 && x[1].abs() < 0.2 { up += 1; }
        }
        println!("  {:<20} upright {up}/30, mean cost {:.1}, None {none}, beyond the motor {over}", $name, cost / 30.0);
    }}; }
    each!(one);
}

fn policy() {
    println!("== P6 what a plan says for odd questions (Mpc with feedback and Ilqr, after 20 steps)");
    macro_rules! one { ($name:expr, $make:expr) => {{
        let mut a = $make;
        let mut x = Vector2::new(3.0_f32, 0.0);
        for _ in 0..20 { let d = a.step(&x, Elapsed::seconds(DT)).unwrap(); x = plant(&x, d.input[0]); }
        let plan = a.plan();
        let ask = |s: Vector2<f32>, age: f32| plan.command(&s, age).map(|u| u[0]);
        println!("  {:<20} now {:?} | state 1e6 off {:?} | age 2.49 s {:?} | age 2.5 s {:?} | age 1e9 {:?} | age -0.01 {:?} | age NaN {:?} | state NaN {:?}", $name,
            ask(x, 0.0), ask(x + Vector2::new(1e6, 0.0), 0.0), ask(x, 2.49), ask(x, 2.5), ask(x, 1e9), ask(x, -0.01), ask(x, f32::NAN), ask(Vector2::new(f32::NAN, 0.0), 0.0));
    }}; }
    one!("Mpc with feedback", mpc_fb());
    one!("Ilqr", ilqr());
}

fn timing() {
    println!("== P7 odd times: the same state 50 times with no time passed, then a gap of 0.5 s, 5 s and 1e6 s");
    macro_rules! one { ($name:expr, $make:expr, $u:expr) => {{
        let mut a = $make;
        let x = Vector2::new(3.0_f32, 0.0);
        let mut bad = 0;
        for _ in 0..50 { match a.step(&x, Elapsed::seconds(0.0)).map($u) { Some(u) if u.is_finite() && u.abs() <= 5.0 => {}, _ => bad += 1 } }
        let gaps: Vec<String> = [0.5f32, 5.0, 1e6].iter().map(|g| format!("{:?}", a.step(&x, Elapsed::seconds(*g)).map($u))).collect();
        println!("  {:<20} bad answers without time {bad}/50; after gaps {:?}", $name, gaps);
    }}; }
    each!(one);
}

fn free() {
    println!("== P4 a task whose inputs cost nothing (the docs of Ilqr say that it needs a cost for each)");
    let task = Pendulum { effort: 0.0 };
    let mut i: I = Ilqr::new(task, DT);
    let mut m: M = Mpc::new(task, DT);
    let (mut xi, mut xm) = (Vector2::new(3.0_f32, 0.0), Vector2::new(3.0_f32, 0.0));
    let (mut ni, mut nm, mut bi, mut bm) = (0, 0, 0, 0);
    for _ in 0..300 {
        match i.step(&xi, Elapsed::seconds(DT)) { Some(d) => { if !(d.input[0].abs() <= 5.0) { bi += 1; } xi = plant(&xi, d.input[0]); } None => { ni += 1; xi = plant(&xi, 0.0); } }
        match m.step(&xm, Elapsed::seconds(DT)) { Some(d) => { if !(d.input[0].abs() <= 5.0) { bm += 1; } xm = plant(&xm, d.input[0]); } None => { nm += 1; xm = plant(&xm, 0.0); } }
    }
    println!("  Ilqr: None {ni}, beyond the motor or NaN {bi}, ends at angle {:.3} speed {:.3} | Mpc: None {nm}, beyond {bm}, ends at angle {:.3} speed {:.3}", xi[0], xi[1], xm[0], xm[1]);
}

fn main() {
    let which: Vec<String> = std::env::args().skip(1).collect();
    let on = |name: &str| which.is_empty() || which.iter().any(|w| w == name);
    if on("replay") { replay(); }
    if on("odd") { odd(); }
    if on("policy") { policy(); }
    if on("timing") { timing(); }
    if on("free") { free(); }
    if on("glitch") { glitch(); }
    if on("swing") { swing(); }
}
