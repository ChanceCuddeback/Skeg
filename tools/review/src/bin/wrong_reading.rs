//! One wrong reading, and what an Mpc and an Ilqr do after it, as their docs say to use them: with feedback and with a plan
//! that is not much longer than the pendulum takes to react. Prints what happens; asserts nothing.
//!
//! A pendulum stands upright with a motor of 5, which can hold it up to about 0.5 rad, or 1.6 rad/s. It is pushed a bit all
//! the time and read with a bit of noise. Then one reading is wrong, its command goes to the motor, and all readings after it
//! are right. Each line is about 40 runs.
use skeg::nalgebra::{SMatrix, Vector1, Vector2};
use skeg::optimize::{Decision, Mpc, Number, Objective, Shooting, Task, ilqr::Ilqr, sets::{Range, Set}};
use skeg::real::Real;
use skeg::{Controller, Elapsed, Policy};

/// Upright at 0 rad. The same as in `remedies`.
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

struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((self.0 >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
    }
    fn normal(&mut self) -> f32 { ((-2.0 * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()) as f32 }
}

/// What both planners can do.
trait Planner<const H: usize>: Controller<Scalar = f32, Input = Vector2<f32>, Output = Decision<f32, 1>> + Copy {
    fn first(&mut self, inputs: SMatrix<f32, 1, H>);
    fn planned(&self) -> SMatrix<f32, 1, H>;
    /// Where the last plan leads after one step, and its input for the time after that.
    fn expects(&self, from: &Vector2<f32>) -> (Vector2<f32>, f32);
}
macro_rules! planner { ($($type:ty),*) => { $(impl<const H: usize> Planner<H> for $type {
    fn first(&mut self, inputs: SMatrix<f32, 1, H>) { self.suggest(inputs); }
    fn planned(&self) -> SMatrix<f32, 1, H> { *self.inputs() }
    fn expects(&self, from: &Vector2<f32>) -> (Vector2<f32>, f32) { let x = plant(from, self.planned()[0]); (x, self.plan().command(&x, DT).unwrap()[0]) }
})* }; }
planner!(Mpc<f32, Pendulum, 2, 1, H>, Ilqr<f32, Pendulum, 2, 1, H>);

/// What a simple feedback would do from here: straight back to upright.
fn straight_back<const H: usize>(from: &Vector2<f32>) -> SMatrix<f32, 1, H> {
    let mut x = *from;
    SMatrix::from_fn(|_, _| { let u = (-20.0 * x[0] - 4.0 * x[1]).clamp(-5.0, 5.0); x = plant(&x, u); u })
}

fn cost<const H: usize>(x: &Vector2<f32>, inputs: &SMatrix<f32, 1, H>) -> f32 { Objective::cost(&Shooting::<f32, Pendulum, 2, H>::new(&Pendulum, x), inputs) }

const WAYS: [&str; 6] = ["no wrong reading", "nothing", "restore", "suggest", "refuse", "cheaper of both"];

/// What goes wrong in one step.
#[derive(Clone, Copy)]
enum Event { Reading(Vector2<f32>), Push(f32) }

/// How far it gets from upright after that, and how many readings were refused that were right.
fn run<const H: usize, P: Planner<H>>(planner: P, event: Event, way: &str, seed: u64) -> (f32, usize) {
    let mut rng = Rng(seed);
    let mut a = planner;
    let mut x = Vector2::new(0.02 * rng.normal(), 0.0);
    a.first(straight_back(&x));
    let (mut time, mut before, mut last, mut refused) = (0.0, a, None, false);
    let (mut far, mut wrongly) = (0.0f32, 0);
    let when = 60 + seed as usize % 20;
    for i in 0..when + 200 {
        let right = x + Vector2::new(rng.normal() * 0.001, rng.normal() * 0.01);
        let mut reading = right;
        if let (true, Event::Reading(wrong), true) = (i == when, event, way != "no wrong reading") { reading += wrong; }
        if i == when + 1 {
            match way {
                // The plan from before is two steps old by now.
                "restore" => { a.restore(before.state()); time = 2.0 * DT; }
                "suggest" => { a.first(straight_back(&reading)); time = 0.0; }
                // Plans from both, and keeps the better one. That is the most that a planner can get out of the plan from before.
                "cheaper of both" => {
                    let (mut one, mut other) = (a, before);
                    let _ = (one.step(&reading, Elapsed::seconds(DT)), other.step(&reading, Elapsed::seconds(2.0 * DT)));
                    if cost(&reading, &other.planned()) < cost(&reading, &one.planned()) { a = before; time = 2.0 * DT; }
                }
                _ => {}
            }
        }
        if i == when { before = a; }
        // Not where the last plan leads, by far more than noise and pushes. But only once: what is still there in the next reading is real.
        let expected = last.map(|last| a.expects(&last));
        let u = match expected {
            Some((expected, u)) if way == "refuse" && !refused && ((reading[0] - expected[0]).abs() > 0.05 || (reading[1] - expected[1]).abs() > 0.5) => {
                refused = true;
                if !(i == when && matches!(event, Event::Reading(_))) { wrongly += 1; }
                last = None;
                time += DT;
                u
            }
            _ => {
                refused = false;
                let d = a.step(&reading, Elapsed::seconds(time)).unwrap();
                last = Some(reading);
                time = DT;
                d.input[0]
            }
        };
        let mut push = rng.normal() * 0.01;
        if let (true, Event::Push(more)) = (i + 1 == when, event) { push += more; }
        x = plant(&x, u) + Vector2::new(0.0, push);
        if i >= when { far = far.max(x[0].abs()); }
    }
    (far, wrongly)
}

fn table<const H: usize, P: Planner<H>>(name: &str, planner: P) {
    let events = [("reads +5 rad/s", Event::Reading(Vector2::new(0.0, 5.0))), ("reads +100 rad/s", Event::Reading(Vector2::new(0.0, 100.0))), ("reads +1 rad", Event::Reading(Vector2::new(1.0, 0.0))), ("a push of 1 rad/s", Event::Push(1.0))];
    for (what, event) in events {
        let mut line = format!("{name:<18} {:.2} s  {what:<17}", H as f32 * DT);
        for way in WAYS {
            if matches!(event, Event::Push(_)) && !["nothing", "refuse"].contains(&way) { line += " |          "; continue; }
            let runs: Vec<_> = (0..40).map(|seed| run(planner, event, way, 1000 + seed)).collect();
            let fell = runs.iter().filter(|r| r.0 > 0.8).count();
            let far = runs.iter().map(|r| r.0).fold(0.0, f32::max);
            line += &format!(" | {fell:>2} {far:>6.3}");
            if way == "refuse" { line += &format!(" ({})", runs.iter().map(|r| r.1).sum::<usize>()); }
        }
        println!("{line}");
    }
}

fn all<const H: usize>() {
    let mpc = Mpc::<f32, Pendulum, 2, 1, H>::new(Pendulum, DT);
    table("Mpc", mpc);
    table("Mpc with feedback", mpc.with_feedback(Vector2::new(1.0, 0.01), Vector1::new(0.01)));
    let ilqr = Ilqr::<f32, Pendulum, 2, 1, H>::new(Pendulum, DT);
    table("Ilqr", ilqr);
    table("Ilqr in real time", ilqr.in_real_time());
}

fn main() {
    println!("How many of 40 runs fell (more than 0.8 rad from upright), and the furthest from upright in rad. For refuse, also how many right readings it refused:");
    println!("{:<18} {:<6}  {:<17} | {}", "planner", "plan", "what happens", WAYS.join(" | "));
    all::<10>();
    all::<15>();
    all::<20>();
    all::<30>();
    all::<50>();
}
