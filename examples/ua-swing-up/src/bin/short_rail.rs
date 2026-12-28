//! The swing-up of `cart_pole_swing_up`, on a rail that is much too short for it.
//!
//! The controller knows nothing of the rail, and needs up to 2 m. A safety filter behind it ([`skeg::safety`]) changes a command only if the
//! cart could not stop before the end of the rail otherwise.
//!
//! * Left: where the cart goes, with and without the filter. The gray lines are the ends of the rail.
//! * Middle: the pole gets to the top all the same.
//! * Right: what the filter did to the force.
//!
//! The pole pulls at the cart with up to 30 N on its way. So with a motor that can do 60 N, the filter can only count on about 2.5 m/s² to
//! brake 11 kg. The last lines of the output show how to check that: they try many states with some room left, and count those where the
//! filter knows no way out. (To find none is no proof.)
//!
//! Run: `cargo run --release -p ua-swing-up --bin short_rail`

use core::f64::consts::PI;

use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg::{
    feedback::StateFeedback,
    nalgebra::{Matrix1, Matrix4, Vector1, Vector2, Vector4},
    optimize::{Number, sets::Range},
    real::{Real, real},
    safety::{Barriers, SafetyFilter, Verdict, braking},
    sim::rk4,
};
use skeg_lab_optimal::{
    System,
    energy::CartPolePump,
    funnel::{self, Weights},
    systems::CartPole,
};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};
use ua_swing_up::{run, run_through, stages};

const PERIOD: f64 = 0.005;
const SECONDS: f64 = 20.0;
/// The rail goes that far in both directions, in m.
const RAIL: f64 = 0.6;
/// The strongest force in N. The controller asks for half of it at most.
const FORCE: f64 = 60.0;

/// The cart and the ends of its rail.
struct Rail {
    robot: CartPole,
    /// How fast the cart can brake, whatever the pole does, in m/s².
    brake: f64,
}

impl<S: Real> Barriers<S, 4, 1, 2> for Rail {
    fn next<T: Number<S>>(&self, x: &Vector4<T>, u: &Vector1<T>) -> Vector4<T> {
        rk4(|x| self.robot.rates::<S, T>(x, u), x, real(PERIOD))
    }
    fn room<T: Number<S>>(&self, x: &Vector4<T>) -> Vector2<T> {
        let (rail, brake) = (T::constant(RAIL), T::constant(self.brake));
        Vector2::new(
            braking(rail - x[0], -x[2], brake),
            braking(rail + x[0], x[2], brake),
        )
    }
}

fn main() -> anyhow::Result<()> {
    let robot = CartPole::default();
    let pump = CartPolePump {
        robot,
        gain: 5.0,
        position: 2.0,
        speed: 2.0,
        limit: FORCE / 2.0,
    };
    let up = Vector4::new(0.0, PI, 0.0, 0.0);
    let weights = Weights {
        state: Matrix4::from_diagonal(&Vector4::new(10.0, 10.0, 1.0, 1.0)),
        input: Matrix1::new(1.0),
    };
    let angles = [false, true, false, false];
    let (gain, mut top) = funnel::hold(&robot, &up, &Vector1::zeros(), &weights, angles)
        .expect("a pole can be held at the top");
    top.level = 100.0;
    let hold = StateFeedback::towards(up, gain).with_limit(pump.limit);
    let list = stages(top, hold, pump);
    let start = Vector4::new(0.0, 0.1, 0.0, 0.0);

    let free = run(&robot, &list, start, PERIOD, SECONDS);
    let filter = SafetyFilter::new(Rail { robot, brake: 2.5 }, Range::within(FORCE))
        .with_shares(Vector2::repeat(0.05));
    let (mut changed, mut impossible, mut changes) = (0, 0, Vec::new());
    let safe = run_through(&robot, &list, start, PERIOD, SECONDS, |x, wanted| {
        let checked = filter.check(x, wanted).expect("numbers that make sense");
        changed += u32::from(checked.verdict != Verdict::Fine);
        impossible += u32::from(checked.verdict == Verdict::Impossible);
        changes.push(checked.input[0] - wanted[0]);
        checked.input
    });
    for (name, run) in [("Without", &free), ("With", &safe)] {
        let furthest = run.states.iter().map(|x| x[0].abs()).fold(0.0, f64::max);
        println!(
            "{name} the filter, the cart moves by at most {furthest:.3} m. The pole stands after {:.1?} s.",
            run.caught
        );
    }
    let steps = safe.states.len();
    println!("The filter changed {changed} of {steps} commands, and {impossible} had no way out.");

    println!("States with room left where nothing helps, of 20 000 with a swinging pole:");
    let mut random = StdRng::seed_from_u64(1);
    for brake in [5.0, 3.5, 2.5] {
        let filter = SafetyFilter::new(Rail { robot, brake }, Range::within(FORCE));
        let mut hopeless = 0;
        for _ in 0..20_000 {
            let angle = random.random_range(-PI..PI);
            // At most the energy that it takes to get to the top.
            let most = (4.0 * robot.gravity / (2.0 * robot.length) * (1.0 + angle.cos())).sqrt();
            let x = Vector4::new(
                random.random_range(-RAIL..RAIL),
                angle,
                random.random_range(-2.0..2.0),
                random.random_range(-1.0..1.0) * most,
            );
            let room = Barriers::<f64, 4, 1, 2>::room(filter.barriers(), &x);
            if room.min() >= 0.0 {
                let checked = filter.check(&x, &Vector1::zeros());
                hopeless += u32::from(checked.is_none_or(|c| c.verdict == Verdict::Impossible));
            }
        }
        println!("  {hopeless:>5} if it counts on {brake} m/s² to brake");
    }

    let gray = RGBColor(170, 170, 170);
    let of = |run: &ua_swing_up::Run<4>, i: usize| -> Vec<f64> {
        run.states.iter().map(|x| x[i]).collect()
    };
    let plot = |title: &str, label: &str| {
        LinePlot::new()
            .title(title)
            .x_label("time / s")
            .y_label(label)
    };
    let mut cart = plot("Cart", "position / m");
    for end in [-RAIL, RAIL] {
        cart = cart.series(
            Series::line(&[0.0, SECONDS], &[end, end])
                .color(gray)
                .width(3),
        );
    }
    let mut pole = plot("Pole", "angle / rad");
    for (run, name, color) in [
        (&free, "without the filter", PALETTE[1]),
        (&safe, "with the filter", PALETTE[0]),
    ] {
        cart = cart.series(
            Series::line(&run.times, &of(run, 0))
                .color(color)
                .label(name),
        );
        pole = pole.series(
            Series::line(&run.times, &of(run, 1))
                .color(color)
                .label(name),
        );
    }
    let force = plot("What the filter changed", "force / N")
        .series(Series::line(&safe.times, &changes).color(PALETTE[0]));
    let path = skeg_lab_examples::output_path("ua-swing-up", "short_rail.png");
    Figure::new(1, 3)
        .panel_size(560, 460)
        .panel(cart)
        .panel(pole)
        .panel(force)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
