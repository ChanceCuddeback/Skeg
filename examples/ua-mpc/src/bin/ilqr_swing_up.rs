//! Swings a pendulum on a cart up with an iterative LQR, on a computer that has all the time it needs.
//!
//! From the section on iterative LQR and differential dynamic programming of the notes, on the cart-pole of
//! `skeg`'s own example. Nothing limits the plan but the force of 4 N.
//!
//! `ilqr_swing_up.png`:
//!
//! * Top left: the cost of the plan, for iLQR, for DDP, which also uses the second derivatives of the model,
//!   and for the solver of `Mpc` (PANOC), which only knows slopes. A pass takes about as long as one
//!   simulation of the plan. All three begin with the same guess, but end with different plans, because each of
//!   these methods only finds a plan from which no small change helps. IPOPT finds the one of iLQR from this
//!   guess (`cart_pole.box` in `py/underactuated/ilqr_reference.py`).
//! * Top right: how far iLQR and DDP are above the cost at which they end. Far from it, both have to feel their
//!   way. Close to it, the gap of iLQR shrinks by about the same factor in each round (linear convergence), and
//!   the one of DDP has twice as many zeros after each (quadratic convergence).
//! * Bottom left: the plan of iLQR. The cart swings the pendulum back and forth, and stops under it.
//! * Bottom right: its force, and the feedback on the angle that comes with it. While the force is at its limit
//!   of 4 N, the feedback is 0.
//!
//! Run: `cargo run --release -p ua-mpc --bin ilqr_swing_up`

// The model is the one that the tests compare with IPOPT.
#[path = "../../../../crates/skeg/examples/cart_pole/model.rs"]
mod model;

use model::SwingUp;
use skeg::{
    Controller, Elapsed,
    nalgebra::{SMatrix, Vector4},
    optimize::{Decision, Mpc, Objective, Shooting, Status, ilqr::Ilqr},
};
use skeg_lab_plot::{Figure, LinePlot, Series};

const STEP: f64 = 0.05;
const AHEAD: usize = 40;
/// The end of the rail is far away, so it does not count.
const TASK: SwingUp = SwingUp {
    step: STEP,
    force: 4.0,
    rail: 100.0,
};
/// It hangs down, but not quite straight.
const START: Vector4<f64> = Vector4::new(0.0, 0.0, 3.0, 0.0);
/// A bit of force, to decide on a side.
const GUESS: f64 = 0.3;

type Inputs = SMatrix<f64, 1, AHEAD>;

fn cost(inputs: &Inputs) -> f64 {
    Shooting::<f64, _, 4, AHEAD, 2>::new(&TASK, &START).cost(inputs)
}

/// The number of passes and the cost after each call, which goes on from the last plan.
fn curve<C>(control: &mut C, inputs: impl Fn(&C) -> Inputs, most: usize) -> Vec<(f64, f64)>
where
    C: Controller<Scalar = f64, Input = Vector4<f64>, Output = Decision<f64, 1>>,
{
    let mut passes = 0;
    let mut points = vec![(1.0, cost(&Inputs::repeat(GUESS)))];
    for _ in 0..most {
        let decision = control
            .step(&START, Elapsed::seconds(0.0))
            .expect("the start is a valid state");
        // Every call simulates the plan once more to begin, which a solver in one go would not need.
        passes += decision.passes - 1;
        points.push((f64::from(passes), cost(&inputs(control))));
        if decision.status == Status::Solved {
            break;
        }
    }
    points
}

fn main() -> anyhow::Result<()> {
    let new = || {
        let mut control = Ilqr::<f64, _, 4, 1, AHEAD, 2>::new(TASK, STEP).with_tolerance(1e-8);
        control.suggest(Inputs::repeat(GUESS));
        control
    };
    let mut ilqr = new().with_iterations(1);
    let by_ilqr = curve(&mut ilqr, |control| *control.inputs(), 500);
    let mut ddp = new().with_iterations(1).with_bends();
    let by_ddp = curve(&mut ddp, |control| *control.inputs(), 500);
    let by_panoc: Vec<(f64, f64)> = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
        .into_iter()
        .map(|passes| {
            let mut control = Mpc::<f64, _, 4, 1, AHEAD, 2>::new(TASK, STEP)
                .with_passes(passes)
                .with_tolerance(1e-6);
            control.suggest(Inputs::repeat(GUESS));
            let decision = control
                .step(&START, Elapsed::seconds(0.0))
                .expect("the start is a valid state");
            (f64::from(decision.passes), cost(control.inputs()))
        })
        .collect();
    let all = [("iLQR", &by_ilqr), ("DDP", &by_ddp), ("PANOC", &by_panoc)];
    let mut costs = LinePlot::new()
        .title("Cost of the plan")
        .x_label("passes")
        .y_label("cost")
        .x_range(0.0, 510.0)
        .y_range(50.0, 300.0);
    let mut gaps = LinePlot::new()
        .title("Above the cost at the end")
        .x_label("round")
        .y_label("cost - last cost")
        .log_y(true)
        .y_range(1e-12, 1e6);
    for (name, points) in all {
        let (passes, last) = points[points.len() - 1];
        println!("{name}: cost {last:.6} after {passes} passes");
        let (x, y): (Vec<f64>, Vec<f64>) = points
            .iter()
            .copied()
            .filter(|(passes, _)| *passes < 510.0)
            .unzip();
        costs = costs.series(Series::line(&x, &y).label(name));
        if name != "PANOC" {
            // The last cost of these two is good to all digits, so they show how fast it gets there.
            let above: Vec<f64> = y.iter().map(|cost| cost - last).collect();
            let rounds = above.iter().take_while(|gap| **gap > 1e-12).count();
            let x: Vec<f64> = (0..rounds).map(|round| round as f64).collect();
            gaps = gaps.series(Series::line(&x, &above[..rounds]).label(name));
            let last: Vec<String> = above[rounds.saturating_sub(5)..rounds]
                .iter()
                .map(|gap| format!("{gap:.0e}"))
                .collect();
            println!(
                "  {rounds} rounds, and the last gaps were {}",
                last.join(", ")
            );
        }
    }

    let plan = ilqr.plan();
    let time: Vec<f64> = (0..AHEAD).map(|k| k as f64 * STEP).collect();
    let row = |i: usize| -> Vec<f64> { plan.states().row(i).iter().copied().collect() };
    let force: Vec<f64> = plan.inputs().iter().copied().collect();
    let gains: Vec<f64> = (0..AHEAD)
        .map(|k| plan.gain(k).map_or(0.0, |gain| gain[2]))
        .collect();
    let at_limit = force.iter().filter(|force| force.abs() > 4.0 - 1e-9);
    println!(
        "The force is at its limit in {} of {AHEAD} steps. At the end, the pendulum is {:.2} degrees from upright.",
        at_limit.count(),
        plan.end()[2].to_degrees()
    );
    let states = LinePlot::new()
        .title("Plan of iLQR")
        .x_label("time in s")
        .y_range(-1.0, 6.0)
        .series(Series::line(&time, &row(0)).label("position in m"))
        .series(Series::line(&time, &row(2)).label("angle in rad"));
    let feedback = LinePlot::new()
        .title("Force and feedback")
        .x_label("time in s")
        .series(Series::line(&time, &force).label("force in N"))
        .series(Series::line(&time, &gains).label("gain in N/rad"));
    let path = skeg_lab_examples::output_path("ua-mpc", "ilqr_swing_up.png");
    Figure::new(2, 2)
        .panel_size(620, 420)
        .panel(costs)
        .panel(gaps)
        .panel(states)
        .panel(feedback)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
