//! A brick on ice with a limited push: an LQR that is cut off at the limit, against a controller that
//! knows the limit in advance.
//!
//! This is the double integrator of "LQR with input and state constraints" in the LQR chapter, solved again in
//! each step as in "Model-Predictive Control" in the chapter on trajectory optimization.
//!
//! * Left: the position. The LQR does not know that it will not be able to brake as hard as it wants, so it
//!   overshoots by far. The planned one overshoots just as much as is worth it for the cost, which does not
//!   count the speed.
//! * Middle: the push. The planned one turns around in time.
//! * Right: position and speed. With a limit on the speed as well, the plan goes along that limit. No gain can
//!   be told to do that.
//!
//! Run: `cargo run --release -p ua-mpc --bin linear_mpc`

use skeg_lab_optimal::{
    nalgebra::{Matrix1, Matrix2, RowVector2, Vector1, Vector2},
    skeg::{
        Controller, Elapsed,
        design::lqr,
        optimize::{
            linear::{LinearMpc, LinearTask},
            sets::Range,
        },
    },
};
use skeg_lab_plot::{Figure, LinePlot, Series};
use ua_mpc::{brick, path};

const DT: f64 = 0.1;
const STEPS: usize = 120;
/// How much a push costs, compared to being 1 m off.
const EFFORT: f64 = 0.01;

struct Run {
    name: &'static str,
    states: Vec<Vector2<f64>>,
    pushes: Vec<f64>,
}

impl Run {
    fn new(name: &'static str, mut policy: impl FnMut(&Vector2<f64>) -> f64) -> Self {
        let model = brick(DT);
        let mut states = vec![Vector2::new(-5.0, 0.0)];
        let mut pushes = Vec::new();
        for k in 0..STEPS {
            let push = policy(&states[k]);
            states.push(model.transition * states[k] + model.input * push);
            pushes.push(push);
        }
        Self {
            name,
            states,
            pushes,
        }
    }

    fn report(&self) {
        let paid = |(x, u): (&Vector2<f64>, &f64)| x.x.powi(2) + EFFORT * u * u;
        let cost: f64 = self.states.iter().zip(&self.pushes).map(paid).sum();
        let settled = self.states.iter().rposition(|x| x.x.abs() > 0.05);
        println!(
            "{:<22} cost {:5.2}, overshoots by {:.2} m, within 5 cm after {:4.1} s, at most {:.2} m/s",
            self.name,
            cost * DT,
            self.states.iter().fold(0.0, |most: f64, x| most.max(x.x)),
            settled.map_or(0.0, |k| (k + 1) as f64 * DT),
            self.states
                .iter()
                .fold(0.0, |most: f64, x| most.max(x.y.abs())),
        );
    }
}

fn main() -> anyhow::Result<()> {
    let error = Matrix2::new(1.0, 0.0, 0.0, 0.0) * DT;
    let effort = Matrix1::new(EFFORT * DT);
    let gain = lqr(&brick(DT), &error, &effort)?;
    let task = LinearTask::new(brick(DT), error, effort, Range::within(1.0))?;
    // 4 s ahead, on 32 bits as on a chip.
    let mut plain = LinearMpc::<f64, 2, 1, 40>::new(task, DT)?
        .with_rounds(300)
        .cast::<f32>();
    let slow = task.with_outputs(RowVector2::new(0.0, 1.0), Range::within(1.2));
    let mut slow = LinearMpc::<f64, 2, 1, 40, 1>::new(slow, DT)?
        .with_rounds(300)
        .cast::<f32>();
    let time = Elapsed::seconds(DT as f32);

    let runs = [
        Run::new("LQR, cut off", |x| (-gain * x)[0].clamp(-1.0, 1.0)),
        Run::new("MPC", |x| {
            let decision = plain.step(&x.cast(), time);
            f64::from(decision.map_or_else(Vector1::zeros, |d| d.input)[0])
        }),
        Run::new("MPC, at most 1.2 m/s", |x| {
            let decision = slow.step(&x.cast(), time);
            f64::from(decision.map_or_else(Vector1::zeros, |d| d.input)[0])
        }),
    ];
    let mut plots = [
        LinePlot::new()
            .title("Position")
            .x_label("time (s)")
            .y_label("position (m)")
            .y_range(-5.2, 5.0),
        LinePlot::new()
            .title("Push")
            .x_label("time (s)")
            .y_label("push (N)")
            .y_range(-1.2, 1.2),
        LinePlot::new()
            .title("Position and speed")
            .x_label("position (m)")
            .y_label("speed (m/s)"),
    ];
    let times: Vec<f64> = (0..=STEPS).map(|k| k as f64 * DT).collect();
    for run in &runs {
        run.report();
        let positions: Vec<f64> = run.states.iter().map(|x| x.x).collect();
        let [position, push, plane] = plots;
        plots = [
            position.series(Series::line(&times, &positions).label(run.name).width(2)),
            push.series(Series::line(&times[..STEPS], &run.pushes).width(2)),
            plane.series(path(&run.states).width(2)),
        ];
    }
    let mut figure = Figure::new(1, 3).panel_size(520, 440);
    for plot in plots {
        figure = figure.panel(plot);
    }
    let file = skeg_lab_examples::output_path("ua-mpc", "linear_mpc.png");
    figure.save(&file)?;
    println!("Wrote {}", file.display());
    Ok(())
}
