//! Why a plan has to end well: a brick on ice that should stop 0.2 m in front of a wall.
//!
//! This is the point of "Recursive feasibility" and of "MPC and Lyapunov functions" in the section on model-predictive
//! control of the notes, as an experiment of our own. Both controllers plan 3 steps of 1 s, with the same model, cost
//! and limits. One of them also demands that each plan ends where an LQR would keep all limits forever.
//!
//! * Left: the first one drives out of the set from which the wall can still be avoided (blue), because it
//!   cannot see that far ahead. After two steps, there is no plan any more. It brakes as hard as it can from
//!   then on, and that is not enough. The other one stays inside.
//! * Middle: the position. The wall is the dashed line.
//! * Right: the cost of each plan of the careful one goes down from step to step, so it is a Lyapunov
//!   function.
//!
//! Run: `cargo run --release -p ua-mpc --bin recursive_feasibility`

use skeg_lab_optimal::{
    explicit_mpc::Constrained,
    invariant::{Polytope, largest_controllable, one_step_back},
    nalgebra::{DVector, Matrix1, Matrix2, Vector2},
};
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series, plotters::style::RGBColor};
use ua_mpc::{brick, outline, path, within};

const STEPS: usize = 12;
const WALL: f64 = 0.2;
const RED: RGBColor = RGBColor(200, 60, 40);
const GREEN: RGBColor = RGBColor(20, 130, 90);
const BLUE: RGBColor = RGBColor(70, 120, 200);

/// The states of the closed loop, and what each plan costs.
fn repeat(problem: &Constrained<2, 1>, start: Vector2<f64>) -> (Vec<Vector2<f64>>, Vec<f64>) {
    let (mut states, mut costs) = (vec![start], Vec::new());
    while costs.len() < STEPS {
        let Ok(plan) = problem.plan(&states[costs.len()]) else {
            break;
        };
        states.push(plan.states[1]);
        costs.push(plan.cost);
    }
    (states, costs)
}

fn main() -> anyhow::Result<()> {
    let states = Polytope::boxed(
        &DVector::from_column_slice(&[-10.0, -3.0]),
        &DVector::from_column_slice(&[WALL, 3.0]),
    );
    let inputs = within(&[0.5]);
    let error = Matrix2::new(1.0, 0.0, 0.0, 0.1);
    let careful = Constrained::stabilizing(
        brick(1.0),
        error,
        Matrix1::new(0.1),
        states.clone(),
        inputs.clone(),
        3,
    )
    .ok_or_else(|| anyhow::anyhow!("no terminal set"))?;
    let careless = Constrained {
        end: states.clone(),
        ..careful.clone()
    };
    let all = largest_controllable(&careful.model, &states, &inputs, 1e-6, 100)
        .ok_or_else(|| anyhow::anyhow!("nothing can be controlled"))?;
    // From where the careful one has a plan: 3 steps back from its last set.
    let mut first = careful.end.clone();
    for _ in 0..careful.steps {
        first = one_step_back(&careful.model, &states, &inputs, &first);
    }

    let start = Vector2::new(-5.0, 1.0);
    let runs = [
        ("may end anywhere", RED, repeat(&careless, start)),
        ("has to end well", GREEN, repeat(&careful, start)),
    ];
    let mut plane = LinePlot::new()
        .title("Position and speed")
        .x_label("position (m)")
        .y_label("speed (m/s)")
        .x_range(-10.2, 1.5)
        .y_range(-3.2, 5.0)
        .series(
            outline(&all)
                .label("the wall can be avoided")
                .color(BLUE)
                .width(2),
        )
        .series(
            outline(&first)
                .label("a careful plan exists")
                .color(Colormap::Gray.color(0.55))
                .width(2),
        )
        .series(
            outline(&careful.end)
                .label("good ends")
                .color(Colormap::Gray.color(0.1))
                .width(2),
        );
    let seconds: Vec<f64> = (0..=STEPS).map(|k| k as f64).collect();
    let mut position = LinePlot::new()
        .title("Position")
        .x_label("time (s)")
        .y_label("position (m)")
        .y_range(-5.5, 4.0)
        .series(
            Series::line(&[0.0, STEPS as f64], &[WALL, WALL])
                .color(Colormap::Gray.color(0.5))
                .dashed(),
        );
    for (name, color, (states, costs)) in &runs {
        let mut way = states.clone();
        // Without a plan, brake until it stands still.
        while costs.len() < STEPS && way[way.len() - 1].y > 0.0 {
            let x = way[way.len() - 1];
            way.push(careful.model.transition * x - careful.model.input * 0.5);
        }
        let end = states[states.len() - 1];
        let inside = all.contains(&DVector::from_column_slice(end.as_slice()), 1e-6);
        println!(
            "{name}: {} of {STEPS} steps, ends at {:.2} m with {:.2} m/s, where the wall {}",
            costs.len(),
            end.x,
            end.y,
            if inside {
                "can be avoided"
            } else {
                "can no longer be avoided"
            },
        );
        let xs: Vec<f64> = way.iter().map(|x| x.x).collect();
        let vs: Vec<f64> = way.iter().map(|x| x.y).collect();
        plane = plane
            .series(path(&way).color(*color).width(2))
            .series(Series::points(&xs, &vs).color(*color).width(4));
        position = position
            .series(
                Series::line(&seconds[..xs.len()], &xs)
                    .label(*name)
                    .color(*color)
                    .width(2),
            )
            .series(
                Series::points(&seconds[..xs.len()], &xs)
                    .color(*color)
                    .width(4),
            );
    }
    let costs = &runs[1].2.1;
    anyhow::ensure!(
        costs.windows(2).all(|two| two[1] < two[0] + 1e-6),
        "the cost went up"
    );
    let cost = LinePlot::new()
        .title("Cost of each careful plan")
        .x_label("time (s)")
        .y_label("cost")
        .y_range(0.0, costs[0] * 1.05)
        .series(
            Series::line(&seconds[..costs.len()], costs)
                .color(GREEN)
                .width(2),
        )
        .series(
            Series::points(&seconds[..costs.len()], costs)
                .color(GREEN)
                .width(4),
        );
    let file = skeg_lab_examples::output_path("ua-mpc", "recursive_feasibility.png");
    Figure::new(1, 3)
        .panel_size(520, 460)
        .panel(plane)
        .panel(position)
        .panel(cost)
        .save(&file)?;
    println!("Wrote {}", file.display());
    Ok(())
}
