//! Tube MPC keeps a limit that ordinary MPC breaks (the notes leave "Tube MPC" open, so this is the example of Mayne, Seron and Raković, 2005).
//!
//! A cart must not go faster than 2, and a disturbance of up to 0.1 pushes both position and velocity in each step.
//!
//! * `tube_mpc.png`, left: the tube around 0 (the outline), and where a million random disturbances and the worst ones take the error. They come
//!   close to the edge and never cross it.
//! * Middle: ten runs of tube MPC, always with corners of the set of disturbances, and the plan of the first step in black.
//!   The plan keeps a distance to the limit that is as large as the tube, and the runs use it.
//! * Right: the same for an MPC that ignores disturbances. Its plan goes along the limit, and many runs cross it.
//!
//! Run: `cargo run --release -p ua-robust --bin tube_mpc`

use std::time::Instant;

use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg::nalgebra::{Matrix1, Matrix2, Vector1, Vector2};
use skeg_lab_optimal::{
    robust::Cost,
    tube::{Limits, TubeMpc, TubeProblem},
};
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};

const RUNS: usize = 10;
const STEPS: usize = 14;

fn design(disturbance: f64) -> anyhow::Result<TubeMpc<2, 1>> {
    Ok(TubeMpc::new(TubeProblem {
        a: Matrix2::new(1.0, 1.0, 0.0, 1.0),
        b: Vector2::new(0.5, 1.0),
        cost: Cost::new(Matrix2::identity(), Matrix1::new(0.01)),
        gain: None,
        state: Limits::between(&Vector2::new(-10.0, -10.0), &Vector2::new(10.0, 2.0)),
        input: Limits::within(&Vector1::new(1.0)),
        disturbance: Limits::within(&Vector2::repeat(disturbance)),
        horizon: 9,
        excess: 0.01,
    })?)
}

fn split(points: &[Vector2<f64>]) -> (Vec<f64>, Vec<f64>) {
    points.iter().map(|p| (p[0], p[1])).unzip()
}

fn main() -> anyhow::Result<()> {
    let (a, b) = (Matrix2::new(1.0, 1.0, 0.0, 1.0), Vector2::new(0.5, 1.0));
    let robust = design(0.1)?;
    // Without an inside, a set of disturbances is refused, so "none" is a tiny one.
    let naive = design(1e-6)?;
    let mut rng = StdRng::seed_from_u64(1);

    // The tube.
    let around = |angle: f64| Vector2::new(angle.cos(), angle.sin());
    let outline: Vec<_> = (0..=360)
        .map(|k| robust.farthest_error(&around((f64::from(k) + 0.5).to_radians())))
        .collect();
    let closed = a - b * robust.gain();
    let (mut e, mut cloud) = (Vector2::zeros(), Vec::new());
    for k in 0..1_000_000 {
        e = closed * e + Vector2::from_fn(|_, _| rng.random_range(-0.1..=0.1));
        if k % 250 == 0 {
            cloud.push(e);
        }
    }
    let mut corners = Vec::new();
    for k in 0..180 {
        let mut e = Vector2::zeros();
        for left in (0..60).rev() {
            let ahead = closed.pow(left).transpose() * around((2.0 * f64::from(k)).to_radians());
            e = closed * e + ahead.map(|d| 0.1 * d.signum());
        }
        corners.push(e);
    }
    let gray = Colormap::Gray.color(0.6);
    let ((ox, oy), (cx, cy), (wx, wy)) = (split(&outline), split(&cloud), split(&corners));
    let tube = LinePlot::new()
        .title("The tube")
        .x_label("error of the position")
        .y_label("error of the velocity")
        .y_range(-0.35, 0.5)
        .series(Series::points(&cx, &cy).color(gray).label("random"))
        .series(Series::points(&wx, &wy).label("worst case"))
        .series(Series::line(&ox, &oy).label("tube"));

    let start = Vector2::new(-7.0, -0.5);
    let mut figure = Figure::new(1, 3).panel_size(500, 440).panel(tube);
    println!(
        "Tube: {:.3} in position, {:.3} in velocity",
        robust.error_reach(&Vector2::x()),
        robust.error_reach(&Vector2::y())
    );
    for (name, mpc) in [("Tube MPC", &robust), ("MPC without a tube", &naive)] {
        let mut plot = LinePlot::new()
            .title(name)
            .x_label("position")
            .y_label("velocity")
            .x_range(-7.5, 1.5)
            .y_range(-1.0, 3.4);
        let (mut broken, mut stuck, mut fastest, mut solves, mut spent) = (0, 0, 0.0_f64, 0, 0.0);
        for run in 0..100 {
            let (mut x, mut path) = (start, vec![start]);
            for _ in 0..STEPS {
                let before = Instant::now();
                let plan = mpc.plan(&x);
                spent += before.elapsed().as_secs_f64();
                solves += 1;
                // Past the limit, there is no plan. Then only the gain is left, as far as the motor goes.
                let u = plan.map_or_else(
                    |_| {
                        stuck += 1;
                        (-(mpc.gain() * x)[0]).clamp(-1.0, 1.0)
                    },
                    |plan| plan.command[0].clamp(-1.0, 1.0),
                );
                let w = Vector2::from_fn(|_, _| if rng.random::<bool>() { 0.1 } else { -0.1 });
                x = a * x + b * u + w;
                path.push(x);
            }
            let most = path.iter().map(|x| x[1]).fold(f64::MIN, f64::max);
            broken += usize::from(most > 2.0 + 1e-9);
            fastest = fastest.max(most);
            if run < RUNS {
                let (px, py) = split(&path);
                plot = plot.series(Series::line(&px, &py).color(gray).width(1));
            }
        }
        println!(
            "{name}: {broken} of 100 runs break the limit, fastest {fastest:.3}, no plan in {stuck} of {solves} steps, {:.2} ms per plan",
            1e3 * spent / f64::from(solves)
        );
        let (zx, zy) = split(&mpc.plan(&start)?.states);
        plot = plot
            .series(Series::line(&zx, &zy).label("first plan"))
            .series(Series::line(&[-7.5, 1.5], &[2.0, 2.0]).label("limit"));
        figure = figure.panel(plot);
    }
    let path = skeg_lab_examples::output_path("ua-robust", "tube_mpc.png");
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
