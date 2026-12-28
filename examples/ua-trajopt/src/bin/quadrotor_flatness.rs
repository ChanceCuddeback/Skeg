//! Quadrotors between obstacles, without an optimization over their dynamics (the notebook `flatness` and the section on
//! differential flatness).
//!
//! * Left: a quadrotor in a plane flies through two gaps. Only the path of its center was searched for, as a
//!   quadratic program. The tilt follows from it.
//! * Middle: its thrusts. A simulation that plays them stays on the path.
//! * Right: a quadrotor in space on the path with the least snap through six points, seen from above and the
//!   side, with the thrust of its rotors printed.
//!
//! Run: `cargo run --release -p ua-trajopt --bin quadrotor_flatness`

use skeg::nalgebra::{Vector2, Vector4};
use skeg_lab_optimal::{
    System,
    flatness::{Airframe, Pin, SmoothPath, planar},
    systems::PlanarQuadrotor,
};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Plot3d, Series, Series3d};

fn main() -> anyhow::Result<()> {
    let mut pins: Vec<_> = [(0.0, 0.0), (2.0, 1.5), (4.0, 1.0), (6.0, 0.0)]
        .into_iter()
        .enumerate()
        .map(|(t, (x, z))| Pin::at(t as f64, 0, Vector2::new(x, z)))
        .collect();
    for (t, order) in [(0.0, 1), (0.0, 2), (3.0, 1), (3.0, 2)] {
        pins.push(Pin::at(t, order, Vector2::zeros()));
    }
    let plan = SmoothPath {
        breaks: (0..6).map(|k| 0.6 * f64::from(k)).collect(),
        degree: 5,
        continuity: 4,
        order: 5,
        pins,
    };
    let path = skeg_lab_examples::timed("Path in a plane", || plan.solve())?;
    let quadrotor = PlanarQuadrotor::default();

    let steps = 3000;
    let dt = path.end() / f64::from(steps);
    let start = planar(&quadrotor, &path, 0.0).0;
    let flown = quadrotor.simulate(&start, dt, steps as usize, |t, _| {
        planar(&quadrotor, &path, t + 0.5 * dt).1
    });
    let ts: Vec<f64> = (0..=steps).map(|i| f64::from(i) * dt).collect();
    let worst = ts
        .iter()
        .zip(&flown)
        .map(|(&t, x)| (x - planar(&quadrotor, &path, t).0).amax())
        .fold(0.0, f64::max);
    println!("Without feedback, a simulation leaves the path by at most {worst:.1e}");

    let mut way = LinePlot::new()
        .title("Through two gaps in 3 s")
        .x_label("x in m")
        .y_label("z in m")
        .x_range(-1.0, 7.0)
        .y_range(-0.3, 3.6);
    for (x, low, high) in [
        (2.0, 0.0, 1.25),
        (2.0, 1.75, 3.0),
        (4.0, 0.0, 0.75),
        (4.0, 1.25, 3.0),
    ] {
        way = way.series(
            Series::line(&[x, x], &[low, high])
                .color(PALETTE[1])
                .width(12),
        );
    }
    let xs: Vec<f64> = flown.iter().map(|x| x[0]).collect();
    let zs: Vec<f64> = flown.iter().map(|x| x[1]).collect();
    way = way.series(Series::line(&xs, &zs).color(PALETTE[2]).label("center"));
    for i in 0..=12 {
        let (x, _) = planar(&quadrotor, &path, 0.25 * f64::from(i));
        let (across, up) = (quadrotor.arm * x[2].cos(), quadrotor.arm * x[2].sin());
        way = way.series(
            Series::line(&[x[0] - across, x[0] + across], &[x[1] - up, x[1] + up])
                .color(PALETTE[0])
                .width(4),
        );
    }

    let mut thrusts = LinePlot::new()
        .title("Thrusts")
        .x_label("time in s")
        .y_label("N")
        .y_range(0.0, 6.0);
    for (i, label) in ["right rotor", "left rotor"].into_iter().enumerate() {
        let thrust: Vec<f64> = ts
            .iter()
            .map(|&t| planar(&quadrotor, &path, t).1[i])
            .collect();
        thrusts = thrusts.series(Series::line(&ts, &thrust).label(label));
    }
    let hover = quadrotor.hover()[0];
    thrusts = thrusts.series(
        Series::line(&[0.0, 3.0], &[hover, hover])
            .label("hover")
            .width(1)
            .dashed(),
    );

    // A lap in space with the nose ahead.
    let points: Vec<Vector4<f64>> = (0..6)
        .map(|k| {
            let turn = core::f64::consts::TAU * f64::from(k) / 5.0;
            let height = 1.0 + 0.5 * f64::from(k % 2);
            Vector4::new(2.0 * turn.sin(), 2.0 - 2.0 * turn.cos(), height, turn)
        })
        .collect();
    let times: Vec<f64> = (0..6).map(|k| 0.9 * f64::from(k)).collect();
    let lap = skeg_lab_examples::timed("Path in space", || {
        SmoothPath::minimum_snap(&times, &points).solve()
    })?;
    let airframe = Airframe::default();
    let flights: Vec<_> = (0..=400)
        .map(|i| airframe.follow(&lap, lap.end() * f64::from(i) / 400.0))
        .collect();
    let tilt = flights
        .iter()
        .map(|f| (f.angles.x.cos() * f.angles.y.cos()).acos())
        .fold(0.0, f64::max);
    let (low, high) = flights
        .iter()
        .fold((f64::INFINITY, 0.0_f64), |(low, high), f| {
            (low.min(f.thrusts.min()), high.max(f.thrusts.max()))
        });
    println!(
        "In space: at most {tilt:.2} rad of tilt, {:.1} m/s, {low:.2} to {high:.2} N per rotor (hover {:.2} N)",
        flights
            .iter()
            .map(|f| f.velocity.norm())
            .fold(0.0, f64::max),
        airframe.mass * airframe.gravity / 4.0
    );
    let column = |i: usize| -> Vec<f64> { flights.iter().map(|f| f.position[i]).collect() };
    let point = |i: usize| -> Vec<f64> { points.iter().map(|p| p[i]).collect() };
    let space = Plot3d::new()
        .title("Least snap through six points in 4.5 s")
        .axis_labels("x in m", "y in m", "z in m")
        .view(0.6, 0.6)
        .series(Series3d::line(&column(0), &column(1), &column(2)).label("path"))
        .series(Series3d::points(&point(0), &point(1), &point(2)).label("given"));

    let file = skeg_lab_examples::output_path("ua-trajopt", "quadrotor_flatness.png");
    Figure::new(1, 3)
        .panel_size(520, 440)
        .panel(way)
        .panel(thrusts)
        .panel(space)
        .save(&file)?;
    println!("Wrote {}", file.display());
    Ok(())
}
