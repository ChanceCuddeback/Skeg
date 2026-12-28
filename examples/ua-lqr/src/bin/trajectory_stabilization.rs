//! Time-varying LQR keeps a quadrotor on a loop ("Local trajectory stabilization for nonlinear systems" in Tedrake's notes;
//! the maneuver and the comparison are an experiment of this repository).
//!
//! The planar quadrotor flies a loop of 3 m and is upside down at the top. It starts a bit off. Three controllers know the
//! same plan: one only plays back its inputs, one adds the gain that lets it hover (LQR for the end of the trajectory),
//! and one the gains that change along the way. They act 100 times per second.
//!
//! `trajectory_stabilization.png`:
//!
//! * Top left: the paths.
//! * Top right: the distance to the plan. Hovering gains push the wrong way when it is upside down (after 1.6 s), and the distance
//!   grows again. Time-varying LQR does not notice the top.
//! * Bottom left: two of its gains, those from the position to the turning of the body. They change sides together with the
//!   quadrotor, and end as the hovering gain (dots).
//! * Bottom right: how many of 200 starts end at rest in the right place, over how far off they are.
//!
//! Run: `cargo run --release -p ua-lqr --bin trajectory_stabilization`

use core::f64::consts::PI;

use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg_lab_core::grid::linspace;
use skeg_lab_optimal::{
    System, Trajectory,
    lqr::{Regulator, stabilize},
    nalgebra::{Matrix2, SMatrix, Vector2, Vector6},
    systems::PlanarQuadrotor,
    tracking::{Schedule, Tracking},
};
use skeg_lab_plot::{Colormap, Figure, LinePlot, PALETTE, Series};
use ua_lqr::column;

const RADIUS: f64 = 1.5;
/// How long the loop takes.
const LOOP: f64 = 3.2;
/// The plan goes on for a while, at rest.
const SECONDS: f64 = 5.0;
const STEP: f64 = 0.01;

/// Where it is on the circle, as an angle from the bottom, and the first two rates of that angle.
fn phase(t: f64) -> [f64; 3] {
    if t >= LOOP {
        return [2.0 * PI, 0.0, 0.0];
    }
    // From rest to rest, so smoothly that even the thrusts have no jumps: the integral of (s (1 − s))⁴.
    let s = t / LOOP;
    let poly = |c: [f64; 5]| c.iter().rev().fold(0.0, |sum, c| sum * s + c);
    let turn = 2.0 * PI;
    let hump = s * (1.0 - s);
    [
        turn * s.powi(5) * poly([126.0, -420.0, 540.0, -315.0, 70.0]),
        turn / LOOP * 630.0 * hump.powi(4),
        turn / (LOOP * LOOP) * 2520.0 * hump.powi(3) * (1.0 - 2.0 * s),
    ]
}

/// The position on the loop, its rate, and the acceleration that the thrust has to give.
fn wanted(t: f64, gravity: f64) -> [Vector2<f64>; 3] {
    let [angle, rate, faster] = phase(t);
    let (sin, cos) = angle.sin_cos();
    let (out, along) = (Vector2::new(sin, -cos), Vector2::new(cos, sin));
    [
        RADIUS * (out + Vector2::new(0.0, 1.0)),
        RADIUS * rate * along,
        RADIUS * (faster * along - rate * rate * out) + Vector2::new(0.0, gravity),
    ]
}

/// The state and the thrusts for the loop. The thrust points along the body, so its direction gives the lean, and how fast that
/// changes gives the difference between the rotors (the quadrotor is differentially flat).
fn plan(quadrotor: &PlanarQuadrotor) -> Trajectory<6, 2> {
    let lean = |t: f64| {
        let thrust = wanted(t.clamp(0.0, SECONDS), quadrotor.gravity)[2];
        let angle = (-thrust[0]).atan2(thrust[1]);
        // `atan2` jumps at half a turn, which is at the top, after half of the time.
        let lowest = if t < 0.5 * LOOP { -0.5 * PI } else { 0.5 * PI };
        if angle < lowest {
            angle + 2.0 * PI
        } else {
            angle
        }
    };
    let steps = 500;
    let times = linspace(0.0, SECONDS, steps + 1);
    let mut states = Vec::new();
    let mut inputs = Vec::new();
    for &t in &times {
        let [place, rate, thrust] = wanted(t, quadrotor.gravity);
        let h = 1e-4;
        let (before, now, after) = (lean(t - h), lean(t), lean(t + h));
        let turning = (after - before) / (2.0 * h);
        let faster = (after - 2.0 * now + before) / (h * h);
        states.push(Vector6::new(
            place[0], place[1], now, rate[0], rate[1], turning,
        ));
        let both = 0.5 * quadrotor.mass * thrust.norm();
        let difference = 0.5 * quadrotor.inertia / quadrotor.arm * faster;
        inputs.push(Vector2::new(both + difference, both - difference));
    }
    Trajectory::new(quadrotor, times, states, inputs)
}

/// What decides about the inputs.
enum Pilot<'a> {
    Playback,
    Hover(&'a Regulator<6, 2>),
    Varying,
}

fn fly(
    quadrotor: &PlanarQuadrotor,
    schedule: &Schedule<6, 2>,
    pilot: &Pilot<'_>,
    off: Vector6<f64>,
) -> Vec<Vector6<f64>> {
    let limit = 4.0 * quadrotor.hover()[0];
    let mut x = schedule.states[0] + off;
    let mut states = vec![x];
    for k in 0..schedule.inputs.len() {
        let u = match pilot {
            Pilot::Playback => schedule.inputs[k],
            Pilot::Hover(hold) => schedule.inputs[k] - hold.gain * (x - schedule.states[k]),
            Pilot::Varying => schedule.command(k, &x).expect("k is a step"),
        };
        x = quadrotor.step(&x, &u.map(|u| u.clamp(0.0, limit)), STEP);
        states.push(x);
    }
    states
}

fn main() -> anyhow::Result<()> {
    let quadrotor = PlanarQuadrotor::default();
    let nominal = plan(&quadrotor);
    let most = nominal.inputs.iter().map(Vector2::max).fold(0.0, f64::max);
    let least = nominal
        .inputs
        .iter()
        .map(Vector2::min)
        .fold(f64::INFINITY, f64::min);
    println!(
        "the plan needs thrusts from {least:.2} to {most:.2} N; to hover takes {:.2} N",
        quadrotor.hover()[0]
    );

    // The costs of the notes for hovering.
    let q = SMatrix::from_diagonal(&Vector6::new(
        10.0,
        10.0,
        10.0,
        1.0,
        1.0,
        quadrotor.arm / (2.0 * PI),
    ));
    let r = Matrix2::new(0.1, 0.05, 0.05, 0.1);
    let last = nominal.states[nominal.states.len() - 1];
    let hold = stabilize(&quadrotor, &last, &quadrotor.hover(), &q, &r)?;
    let task = Tracking::to_rest(&quadrotor, &nominal, q, r)?;
    let feedback = task.solve(&quadrotor, STEP)?;
    let (schedule, _) = task.solve_sampled(&quadrotor, STEP)?;
    println!(
        "{} steps for the chip: {} numbers",
        schedule.gains.len(),
        schedule.gains.len() * (6 + 2 + 12)
    );

    let miss = feedback.pushes.iter().map(Vector2::amax);
    println!(
        "the plan misses the equations of motion by at most {:.1e} N",
        miss.fold(0.0, f64::max)
    );

    let pilots = [
        ("playback", Pilot::Playback, PALETTE[2]),
        ("hovering gain", Pilot::Hover(&hold), PALETTE[1]),
        ("time-varying LQR", Pilot::Varying, PALETTE[0]),
    ];
    let times: Vec<f64> = (0..=schedule.inputs.len())
        .map(|k| STEP * k as f64)
        .collect();
    let mut paths = LinePlot::new()
        .title("A loop, starting 0.3 m off")
        .x_label("x (m)")
        .y_label("z (m)")
        .x_range(-3.0, 3.5)
        .y_range(-1.5, 5.5)
        .series(
            Series::line(&column(&schedule.states, 0), &column(&schedule.states, 1))
                .label("plan")
                .color(Colormap::Gray.color(0.75))
                .width(5),
        );
    let mut gaps = LinePlot::new()
        .title("Distance to the plan")
        .x_label("time (s)")
        .y_label("distance (m)")
        .log_y(true)
        .y_range(1e-7, 1e4);
    let off = Vector6::new(-0.3, 0.0, 0.1, 0.0, 0.0, 0.0);
    for (name, pilot, color) in &pilots {
        let states = fly(&quadrotor, &schedule, pilot, off);
        let gap: Vec<f64> = states
            .iter()
            .zip(&schedule.states)
            .map(|(x, plan)| (x - plan).fixed_rows::<2>(0).norm())
            .collect();
        println!(
            "{name}: {:.4} m off at the end of the loop, {:.4} m at the end",
            gap[(LOOP / STEP) as usize],
            gap[gap.len() - 1]
        );
        // Only what is inside the plot.
        let shown = states.iter().take_while(|x| x[0] > -3.0).count();
        paths = paths.series(
            Series::line(&column(&states[..shown], 0), &column(&states[..shown], 1))
                .label(*name)
                .color(*color),
        );
        gaps = gaps.series(Series::line(&times, &gap).label(*name).color(*color));
    }

    // The part of the gains that turns the body: rotor 0 against rotor 1.
    let turning = |i: usize| -> Vec<f64> {
        feedback
            .gains
            .iter()
            .map(|k| k[(0, i)] - k[(1, i)])
            .collect()
    };
    let mut gains = LinePlot::new()
        .title("Gains from position to turning")
        .x_label("time (s)")
        .y_label("gain (N/m)")
        .y_range(-30.0, 45.0);
    for (i, name) in [(0, "x"), (1, "z")] {
        gains = gains
            .series(
                Series::line(&feedback.times, &turning(i))
                    .label(name)
                    .color(PALETTE[i]),
            )
            .series(
                Series::points(&[SECONDS], &[hold.gain[(0, i)] - hold.gain[(1, i)]])
                    .width(6)
                    .color(PALETTE[i]),
            );
    }

    let sizes = linspace(0.0, 10.0, 11);
    let mut shares = LinePlot::new()
        .title("Starts that end where they should")
        .x_label("size of the first error")
        .y_label("share")
        .y_range(-0.05, 1.45);
    for (name, pilot, color) in pilots.iter().rev() {
        let share: Vec<f64> = sizes
            .iter()
            .map(|size| {
                // The same starts for each.
                let mut rng = StdRng::seed_from_u64(4);
                let good = (0..200)
                    .filter(|_| {
                        // As far in m, rad, m/s and rad/s, in a random direction.
                        let ball = loop {
                            let v = Vector6::from_fn(|_, _| rng.random::<f64>() * 2.0 - 1.0);
                            if v.norm() <= 1.0 && v.norm() > 0.1 {
                                break v.normalize();
                            }
                        };
                        let states = fly(&quadrotor, &schedule, pilot, ball * *size);
                        (states[states.len() - 1] - last).fixed_rows::<3>(0).norm() < 0.1
                    })
                    .count();
                good as f64 / 200.0
            })
            .collect();
        println!(
            "{name}: share that recovers from errors of 1, 4 and 8: {:.2}, {:.2}, {:.2}",
            share[1], share[4], share[8]
        );
        shares = shares.series(Series::line(&sizes, &share).label(*name).color(*color));
    }

    let path = skeg_lab_examples::output_path("ua-lqr", "trajectory_stabilization.png");
    Figure::new(2, 2)
        .panel_size(620, 480)
        .panel(paths)
        .panel(gaps)
        .panel(gains)
        .panel(shares)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
