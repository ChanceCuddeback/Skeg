//! LQR for a state that cannot leave a surface ("LQR on a manifold" in Tedrake's notes, with the ballbot of "Balancing a
//! Segway").
//!
//! A robot balances on a ball. The ball rolls, so its position and its angle say the same. A simulator has both in its
//! state, and then LQR fails: no motor can change the difference between them. LQR only for the directions that are left
//! gives a gain for the whole state.
//!
//! `manifold_lqr.png`: the robot starts 0.2 rad off balance and 0.5 m from where it should be. Left: the ball first rolls *further away*,
//! to get under the robot. Right: the constraint, which neither the model nor the controller leaves.
//!
//! Run: `cargo run --release -p ua-lqr --bin manifold_lqr`

use skeg_lab_core::grid::linspace;
use skeg_lab_optimal::{
    System,
    lqr::{lqr, lqr_on_manifold, reachable, tangent},
    nalgebra::{Matrix1, SMatrix, Vector1, Vector6},
};
use skeg_lab_plot::{Colormap, Figure, LinePlot, PALETTE, Series};
use ua_lqr::{Ballbot, column};

fn main() -> anyhow::Result<()> {
    let robot = Ballbot::default();
    let (a, b) = robot.jacobians(&Vector6::zeros(), &Vector1::zeros());
    let f = robot.rolling();
    // 10 for the ball and for the angle of the robot, 1 for their rates, all along the constraint, as in the notebook.
    let q = SMatrix::from_diagonal(&Vector6::new(10.0, 10.0, 10.0, 1.0, 1.0, 1.0));
    let r = Matrix1::new(1.0);

    println!(
        "the motor reaches {} of 6 directions; {} are left by the constraint",
        reachable(&a, &b).len(),
        tangent(&f).nrows()
    );
    match lqr(&a, &b, &q, &r) {
        Ok(_) => println!("LQR for the whole state works"),
        Err(error) => println!("LQR for the whole state: {error}"),
    }
    let (gain, cost) = lqr_on_manifold(&a, &b, &q, &r, &f)?;
    println!("LQR along the constraint: K = {gain:.3}");

    let mut start = Vector6::zeros();
    start[0] = 0.5;
    start[1] = -start[0] / robot.radius;
    // The lean of the robot is the sum of both angles.
    start[2] = -start[1] - 0.2;
    let (steps, dt) = (4000, 0.002);
    let states = robot.simulate(&start, dt, steps, |_, x| -gain * x);
    let end = states[steps].amax();
    let slip = states.iter().map(|x| (f * x).amax()).fold(0.0, f64::max);
    println!(
        "after {} s the state is {end:.1e} from rest; the ball never slips by more than {slip:.1e}",
        dt * steps as f64
    );
    let small = start * 1e-3;
    let path_cost: f64 = {
        let dt = 0.1 * dt;
        let states = robot.simulate(&small, dt, 20 * steps, |_, x| -gain * x);
        // The rule of trapezoids.
        let costs = states.iter().map(|x| {
            let u = -gain * x;
            x.dot(&(q * x)) + u.dot(&(r * u))
        });
        costs.sum::<f64>() * dt - 0.5 * dt * small.dot(&((q + gain.transpose() * r * gain) * small))
    };
    println!(
        "close to rest, the simulation costs {:.5} times what the cost-to-go says",
        path_cost / small.dot(&(cost * small))
    );
    let furthest = states.iter().map(|x| x[0]).fold(0.0, f64::max);
    println!("the ball rolls out to {furthest:.2} m before it comes back");

    let times = linspace(0.0, dt * steps as f64, steps + 1);
    let lean: Vec<f64> = states.iter().map(|x| x[1] + x[2]).collect();
    let motion = LinePlot::new()
        .title("Balancing on a ball")
        .x_label("time (s)")
        .y_label("position (m), lean (rad)")
        .series(
            Series::line(&times, &column(&states, 0))
                .label("ball")
                .color(PALETTE[0]),
        )
        .series(
            Series::line(&times, &lean)
                .label("lean of the robot")
                .color(PALETTE[1]),
        );
    let angle: Vec<f64> = column(&states, 1);
    let line = [-0.2, 1.2];
    let surface = LinePlot::new()
        .title("The state stays where the ball rolls")
        .x_label("position of the ball (m)")
        .y_label("angle of the ball (rad)")
        .x_range(line[0], line[1])
        .y_range(-12.0, 4.0)
        .series(
            Series::line(&line, &line.map(|x| -x / robot.radius))
                .label("x = -r θ")
                .color(Colormap::Gray.color(0.6))
                .width(1),
        )
        .series(
            Series::line(&column(&states, 0), &angle)
                .label("simulated")
                .color(PALETTE[0])
                .width(4),
        );
    let path = skeg_lab_examples::output_path("ua-lqr", "manifold_lqr.png");
    Figure::new(1, 2)
        .panel_size(600, 440)
        .panel(motion)
        .panel(surface)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
