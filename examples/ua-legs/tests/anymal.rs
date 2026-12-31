//! What our estimators make of a real `ANYmal` D that starts to walk. `py/anymal_real.py --write` took 4 s from a recording of ETH Zürich, and satellites say how fast it really was.

use skeg::{Elapsed, nalgebra::Vector3};
use ua_legs::anymal::{FEELS, FEET, Feeler, names, robot};

fn numbers(name: &str) -> Vec<f64> {
    let line = include_str!("reference/anymal.txt")
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name} = ")))
        .unwrap();
    line.split(' ').map(|x| x.parse().unwrap()).collect()
}

#[test]
fn the_joints_have_the_order_of_the_recording() {
    let expected = ["LF", "RF", "LH", "RH"]
        .into_iter()
        .flat_map(|leg| ["HAA", "HFE", "KFE"].map(|joint| format!("{leg}_{joint}")));
    assert_eq!(names(), expected.collect::<Vec<_>>());
    assert!((robot().total_mass() - 57.03).abs() < 0.01);
}

#[test]
fn it_knows_how_fast_a_real_robot_walks_and_which_feet_stand() {
    /// So many steps are 0.2 s.
    const WINDOW: usize = 40;
    let (feels, stands) = (numbers("feels"), numbers("stands"));
    let speeds = numbers("speeds");
    let mut feeler = Feeler::default();
    let (mut mean, mut errors, mut same, mut fastest) = (Vector3::zeros(), 0.0, 0, 0.0_f64);
    let steps = feels.len() / FEELS;
    for (k, row) in feels.chunks_exact(FEELS).enumerate() {
        let row = std::array::from_fn(|i| row[i] as f32);
        let time = Elapsed::seconds(if k == 0 { 0.0 } else { 0.005 });
        let thought = feeler.step(&row, None, time).unwrap();
        let state = thought.state;
        mean += (state.pose.turn.inverse() * state.speeds.moving).cast::<f64>() / WINDOW as f64;
        let theirs = &stands[FEET * k..FEET * (k + 1)];
        same += (thought.standing.iter().zip(theirs))
            .filter(|(ours, theirs)| **ours == (**theirs > 0.5))
            .count();
        if (k + 1) % WINDOW == 0 {
            let right = Vector3::from_column_slice(&speeds[3 * (k / WINDOW)..][..3]);
            errors += (mean - right).norm_squared();
            fastest = fastest.max(right.norm());
            mean = Vector3::zeros();
        }
    }
    let error = (errors / (steps / WINDOW) as f64).sqrt();
    let same = same as f64 / (steps * FEET) as f64;
    println!(
        "off by {error} m/s of {fastest}, and {same} of the feet are as the robot itself says"
    );
    assert!(fastest > 0.4, "it walks");
    assert!(error < 0.04, "{error}");
    assert!(same > 0.9, "{same}");
}
