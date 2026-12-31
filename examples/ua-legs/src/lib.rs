//! Shared pieces for the walking, running and limit cycles examples.

pub mod anymal;
pub mod approach;
pub mod atlas;
#[expect(
    clippy::unreadable_literal,
    clippy::approx_constant,
    reason = "a program wrote them"
)]
mod atlas_links;
pub mod carry;
pub mod choose;
pub mod explore;
pub mod eye;
pub mod fingers;
pub mod four_legs;
pub mod g1;
#[expect(
    clippy::unreadable_literal,
    clippy::approx_constant,
    reason = "a program wrote them"
)]
mod g1_links;
pub mod go2;
pub mod humanoid;
pub mod jump;
pub mod motors;
pub mod sight;
pub mod smooth;

use skeg_body::{Floating, Foot, State};
use skeg_lab_optimal::{
    hybrid::Run,
    skeg::nalgebra::{SVector, Vector3},
};
use skeg_lab_plot::Series;

/// Entry `i` of each state.
pub fn entry<const N: usize>(states: &[SVector<f64, N>], i: usize) -> Vec<f64> {
    states.iter().map(|x| x[i]).collect()
}

/// Entry `y` of the states over entry `x`, one line for each piece of a simulation, so that jumps stay open.
pub fn portrait<const N: usize, const M: usize>(
    run: &Run<N, M>,
    x: usize,
    y: usize,
) -> Vec<Series> {
    run.pieces
        .iter()
        .map(|p| Series::line(&entry(&p.path.states, x), &entry(&p.path.states, y)))
        .collect()
}

/// The staircase between the map `f` and the diagonal: up or down to the map, then across to the diagonal.
pub fn staircase(start: f64, steps: usize, f: impl Fn(f64) -> Option<f64>) -> (Vec<f64>, Vec<f64>) {
    let (mut xs, mut ys) = (vec![start], vec![start]);
    let mut now = start;
    for _ in 0..steps {
        let Some(next) = f(now) else { break };
        xs.extend([now, next]);
        ys.extend([next, next]);
        now = next;
    }
    (xs, ys)
}

/// A robot as lines in the room, from and to: from each joint to the one that holds it, and to its feet.
pub fn outline<const N: usize, const F: usize>(
    robot: &Floating<f64, N>,
    feet: &[Foot<f64>; F],
    state: &State<f64, N>,
) -> Vec<[Vector3<f64>; 2]> {
    let zero = Vector3::zeros();
    let links = robot.tree().links().iter().enumerate();
    let lines = links.map(|(i, link)| (link.parent, Some(i), zero));
    let feet = feet.iter().map(|foot| (foot.link, foot.link, foot.at));
    lines
        .chain(feet)
        .map(|(from, to, at)| [robot.point(state, from, &zero), robot.point(state, to, &at)])
        .collect()
}
