//! Shared pieces for the walking, running and limit cycles examples.

pub mod eye;
pub mod four_legs;
pub mod g1;
#[expect(
    clippy::unreadable_literal,
    clippy::approx_constant,
    reason = "a program wrote them"
)]
mod g1_links;
pub mod sight;

use skeg_lab_optimal::{hybrid::Run, skeg::nalgebra::SVector};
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
