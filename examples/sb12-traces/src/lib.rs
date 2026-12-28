//! Shared pieces for the Sutton & Barto Chapter 12 examples.

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_plot::{Colormap, Series};
use skeg_lab_rl::features::{PerAction, TileCoding};
use skeg_lab_rl::mountain_car::MountainCar;
use skeg_lab_rl::traces::{ControlConfig, TraceLearner, sarsa_lambda_linear};

/// Tilings of the mountain car's state space, and so the number of active features.
pub const TILINGS: usize = 8;

/// Steps after which a mountain-car episode is cut off, so that a bad step size
/// cannot run forever.
pub const MAX_STEPS: usize = 5000;

/// Trace entries below this are dropped, which keeps the traces short at a cost far
/// below the noise of the experiments.
pub const CUTOFF: f64 = 1e-4;

/// Mountain-car action values: 8 tilings of 8 × 8 tiles, one set per action.
pub fn mountain_car_features() -> PerAction<TileCoding> {
    let tiles = TileCoding::new(&MountainCar::bounds(), &[8, 8], TILINGS);
    PerAction::new(tiles, 3)
}

/// Mean and standard error of a sample.
pub fn mean_and_error(samples: &[f64]) -> (f64, f64) {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let variance = samples.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (variance / n).sqrt())
}

/// Steps per episode of SARSA(λ) on the mountain car over the first `episodes`
/// episodes: the mean over `runs` runs, and its standard error.
///
/// The policy is greedy (`ε = 0`): the zero initial values are optimistic, because
/// every step costs −1, and that alone makes the car explore. Run `i` uses seed
/// `i` for every method.
pub fn mountain_car_steps<L: TraceLearner>(
    new_learner: impl Fn(Vec<f64>) -> L,
    lambda: f64,
    episodes: usize,
    runs: u64,
) -> (f64, f64) {
    let q = mountain_car_features();
    let cfg = ControlConfig {
        episodes,
        gamma: 1.0,
        lambda,
        epsilon: 0.0,
    };
    let per_run: Vec<f64> = (0..runs)
        .map(|seed| {
            let mut env = MountainCar::new(MAX_STEPS);
            let mut learner = new_learner(vec![0.0; q.dim()]);
            let mut rng = StdRng::seed_from_u64(seed);
            let log = sarsa_lambda_linear(&mut env, &q, &mut learner, &cfg, &mut rng);
            log.lengths.iter().sum::<usize>() as f64 / episodes as f64
        })
        .collect();
    mean_and_error(&per_run)
}

/// Results of a sweep over the step size, for one curve of a figure.
#[derive(Clone, Debug, Default)]
pub struct Sweep {
    /// Step sizes, as shown on the axis.
    pub x: Vec<f64>,
    /// Performance at each of them.
    pub y: Vec<f64>,
}

impl Sweep {
    /// Evaluate `f` at increasing `x`, and stop once the curve has been inside the plot
    /// (at or below `limit`) and leaves it again.
    pub fn run(x: &[f64], limit: f64, mut f: impl FnMut(f64) -> f64) -> Self {
        let mut sweep = Self::default();
        let mut entered = false;
        for &x in x {
            let y = f(x);
            sweep.x.push(x);
            sweep.y.push(y);
            // A diverged run gives NaN, and larger steps will not bring it back.
            if y.is_nan() || (entered && y > limit) {
                break;
            }
            entered |= y <= limit;
        }
        sweep
    }

    /// The step size with the smallest value, and that value.
    pub fn best(&self) -> (f64, f64) {
        self.x
            .iter()
            .copied()
            .zip(self.y.iter().copied())
            .fold((0.0, f64::INFINITY), |a, b| if b.1 < a.1 { b } else { a })
    }

    /// The curve, colored by `rank` in `[0, 1]` (dark to light). Points above `limit`
    /// are left out, and the segments toward them are drawn up to the edge of the plot.
    pub fn series(&self, rank: f64, limit: f64) -> Series {
        let points: Vec<(f64, f64)> = self.x.iter().copied().zip(self.y.iter().copied()).collect();
        let (mut x, mut y) = (Vec::new(), Vec::new());
        let mut push = |p: (f64, f64)| {
            x.push(p.0);
            y.push(p.1);
        };
        for (k, &p) in points.iter().enumerate() {
            if k > 0 {
                let q = points[k - 1];
                if (q.1 <= limit) != (p.1 <= limit) && q.1.is_finite() && p.1.is_finite() {
                    let t = (limit - q.1) / (p.1 - q.1);
                    push((q.0 + t * (p.0 - q.0), limit));
                }
            }
            if p.1 <= limit {
                push(p);
            }
        }
        Series::line(&x, &y).color(Colormap::Viridis.color(0.85 * rank))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sweep_stops_when_it_leaves_the_plot() {
        let sweep = Sweep::run(&[0.0, 1.0, 2.0, 3.0], 1.5, |x| x);
        assert_eq!(sweep.x, [0.0, 1.0, 2.0]);
        let series = sweep.series(0.0, 1.5);
        assert_eq!(series.y, [0.0, 1.0, 1.5]);
        assert_eq!(sweep.best(), (0.0, 0.0));
    }

    #[test]
    fn a_curve_can_enter_the_plot_from_above() {
        let sweep = Sweep::run(&[0.0, 1.0, 2.0], 3.5, |x| 4.0 - x);
        let series = sweep.series(0.0, 3.5);
        assert_eq!(series.x, [0.5, 1.0, 2.0]);
        assert_eq!(series.y, [3.5, 3.0, 2.0]);
    }
}
