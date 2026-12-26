//! Shared pieces for the Sutton & Barto Chapter 9 examples.

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_rl::features::{FeatureMap, FeatureVec};
use skeg_lab_rl::prediction::{JumpWalk, LinearValue, RewardProcess, mean_squared_value_error};

/// The 1000-state random walk of Example 9.1 with everything known about it.
#[derive(Debug)]
pub struct ThousandStates {
    /// The environment.
    pub walk: JumpWalk,
    /// Its exact model.
    pub model: RewardProcess,
    /// The true values.
    pub truth: Vec<f64>,
    /// The fraction of time spent in each state.
    pub mu: Vec<f64>,
}

impl ThousandStates {
    /// Build the walk and solve it.
    pub fn new() -> Self {
        let walk = JumpWalk::thousand();
        let model = walk.model();
        Self {
            truth: model.values(1.0),
            mu: model.state_distribution(),
            walk,
            model,
        }
    }

    /// State numbers as in the book, 1 to 1000.
    pub fn numbers(&self) -> Vec<f64> {
        (1..=self.walk.len()).map(|s| s as f64).collect()
    }

    /// The root of the mean squared value error, weighted by `μ`.
    pub fn root_ve<F: FeatureMap>(&self, v: &LinearValue<F>) -> f64 {
        mean_squared_value_error(&v.table(self.walk.len()), &self.truth, &self.mu).sqrt()
    }

    /// The root-mean-square error with all states weighted alike.
    pub fn rms_error<F: FeatureMap>(&self, v: &LinearValue<F>) -> f64 {
        let uniform = vec![1.0 / self.walk.len() as f64; self.walk.len()];
        mean_squared_value_error(&v.table(self.walk.len()), &self.truth, &uniform).sqrt()
    }

    /// The error [`root_ve`](Self::root_ve) as a function of the number of episodes, from
    /// zero weights, averaged over `runs` runs. `learn` trains for one episode. Returns the
    /// episode numbers (0, `every`, 2 `every`, …) and the errors.
    pub fn learning_curve<F: FeatureMap + Clone>(
        &self,
        features: &F,
        (episodes, every, runs): (usize, usize, u64),
        mut learn: impl FnMut(&mut JumpWalk, &mut LinearValue<F>, &mut StdRng),
    ) -> (Vec<f64>, Vec<f64>) {
        let x: Vec<f64> = (0..=episodes / every).map(|k| (k * every) as f64).collect();
        let mut error = vec![0.0; x.len()];
        for run in 0..runs {
            let mut walk = self.walk.clone();
            let mut v = LinearValue::new(features.clone());
            let mut rng = StdRng::seed_from_u64(run);
            error[0] += self.root_ve(&v) / runs as f64;
            for e in &mut error[1..] {
                for _ in 0..every {
                    learn(&mut walk, &mut v, &mut rng);
                }
                *e += self.root_ve(&v) / runs as f64;
            }
        }
        (x, error)
    }
}

impl Default for ThousandStates {
    fn default() -> Self {
        Self::new()
    }
}

/// The features of the states `[0], [1], …`, computed once. The runs evaluate the same
/// cosines and powers a hundred million times otherwise.
#[derive(Clone, Debug)]
pub struct Cached {
    dim: usize,
    rows: Vec<FeatureVec>,
}

impl Cached {
    /// Tabulate `features` for `n_states` states.
    pub fn new(features: &impl FeatureMap, n_states: usize) -> Self {
        Self {
            dim: features.dim(),
            rows: (0..n_states)
                .map(|s| features.features(&[s as f64]))
                .collect(),
        }
    }
}

impl FeatureMap for Cached {
    fn dim(&self) -> usize {
        self.dim
    }

    fn write(&self, state: &[f64], out: &mut FeatureVec) {
        out.clone_from(&self.rows[state[0] as usize]);
    }
}
