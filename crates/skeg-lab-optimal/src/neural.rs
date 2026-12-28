//! Fitted value iteration with neural networks.
//!
//! A mesh needs a number for each node, and the number of nodes multiplies with each state. A network needs samples of states instead, which can
//! be anywhere, and it can guess in between. In return, nothing is certain: the iteration may diverge, and the result depends on the
//! random numbers that it starts from.
//!
//! Each round works out what the [equation of dynamic programming](crate::dp) says about the cost-to-go of each sample, with the
//! network as it is now, and then moves the network toward these numbers by some steps of gradient descent (Adam). During these steps, the numbers stay.
//!
//! - [`Training::fit`] tries every input from a list.
//! - [`Training::fit_smooth`] works out the best input from the slope of the network (continuous fitted value iteration, as by
//!   M. Lutter and others). The system has to be linear in its input, and the input has to cost its square.
//!
//! To use the result on a chip, look up its policy on a grid: [`tabulate`](crate::dp::tabulate) makes a table of it, and
//! [`on_chip`](crate::dp::on_chip) one in single precision.
//!
//! ```
//! use skeg::{mesh::{Axis, Grid}, nalgebra::{Vector1, Vector2}};
//! use skeg_lab_optimal::{dp::{Effort, tabulate}, neural::{Input, Training, ValueNetwork}, systems::DoubleIntegrator};
//!
//! // Samples on a grid. They could as well be random.
//! let grid = Grid::new([Axis::range(-1.0, 1.0, 9), Axis::range(-1.0, 1.0, 9)]);
//! let states: Vec<_> = (0..grid.nodes()).map(|k| grid.point(k)).collect();
//! let mut network = ValueNetwork::new([Input::Number { size: 1.0 }; 2], &[16], 1);
//! let training = Training { time_step: 0.2, discount: 0.8, rounds: 60, ..Training::default() };
//! let effort = Effort::new(Vector1::new(1.0));
//! training.fit_smooth(&mut network, &DoubleIntegrator, &states, &effort, |x| x.norm_squared());
//!
//! let policy = tabulate(grid, |x| training.best_smooth(&network, &DoubleIntegrator, &effort, x));
//! // Too far to the right, so to the left.
//! assert!(policy.value(&Vector2::new(0.8, 0.0)).is_some_and(|u| u[0] < 0.0));
//! ```
//!
//! # What to expect
//!
//! - Use a discount. Each round makes an error, and without a discount they add up.
//! - The samples have to cover all states that the best policy visits. Outside of them, the network says anything.
//! - The policy depends on the slope of the network, which is less accurate than its value. For two states, the mesh is better and faster in every way.

use skeg::nalgebra::SVector;
use skeg_lab_core::Mat;
use skeg_lab_nn::{Activation, Adam, Dense, Loss, Rng, Sequential, select_columns};

use crate::{
    System,
    dp::{Ahead, Effort},
};

/// How a state goes into the network.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Input {
    /// As a number, divided by `size`, which is about how large it gets.
    Number {
        /// Positive.
        size: f64,
    },
    /// As its sine and cosine, so that a full turn makes no difference.
    Angle,
}

impl Input {
    const fn count(self) -> usize {
        match self {
            Self::Number { .. } => 1,
            Self::Angle => 2,
        }
    }
}

/// A cost-to-go that is a neural network.
#[derive(Clone, Debug)]
pub struct ValueNetwork<const N: usize> {
    inputs: [Input; N],
    network: Sequential,
    /// What an output of 1 stands for.
    size: f64,
}

impl<const N: usize> ValueNetwork<N> {
    /// Random weights and biases, and layers of these sizes between the states and the cost, each followed by a hyperbolic tangent. That is smooth, and so is the policy.
    ///
    /// # Panics
    ///
    /// If a size is not positive.
    pub fn new(inputs: [Input; N], hidden: &[usize], seed: u64) -> Self {
        for input in inputs {
            if let Input::Number { size } = input {
                assert!(size > 0.0, "a size is positive");
            }
        }
        let mut rng = Rng::seed_from_u64(seed);
        let mut last = inputs.iter().map(|input| input.count()).sum();
        let mut network = Sequential::new();
        for &size in hidden {
            let mut layer = Dense::new(last, size, Activation::Tanh, &mut rng);
            // Without a bias, the network is odd: f(−x) = −f(x). But a cost around a target is the same on both sides, and
            // the best odd function for that is 0, from where gradient descent never gets away.
            layer.bias = Mat::from_fn(size, 1, |_, _| rng.uniform_range(-1.0, 1.0));
            network.push(layer);
            last = size;
        }
        network.push(Dense::new(last, 1, Activation::Linear, &mut rng));
        Self {
            inputs,
            network,
            size: 1.0,
        }
    }

    /// For a cost-to-go of about this `size`. Learning is slow if the network has to give numbers much larger than 1.
    ///
    /// # Panics
    ///
    /// If the size is not positive.
    #[must_use]
    pub fn with_cost_of(mut self, size: f64) -> Self {
        assert!(size > 0.0, "a size is positive");
        self.size = size;
        self
    }

    /// The network itself. Its output is the cost-to-go divided by its [size](Self::with_cost_of).
    pub const fn network(&self) -> &Sequential {
        &self.network
    }

    /// The cost-to-go of a state.
    pub fn value(&self, x: &SVector<f64, N>) -> f64 {
        self.values(core::slice::from_ref(x))[0]
    }

    /// The costs-to-go of many states, which is faster than one after the other.
    pub fn values(&self, states: &[SVector<f64, N>]) -> Vec<f64> {
        let outputs = self.network.predict(self.encode(states).as_ref());
        (0..states.len())
            .map(|j| outputs[(0, j)] * self.size)
            .collect()
    }

    /// How fast the cost-to-go changes with each state, by backpropagation.
    pub fn slopes(&self, states: &[SVector<f64, N>]) -> Vec<SVector<f64, N>> {
        // The network remembers what went through it, for its own gradient.
        let mut network = self.network.clone();
        network.forward(self.encode(states).as_ref());
        let ones = Mat::from_fn(1, states.len(), |_, _| self.size);
        let back = network.backward(ones.as_ref());
        let slope = |(column, x): (usize, &SVector<f64, N>)| {
            let mut first = 0;
            SVector::from_fn(|k, _| {
                let place = first;
                first += self.inputs[k].count();
                match self.inputs[k] {
                    Input::Number { size } => back[(place, column)] / size,
                    Input::Angle => {
                        back[(place, column)] * x[k].cos() - back[(place + 1, column)] * x[k].sin()
                    }
                }
            })
        };
        states.iter().enumerate().map(slope).collect()
    }

    /// One column for each state.
    fn encode(&self, states: &[SVector<f64, N>]) -> Mat {
        let mut matrix = Mat::zeros(self.network.input_size(), states.len());
        for (column, x) in states.iter().enumerate() {
            let mut place = 0;
            for (input, &x) in self.inputs.iter().zip(x.iter()) {
                match input {
                    Input::Number { size } => matrix[(place, column)] = x / size,
                    Input::Angle => {
                        (matrix[(place, column)], matrix[(place + 1, column)]) = x.sin_cos();
                    }
                }
                place += input.count();
            }
        }
        matrix
    }
}

/// How to fit a [`ValueNetwork`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Training {
    /// For how long an input is held, in seconds.
    pub time_step: f64,
    /// How much the cost of each step counts, compared to the one before.
    pub discount: f64,
    /// How often the costs-to-go of the samples are worked out again.
    pub rounds: usize,
    /// Steps of gradient descent in each round.
    pub steps: usize,
    /// How far each of these goes. See [`Adam`].
    pub learning_rate: f64,
    /// Number of random samples in each step. All of them if `None`.
    pub batch: Option<usize>,
    /// For the choice of these samples.
    pub seed: u64,
}

impl Default for Training {
    /// 100 rounds of 25 steps, with all samples in each. Steps of 0.1 s, and a discount of 0.95.
    fn default() -> Self {
        Self {
            time_step: 0.1,
            discount: 0.95,
            rounds: 100,
            steps: 25,
            learning_rate: 3e-3,
            batch: None,
            seed: 0,
        }
    }
}

impl Training {
    /// Fits the cost-to-go of the best policy among `inputs`, for a `cost(x, u)` per second.
    ///
    /// The result says how far the network was from the numbers of each round, in the end of the round: the mean of the squares of all gaps in its last step,
    /// in units of the square of the [size](ValueNetwork::with_cost_of).
    ///
    /// # Panics
    ///
    /// If there is no state or no input.
    pub fn fit<const N: usize, const M: usize>(
        &self,
        network: &mut ValueNetwork<N>,
        system: &impl System<N, M>,
        states: &[SVector<f64, N>],
        inputs: &[SVector<f64, M>],
        cost: impl Fn(&SVector<f64, N>, &SVector<f64, M>) -> f64,
    ) -> Vec<f64> {
        assert!(!inputs.is_empty(), "needs an input to choose from");
        // All inputs for the first state, then all for the second.
        let pairs = || {
            states
                .iter()
                .flat_map(|x| inputs.iter().map(move |u| (x, u)))
        };
        let next: Vec<_> = pairs()
            .map(|(x, u)| system.step(x, u, self.time_step))
            .collect();
        let costs: Vec<_> = pairs().map(|(x, u)| self.time_step * cost(x, u)).collect();
        self.descend(network, states, |network| {
            let later = network.values(&next);
            let totals: Vec<_> = costs
                .iter()
                .zip(later)
                .map(|(cost, later)| cost + self.discount * later)
                .collect();
            totals
                .chunks(inputs.len())
                .map(|totals| totals.iter().copied().fold(f64::INFINITY, f64::min))
                .collect()
        })
    }

    /// Fits the cost-to-go of the best policy among all inputs within limits, for a cost of `state_cost(x) + effort` per second and a system that is
    /// linear in its input. The result is as in [`fit`](Self::fit).
    ///
    /// # Panics
    ///
    /// If there is no state, or if the system is not linear in its input at one of them, or gives NaN or infinity.
    pub fn fit_smooth<const N: usize, const M: usize>(
        &self,
        network: &mut ValueNetwork<N>,
        system: &impl System<N, M>,
        states: &[SVector<f64, N>],
        effort: &Effort<M>,
        state_cost: impl Fn(&SVector<f64, N>) -> f64,
    ) -> Vec<f64> {
        let ahead: Vec<_> = states
            .iter()
            .map(|x| Ahead::new(system, *x, self.time_step, state_cost(x)))
            .collect();
        self.descend(network, states, |network| {
            let (costs, next): (Vec<_>, Vec<_>) = ahead
                .iter()
                .zip(network.slopes(states))
                .map(|(ahead, slope)| {
                    let u = self.follow(ahead, effort, &slope);
                    let cost = self.time_step * (ahead.cost + effort.cost(&u));
                    (cost, ahead.drift + ahead.push * u)
                })
                .unzip();
            costs
                .iter()
                .zip(network.values(&next))
                .map(|(cost, later)| cost + self.discount * later)
                .collect()
        })
    }

    /// The best input from the list in a state.
    ///
    /// # Panics
    ///
    /// If there is no input.
    pub fn best<const N: usize, const M: usize>(
        &self,
        network: &ValueNetwork<N>,
        system: &impl System<N, M>,
        inputs: &[SVector<f64, M>],
        cost: impl Fn(&SVector<f64, N>, &SVector<f64, M>) -> f64,
        x: &SVector<f64, N>,
    ) -> SVector<f64, M> {
        let total = |u: &SVector<f64, M>| {
            let later = network.value(&system.step(x, u, self.time_step));
            self.time_step * cost(x, u) + self.discount * later
        };
        let best = inputs
            .iter()
            .map(|u| (total(u), *u))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        best.expect("needs an input to choose from").1
    }

    /// The best input in a state according to the slope of the network.
    ///
    /// # Panics
    ///
    /// If the system is not linear in its input there, or gives NaN or infinity.
    pub fn best_smooth<const N: usize, const M: usize>(
        &self,
        network: &ValueNetwork<N>,
        system: &impl System<N, M>,
        effort: &Effort<M>,
        x: &SVector<f64, N>,
    ) -> SVector<f64, M> {
        let slope = network.slopes(core::slice::from_ref(x))[0];
        self.follow(&Ahead::new(system, *x, self.time_step, 0.0), effort, &slope)
    }

    fn follow<const N: usize, const M: usize>(
        &self,
        ahead: &Ahead<N, M>,
        effort: &Effort<M>,
        slope: &SVector<f64, N>,
    ) -> SVector<f64, M> {
        // The effort counts for the whole step, and the slope for its end.
        effort.best(&(ahead.push.tr_mul(slope) * (self.discount / self.time_step)))
    }

    /// Moves the network toward the `goals` of each round.
    fn descend<const N: usize>(
        &self,
        network: &mut ValueNetwork<N>,
        states: &[SVector<f64, N>],
        goals: impl Fn(&ValueNetwork<N>) -> Vec<f64>,
    ) -> Vec<f64> {
        assert!(!states.is_empty(), "needs a state to learn from");
        let encoded = network.encode(states);
        let mut adam = Adam::new(self.learning_rate);
        let mut rng = Rng::seed_from_u64(self.seed);
        let mut losses = Vec::with_capacity(self.rounds);
        for _ in 0..self.rounds {
            let goals = goals(network);
            let goals = Mat::from_fn(1, goals.len(), |_, j| goals[j] / network.size);
            let mut loss = f64::NAN;
            for _ in 0..self.steps {
                loss = if let Some(batch) = self.batch {
                    let chosen: Vec<_> = (0..batch).map(|_| rng.below(states.len())).collect();
                    let x = select_columns(encoded.as_ref(), &chosen);
                    let y = select_columns(goals.as_ref(), &chosen);
                    let network = &mut network.network;
                    network.train_step(x.as_ref(), y.as_ref(), Loss::Mse, &mut adam)
                } else {
                    let (x, y) = (encoded.as_ref(), goals.as_ref());
                    network.network.train_step(x, y, Loss::Mse, &mut adam)
                };
            }
            losses.push(loss);
        }
        losses
    }
}

#[cfg(test)]
mod tests {
    use skeg::nalgebra::Vector2;

    use super::*;

    #[test]
    fn slopes_match_small_differences() {
        let network = ValueNetwork::new([Input::Angle, Input::Number { size: 5.0 }], &[8, 8], 3)
            .with_cost_of(7.0);
        let x = Vector2::new(2.0, -3.0);
        let slope = network.slopes(&[Vector2::zeros(), x])[1];
        for k in 0..2 {
            let step = Vector2::ith(k, 1e-6);
            let difference = (network.value(&(x + step)) - network.value(&(x - step))) / 2e-6;
            assert!((slope[k] - difference).abs() < 1e-8);
        }
        let turned = x + Vector2::new(core::f64::consts::TAU, 0.0);
        assert!((network.value(&x) - network.value(&turned)).abs() < 1e-14);
    }

    /// With biases of 0 at the start, this ends at the average, 2/3.
    #[test]
    fn it_learns_something_that_is_the_same_on_both_sides() {
        let states: Vec<_> = (-10..=10)
            .map(|k| Vector2::new(f64::from(k) / 10.0, 0.0))
            .collect();
        let mut network = ValueNetwork::new([Input::Number { size: 1.0 }; 2], &[8, 8], 1);
        let training = Training {
            rounds: 1,
            steps: 1500,
            ..Training::default()
        };
        training.descend(&mut network, &states, |_| {
            states.iter().map(|x| 2.0 * x[0] * x[0]).collect()
        });
        let ends = [0.0, 1.0].map(|q| network.value(&Vector2::new(q, 0.0)));
        assert!(
            ends[0].abs() < 0.1 && (ends[1] - 2.0).abs() < 0.2,
            "{ends:?}"
        );
    }
}
