//! Reinforcement learning (Brunton & Kutz, 2nd ed., Ch. 11; Sutton & Barto, 2nd ed.).
//!
//! # Foundations
//!
//! * [`env`](mod@env): the agent–environment loop as traits, Gymnasium-style.
//! * [`mdp`]: finite MDPs solved by dynamic programming (value and policy
//!   iteration) when the model is known.
//! * [`policy`]: stochastic tabular policies.
//! * [`features`]: feature maps for linear function approximation, incl. tile coding.
//! * [`tabular`]: model-free control from samples: Monte Carlo, SARSA, Q-learning.
//! * [`td`]: multi-step prediction: n-step TD, the λ-return, TD(λ) with traces.
//! * [`policy_gradient`]: REINFORCE with a linear-softmax policy.
//! * [`hjb`]: optimal nonlinear control from the HJB equation on a grid, the
//!   continuous-time counterpart of the Bellman equation.
//! * [`replay`], [`schedule`]: experience replay and ε schedules for deep RL.
//!
//! # Sutton & Barto, chapter by chapter
//!
//! | Chapter | Modules |
//! |---|---|
//! | 1 Introduction | [`tictactoe`] |
//! | 2 Bandits | [`bandit`] |
//! | 3–4 MDPs, dynamic programming | [`mdp`], [`mdps`] |
//! | 5 Monte Carlo | [`monte_carlo`], [`blackjack`], [`racetrack`] |
//! | 6 Temporal differences | [`td`], [`tabular`], [`td_control`], [`windy_grid`] |
//! | 7 n-step methods | [`td`], [`tabular`], [`n_step`] |
//! | 8 Planning | [`planning`], [`mcts`] |
//! | 9 Prediction with approximation | [`features`], [`prediction`] |
//! | 10 Control with approximation | [`control`], [`mountain_car`], [`queuing`] |
//! | 11 Off-policy with approximation | [`off_policy`] |
//! | 12 Eligibility traces | [`td`], [`tabular`], [`traces`] |
//! | 13 Policy gradients | [`policy_gradient`], [`actor_critic`] |
//! | 14 Psychology | [`conditioning`] |
//!
//! The items of the chapter modules are not re-exported here, because some share a
//! name: `off_policy::EmphaticTd` is the one-step method, `traces::EmphaticTd` the
//! one with traces.
//!
//! # Other environments
//!
//! * [`gridworld`]: grid worlds usable both as MDPs and as environments.
//! * [`cartpole`]: cart-pole balancing on the book's cart-pendulum model.
//! * [`corridor`]: the short corridor, where the optimal policy is stochastic.
//! * [`random_walk`]: the random walk, with known true values for prediction.
//!
//! This crate has no neural-network dependency. Deep agents (DQN, REINFORCE,
//! A2C) live in the chapter examples, which bring their own tensor library.

pub mod actor_critic;
pub mod bandit;
pub mod blackjack;
pub mod cartpole;
pub mod conditioning;
pub mod control;
pub mod corridor;
pub mod env;
pub mod features;
pub mod gridworld;
pub mod hjb;
pub mod mcts;
pub mod mdp;
pub mod mdps;
pub mod monte_carlo;
pub mod mountain_car;
pub mod n_step;
pub mod off_policy;
pub mod planning;
pub mod policy;
pub mod policy_gradient;
pub mod prediction;
pub mod queuing;
pub mod racetrack;
pub mod random_walk;
pub mod replay;
pub mod schedule;
pub mod tabular;
pub mod td;
pub mod td_control;
pub mod tictactoe;
pub mod traces;
pub mod windy_grid;

pub use cartpole::CartPole;
pub use corridor::ShortCorridor;
pub use env::{DiscreteActions, DiscreteStates, Environment, Step};
pub use gridworld::{Cell, GridWorld};
pub use hjb::{Axis, Grid2, HjbConfig, HjbSolution, solve_hjb};
pub use mdp::{
    DpSolution, FiniteMdp, Outcome, policy_evaluation, policy_iteration, value_iteration,
};
pub use policy_gradient::{Features, ReinforceConfig, SoftmaxPolicy, reinforce, sample_index};
pub use random_walk::RandomWalk;
pub use replay::{ReplayBuffer, Transition};
pub use schedule::LinearSchedule;
pub use tabular::{
    QTable, TabularConfig, Training, epsilon_greedy, monte_carlo_control, n_step_sarsa, q_learning,
    rollout, sarsa, sarsa_lambda,
};
pub use td::{Trace, lambda_return_offline, n_step_td, td_lambda};
