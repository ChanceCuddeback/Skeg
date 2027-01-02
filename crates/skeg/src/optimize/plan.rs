use nalgebra::{RowSVector, SMatrix, SVector};
use num_traits::float::FloatCore;

use super::{
    AnyTask,
    curved::{Curved, slopes},
    sets::Set,
    tube::Reach,
};
use crate::{
    Policy,
    manifold::Space,
    real::{Real, all_finite, real, symmetric},
};

/// Where a plan leads, and how to get back to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub(super) struct Track<S, const N: usize, const M: usize, const H: usize> {
    /// The inputs of all steps.
    pub inputs: SMatrix<S, M, H>,
    /// The state before each step, and the one after the last, as [coordinates](Space::coordinates).
    pub states: SMatrix<S, N, H>,
    pub end: SVector<S, N>,
    /// How much to add to each input for each unit that the state is off.
    pub gains: SVector<SMatrix<S, M, N>, H>,
}

impl<S: Real, const N: usize, const M: usize, const H: usize> Track<S, N, M, H> {
    pub fn blank() -> Self {
        Self {
            inputs: SMatrix::zeros(),
            states: SMatrix::zeros(),
            end: SVector::zeros(),
            gains: SVector::repeat(SMatrix::zeros()),
        }
    }

    /// The states that some inputs lead to. There are no gains yet.
    pub fn new<P: AnyTask<S, N, M, C>, const C: usize>(
        task: &P,
        from: &SVector<S, N>,
        inputs: SMatrix<S, M, H>,
    ) -> Self {
        let mut track = Self {
            inputs,
            ..Self::blank()
        };
        let mut state = P::State::at(from);
        for k in 0..H {
            track.states.set_column(k, &state.coordinates());
            state = task.next(k, &state, &inputs.column(k).into_owned());
        }
        track.end = state.coordinates();
        track
    }

    /// The state after step `k`, as coordinates.
    fn after(&self, k: usize) -> SVector<S, N> {
        if k + 1 < H {
            self.states.column(k + 1).into_owned()
        } else {
            self.end
        }
    }

    /// How the state after step `k` changes with the one before it and with the input.
    fn slopes<P: AnyTask<S, N, M, C>, const C: usize>(
        &self,
        task: &P,
        k: usize,
    ) -> (SMatrix<S, N, N>, SMatrix<S, N, M>) {
        let state = P::State::at(&self.states.column(k).into_owned());
        let input = self.inputs.column(k).into_owned();
        let next = task.next(
            k,
            &state.moved(&Curved::states(&SVector::zeros())),
            &Curved::inputs(&input),
        );
        let (_, a, b) = slopes(&P::State::at(&self.after(k)).step_to(&next));
        (a, b)
    }

    /// Finds the gains that are best if errors count as much as `weights` says for the state and for the
    /// input. (This is known as a time-varying LQR.)
    ///
    /// It takes the last step to go on for as long as the whole plan. Otherwise there would be almost no
    /// gain at the end, since nothing seems to come after it. But if the next plan is late, that is just
    /// where it is needed.
    pub fn stabilize<P: AnyTask<S, N, M, C>, const C: usize>(
        &mut self,
        task: &P,
        (state, input): &(SVector<S, N>, SVector<S, M>),
    ) {
        let (q, r) = (
            SMatrix::from_diagonal(state),
            SMatrix::<S, M, M>::from_diagonal(input),
        );
        let mut later = q;
        for k in (0..H).rev() {
            let (a, b) = self.slopes(task, k);
            for _ in 0..if k + 1 == H { H + 1 } else { 1 } {
                let push = b.transpose() * later;
                let gain = (r + push * b)
                    .cholesky()
                    .map(|root| -root.solve(&(push * a)))
                    .filter(all_finite)
                    // Without one, it is just the plan.
                    .unwrap_or_else(SMatrix::zeros);
                self.gains[k] = gain;
                let closed = a + b * gain;
                later = q
                    + gain.transpose() * r * gain
                    + symmetric(closed.transpose() * later * closed);
            }
        }
    }

    /// What to do in a state during step `k`, when `part` of that step is over. It may be more than is
    /// allowed. `None` after the end.
    pub fn command<X: Space<S, N>>(&self, state: &X, k: usize, part: S) -> Option<SVector<S, M>> {
        if k >= H {
            return None;
        }
        let here = X::at(&self.states.column(k).into_owned());
        let next = X::at(&self.after(k));
        let planned = here.plus(&(next.minus(&here) * part));
        Some(self.inputs.column(k) + self.gains[k] * state.minus(&planned))
    }
}

/// A plan that a fast loop can follow while the next one is still in the making.
///
/// It says more than what to do in each step: it also corrects the input for how far the state is from
/// where the plan expected it. Something unstable needs that. With the planned inputs alone, a pendulum
/// that is off by 1° falls over within a second.
///
/// Get one from [`Mpc::plan`](crate::optimize::Mpc::plan) or [`Ilqr::plan`](crate::optimize::ilqr::Ilqr::plan),
/// or hand over [one from a computer](Self::new). Each [`command`](Policy::command) is
/// [allowed](super::Task::allowed), but [other limits](super::Task::excess) are up to the plan.
///
/// `age` counts from the moment that the plan starts, which is when the state was measured. It takes
/// some time until a plan is ready, so its first steps are often never used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan<S, P, const N: usize, const M: usize, const H: usize, const C: usize = 0> {
    pub(super) task: P,
    /// How long a step is, in seconds.
    pub(super) step: S,
    pub(super) track: Track<S, N, M, H>,
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize> Plan<S, P, N, M, H, C>
where
    S: Real,
    P: AnyTask<S, N, M, C>,
{
    /// A plan that was made somewhere else, such as on a computer with much more time.
    ///
    /// `seconds` is how long a step is. `states` are the ones before each step, and `end` is the one after
    /// the last. All they have to do is fit the `inputs` and the task, because nothing here checks that.
    ///
    /// `gains` say how to stay on the plan, as for a [`StateFeedback`](crate::feedback::StateFeedback):
    /// `input = planned input + gain * (planned state - state)`. So the gains of a time-varying LQR fit as
    /// they are, if they are for a law like `u = u₀ - K (x - x₀)`. If the design has another sign, turn it
    /// around first.
    ///
    /// States that are not vectors have to be [coordinates](Space::coordinates), and gains are about steps between them.
    ///
    /// `None` if `seconds` is not above 0, or if there is NaN or infinity in any of the others.
    ///
    /// ```
    /// use skeg::{Policy, nalgebra::{Matrix1, SMatrix, Vector1}, real::Real};
    /// use skeg::optimize::{Number, Plan, Task, sets::{Range, Set}};
    ///
    /// /// Something that moves by its input in each step.
    /// struct Slide;
    /// # impl<S: Real> Task<S, 1, 1> for Slide {
    /// #     fn next<T: Number<S>>(&self, x: &Vector1<T>, u: &Vector1<T>) -> Vector1<T> {
    /// #         x + u
    /// #     }
    /// #     fn cost<T: Number<S>>(&self, _: usize, x: &Vector1<T>, u: &Vector1<T>) -> T {
    /// #         x[0].squared() + u[0].squared()
    /// #     }
    /// #     fn final_cost<T: Number<S>>(&self, x: &Vector1<T>) -> T {
    /// #         x[0].squared()
    /// #     }
    /// #     fn allowed(&self) -> impl Set<S, 1> {
    /// #         Range::within(S::one())
    /// #     }
    /// # }
    ///
    /// // From 0 to 0.6 in three steps of 0.1 s.
    /// let (inputs, states) = (SMatrix::repeat(0.2), SMatrix::from([[0.0], [0.2], [0.4]]));
    /// let gains = [Matrix1::new(0.5); 3];
    /// let plan = Plan::<f32, _, 1, 1, 3>::new(Slide, 0.1, inputs, states, Vector1::new(0.6), gains)
    ///     .expect("all numbers are finite");
    ///
    /// // In the second step, it is 0.1 too far. So it does a bit less.
    /// let input = plan.command(&Vector1::new(0.3), 0.1).expect("the plan is not over");
    /// assert!((input[0] - 0.15).abs() < 1e-6);
    /// ```
    pub fn new(
        task: P,
        seconds: S,
        inputs: SMatrix<S, M, H>,
        states: SMatrix<S, N, H>,
        end: SVector<S, N>,
        gains: [SMatrix<S, M, N>; H],
    ) -> Option<Self> {
        let is_fine = seconds > S::zero()
            && FloatCore::is_finite(seconds)
            && all_finite(&inputs)
            && all_finite(&states)
            && all_finite(&end)
            && gains.iter().all(all_finite);
        is_fine.then(|| Self {
            task,
            step: seconds,
            track: Track {
                inputs,
                states,
                end,
                gains: SVector::from(gains.map(|gain| -gain)),
            },
        })
    }

    /// How it corrects the input in step `k`, as for a [`StateFeedback`](crate::feedback::StateFeedback).
    /// `None` after the end. All zeros if there is no feedback.
    pub fn gain(&self, k: usize) -> Option<SMatrix<S, M, N>> {
        (k < H).then(|| -self.track.gains[k])
    }

    /// The same plan with new gains to stay on it, which it finds with an LQR along the plan. For the weights, see
    /// [`Mpc::with_feedback`](crate::optimize::Mpc::with_feedback).
    ///
    /// The gains of an [`Ilqr`](crate::optimize::ilqr::Ilqr) are 0 where an input is at its limit. These are not.
    #[must_use]
    pub fn with_feedback(mut self, state: SVector<S, N>, input: SVector<S, M>) -> Self {
        self.track.stabilize(&self.task, &(state, input));
        self
    }

    /// How far gusts can push this away from its limits while the gains pull it back.
    ///
    /// `gusts` says what the strongest gust of each kind adds to the state in one step, one column for each, as for a
    /// [`Tube`](super::tube::Tube). The start is known exactly. It takes the system to be linear close to the plan, so this
    /// is only right for gusts that are not too strong.
    ///
    /// Together with [`with_feedback`](Self::with_feedback), it takes a bit longer than a round of an
    /// [`Ilqr`](crate::optimize::ilqr::Ilqr). The time grows with the square of the number of steps.
    ///
    /// Limits must not depend on [notes](Space::COMPLETE) of a state, because a plan has none.
    ///
    /// Give the result to a [`Careful`](super::tube::Careful) task, and the next plan leaves that much room.
    pub fn reach<const W: usize>(&self, gusts: &SMatrix<S, N, W>) -> Reach<S, M, H, C> {
        let track = &self.track;
        let mut closed = [SMatrix::<S, N, N>::zeros(); H];
        let mut reach = Reach::none();
        for k in 0..H {
            let gain = &track.gains[k];
            let (a, b) = track.slopes(&self.task, k);
            closed[k] = a + b * gain;
            // What a change along this at step `k` can come from: the gusts of all steps before.
            let so_far = |mut along: RowSVector<S, N>| {
                let mut sum = S::zero();
                for closed in closed[..k].iter().rev() {
                    sum += (along * gusts).lp_norm(1);
                    along *= closed;
                }
                sum
            };
            for i in 0..M {
                reach.inputs[(i, k)] = so_far(gain.row(i).into_owned());
            }
            if C > 0 {
                let after = P::State::at(&track.after(k));
                let after = after.moved(&Curved::states(&SVector::zeros()));
                let input = Curved::inputs(&track.inputs.column(k).into_owned());
                let (_, x, u) = slopes(&self.task.excess(k, &after, &input));
                for i in 0..C {
                    let (x, u) = (x.row(i), u.row(i));
                    reach.excess[(i, k)] =
                        (x * gusts).lp_norm(1) + so_far(x * closed[k] + u * gain);
                }
            }
        }
        reach
    }

    /// The state that it expects after the last step. If a state is not a vector, these are its
    /// [coordinates](Space::coordinates).
    pub const fn end(&self) -> &SVector<S, N> {
        &self.track.end
    }

    /// The planned inputs, one column for each step.
    pub const fn inputs(&self) -> &SMatrix<S, M, H> {
        &self.track.inputs
    }

    /// The state that it expects before each step, one column for each. If a state is not a vector, these are its
    /// [coordinates](Space::coordinates).
    pub const fn states(&self) -> &SMatrix<S, N, H> {
        &self.track.states
    }

    /// How long it is good for, in seconds from its start.
    pub fn seconds(&self) -> S {
        self.step * real(H as f64)
    }
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize> Policy
    for Plan<S, P, N, M, H, C>
where
    S: Real,
    P: AnyTask<S, N, M, C>,
{
    type Scalar = S;
    type State = P::State;
    type Command = SVector<S, M>;

    fn command(&self, state: &P::State, age: S) -> Option<SVector<S, M>> {
        if !(all_finite(&state.coordinates()) && age >= S::zero()) {
            return None;
        }
        let steps = age / self.step;
        let k = steps.to_usize()?;
        let mut command = self.track.command(state, k, steps - real(k as f64))?;
        // A limit would turn NaN into some number.
        if !all_finite(&command) {
            return None;
        }
        self.task.allowed().project(&mut command);
        Some(command)
    }
}

/// What a policy would do from a state on, step by step, as far as that is allowed. `None` if it has no answer on the way.
pub(super) fn inputs_of<S: Real, L, const M: usize, const H: usize>(
    policy: &L,
    from: &L::State,
    step: S,
    allowed: &impl Set<S, M>,
    next: impl Fn(usize, &L::State, &SVector<S, M>) -> L::State,
) -> Option<SMatrix<S, M, H>>
where
    L: Policy<Scalar = S, Command = SVector<S, M>>,
    L::State: Copy,
{
    let mut inputs = SMatrix::<S, M, H>::zeros();
    let mut state = *from;
    for k in 0..H {
        // A hair more than the start of the step. If rounding made it less, a plan would say what to do in the step before.
        let age = step * real::<S>(k as f64) * (S::one() + S::epsilon() * real(4.0));
        let mut input = policy.command(&state, age)?;
        if !all_finite(&input) {
            return None;
        }
        allowed.project(&mut input);
        inputs.set_column(k, &input);
        state = next(k, &state, &input);
    }
    Some(inputs)
}
