use nalgebra::{SMatrix, SVector};
use num_traits::float::FloatCore;

use super::{
    Task,
    number::{jacobian, varying},
    sets::Set,
};
use crate::{
    Policy,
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
    /// The state before each step, and the one after the last.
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
    pub fn new<P: Task<S, N, M, C>, const C: usize>(
        task: &P,
        from: &SVector<S, N>,
        inputs: SMatrix<S, M, H>,
    ) -> Self {
        let mut track = Self {
            inputs,
            end: *from,
            ..Self::blank()
        };
        for k in 0..H {
            track.states.set_column(k, &track.end);
            track.end = task.next(&track.end, &inputs.column(k).into_owned());
        }
        track
    }

    /// Finds the gains that are best if errors count as much as `weights` says for the state and for the
    /// input. (This is known as a time-varying LQR.)
    ///
    /// It takes the last step to go on for as long as the whole plan. Otherwise there would be almost no
    /// gain at the end, since nothing seems to come after it. But if the next plan is late, that is just
    /// where it is needed.
    pub fn stabilize<P: Task<S, N, M, C>, const C: usize>(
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
            let (x, u) = (
                self.states.column(k).into_owned(),
                self.inputs.column(k).into_owned(),
            );
            let a = jacobian(&task.next(&varying(&x), &u.map(Into::into)));
            let b = jacobian(&task.next(&x.map(Into::into), &varying(&u)));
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
    pub fn command(&self, state: &SVector<S, N>, k: usize, part: S) -> Option<SVector<S, M>> {
        if k >= H {
            return None;
        }
        let here = self.states.column(k).into_owned();
        let next = if k + 1 < H {
            self.states.column(k + 1).into_owned()
        } else {
            self.end
        };
        let planned = here + (next - here) * part;
        Some(self.inputs.column(k) + self.gains[k] * (state - planned))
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
/// [allowed](Task::allowed), but [other limits](Task::excess) are up to the plan.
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
    P: Task<S, N, M, C>,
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

    /// The state that it expects after the last step.
    pub const fn end(&self) -> &SVector<S, N> {
        &self.track.end
    }

    /// The planned inputs, one column for each step.
    pub const fn inputs(&self) -> &SMatrix<S, M, H> {
        &self.track.inputs
    }

    /// The state that it expects before each step, one column for each.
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
    P: Task<S, N, M, C>,
{
    type Scalar = S;
    type State = SVector<S, N>;
    type Command = SVector<S, M>;

    fn command(&self, state: &SVector<S, N>, age: S) -> Option<SVector<S, M>> {
        if !(all_finite(state) && age >= S::zero()) {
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
