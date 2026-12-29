use core::task::Poll;

use nalgebra::{SMatrix, SVector};

use super::{
    Limit, Number, Status,
    limits::{Limited, Limits, Search},
    number::{add, varying},
    sets::Set,
};
use crate::{
    Anytime, Controller, Elapsed,
    format::Format,
    real::{Real, all_finite, real},
};

/// Something to minimize by choosing `M` numbers, with `C` limits.
///
/// Write the functions once for any [`Number`], and the solver works out the slopes. They should be
/// smooth: no `if`, no jumps and no corners.
pub trait Problem<S: Real, const M: usize, const C: usize = 0> {
    /// How bad a choice is.
    fn cost<T: Number<S>>(&self, choice: &SVector<T, M>) -> T;

    /// Which choices are allowed. The answer is always one of these, even an unfinished one.
    ///
    /// Put a limit here if one of the [`sets`](crate::optimize::sets) fits, because that is much faster
    /// than [`excess`](Self::excess).
    fn allowed(&self) -> impl Set<S, M>;

    /// Other limits. Each number must not be above 0, unless [`limit`](Self::limit) says something else.
    ///
    /// The solver may break these a bit, and says so in [`Answer::excess`]. All numbers should be of a
    /// similar size.
    fn excess<T: Number<S>>(&self, _choice: &SVector<T, M>) -> SVector<T, C> {
        SVector::from_element(T::zero())
    }

    /// What number `row` of [`excess`](Self::excess) has to do.
    fn limit(&self, _row: usize) -> Limit {
        Limit::NotAbove
    }
}

/// What an [`Optimizer`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct Answer<S, const M: usize> {
    /// The best choice. It is always [allowed](Problem::allowed).
    pub choice: SVector<S, M>,
    /// How good it is.
    pub status: Status,
    /// The most that it breaks one of the [other limits](Problem::excess). 0 if it keeps them all.
    pub excess: S,
    /// How much it computed. Each cost counts as one, and each gradient as three.
    pub passes: u32,
}

/// Finds the best choice for a [`Problem`], again and again while its parameters change.
///
/// Each time, it starts from the last answer. That saves most of the work if little has changed. If
/// there are several valleys, it finds the lowest point of the one where it starts, and not the lowest
/// of all.
///
/// For something that moves, use an [`Mpc`](crate::optimize::Mpc), which is faster for that.
///
/// ```
/// use skeg::{nalgebra::{Vector1, Vector2}, real::Real};
/// use skeg::optimize::{Limit, Number, Optimizer, Problem, Status, sets::{Range, Set}};
///
/// /// Two heaters share the work. The second one is worse, but the first one is small.
/// struct Heating {
///     watts: f32,
/// }
///
/// impl<S: Real> Problem<S, 2, 1> for Heating {
///     fn cost<T: Number<S>>(&self, p: &Vector2<T>) -> T {
///         p[0].squared() + p[1].squared() * T::constant(3.0)
///     }
///     fn allowed(&self) -> impl Set<S, 2> {
///         let most = nalgebra::convert::<f64, S>;
///         Range::new(Vector2::zeros(), Vector2::new(most(6.0), most(20.0)))
///     }
///     fn excess<T: Number<S>>(&self, p: &Vector2<T>) -> Vector1<T> {
///         Vector1::new(p[0] + p[1] - T::constant(self.watts.into()))
///     }
///     fn limit(&self, _: usize) -> Limit {
///         Limit::Zero // Neither more nor less.
///     }
/// }
/// # use skeg::nalgebra;
///
/// let mut optimizer = Optimizer::<f32, _, 2, 1>::new(Heating { watts: 4.0 });
/// let answer = optimizer.solve().expect("a valid problem");
/// assert_eq!(answer.status, Status::Solved);
/// assert!((answer.choice - Vector2::new(3.0, 1.0)).norm() < 0.02);
///
/// // Now it is colder.
/// optimizer.problem_mut().watts = 10.0;
/// let answer = optimizer.solve().expect("a valid problem");
/// assert!((answer.choice - Vector2::new(6.0, 4.0)).norm() < 0.02);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Optimizer<S, P, const M: usize, const C: usize = 0, const K: usize = 8> {
    problem: P,
    search: Search<S, M, 1, K>,
    memory: OptimizerState<S, M, C>,
    /// While it is searching: how much the limits count.
    run: Option<Limits<S, C, 1>>,
}

/// What an [`Optimizer`] remembers: its last answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct OptimizerState<S, const M: usize, const C: usize> {
    format: Format<1>,
    choice: SVector<S, M>,
    limits: Limits<S, C, 1>,
}

impl<S, P, const M: usize, const C: usize, const K: usize> Optimizer<S, P, M, C, K>
where
    S: Real,
    P: Problem<S, M, C>,
{
    /// Starts to look at zeros, unless you [`suggest`](Self::suggest) something else.
    pub fn new(problem: P) -> Self {
        let mut search = Search::new();
        search.weight = real(10.0);
        Self {
            problem,
            memory: OptimizerState {
                format: Format,
                choice: SVector::zeros(),
                limits: Limits::new(search.weight),
            },
            search,
            run: None,
        }
    }

    /// How much it may compute for one answer. Each cost counts as one, and each gradient as three. It is
    /// 500 unless you change it.
    #[must_use]
    pub const fn with_passes(mut self, most: u32) -> Self {
        self.search.passes = most;
        self
    }

    /// When an answer is good enough: if no number could lower the cost by more than about `tolerance`
    /// for each unit that it changes. It is 0.01 unless you change it.
    #[must_use]
    pub const fn with_tolerance(mut self, tolerance: S) -> Self {
        self.search.set_tolerance(tolerance);
        self
    }

    /// About the [other limits](Problem::excess): by how much they may be broken, and how strict it is
    /// about them at first. It gets stricter by itself if that does not do.
    ///
    /// They are 0.01 and 10 unless you change them. With a larger `weight`, it hurries to where the limits
    /// are kept before it looks at the cost. Then it breaks them less if it runs
    /// [out of time](Status::OutOfTime), but it can end up in a worse valley.
    #[must_use]
    pub fn with_limits(mut self, excess: S, weight: S) -> Self {
        self.search.excess = excess;
        self.search.weight = weight;
        self.memory.limits = Limits::new(weight);
        self
    }

    /// The problem.
    pub const fn problem(&self) -> &P {
        &self.problem
    }

    /// The problem, to change a parameter. That stops a search that has [begun](Anytime::begin).
    pub const fn problem_mut(&mut self) -> &mut P {
        self.run = None;
        &mut self.problem
    }

    /// Starts the next search here instead of at the last answer.
    pub const fn suggest(&mut self, choice: SVector<S, M>) {
        self.run = None;
        self.memory.choice = choice;
    }

    /// Finds the best choice. `None` if the cost or its slope is NaN or infinite at the start.
    pub fn solve(&mut self) -> Option<Answer<S, M>> {
        self.start();
        loop {
            // It ends, because its work is limited.
            if let Poll::Ready(answer) = self.go_on() {
                return answer;
            }
        }
    }

    fn go_on(&mut self) -> Poll<Option<Answer<S, M>>> {
        let Some(limits) = &mut self.run else {
            return Poll::Ready(None);
        };
        let Poll::Ready(outcome) = self.search.advance(&Written(&self.problem), limits) else {
            return Poll::Pending;
        };
        let limits = *limits;
        self.run = None;
        let choice = *self.search.best();
        // If time ran out before the first cost, nobody has checked it yet.
        Poll::Ready(outcome.ok().filter(|_| all_finite(&choice)).map(|outcome| {
            self.memory = OptimizerState {
                format: Format,
                choice,
                limits,
            };
            Answer {
                choice,
                status: outcome.status,
                excess: outcome.excess,
                passes: outcome.passes,
            }
        }))
    }

    fn start(&mut self) {
        let mut limits = self.memory.limits;
        self.search
            .begin(&Written(&self.problem), &mut limits, self.memory.choice);
        self.run = Some(limits);
    }
}

/// Its input is a new version of the problem, such as one with another target.
impl<S, P, const M: usize, const C: usize, const K: usize> Controller for Optimizer<S, P, M, C, K>
where
    S: Real,
    P: Problem<S, M, C> + Clone,
{
    type Scalar = S;
    type Input = P;
    type Output = Answer<S, M>;
    type State = OptimizerState<S, M, C>;

    fn step(&mut self, problem: &P, time: Elapsed<S>) -> Option<Answer<S, M>> {
        if !self.begin(problem, time) {
            return None;
        }
        self.finish()
    }

    fn state(&self) -> Self::State {
        self.memory
    }

    fn restore(&mut self, state: Self::State) {
        self.run = None;
        self.memory = state;
    }
}

/// Each portion is at most one gradient.
impl<S, P, const M: usize, const C: usize, const K: usize> Anytime for Optimizer<S, P, M, C, K>
where
    S: Real,
    P: Problem<S, M, C> + Clone,
{
    /// The time makes no difference, but it has to be valid.
    fn begin(&mut self, problem: &P, time: Elapsed<S>) -> bool {
        self.run = None;
        if !time.is_valid() {
            return false;
        }
        self.problem = problem.clone();
        self.start();
        true
    }

    fn advance(&mut self) -> Poll<Option<Answer<S, M>>> {
        self.go_on()
    }

    fn wrap_up(&mut self) {
        self.search.wrap_up();
    }
}

/// A [`Problem`] whose slopes come from its functions.
struct Written<'a, P>(&'a P);

impl<S, P, const M: usize, const C: usize> Limited<S, M, 1, C> for Written<'_, P>
where
    S: Real,
    P: Problem<S, M, C>,
{
    fn cost(&self, choice: &SVector<S, M>, limits: Option<&Limits<S, C, 1>>) -> S {
        let mut cost = self.0.cost(choice);
        if let Some(limits) = limits.filter(|_| C > 0) {
            cost += limits.cost(0, &self.0.excess(choice), |row| self.0.limit(row));
        }
        cost
    }

    fn gradient(
        &self,
        choice: &SVector<S, M>,
        limits: Option<&Limits<S, C, 1>>,
    ) -> (S, SVector<S, M>) {
        let choice = varying(choice);
        let cost = self.0.cost(&choice);
        let mut slopes = SVector::from(cost.slopes);
        let mut value = cost.value;
        if let Some(limits) = limits.filter(|_| C > 0) {
            let excess = self.0.excess(&choice);
            let values = excess.map(|over| over.value);
            value += limits.cost(0, &values, |row| self.0.limit(row));
            let pushes = limits.pushes(0, &values, |row| self.0.limit(row));
            add(&mut slopes, &excess, &pushes);
        }
        (value, slopes)
    }

    fn project(&self, choice: &mut SMatrix<S, M, 1>) {
        self.0.allowed().project(choice);
    }

    fn each_excess(&self, choice: &SVector<S, M>, mut f: impl FnMut(usize, &SVector<S, C>)) {
        if C > 0 {
            f(0, &self.0.excess(choice));
        }
    }

    fn limit(&self, row: usize) -> Limit {
        self.0.limit(row)
    }
}
