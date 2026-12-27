//! LQR-trees: many stabilized trajectories that cover the state space.
//!
//! One plan with feedback works around one path. A tree of them works from everywhere: the root is an LQR that holds the goal,
//! each branch is a [funnel](crate::funnel) that ends inside another branch or the root, and it grows until random states
//! are nearly always inside some funnel already. What the robot does then takes no planning any more. It looks up a funnel, follows
//! it, and enters the next one.
//!
//! 1. Take a random state. If the tree covers it, take another one.
//! 2. Plan a way from there to the goal, with whatever finds one. [`Reach`] is a task for [`Mpc`](skeg::optimize::Mpc)
//!    that does.
//! 3. Follow the plan until it first gets well inside the tree. Cut it off there.
//! 4. Make a funnel around the rest, whose end fits into the region that it enters.
//!
//! [`LqrTree::cover`] does that. The result runs on a chip with [`skeg::region::Switch`]: get the list from
//! [`LqrTree::stages`]. As each branch leads to one that was there before, it always arrives at the root in the end.
//!
//! This is the algorithm of Tedrake, Manchester, Tobenkin and Roberts, but the funnels come from simulations
//! instead of sums of squares. So the [limits](crate::funnel#what-it-cannot-do) of that apply.
//!
//! It is for few dimensions. The number of funnels that it takes to fill a space grows fast with each
//! dimension, and so does the table that the chip has to look through.

use nalgebra::{SMatrix, SVector};
use rand::Rng;
use skeg::{
    feedback::StateFeedback,
    optimize::{
        Number, Task,
        sets::{Range, Set},
    },
    real::{Real, real},
    region::{Funnel, Knot, Region, Stage},
    sim::rk4,
};

use crate::{
    System,
    funnel::{Search, Weights, level_of_half_a_turn, level_that_fits, shrink, stabilize},
};

/// States and inputs from a start to somewhere. Each input lasts for one step of the tree.
#[derive(Clone, Debug, PartialEq)]
pub struct Path<const N: usize, const M: usize> {
    /// The states before each input, and the one after the last.
    pub states: Vec<SVector<f64, N>>,
    /// The inputs.
    pub inputs: Vec<SVector<f64, M>>,
}

/// A funnel of a tree.
#[derive(Clone, Debug, PartialEq)]
pub struct Branch<const N: usize, const M: usize> {
    /// Its knots, one step apart.
    pub knots: Vec<Knot<f64, N, M>>,
    /// The [stage](LqrTree::stages) that it leads into: 0 is the root, and 1 the first branch.
    pub into: usize,
}

/// How a tree grows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Growth<const N: usize, const M: usize> {
    /// For the feedback along each branch.
    pub weights: Weights<N, M>,
    /// How to look for the size of each funnel.
    pub search: Search,
    /// A plan ends as soon as it is this far inside the tree, as part of the level: above 0 and below 1. The end of the
    /// funnel takes the rest of the room there. 0.2 is a good start.
    pub join: f64,
    /// How much larger than the level of its end that of each funnel can be. The search begins there, unless
    /// that would be more than half a turn.
    pub widest: f64,
}

/// A root that holds the goal, and branches that lead there. See the [module docs](self).
#[derive(Clone, Debug, PartialEq)]
pub struct LqrTree<const N: usize, const M: usize> {
    root: Region<f64, N>,
    gain: SMatrix<f64, M, N>,
    limit: f64,
    step: f64,
    branches: Vec<Branch<N, M>>,
}

impl<const N: usize, const M: usize> LqrTree<N, M> {
    /// Only the root: `u = −gain · (x − center)`, limited to `±limit`, which works inside `root`. For how large that is, see
    /// [`shrink_region`](crate::funnel::shrink_region).
    ///
    /// `step` is the time from one knot of a branch to the next, in seconds.
    ///
    /// # Panics
    ///
    /// If the limit or the step is not above 0.
    pub fn new(root: Region<f64, N>, gain: SMatrix<f64, M, N>, limit: f64, step: f64) -> Self {
        assert!(limit > 0.0 && step > 0.0, "limit and step must be above 0");
        Self {
            root,
            gain,
            limit,
            step,
            branches: Vec::new(),
        }
    }

    /// The branches, in the order in which they grew.
    pub fn branches(&self) -> &[Branch<N, M>] {
        &self.branches
    }

    /// The time from one knot to the next, in seconds.
    pub const fn step(&self) -> f64 {
        self.step
    }

    /// The list for a [`Switch`](skeg::region::Switch).
    pub fn stages(&self) -> Vec<Stage<'_, f64, N, M, StateFeedback<f64, N, M>>> {
        let root = Stage::Hold {
            region: self.root,
            policy: StateFeedback::towards(self.root.center, self.gain).with_limit(self.limit),
        };
        core::iter::once(root)
            .chain(self.branches.iter().map(|branch| {
                Stage::Follow(Funnel::new(&branch.knots, self.step).with_limit(self.limit))
            }))
            .collect()
    }

    /// The first stage that has the state in the innermost `part` of its region, and that region. In a funnel, it is that
    /// of the last such knot.
    fn find(&self, x: &SVector<f64, N>, part: f64) -> Option<(usize, Region<f64, N>)> {
        let inside = |region: &Region<f64, N>| region.value(x) <= region.level * part;
        if inside(&self.root) {
            return Some((0, self.root));
        }
        self.branches.iter().enumerate().find_map(|(i, branch)| {
            let starts = &branch.knots[..branch.knots.len() - 1];
            let knot = starts.iter().rfind(|knot| inside(&knot.region))?;
            Some((i + 1, knot.region))
        })
    }

    /// Whether a switch would know what to do in this state.
    pub fn covers(&self, x: &SVector<f64, N>) -> bool {
        self.find(x, 1.0).is_some()
    }

    /// Makes a branch out of the part of a path before it gets into the tree.
    ///
    /// `false` if the path never does that, or if the funnel around it gets no size. Then the tree is as before.
    ///
    /// # Panics
    ///
    /// If there is not one state more than inputs.
    pub fn grow(
        &mut self,
        system: &impl System<N, M>,
        path: &Path<N, M>,
        growth: &Growth<N, M>,
        rng: &mut impl Rng,
    ) -> bool {
        let Path { states, inputs } = path;
        assert_eq!(states.len(), inputs.len() + 1, "one state more than inputs");
        let Some((end, (into, outer))) = states
            .iter()
            .enumerate()
            .skip(1)
            .find_map(|(k, x)| Some((k, self.find(x, growth.join)?)))
        else {
            return false;
        };
        let Some(mut knots) = stabilize(
            system,
            &states[..=end],
            &inputs[..end],
            self.step,
            &growth.weights,
            &outer.shape,
            self.root.angles.into(),
        ) else {
            return false;
        };
        let Some(last) = level_that_fits(&knots[end].region, &outer, 1.0) else {
            return false;
        };
        for knot in &mut knots {
            let most = level_of_half_a_turn(&knot.region).unwrap_or(0.0);
            knot.region.level = most.min(last * growth.widest);
        }
        knots[end].region.level = last;
        if !knots.iter().all(|knot| knot.region.level > 0.0) {
            return false;
        }
        let searched = shrink(
            system,
            &mut knots,
            self.step,
            self.limit,
            &growth.search,
            rng,
        );
        // A funnel that hardly has a width covers nothing but the plan.
        let is_thin = knots.iter().any(|knot| knot.region.level < 1e-3 * last);
        if !searched.settled || is_thin {
            return false;
        }
        self.branches.push(Branch { knots, into });
        true
    }

    /// Grows until `streak` random states in a row were covered already, or until there are `most` branches.
    ///
    /// `sample` gives random states, and `plan` finds a path from one of them, if it can. Its steps are those of the tree.
    /// Returns how many of the states got no branch, although they needed one.
    pub fn cover<R: Rng>(
        &mut self,
        system: &impl System<N, M>,
        mut sample: impl FnMut(&mut R) -> SVector<f64, N>,
        mut plan: impl FnMut(&SVector<f64, N>) -> Option<Path<N, M>>,
        growth: &Growth<N, M>,
        (streak, most): (usize, usize),
        rng: &mut R,
    ) -> usize {
        let (mut covered, mut given_up) = (0, 0);
        while covered < streak && self.branches.len() < most && given_up < most {
            let x = sample(rng);
            if self.covers(&x) {
                covered += 1;
                continue;
            }
            covered = 0;
            if !plan(&x).is_some_and(|path| self.grow(system, &path, growth, rng)) {
                given_up += 1;
            }
        }
        given_up
    }
}

/// Go to a goal and arrive there after the last step: a [`Task`] for an [`Mpc`](skeg::optimize::Mpc).
///
/// The cost is about `xᵀ Q x + uᵀ R u` per second, for the distance to the goal, and at the end `strength` times a cost-to-go. An
/// angle counts the short way, smoothly: `2 − 2 cos` instead of its square.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reach<P, const N: usize, const M: usize> {
    /// The model.
    pub system: P,
    /// Center: the goal. Shape: the cost-to-go there, such as that of an LQR. The level does not matter.
    pub goal: Region<f64, N>,
    /// How much each number of the state and of the input counts per second: the diagonals of `Q` and `R`.
    pub weights: (SVector<f64, N>, SVector<f64, M>),
    /// How much more the end counts than its cost-to-go. With 10 or more, the plan really arrives, if there is time enough.
    pub strength: f64,
    /// The largest input.
    pub limit: f64,
    /// The time of a step in seconds.
    pub step: f64,
}

impl<P, const N: usize, const M: usize> Reach<P, N, M> {
    /// For each number of the state, how far it is off, once so that it is right in products and once squared.
    fn off<S: Real, T: Number<S>>(&self, x: &SVector<T, N>) -> SVector<(T, T), N> {
        SVector::from_fn(|i, _| {
            let off = x[i] - real::<S>(self.goal.center[i]);
            if self.goal.angles[i] {
                let (sin, cos) = off.sin_cos();
                (sin, (T::one() - cos) * real::<S>(2.0))
            } else {
                (off, off * off)
            }
        })
    }
}

impl<S: Real, P: System<N, M>, const N: usize, const M: usize> Task<S, N, M> for Reach<P, N, M> {
    fn next<T: Number<S>>(&self, x: &SVector<T, N>, u: &SVector<T, M>) -> SVector<T, N> {
        rk4(|x| self.system.rates(x, u), x, real(self.step))
    }

    fn cost<T: Number<S>>(&self, _: usize, x: &SVector<T, N>, u: &SVector<T, M>) -> T {
        let off = self.off(x);
        let per_step = |weight: f64| real::<S>(weight * self.step);
        let state = (0..N).fold(T::zero(), |sum, i| {
            sum + off[i].1 * per_step(self.weights.0[i])
        });
        (0..M).fold(state, |sum, i| {
            sum + u[i] * u[i] * per_step(self.weights.1[i])
        })
    }

    fn final_cost<T: Number<S>>(&self, x: &SVector<T, N>) -> T {
        let off = self.off(x);
        let mut sum = T::zero();
        for i in 0..N {
            for j in 0..N {
                let product = if i == j {
                    off[i].1
                } else {
                    off[i].0 * off[j].0
                };
                sum += product * real::<S>(self.goal.shape[(i, j)] * self.strength);
            }
        }
        sum
    }

    fn allowed(&self) -> impl Set<S, M> {
        Range::within(real(self.limit))
    }
}
