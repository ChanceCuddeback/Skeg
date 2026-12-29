//! Where to step if not every place is fine: stairs, stones, gaps.
//!
//! The ground has some flat pieces, and each foot has to land on one of them. Which one is a choice, and where on it is not: once somebody has chosen, the best places are a small convex problem
//! ([`Situation::solve_within`]). So everything here is a way to choose, a [`Planner`], and all of them get the same [`Choices`].

mod exact;
mod situation;

use num_traits::float::FloatCore;
use skeg::{
    nalgebra::{Rotation2, Vector2, Vector3},
    real::{Real, real},
};

pub use exact::Exact;
pub use situation::{Falling, PAIRS, Pair, Planned, STEPS, Situation};

/// The most sides that a piece of ground can have.
pub const EDGES: usize = 8;
/// The most pieces of ground that it chooses from in each step.
pub const PIECES: usize = 6;

/// One side of a piece of ground: all places with `way · place ≤ most` are on the inner side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge<S> {
    /// Outwards, with a length of 1.
    pub way: Vector2<S>,
    /// In m.
    pub most: S,
}

/// A flat piece of ground without holes and with straight sides that nowhere bend inwards, seen from above in the axes of the room.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Region<S> {
    /// Its sides.
    pub edges: [Option<Edge<S>>; EDGES],
    /// Some place on its plane.
    pub at: Vector3<S>,
    /// Which way it pushes, with a length of 1.
    pub up: Vector3<S>,
}

impl<S: Real> Region<S> {
    /// How high it is there.
    pub fn height(&self, place: &Vector2<S>) -> S {
        let away = place - self.at.xy();
        self.at.z - away.dot(&self.up.xy()) / self.up.z
    }

    /// How far a place is beyond the side that it is furthest beyond, in m. Below 0 inside.
    pub fn beyond(&self, place: &Vector2<S>) -> S {
        self.edges
            .iter()
            .flatten()
            .map(|edge| edge.way.dot(place) - edge.most)
            .fold(-<S as FloatCore>::infinity(), FloatCore::max)
    }

    /// Moves it.
    pub fn shift(&mut self, by: &Vector2<S>) {
        for edge in self.edges.iter_mut().flatten() {
            edge.most += edge.way.dot(by);
        }
        self.at.x += by.x;
        self.at.y += by.y;
    }

    /// What is in both. `None` if that has more than [`EDGES`] sides.
    #[must_use]
    pub fn and(&self, other: &Self) -> Option<Self> {
        let mut both = *self;
        for edge in other.edges.iter().flatten() {
            let same = both
                .edges
                .iter_mut()
                .flatten()
                .find(|its| its.way.dot(&edge.way) > real(0.999_99));
            if let Some(same) = same {
                same.most = FloatCore::min(same.most, edge.most);
            } else {
                *both.edges.iter_mut().find(|its| its.is_none())? = Some(*edge);
            }
        }
        Some(both)
    }

    /// Where the middle of a foot can be, so that all of its points are inside, and `margin` more. The points are from the middle of the foot, as seen by the robot, which is turned to `heading`.
    #[must_use]
    pub fn for_foot(
        &self,
        points: &(impl Iterator<Item = Vector2<S>> + Clone),
        heading: S,
        margin: S,
    ) -> Self {
        let turned = Rotation2::new(heading);
        let mut own = *self;
        for edge in own.edges.iter_mut().flatten() {
            let far = points
                .clone()
                .map(|point| edge.way.dot(&(turned * point)))
                .fold(S::zero(), FloatCore::max);
            edge.most -= far + margin;
        }
        own
    }
}

/// What each of the next steps can choose from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Choices<S> {
    /// For each step, the regions for the middle of the feet that land. If all of them are `None`, every place is fine.
    pub regions: [[Option<Region<S>>; PIECES]; STEPS],
    /// Where the first one was about to land. It should not change its mind for nothing.
    pub kept: Option<Vector2<S>>,
    /// What it costs to land somewhere else instead, like [`Planned::cost`].
    pub switch: S,
}

impl<S: Real> Choices<S> {
    /// Whether a step may land anywhere.
    pub fn is_free(&self, step: usize) -> bool {
        self.regions[step].iter().all(Option::is_none)
    }

    /// What a choice costs beyond its plan.
    pub fn price(&self, step: usize, region: &Region<S>) -> S {
        match self.kept {
            Some(kept) if step == 0 && region.beyond(&kept) > real(0.01) => self.switch,
            _ => real(0.0),
        }
    }
}

/// Chooses where to step.
pub trait Planner<S: Real, const F: usize> {
    /// The next steps, and in which region the first one lands. `None` if there is no plan.
    fn plan(
        &mut self,
        situation: &Situation<'_, S, F>,
        choices: &Choices<S>,
    ) -> Option<(Planned<S>, Option<Region<S>>)>;
}
