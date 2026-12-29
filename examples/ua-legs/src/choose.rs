//! All planners for footholds by their names, so that you can compare them.

use skeg::real::Real;
use skeg_body::steps::{
    Choices, Exact, Grid, Nearest, Planned, Planner, Region, Route, Situation, Sparse, TreeSearch,
};

/// One of the planners of [`skeg_body::steps`].
#[derive(Clone, Copy, Debug)]
pub enum Chooser {
    /// See [`Exact`].
    Exact(Exact),
    /// See [`Nearest`].
    Nearest(Nearest),
    /// See [`Sparse`].
    Sparse(Sparse),
    /// See [`Grid`].
    Grid(Grid),
    /// See [`Route`].
    Route(Route),
    /// See [`TreeSearch`].
    Tree(TreeSearch),
}

impl Chooser {
    /// What [`new`](Self::new) knows.
    pub const NAMES: [&str; 6] = ["exact", "nearest", "sparse", "grid", "route", "tree"];

    /// The one with this name. `None` if there is no such planner.
    #[must_use]
    pub fn new(name: &str) -> Option<Self> {
        Some(match name {
            "exact" => Self::Exact(Exact::default()),
            "nearest" => Self::Nearest(Nearest::default()),
            "sparse" => Self::Sparse(Sparse::default()),
            "grid" => Self::Grid(Grid::default()),
            "route" => Self::Route(Route::default()),
            "tree" => Self::Tree(TreeSearch::default()),
            _ => return None,
        })
    }

    /// How many convex problems it solved for the last plan.
    #[must_use]
    pub const fn solved(&self) -> u32 {
        match self {
            Self::Exact(its) => its.solved,
            Self::Nearest(its) => its.solved,
            Self::Sparse(its) => its.solved,
            Self::Grid(its) => its.solved,
            Self::Route(its) => its.solved,
            Self::Tree(its) => its.solved,
        }
    }
}

impl<S: Real, const F: usize> Planner<S, F> for Chooser {
    fn plan(
        &mut self,
        situation: &Situation<'_, S, F>,
        choices: &Choices<S>,
    ) -> Option<(Planned<S>, Option<Region<S>>)> {
        match self {
            Self::Exact(its) => its.plan(situation, choices),
            Self::Nearest(its) => its.plan(situation, choices),
            Self::Sparse(its) => its.plan(situation, choices),
            Self::Grid(its) => its.plan(situation, choices),
            Self::Route(its) => its.plan(situation, choices),
            Self::Tree(its) => its.plan(situation, choices),
        }
    }
}
