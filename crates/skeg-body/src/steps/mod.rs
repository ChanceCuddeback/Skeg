//! Where to step if not every place is fine: stairs, stones, gaps.
//!
//! The ground has some flat pieces, and each foot has to land on one of them. Which one is a choice, and where on it is not: once somebody has chosen, the best places are a small convex problem
//! ([`Situation::solve_within`]). So everything here is a way to choose, a [`Planner`], and all of them get the same [`Choices`].

mod exact;
mod grid;
mod nearest;
mod pieces;
mod route;
mod situation;
mod sparse;
mod tree;

use num_traits::float::FloatCore;
use skeg::{
    nalgebra::{Rotation2, Vector2, Vector3},
    real::{Real, real},
};

pub use exact::Exact;
pub use grid::Grid;
pub use nearest::Nearest;
pub use pieces::Pieces;
pub use route::Route;
pub use situation::{Falling, PAIRS, Pair, Planned, STEPS, Situation};
pub use sparse::Sparse;
pub use tree::TreeSearch;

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

    /// The place in it that is closest to another one. `None` if nothing is inside, such as on a stair that is shorter than a foot.
    pub fn closest(&self, place: &Vector2<S>) -> Option<Vector2<S>> {
        let is_in = |place: &Vector2<S>| self.beyond(place) <= real(1e-4);
        if is_in(place) {
            return Some(*place);
        }
        let mut best: Option<(S, Vector2<S>)> = None;
        let mut look = |its: Vector2<S>| {
            let far = (its - place).norm_squared();
            if is_in(&its) && best.is_none_or(|(least, _)| far < least) {
                best = Some((far, its));
            }
        };
        // It is on one side, or where two of them meet.
        for (i, edge) in self.edges.iter().enumerate() {
            let Some(edge) = edge else { continue };
            look(place - edge.way * (edge.way.dot(place) - edge.most));
            for other in self.edges[..i].iter().flatten() {
                let across = edge.way.perp(&other.way);
                if FloatCore::abs(across) > real(1e-3) {
                    look(
                        Vector2::new(
                            edge.most * other.way.y - other.most * edge.way.y,
                            edge.way.x * other.most - other.way.x * edge.most,
                        ) / across,
                    );
                }
            }
        }
        best.map(|(_, place)| place)
    }

    /// Only this place.
    #[must_use]
    pub fn only(&self, place: &Vector2<S>) -> Self {
        let mut edges = [None; EDGES];
        for (edge, way) in
            edges
                .iter_mut()
                .zip([Vector2::x(), -Vector2::x(), Vector2::y(), -Vector2::y()])
        {
            *edge = Some(Edge {
                way,
                most: way.dot(place),
            });
        }
        Self { edges, ..*self }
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
                .find(|its| (its.way - edge.way).norm_squared() < real(1e-8));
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

#[cfg(test)]
mod tests {
    extern crate std;

    use core::array::from_fn;

    use super::*;

    /// The same numbers each time, from -1 to 1 (a linear congruential generator).
    struct Dice(u32);

    impl Dice {
        fn roll(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(self.0 >> 8) / f64::from(1 << 23) - 1.0
        }

        fn place(&mut self, far: f64) -> Vector2<f64> {
            Vector2::new(self.roll(), self.roll()) * far
        }

        /// Some triangle, or something with up to 6 sides, around a place.
        fn region(&mut self, middle: &Vector2<f64>) -> Region<f64> {
            let count = 3 + (self.0 >> 20) as usize % 4;
            let begins = self.roll();
            let edges = from_fn(|i| {
                (i < count).then(|| {
                    let angle = begins + core::f64::consts::TAU * i as f64 / count as f64;
                    let way = Vector2::new(angle.cos(), angle.sin());
                    let far = 0.05 + 0.03 * self.roll();
                    Edge {
                        way,
                        most: way.dot(middle) + far,
                    }
                })
            });
            Region {
                edges,
                at: Vector3::zeros(),
                up: Vector3::z(),
            }
        }
    }

    #[test]
    fn the_closest_place_is_the_closest_of_all() {
        let mut dice = Dice(1);
        for _ in 0..50 {
            let region = dice.region(&Vector2::zeros());
            let place = dice.place(0.3);
            let closest = region.closest(&place).unwrap();
            assert!(region.beyond(&closest) < 2e-4);
            let far = (closest - place).norm();
            // Nothing on a fine grid is closer.
            for x in -40..=40 {
                for y in -40..=40 {
                    let other = Vector2::new(f64::from(x), f64::from(y)) * 0.005;
                    assert!(region.beyond(&other) > 0.0 || (other - place).norm() > far - 2e-4);
                }
            }
        }
        // Between two sides that leave no room, there is no place.
        let mut empty = [None; EDGES];
        for (edge, side) in empty.iter_mut().zip([1.0, -1.0]) {
            *edge = Some(Edge {
                way: Vector2::x() * side,
                most: -0.01,
            });
        }
        let empty = Region {
            edges: empty,
            at: Vector3::zeros(),
            up: Vector3::z(),
        };
        assert_eq!(empty.closest(&Vector2::zeros()), None);
    }

    #[test]
    fn a_foot_fits_if_its_corners_do() {
        let mut dice = Dice(2);
        let corners = [[0.1, 0.03], [0.1, -0.03], [-0.07, 0.03], [-0.07, -0.03]].map(Vector2::from);
        for _ in 0..200 {
            let (region, other) = (
                dice.region(&Vector2::zeros()),
                dice.region(&Vector2::new(0.02, 0.0)),
            );
            let (heading, margin) = (dice.roll() * 3.0, 0.01);
            let own = region.for_foot(&corners.into_iter(), heading, margin);
            let place = dice.place(0.05);
            let furthest = corners
                .map(|corner| region.beyond(&(place + Rotation2::new(heading) * corner)))
                .into_iter()
                .fold(f64::NEG_INFINITY, f64::max);
            assert!((own.beyond(&place) - (furthest + margin)).abs() < 1e-12);
            // In both means in each of them, and moving everything changes nothing.
            if let Some(mut both) = region.and(&other) {
                let beyond = region.beyond(&place).max(other.beyond(&place));
                assert!((both.beyond(&place) - beyond).abs() < 1e-4);
                let by = dice.place(1.0);
                both.shift(&by);
                assert!((both.beyond(&(place + by)) - beyond).abs() < 1e-4);
            }
        }
    }

    /// A humanoid that somebody shoved, with some pieces of ground around where it would step.
    fn situations(mut check: impl FnMut(&Situation<'_, f64, 2>, &Choices<f64>)) {
        let mut dice = Dice(3);
        let homes = [Vector2::new(0.0, 0.12), Vector2::new(0.0, -0.12)];
        for _ in 0..60 {
            let stands = homes[0] + dice.place(0.02);
            let situation = Situation {
                center: dice.place(0.05),
                rest: Vector2::new(0.05, 0.03) + dice.place(0.08),
                fall: Falling { rate: 3.8 },
                group: 1,
                left: 0.25,
                seconds: 0.4,
                count: 2,
                sizes: &[4.0, 4.0],
                places: &[stands, homes[1]],
                homes: &homes,
                heading: 0.2,
                turning: 0.1,
                moving: Vector2::new(0.5, 0.0),
                reach: [0.4, 0.3],
                pairs: &[[None; PAIRS]; 2],
                time: Some([0.15, 0.4]),
                ankle: [0.08, 0.03],
            };
            let free = situation.solve().unwrap();
            let regions = from_fn(|step| {
                from_fn(|i| {
                    let middle = free.places[step] + dice.place(0.25);
                    (i < 4).then(|| dice.region(&middle))
                })
            });
            let choices = Choices {
                regions,
                kept: Some(free.places[0]),
                switch: 0.001,
            };
            check(&situation, &choices);
        }
    }

    fn whole(choices: &Choices<f64>, plan: &(Planned<f64>, Option<Region<f64>>)) -> f64 {
        plan.0.cost + choices.price(0, &plan.1.unwrap())
    }

    #[test]
    fn the_exact_one_finds_the_best_of_all() {
        let mut solved = 0;
        situations(|situation, choices| {
            let mut least = f64::INFINITY;
            for i in 0..4 * 4 * 4 {
                let at = [i / 16, i / 4 % 4, i % 4];
                let chosen = from_fn(|step| choices.regions[step][at[step]].as_ref());
                let plan = situation.solve_within(chosen).unwrap();
                least = least.min(whole(choices, &(plan, chosen[0].copied())));
            }
            let mut exact = Exact::default();
            let cost = whole(choices, &exact.plan(situation, choices).unwrap());
            assert!((cost - least).abs() < 1e-6 * (1.0 + least));
            solved += exact.solved;
            // With enough time, the tree has tried all.
            let mut tree = TreeSearch {
                tries: 200,
                solved: 0,
            };
            let cost = whole(choices, &tree.plan(situation, choices).unwrap());
            assert!((cost - least).abs() < 1e-6 * (1.0 + least));
            assert_eq!(tree.solved, 65);
        });
        // It did not have to try all 64.
        assert!(solved < 60 * 40, "{solved}");
    }

    #[test]
    fn all_of_them_land_on_the_ground() {
        fn lands(mut planner: impl Planner<f64, 2>, [usual, close]: [usize; 2]) {
            let (mut best, mut good) = (0, 0);
            situations(|situation, choices| {
                let least = whole(choices, &Exact::default().plan(situation, choices).unwrap());
                // The grid may find no place on small pieces.
                let Some((plan, region)) = planner.plan(situation, choices) else {
                    return;
                };
                let region = region.unwrap();
                assert!(choices.regions[0].contains(&Some(region)));
                // A price and not a wall keeps it there, so if legs do not reach, it may be off.
                if region.beyond(&plan.places[0]) > 1e-6 {
                    return;
                }
                good += 1;
                let mut its = Exact::default();
                // The best that is possible after this first step.
                let mut then = *choices;
                then.regions[0] = [None; PIECES];
                then.regions[0][0] = Some(region.only(&plan.places[0]));
                let cost = its.plan(situation, &then).unwrap().0.cost + choices.price(0, &region);
                assert!(cost > least - 1e-3 * (1.0 + least), "{cost} {least}");
                if cost < least * 1.1 + 1e-3 {
                    best += 1;
                }
            });
            std::println!(
                "{best} of 60 first steps are as good as the best, and {good} are inside"
            );
            assert!(best >= usual && good >= close, "{best} {good}");
        }
        lands(Exact::default(), [59, 59]);
        lands(TreeSearch::default(), [50, 55]);
        lands(Nearest::default(), [35, 45]);
        lands(Sparse::default(), [35, 50]);
        lands(Route::default(), [20, 30]);
        lands(Grid::default(), [8, 55]);
    }

    #[test]
    fn it_does_not_change_its_mind_for_nothing() {
        // Two pieces that are almost as good as each other. It stays with the one where it was about to land, unless the other one is much better.
        situations(|situation, choices| {
            let free = situation.solve().unwrap().places[0];
            let side = Vector2::new(0.0, 0.1);
            let mut choices = *choices;
            choices.regions = [[None; PIECES]; STEPS];
            for (i, side) in [side, -side].into_iter().enumerate() {
                choices.regions[0][i] = Some(square(&(free + side)));
            }
            for (kept, i) in [(side, 0), (-side, 1)] {
                choices.kept = Some(free + kept);
                choices.switch = 1e3;
                for name in 0..3 {
                    let region = match name {
                        0 => Exact::default().plan(situation, &choices),
                        1 => TreeSearch::default().plan(situation, &choices),
                        _ => Nearest::default().plan(situation, &choices),
                    };
                    assert_eq!(region.unwrap().1, choices.regions[0][i]);
                }
            }
        });
    }

    /// A square with sides of 6 cm.
    fn square(middle: &Vector2<f64>) -> Region<f64> {
        let ways = [Vector2::x(), -Vector2::x(), Vector2::y(), -Vector2::y()];
        Region {
            edges: from_fn(|i| {
                ways.get(i).map(|way| Edge {
                    way: *way,
                    most: way.dot(middle) + 0.03,
                })
            }),
            at: Vector3::zeros(),
            up: Vector3::z(),
        }
    }

    #[test]
    fn nobody_needs_ground_that_is_not_there() {
        // If it knows nothing about the ground, all of them plan as if every place was fine.
        situations(|situation, choices| {
            let none = Choices {
                regions: [[None; PIECES]; STEPS],
                ..*choices
            };
            let free = situation.solve().unwrap();
            let check = |plan: Option<(Planned<f64>, Option<Region<f64>>)>| {
                let (plan, region) = plan.unwrap();
                assert!(region.is_none());
                assert!((plan.places[0] - free.places[0]).norm() < 1e-5);
            };
            check(Exact::default().plan(situation, &none));
            check(TreeSearch::default().plan(situation, &none));
            check(Nearest::default().plan(situation, &none));
            check(Sparse::default().plan(situation, &none));
            check(Route::default().plan(situation, &none));
            check(Grid::default().plan(situation, &none));
        });
    }
}
