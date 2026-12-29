use num_traits::float::FloatCore;
use skeg::{
    nalgebra::Vector2,
    real::{Real, real},
};

use super::{Choices, PIECES, Planned, Planner, Region, STEPS, Situation};

/// How many unfinished routes it remembers. If there are more, it forgets the worst.
const OPEN: usize = 48;

/// Looks for a route over the pieces of ground, like a map app, and only then thinks about balance. (A* over contact surfaces, as CASSR, 2026.)
///
/// From each foot, it knows where the next one usually lands. Each step costs the square of how far a piece of ground is from there, and it always goes on with the route that was cheapest so far, so the first
/// one that has all steps is the cheapest one. That takes no convex problem at all, only one at the end. But it does not see that the robot is falling, so after a shove it chooses as if there had been none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Route {
    /// How many convex problems it solved for the last plan.
    pub solved: u32,
}

/// A route that has some steps.
#[derive(Clone, Copy)]
struct Part<S: Real, const F: usize> {
    cost: S,
    steps: usize,
    group: usize,
    /// Where each group is then.
    places: [Vector2<S>; F],
    /// Which piece each step took.
    chosen: [usize; STEPS],
}

impl<S: Real, const F: usize> Planner<S, F> for Route {
    fn plan(
        &mut self,
        situation: &Situation<'_, S, F>,
        choices: &Choices<S>,
    ) -> Option<(Planned<S>, Option<Region<S>>)> {
        let mut open: [Option<Part<S, F>>; OPEN] = [None; OPEN];
        open[0] = Some(Part {
            cost: S::zero(),
            steps: 0,
            group: situation.group,
            places: *situation.places,
            chosen: [PIECES; STEPS],
        });
        let cost = |part: &Option<Part<S, F>>| {
            part.map_or_else(<S as FloatCore>::infinity, |part| part.cost)
        };
        self.solved = 0;
        loop {
            let first = (0..OPEN).reduce(|a, b| {
                if cost(&open[b]) < cost(&open[a]) {
                    b
                } else {
                    a
                }
            })?;
            let part = open[first].take()?;
            if part.steps == STEPS {
                let its = |step: usize| choices.regions[step].get(part.chosen[step])?.as_ref();
                let chosen = core::array::from_fn(its);
                self.solved = 1;
                return Some((situation.solve_within(chosen)?, chosen[0].copied()));
            }
            let wished = situation.usual(part.steps, part.group, &part.places);
            let mut goes = |place: Vector2<S>, piece: usize, price: S| {
                let mut next = part;
                next.cost += (place - wished).norm_squared() + price;
                next.places[part.group] = place;
                next.chosen[part.steps] = piece;
                next.steps += 1;
                next.group = (part.group + 1) % situation.count;
                // Into a free place, or instead of the worst one.
                let worst = (0..OPEN)
                    .reduce(|a, b| {
                        if cost(&open[b]) > cost(&open[a]) {
                            b
                        } else {
                            a
                        }
                    })
                    .unwrap_or(0);
                if next.cost < cost(&open[worst]) {
                    open[worst] = Some(next);
                }
            };
            if choices.is_free(part.steps) {
                goes(wished, PIECES, real(0.0));
                continue;
            }
            for (piece, region) in choices.regions[part.steps].iter().enumerate() {
                if let Some(region) = region
                    && let Some(place) = region.closest(&wished)
                {
                    goes(place, piece, choices.price(part.steps, region));
                }
            }
        }
    }
}
