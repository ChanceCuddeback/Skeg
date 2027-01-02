use skeg::{
    nalgebra::Vector2,
    real::{Real, real},
};

use super::{
    Choices, Planned, Planner, Region, STEPS, Situation,
    situation::{LAST, hurries},
};

/// How far it is from one place to the next one, in m.
const CELL: f64 = 0.04;
/// How many places it tries on each side of the best one.
const CELLS: i32 = 7;
/// How many times it tries for the end of the step.
const TIMES: u32 = 5;

/// Tries all places on a grid and some times for the next step, with a formula instead of a plan. (As the foothold planner of `FastStair`, 2026.)
///
/// It first plans as if every place was fine. That says how far the point of rest should be from a foot when it lands. Each place and time then only costs a few multiplications: how far the point of rest
/// would be from there instead. That is quick, always takes the same time, and would run well in parallel. But it only thinks about one step, and lands on the grid and not at the best place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Grid {
    /// How many convex problems it solved for the last plan.
    pub solved: u32,
}

impl<S: Real, const F: usize> Planner<S, F> for Grid {
    fn plan(
        &mut self,
        situation: &Situation<'_, S, F>,
        choices: &Choices<S>,
    ) -> Option<(Planned<S>, Option<Region<S>>)> {
        self.solved = 1;
        let free = situation.solve()?;
        if choices.is_free(0) {
            return Some((free, None));
        }
        let stands = situation.stands();
        let away = free.rest - free.places[0];
        let count = real::<S>(f64::from(TIMES - 1));
        // Where the point of rest can be when it lands, and what each of these times costs.
        let ends = core::array::from_fn::<_, { TIMES as usize }, _>(|i| {
            let left = situation.time.map_or(situation.left, |[least, most]| {
                least + (most - least) * real(i as f64) / count
            });
            let growth = situation.fall.growth(left);
            let push =
                free.rest - stands - (situation.rest - stands) * situation.fall.growth(free.left);
            let haste = growth - situation.fall.growth(situation.left);
            (
                left,
                stands + (situation.rest - stands) * growth + push,
                hurries(haste),
            )
        });
        let mut best: Option<(S, Vector2<S>, S, &Region<S>)> = None;
        for x in -CELLS..=CELLS {
            for y in -CELLS..=CELLS {
                let far = Vector2::new(real(f64::from(x)), real(f64::from(y))) * real::<S>(CELL);
                let place = free.places[0] + far;
                let inside = |region: &&Region<S>| region.beyond(&place) <= S::zero();
                let Some(region) = choices.regions[0].iter().flatten().find(inside) else {
                    continue;
                };
                for (left, rest, haste) in ends {
                    let off = (rest - place - away) * real::<S>(LAST);
                    let cost =
                        off.norm_squared() + far.norm_squared() + haste + choices.price(0, region);
                    if best.is_none_or(|(least, ..)| cost < least) {
                        best = Some((cost, place, left, region));
                    }
                }
            }
        }
        let (_, place, left, region) = best?;
        self.solved = 2;
        let mut its = *situation;
        its.time = situation.time.map(|_| [left; 2]);
        let only = region.only(&place);
        let mut chosen = [None; STEPS];
        chosen[0] = Some(&only);
        Some((its.solve_within(chosen)?, Some(*region)))
    }
}
