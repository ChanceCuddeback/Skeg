use skeg::real::Real;

use super::{Choices, Planned, Planner, Region, STEPS, Situation};

/// Plans as if every place was fine, and then takes the pieces of ground that are closest to that.
///
/// That is what most walking robots do ("nearest safe foothold"). It only takes two convex problems. But it chooses each piece on its own: if the first step has to be shorter, the next ones should
/// move as well, and it does not see that. It stays with its last choice until another one is clearly closer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nearest {
    /// How many convex problems it solved for the last plan.
    pub solved: u32,
}

/// For each step, the region that is closest to a plan that knows none.
pub(super) fn closest<'a, S: Real>(
    choices: &'a Choices<S>,
    planned: &Planned<S>,
) -> [Option<&'a Region<S>>; STEPS] {
    core::array::from_fn(|step| {
        let place = &planned.places[step];
        let mut best: Option<(S, &Region<S>)> = None;
        for region in choices.regions[step].iter().flatten() {
            let Some(its) = region.closest(place) else {
                continue;
            };
            let far = (its - place).norm_squared() + choices.price(step, region);
            if best.is_none_or(|(least, _)| far < least) {
                best = Some((far, region));
            }
        }
        best.map(|(_, region)| region)
    })
}

impl<S: Real, const F: usize> Planner<S, F> for Nearest {
    fn plan(
        &mut self,
        situation: &Situation<'_, S, F>,
        choices: &Choices<S>,
    ) -> Option<(Planned<S>, Option<Region<S>>)> {
        self.solved = 2;
        let chosen = closest(choices, &situation.solve()?);
        Some((situation.solve_within(chosen)?, chosen[0].copied()))
    }
}
