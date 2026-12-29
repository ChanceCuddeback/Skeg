use num_traits::float::FloatCore;
use skeg::real::Real;

use super::{Choices, PIECES, Planned, Planner, Region, STEPS, Situation};

/// Tries all choices, except those that cannot be the best. (Branch and bound for a mixed-integer quadratic program, as Deits and Tedrake, 2014, and Acosta and Posa, 2023.)
///
/// It first solves the problem as if the later steps could land anywhere. That can only be better than with a choice for them, so if it is already worse than some whole plan, it leaves out
/// everything behind it. So it always finds the best plan, but how long it takes depends on the ground.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Exact {
    /// How many convex problems it solved for the last plan.
    pub solved: u32,
}

struct Search<'a, S: Real, const F: usize> {
    situation: &'a Situation<'a, S, F>,
    choices: &'a Choices<S>,
    best: Option<(Planned<S>, Option<Region<S>>)>,
    least: S,
    solved: u32,
}

impl<'a, S: Real, const F: usize> Search<'a, S, F> {
    /// All choices from this step on. `paid` is what the ones before cost on top of the plan.
    fn from(&mut self, step: usize, chosen: [Option<&'a Region<S>>; STEPS], paid: S) {
        if step == STEPS {
            return;
        }
        if self.choices.is_free(step) {
            return self.look(step, chosen, paid);
        }
        // Those with the best chance first, so that it can leave out more.
        let mut next = [None; PIECES];
        for (region, next) in self.choices.regions[step].iter().zip(&mut next) {
            let Some(region) = region else { continue };
            let mut chosen = chosen;
            chosen[step] = Some(region);
            let paid = paid + self.choices.price(step, region);
            self.solved += 1;
            *next = self
                .situation
                .solve_within(chosen)
                .map(|plan| (plan.cost + paid, plan, chosen, paid));
        }
        while let Some(first) = next
            .iter_mut()
            .filter(|next| next.is_some())
            .min_by(|a, b| {
                let cost = |x: &Option<(S, _, _, _)>| x.as_ref().map(|x| x.0);
                cost(a)
                    .partial_cmp(&cost(b))
                    .unwrap_or(core::cmp::Ordering::Equal)
            })
        {
            let Some((cost, plan, chosen, paid)) = first.take() else {
                return;
            };
            if cost >= self.least {
                return;
            }
            if step + 1 == STEPS || (step + 1..STEPS).all(|later| self.choices.is_free(later)) {
                self.least = cost;
                self.best = Some((plan, chosen[0].copied()));
            } else {
                self.from(step + 1, chosen, paid);
            }
        }
    }

    /// This step can land anywhere.
    fn look(&mut self, step: usize, chosen: [Option<&'a Region<S>>; STEPS], paid: S) {
        if step + 1 < STEPS {
            return self.from(step + 1, chosen, paid);
        }
        self.solved += 1;
        if let Some(plan) = self.situation.solve_within(chosen)
            && plan.cost + paid < self.least
        {
            self.least = plan.cost + paid;
            self.best = Some((plan, chosen[0].copied()));
        }
    }
}

impl<S: Real, const F: usize> Planner<S, F> for Exact {
    fn plan(
        &mut self,
        situation: &Situation<'_, S, F>,
        choices: &Choices<S>,
    ) -> Option<(Planned<S>, Option<Region<S>>)> {
        let mut search = Search {
            situation,
            choices,
            best: None,
            least: <S as FloatCore>::infinity(),
            solved: 0,
        };
        search.from(0, [None; STEPS], S::zero());
        self.solved = search.solved;
        search.best
    }
}
