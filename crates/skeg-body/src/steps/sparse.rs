use num_traits::float::FloatCore;
use skeg::real::{Real, real};

use super::{Choices, PIECES, Planned, Planner, Region, STEPS, Situation};

/// What each m beyond a region costs at first.
const PRICE: f64 = 0.1;
/// How often it asks again, with other prices.
const ROUNDS: u32 = 2;
/// So close to a region counts as in it, in m.
const CLOSE: f64 = 0.01;

/// Lets all choices pull at once, and looks where the feet end up. (Sparse contacts by L1 relaxation, SL1M, as Tonneau et al., 2020, with reweighting as Candès et al., 2008.)
///
/// A foot cannot be on all pieces of ground, but it can pay for each m that it is off each of them. Such a price makes most plans land on one of them exactly, and be off the others. If not, those that
/// are close become more expensive and those that are far away cheaper, and it tries again. So it always takes the same number of convex problems, but larger ones, and what it finds may not be the best.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sparse {
    /// How many convex problems it solved for the last plan.
    pub solved: u32,
}

impl<S: Real, const F: usize> Planner<S, F> for Sparse {
    fn plan(
        &mut self,
        situation: &Situation<'_, S, F>,
        choices: &Choices<S>,
    ) -> Option<(Planned<S>, Option<Region<S>>)> {
        let mut prices = [[real::<S>(PRICE); PIECES]; STEPS];
        let mut chosen: [Option<&Region<S>>; STEPS] = [None; STEPS];
        self.solved = 0;
        for _ in 0..=ROUNDS {
            self.solved += 1;
            let planned = situation.solve_between(&choices.regions, &prices)?;
            for step in 0..STEPS {
                let mut least = <S as FloatCore>::infinity();
                for (region, price) in choices.regions[step].iter().zip(&mut prices[step]) {
                    let Some(region) = region else { continue };
                    let far = FloatCore::max(region.beyond(&planned.places[step]), S::zero());
                    *price = real::<S>(PRICE * CLOSE) / (far + real(CLOSE));
                    let far = far + choices.price(step, region);
                    if far < least {
                        least = far;
                        chosen[step] = Some(region);
                    }
                }
            }
        }
        self.solved += 1;
        Some((situation.solve_within(chosen)?, chosen[0].copied()))
    }
}
