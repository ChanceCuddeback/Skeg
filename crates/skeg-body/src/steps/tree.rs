use num_traits::float::FloatCore;
use skeg::{
    nalgebra::ComplexField,
    real::{Real, real},
};

use super::{Choices, PIECES, Planned, Planner, Region, STEPS, Situation};

/// How much it tries what it has not tried often.
const CURIOUS: f64 = 0.3;

/// Tries whole plans one after the other, and more often those that begin like the good ones. (Monte Carlo tree search, with upper confidence bounds as Kocsis and Szepesvári, 2006.)
///
/// For each first step and each pair of steps, it remembers how good the plans were that began like that. It never tries the same plan twice, and what it does not know yet begins with what is closest to a plan
/// for ground where every place is fine. So there is nothing random in it. You can stop it at any time, and it has the best plan so far: `tries` says when.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeSearch {
    /// How many whole plans it tries at most.
    pub tries: u32,
    /// How many convex problems it solved for the last plan.
    pub solved: u32,
}

impl Default for TreeSearch {
    fn default() -> Self {
        Self {
            tries: 12,
            solved: 0,
        }
    }
}

/// What it knows about plans that begin with the same steps.
#[derive(Clone, Copy)]
struct Known<S> {
    tried: u32,
    /// The sum of how good they were, each from 0 to 1.
    good: S,
    /// Nothing is left to try there.
    is_done: bool,
}

impl<S: Real> Known<S> {
    fn learn(&mut self, good: S) {
        self.tried += 1;
        self.good += good;
    }
}

/// The best one to go on with. `far` is how far each one is from what it would like, or `None` if it is not there.
fn pick<S: Real>(known: &[Known<S>; PIECES], far: &[Option<S>; PIECES]) -> Option<usize> {
    let all: u32 = known.iter().map(|its| its.tried).sum();
    let mut best: Option<(usize, S)> = None;
    for (i, (its, far)) in known.iter().zip(far).enumerate() {
        let Some(far) = far else { continue };
        if its.is_done {
            continue;
        }
        let score = if its.tried == 0 {
            // Between 1 and 2 for those that nobody has tried, so that close ones come first.
            real::<S>(1.0) + real::<S>(1.0) / (*far + real(1.0))
        } else {
            let tried = real::<S>(f64::from(its.tried));
            let doubt = ComplexField::sqrt(real::<S>(f64::from(all).ln()) / tried);
            its.good / tried + doubt * real(CURIOUS)
        };
        if best.is_none_or(|(_, most)| score > most) {
            best = Some((i, score));
        }
    }
    best.map(|(i, _)| i)
}

impl<S: Real, const F: usize> Planner<S, F> for TreeSearch {
    fn plan(
        &mut self,
        situation: &Situation<'_, S, F>,
        choices: &Choices<S>,
    ) -> Option<(Planned<S>, Option<Region<S>>)> {
        const { assert!(STEPS == 3) }
        let free = situation.solve()?;
        self.solved = 1;
        // How far each piece is from where that would step. A step that may land anywhere has one choice.
        let far: [[Option<S>; PIECES]; STEPS] = core::array::from_fn(|step| {
            let mut far = [None; PIECES];
            for (region, far) in choices.regions[step].iter().zip(&mut far) {
                *far = region.as_ref().and_then(|region| {
                    let place = region.closest(&free.places[step])?;
                    Some((place - free.places[step]).norm())
                });
            }
            if choices.is_free(step) {
                far[0] = Some(S::zero());
            }
            far
        });
        let nothing = Known {
            tried: 0,
            good: S::zero(),
            is_done: false,
        };
        let mut first = [nothing; PIECES];
        let mut second = [[nothing; PIECES]; PIECES];
        let mut third = [[[nothing; PIECES]; PIECES]; PIECES];
        let mut best: Option<(S, Planned<S>, Option<Region<S>>)> = None;
        for _ in 0..self.tries {
            let Some(a) = pick(&first, &far[0]) else {
                break;
            };
            let Some(b) = pick(&second[a], &far[1]) else {
                first[a].is_done = true;
                continue;
            };
            let Some(c) = pick(&third[a][b], &far[2]) else {
                second[a][b].is_done = true;
                continue;
            };
            let its = |step: usize| choices.regions[step][[a, b, c][step]].as_ref();
            let chosen: [Option<&Region<S>>; STEPS] = core::array::from_fn(its);
            self.solved += 1;
            let Some(planned) = situation.solve_within(chosen) else {
                third[a][b][c].is_done = true;
                continue;
            };
            let price = chosen[0].map_or_else(S::zero, |region| choices.price(0, region));
            let cost = planned.cost + price;
            // Compared to the best one so far.
            let least = best.map_or(cost, |(least, ..)| FloatCore::min(least, cost));
            let good = least / FloatCore::max(cost, real(1e-9));
            first[a].learn(good);
            second[a][b].learn(good);
            third[a][b][c].is_done = true;
            if best.is_none_or(|(least, ..)| cost < least) {
                best = Some((cost, planned, chosen[0].copied()));
            }
        }
        best.map(|(_, planned, region)| (planned, region))
    }
}
