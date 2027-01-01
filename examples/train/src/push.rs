use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::{Batch, Worlds};

/// Many masses of 1 kg on ice. Each should come to rest in the middle, and pushing costs something.
///
/// This is the smallest task for which the best answer is known exactly (the linear-quadratic regulator), so it shows whether somebody learns what they should.
#[derive(Debug)]
pub struct Push {
    states: Vec<[f32; 2]>,
    ages: Vec<u32>,
    rng: StdRng,
}

impl Push {
    /// Each step takes that long, in s.
    pub const STEP: f32 = 0.05;
    /// What it costs to be 1 m away, to move with 1 m/s, and to push with 1 N, for each step.
    pub const COSTS: [f32; 3] = [1.0, 0.1, 0.1];
    /// So many steps long.
    pub const LONG: u32 = 200;

    /// So many masses. The same `seed` gives the same places to start from.
    #[must_use]
    pub fn new(count: usize, seed: u64) -> Self {
        Self {
            states: vec![[0.0; 2]; count],
            ages: vec![0; count],
            rng: StdRng::seed_from_u64(seed),
        }
    }

    /// Where a mass is and how fast it moves after a push with a force in N.
    #[must_use]
    pub fn next([place, speed]: [f32; 2], force: f32) -> [f32; 2] {
        [place + Self::STEP * speed, speed + Self::STEP * force]
    }

    /// What a step costs.
    #[must_use]
    pub fn cost([place, speed]: [f32; 2], force: f32) -> f32 {
        let [a, b, c] = Self::COSTS;
        a * place * place + b * speed * speed + c * force * force
    }

    fn begin(&mut self, i: usize) {
        self.states[i] = [
            self.rng.random_range(-1.0..1.0),
            self.rng.random_range(-1.0..1.0),
        ];
        self.ages[i] = 0;
    }
}

impl Worlds for Push {
    fn count(&self) -> usize {
        self.states.len()
    }

    fn sees(&self) -> usize {
        2
    }

    fn knows(&self) -> usize {
        2
    }

    fn does(&self) -> usize {
        1
    }

    fn start(&mut self) -> anyhow::Result<[Vec<f32>; 2]> {
        for i in 0..self.count() {
            self.begin(i);
            // Not all of them end at the same time.
            self.ages[i] = self.rng.random_range(0..Self::LONG);
        }
        let seen = self.states.as_flattened().to_vec();
        Ok([seen.clone(), seen])
    }

    fn step(&mut self, actions: &[f32], out: &mut Batch) -> anyhow::Result<()> {
        out.rewards.clear();
        for ((state, age), force) in self.states.iter_mut().zip(&mut self.ages).zip(actions) {
            out.rewards.push(-Self::cost(*state, *force));
            *state = Self::next(*state, *force);
            *age += 1;
        }
        out.last = self.states.as_flattened().to_vec();
        out.ended = vec![false; self.count()];
        out.cut = self.ages.iter().map(|age| *age >= Self::LONG).collect();
        for i in 0..self.count() {
            if out.cut[i] {
                self.begin(i);
            }
        }
        out.seen = self.states.as_flattened().to_vec();
        out.known.clone_from(&out.seen);
        Ok(())
    }
}
