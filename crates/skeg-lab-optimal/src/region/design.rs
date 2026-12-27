//! Controllers that are made for a large region.

use skeg::nalgebra::{SMatrix, SVector};

use super::{
    Dynamics, NoRegion, Region, bisect, directions, first_crossing, frame, linear_map, scaled_level,
};
use crate::sos::{Affine, Monomial, Polynomial, Program, Solution, monomials};

/// A controller from [`design`], and the region in which it is proven to work.
#[derive(Clone, Debug, PartialEq)]
pub struct Design<const N: usize> {
    /// `u = policy(x)`, one polynomial per input. It keeps the limits everywhere in the region by itself.
    pub policy: Vec<Polynomial>,
    /// From where every motion ends at 0.
    pub region: Region<N>,
}

/// The rates `f₁(x) + F₂(x) u` of a system in scaled states, and its limits.
struct Plant {
    drift: Vec<Polynomial>,
    /// One list per input.
    effect: Vec<Vec<Polynomial>>,
    equal: Vec<Polynomial>,
}

impl Plant {
    fn new<const N: usize>(rates: &[Polynomial], inputs: usize, equal: &[Polynomial]) -> Self {
        let mut without = Polynomial::variables::<N>().to_vec();
        without.resize(N + inputs, Polynomial::zero(N));
        let effect = (0..inputs).map(|j| {
            let of = |f: &Polynomial| {
                let slope = f.derivative(N + j);
                let linear = |(m, _): (&Monomial, f64)| m.powers()[N..].iter().all(|&p| p == 0);
                assert!(slope.terms().all(linear), "the inputs must enter linearly");
                slope.substitute(&without)
            };
            rates.iter().map(of).collect()
        });
        Self {
            effect: effect.collect(),
            drift: rates.iter().map(|f| f.substitute(&without)).collect(),
            equal: equal.to_vec(),
        }
    }

    /// The same in variables `z` with `x = T z`.
    fn stretched<const N: usize>(&self, t: &SMatrix<f64, N, N>, back: &SMatrix<f64, N, N>) -> Self {
        let of = |rates: &Vec<Polynomial>| {
            let mut one = Dynamics::smooth(rates.clone()).stretched(t, back);
            one.pieces.remove(0).rates
        };
        Self {
            drift: of(&self.drift),
            effect: self.effect.iter().map(of).collect(),
            equal: Dynamics::smooth(self.drift.clone())
                .on(self.equal.clone())
                .stretched(t, back)
                .equal,
        }
    }

    /// The highest degree of a rate if the policies have this degree.
    fn degree(&self, policy: usize) -> usize {
        let of = |rates: &Vec<Polynomial>| rates.iter().map(Polynomial::degree).max().unwrap_or(0);
        let effect = self.effect.iter().map(of).max().unwrap_or(0);
        of(&self.drift).max(effect + policy)
    }
}

/// Adds a sum of squares condition that has to hold only where the equalities do.
fn require_on(program: &mut Program, mut p: Affine, total: usize, equal: &[Polynomial]) {
    for h in equal {
        let room = total - h.degree().min(total);
        let free = program.polynomial(&monomials(h.dimension(), 0..=room));
        p = p - &(free * h);
    }
    program.require_squares(&p);
}

/// Looks for a polynomial controller with a large region of attraction, in turns with the shape of the region.
///
/// * `rates`: polynomials in the `N` states and then the `M` inputs, which enter linearly.
/// * `equal`: what is always 0, as in [`Dynamics::on`].
/// * `policy` and `v`: where to start, such as `u = −K x` and `xᵀ S x` from LQR. With the inputs clipped, they must have
///   a region.
/// * `low`, `high`: the limits of the inputs. The new controller does not reach them inside its region, so there is no
///   clipping to think about.
/// * `degree`: that of the new controller. `multiplier`: as in [`largest_level_by_search`](super::largest_level_by_search).
///
/// One half of a round fixes `V` and finds the controller with the largest `ρ`. For that `V`, no controller of this degree is
/// proven for more. The other half fixes the controller and the multipliers and reshapes `V`. Returns one
/// design per round, or fewer if a round finds nothing. All are proven, but it is a local search, and the last need not be
/// the largest in volume.
///
/// # Errors
///
/// [`NoRegion`] if the start has no region, or no first design is found.
///
/// # Panics
///
/// If the sizes do not fit, the degree of the multiplier is odd, or the inputs do not enter linearly.
#[expect(
    clippy::too_many_arguments,
    reason = "each is one part of the problem, and none has a natural default"
)]
pub fn design<const N: usize, const M: usize>(
    rates: &[Polynomial],
    equal: &[Polynomial],
    policy: &[Polynomial],
    v: &Polynomial,
    (low, high): (&SVector<f64, M>, &SVector<f64, M>),
    degree: usize,
    multiplier: usize,
    rounds: usize,
) -> Result<Vec<Design<N>>, NoRegion> {
    assert!(multiplier.is_multiple_of(2), "squares have an even degree");
    let plant = Plant::new::<N>(rates, M, equal);
    let clipped = Dynamics::saturated::<N, M>(rates, policy, low, high).on(equal.to_vec());
    let mut scale = scaled_level::<N>(v, &clipped, multiplier)?.scale;
    let mut v = v.clone();
    let mut designs = Vec::new();
    for _ in 0..rounds.max(1) {
        let (t, back) = frame::<N>(&v, scale).ok_or(NoRegion::NotAttractive)?;
        let scaled = (v.substitute(&linear_map(&t)) * (1.0 / scale)).without_tiny(1e-14);
        let plant = plant.stretched(&t, &back);

        // V is fixed: the best level, controller and multipliers.
        let prove = |level: f64| {
            let conditions =
                Conditions::new(&plant, (low, high), scaled.degree(), degree, multiplier);
            conditions.solve(&scaled, level)
        };
        let Some((level, found)) = bisect(1.0, prove) else {
            break;
        };
        let to_x = |p: &Polynomial| p.substitute(&linear_map(&back));
        designs.push(Design {
            policy: found.policy.iter().map(to_x).collect(),
            region: Region {
                v: v.clone(),
                level: level * scale,
                highest: level * scale,
                certificates: found.solution.certificates().to_vec(),
            },
        });

        // The controller and the multipliers are fixed: the V that is lowest on the edge.
        let Some(next) = reshape::<N, M>(&plant, (low, high), &scaled, level, &found) else {
            break;
        };
        v = to_x(&next);
        scale = 1.0;
    }
    if designs.is_empty() {
        return Err(NoRegion::NotProven);
    }
    Ok(designs)
}

/// The degrees in the conditions for a fixed `V`.
struct Conditions<'a, const M: usize> {
    plant: &'a Plant,
    limits: (&'a SVector<f64, M>, &'a SVector<f64, M>),
    /// Degree of the policy.
    degree: usize,
    multiplier: usize,
    /// Degree of the condition that `V` falls.
    total: usize,
    /// Degree of the conditions for the limits.
    limit_total: usize,
}

/// The unknowns of [`Conditions`], filled in.
struct Found {
    policy: Vec<Polynomial>,
    fall: Polynomial,
    /// Two per input.
    limits: Vec<Polynomial>,
    solution: Solution,
}

impl<'a, const M: usize> Conditions<'a, M> {
    fn new(
        plant: &'a Plant,
        limits: (&'a SVector<f64, M>, &'a SVector<f64, M>),
        v_degree: usize,
        degree: usize,
        multiplier: usize,
    ) -> Self {
        let falls = v_degree - 1 + plant.degree(degree);
        Self {
            plant,
            limits,
            degree,
            multiplier,
            total: falls.max(multiplier + v_degree).next_multiple_of(2),
            limit_total: degree.max(v_degree).next_multiple_of(2),
        }
    }

    fn solve(&self, v: &Polynomial, level: f64) -> Option<Found> {
        let n = v.dimension();
        let mut program = Program::new(n);
        let inside = v.clone() - level;
        let policy: Vec<_> = (0..M)
            .map(|_| program.polynomial(&monomials(n, 1..=self.degree)))
            .collect();
        // −V̇ + λ (V − ρ)
        let fall = program.squares(&monomials(n, 0..=self.multiplier / 2));
        let mut p = &fall * &inside - &v.along(&self.plant.drift);
        for (u, effect) in policy.iter().zip(&self.plant.effect) {
            p = p - &(u * &v.along(effect));
        }
        require_on(&mut program, p, self.total, &self.plant.equal);
        // high − u + τ (V − ρ) and u − low + τ (V − ρ)
        let room = (self.limit_total - v.degree()) / 2;
        let mut limits = Vec::new();
        for (i, u) in policy.iter().enumerate() {
            for (sign, limit) in [(-1.0, self.limits.1[i]), (1.0, -self.limits.0[i])] {
                let outside = program.squares(&monomials(n, 0..=room));
                let p = u * sign + &outside * &inside + &Polynomial::constant(n, limit);
                require_on(&mut program, p, self.limit_total, &self.plant.equal);
                limits.push(outside);
            }
        }
        let solution = program.solve_inside().ok().filter(Solution::is_proof)?;
        Some(Found {
            policy: policy.iter().map(|u| solution.value(u)).collect(),
            fall: solution.value(&fall),
            limits: limits.iter().map(|t| solution.value(t)).collect(),
            solution,
        })
    }
}

/// The `V` that is lowest on the edge `old = level` and keeps all conditions with its own edge at 1.
fn reshape<const N: usize, const M: usize>(
    plant: &Plant,
    (low, high): (&SVector<f64, M>, &SVector<f64, M>),
    old: &Polynomial,
    level: f64,
    found: &Found,
) -> Option<Polynomial> {
    let mut program = Program::new(N);
    let v = program.squares(&monomials(N, 1..=old.degree() / 2));
    let one = Polynomial::constant(N, 1.0);
    // The multipliers belong to V − ρ, and this is V/ρ − 1.
    let fall = &found.fall;
    let mut closed = plant.drift.clone();
    for (u, effect) in found.policy.iter().zip(&plant.effect) {
        for (rate, effect) in closed.iter_mut().zip(effect) {
            *rate = &*rate + effect * u;
        }
    }
    let inside = v.clone() - &one;
    let rates = closed.iter().map(Polynomial::degree).max().unwrap_or(0);
    let total = (old.degree() - 1 + rates)
        .max(fall.degree() + old.degree())
        .next_multiple_of(2);
    let p = &inside * fall - &v.along(&closed);
    require_on(&mut program, p, total, &plant.equal);
    for (i, u) in found.policy.iter().enumerate() {
        for (k, (sign, limit)) in [(-1.0, high[i]), (1.0, -low[i])].into_iter().enumerate() {
            let outside = &found.limits[2 * i + k] * level;
            let known = u * sign + limit;
            let total = known.degree().max(outside.degree() + old.degree());
            let p = &inside * &outside + &known;
            require_on(&mut program, p, total.next_multiple_of(2), &plant.equal);
        }
    }
    let points = directions::<N>(if old.degree() == 2 { 0 } else { 60 });
    let points = points
        .into_iter()
        .filter_map(|d| first_crossing(|r| old.at((d * r).as_slice()) - level).map(|r| d * r));
    let sum = points.map(|x| v.at(x.as_slice())).reduce(|a, b| a + b)?;
    program.minimize(&sum);
    let solution = program.solve().ok()?;
    // The conditions are linear in V, and the old V has room in them, so a mixture has some, too.
    let mixture = solution.value(&v) * 0.9 + old * (0.1 / level);
    Some(mixture.without_tiny(1e-9))
}

#[cfg(test)]
mod tests {
    use skeg::nalgebra::{matrix, vector};

    use super::*;

    #[test]
    fn the_best_controller_uses_its_limits() {
        // ẋ = x + u with |u| ≤ 1: no controller brings x back from beyond 1. u = −1.2x reaches its limit at 1/1.2 but
        // clipped it works up to 1. Without clipping, u = −x − … gets close to 1.
        let [x, u] = Polynomial::variables();
        let rates = [x + u];
        let policy = [Polynomial::variables::<1>()[0].clone() * -1.2];
        let v = Polynomial::quadratic(&matrix![1.0]);
        let limits = (&vector![-1.0], &vector![1.0]);
        let found = design::<1, 1>(&rates, &[], &policy, &v, limits, 1, 2, 2).unwrap();
        for d in &found {
            let edge = d.region.edge(&vector![1.0]);
            assert!(edge < 1.0 && edge > 0.99, "{edge}");
            assert!(d.policy[0].at(&[edge]).abs() <= 1.0);
        }
    }
}
