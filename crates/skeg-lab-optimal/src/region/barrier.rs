//! Claims about the whole space, about places that are never reached, and about the time it takes.

use skeg::nalgebra::SVector;

use super::{Dynamics, NoRegion};
use crate::sos::{Affine, Certificate, Monomial, Polynomial, Program, Solution, monomials};

/// A function that falls everywhere, so that every motion ends at rest.
#[derive(Clone, Debug, PartialEq)]
pub struct Global {
    /// `V`, which is positive except at the goal.
    pub v: Polynomial,
    /// The sums of squares behind it: `V`, and then `−V̇` (minus multiples of the equalities).
    pub certificates: Vec<Certificate>,
}

/// Looks for a `V` of this degree that is positive except at 0 and falls everywhere, except at the states `rests`.
///
/// `equal` is what is always 0, as in [`Dynamics::on`]. `rests` are the other states where the system can stay, such as a pendulum on
/// its head. `V̇` is 0 there, too, so the squares may only have monomials that are 0 at all of them. Choose the
/// variables such that enough monomials are.
///
/// The result has a margin for rounding. Some systems leave none, because only a single `V` works; for those, write
/// a [`Program`] and look at how far its answer is from a proof.
///
/// Every motion then ends at 0 or at one of `rests`. In all variables, `V` is at least a multiple of `|x|²`, so no motion escapes to
/// infinity.
///
/// # Errors
///
/// [`NoRegion::NotProven`] if there is none, or none that the solver finds.
///
/// # Panics
///
/// If the degree is odd or 0, or there are not `N` rates.
pub fn global<const N: usize>(
    rates: &[Polynomial],
    equal: &[Polynomial],
    degree: usize,
    rests: &[SVector<f64, N>],
) -> Result<Global, NoRegion> {
    assert!(
        degree >= 2 && degree.is_multiple_of(2),
        "V needs an even degree"
    );
    assert_eq!(rates.len(), N, "one rate per variable");
    let mut program = Program::new(N);
    let v = program.squares(&monomials(N, 1..=degree / 2));
    let fastest = rates.iter().map(Polynomial::degree).max().unwrap_or(0);
    let total = (degree - 1 + fastest).next_multiple_of(2);
    let mut p = v.along(rates) * -1.0;
    for h in equal {
        let room = total - h.degree().min(total);
        p = p - &(program.polynomial(&monomials(N, 0..=room)) * h);
    }
    let mut basis = monomials(N, 1..=total / 2);
    basis.retain(|m| rests.iter().all(|x| m.at(x.as_slice()) == 0.0));
    program.require_squares_of(&p, &basis);
    let solution = program.solve_inside().map_err(|_| NoRegion::NotProven)?;
    // A power of each variable must be left in −V̇ after sorting out monomials, or V̇ can be 0 elsewhere.
    let falls = &solution.certificates()[1].monomials;
    let moves = |i: usize| {
        let power = |m: &Monomial| m.degree() == usize::from(m.powers()[i]);
        falls.iter().any(power) || rests.iter().any(|x| x[i] != 0.0)
    };
    if !solution.is_proof() || !(0..N).all(moves) {
        return Err(NoRegion::NotProven);
    }
    Ok(Global {
        v: solution.value(&v),
        certificates: solution.certificates().to_vec(),
    })
}

/// A fence that no motion crosses from the start to the forbidden set.
#[derive(Clone, Debug, PartialEq)]
pub struct Barrier {
    /// `B`, which is negative in the whole start set, positive in the whole forbidden set, and never crosses 0 upward.
    pub b: Polynomial,
    /// The sums of squares behind it.
    pub certificates: Vec<Certificate>,
}

/// Looks for a `B` of this degree which proves that motions from `start(x) ≤ 0` never get to `forbidden(x) ≤ 0`.
///
/// The conditions are `B < 0` in the start set, `B > 0` in the forbidden set, and `Ḃ ≤ −rate · B` everywhere. With `rate = 0`,
/// `B` never grows. That leaves no margin at a state where the system rests, because `Ḃ = 0` there. With a
/// `rate` above 0, `B < 0` still stays below 0, and there is room as long as `B` is negative at all rests. Try 0.1 to 1
/// times the speed of the system.
///
/// # Errors
///
/// [`NoRegion::NotProven`] if there is none, or none that the solver finds.
///
/// # Panics
///
/// If the numbers of variables differ.
pub fn barrier(
    rates: &[Polynomial],
    start: &Polynomial,
    forbidden: &Polynomial,
    degree: usize,
    rate: f64,
) -> Result<Barrier, NoRegion> {
    let n = rates.len();
    let mut program = Program::new(n);
    let b = program.polynomial(&monomials(n, 0..=degree));
    let even = degree.next_multiple_of(2);
    for (set, sign) in [(start, -1.0), (forbidden, 1.0)] {
        let room = (even - set.degree().min(even)) / 2;
        let outside = program.squares(&monomials(n, 0..=room)) * set;
        program.require_squares(&(&b * sign + outside));
    }
    program.require_squares(&(b.along(rates) * -1.0 - &b * rate));
    let solution = program.solve_inside().map_err(|_| NoRegion::NotProven)?;
    // A constant with a positive diagonal in the squares makes B different from 0 in both sets.
    let strict = |c: &Certificate| c.monomials.iter().any(|m| m.degree() == 0);
    if !solution.is_proof()
        || !strict(&solution.certificates()[1])
        || !strict(&solution.certificates()[3])
    {
        return Err(NoRegion::NotProven);
    }
    Ok(Barrier {
        b: solution.value(&b),
        certificates: solution.certificates().to_vec(),
    })
}

/// A number that `V̇` never exceeds while `low ≤ V ≤ high`, as small as sums of squares can prove, and the proof.
///
/// A motion from `V ≤ low` then needs at least `(high − low)` over this number of seconds to get to `V = high`, also for a
/// system that is not stable (reachability in a finite time). If it is negative, `V ≤ high` ends in `V ≤ low`, after at
/// most that time without its sign.
///
/// # Errors
///
/// [`NoRegion::NotProven`] if there is none, or none that the solver finds.
pub fn fastest_growth(
    v: &Polynomial,
    system: &Dynamics,
    low: f64,
    high: f64,
    multiplier: usize,
) -> Result<(f64, Vec<Certificate>), NoRegion> {
    let n = v.dimension();
    let build = |fixed: Option<f64>| -> (Program, Affine) {
        let mut program = Program::new(n);
        let most = match fixed {
            Some(value) => Polynomial::constant(n, value).into(),
            None => program.number(),
        };
        for piece in &system.pieces {
            let change = v.along(&piece.rates);
            let total = change
                .degree()
                .max(multiplier + v.degree())
                .next_multiple_of(2);
            let mut p = most.clone() - &change;
            let sides = [v.clone() - low, -v.clone() + high];
            for g in sides.iter().chain(&piece.inside) {
                let room = (total - g.degree().min(total)) / 2;
                p = p - &(program.squares(&monomials(n, 0..=room)) * g);
            }
            for h in &system.equal {
                let room = total - h.degree().min(total);
                p = p - &(program.polynomial(&monomials(n, 0..=room)) * h);
            }
            program.require_squares(&p);
        }
        if fixed.is_none() {
            program.minimize(&most);
        }
        (program, most)
    };
    let (program, most) = build(None);
    let best = program
        .solve()
        .map_err(|_| NoRegion::NotProven)?
        .number(&most);
    for back in [1e-4, 1e-3, 1e-2] {
        let value = best + back * (best.abs() + 1e-3 * (high - low));
        let solution = build(Some(value)).0.solve_inside();
        if let Some(solution) = solution.ok().filter(Solution::is_proof) {
            return Ok((value, solution.certificates().to_vec()));
        }
    }
    Err(NoRegion::NotProven)
}

#[cfg(test)]
mod tests {
    use skeg::nalgebra::matrix;

    use super::*;

    #[test]
    fn a_known_function_for_the_whole_plane() {
        // Parrilo's example with 3 y³ instead of 2 y³, for which V = x² + 2y² works, and others near it.
        let [x, y] = Polynomial::variables();
        let rates = [
            -x.clone() - y.power(2) * 2.0,
            -y.clone() - &x * &y - y.power(3) * 3.0,
        ];
        let found = global::<2>(&rates, &[], 2, &[]).unwrap();
        let falls = -found.v.along(&rates);
        for k in 0..100 {
            let angle = f64::from(k) * 0.0628;
            let at = [3.0 * angle.cos(), 2.0 * angle.sin()];
            assert!(found.v.at(&at) > 0.0 && falls.at(&at) > 0.0);
        }
        // −x + x³ is not attracted from everywhere.
        let [x] = Polynomial::variables();
        let cubic = [x.power(3) - x];
        assert_eq!(global::<1>(&cubic, &[], 2, &[]), Err(NoRegion::NotProven));
    }

    #[test]
    fn growth_of_a_linear_system_is_exact() {
        // ẋ = x/2 and V = x²: V̇ = V, at most 4 for V ≤ 4.
        let [x] = Polynomial::variables();
        let system = Dynamics::smooth(vec![&x * 0.5]);
        let v = Polynomial::quadratic(&matrix![1.0]);
        let (most, _) = fastest_growth(&v, &system, 1.0, 4.0, 0).unwrap();
        assert!((4.0..4.01).contains(&most), "{most}");
        let shrinking = Dynamics::smooth(vec![&x * -0.5]);
        let (most, _) = fastest_growth(&v, &shrinking, 1.0, 4.0, 0).unwrap();
        assert!((-1.0..-0.99).contains(&most), "{most}");
    }

    #[test]
    fn a_fence_exists_only_where_nothing_crosses() {
        // ẋ = −x from [1, 2]: −1 is never reached, but 0.5 is.
        let [x] = Polynomial::variables();
        let rates = [-x.clone()];
        let around = |center: f64, radius: f64| (x.clone() - center).power(2) - radius * radius;
        let start = around(1.5, 0.5);
        let found = barrier(&rates, &start, &around(-1.0, 0.5), 2, 0.5).unwrap();
        assert!(found.b.at(&[1.0]) < 0.0 && found.b.at(&[-0.5]) > 0.0);
        assert!(barrier(&rates, &start, &around(0.5, 0.1), 2, 0.5).is_err());
    }
}
