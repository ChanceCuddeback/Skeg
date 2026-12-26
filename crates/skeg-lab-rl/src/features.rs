//! Feature maps for linear function approximation (S&B §9.5).
//!
//! With more states than a table can hold, the value function is approximated as
//! `v̂(s, w) = w · x(s)`. A [`FeatureMap`] is the `x`. Every map writes a *sparse*
//! [`FeatureVec`] of `(index, value)` pairs, because the most useful one, tile
//! coding, switches on a handful of features out of thousands; a dense basis
//! simply lists all of its entries. [`dot`] evaluates the value function and
//! [`add_scaled`] takes the gradient step `w += α δ x(s)`.
//!
//! | Map | Features | Generalizes |
//! |---|---|---|
//! | [`OneHot`] | one per state | not at all (a table) |
//! | [`Aggregation`] | one per group of states | within a group |
//! | [`Polynomial`] | products of powers | globally |
//! | [`Fourier`] | cosines | globally, smoothly |
//! | [`CoarseCoding`] | overlapping balls | within a radius |
//! | [`TileCoding`] | several offset grids | locally, at a fixed cost per step |
//!
//! For control, [`PerAction`] gives each action its own copy of the state features.

/// A sparse feature vector: `(index, value)` pairs, each index at most once.
pub type FeatureVec = Vec<(usize, f64)>;

/// A map from a state (its observation vector) to features `x(s)`.
pub trait FeatureMap {
    /// Number of features, i.e. the length of the weight vector.
    fn dim(&self) -> usize;

    /// Replace the contents of `out` with the nonzero features of `state`.
    fn write(&self, state: &[f64], out: &mut FeatureVec);

    /// The nonzero features of `state`, in a new vector.
    fn features(&self, state: &[f64]) -> FeatureVec {
        let mut out = FeatureVec::new();
        self.write(state, &mut out);
        out
    }
}

impl<F: FeatureMap + ?Sized> FeatureMap for &F {
    fn dim(&self) -> usize {
        (**self).dim()
    }

    fn write(&self, state: &[f64], out: &mut FeatureVec) {
        (**self).write(state, out);
    }
}

/// The linear value `w · x`.
pub fn dot(w: &[f64], x: &[(usize, f64)]) -> f64 {
    x.iter().map(|&(i, xi)| w[i] * xi).sum()
}

/// The gradient step `w += scale · x`.
pub fn add_scaled(w: &mut [f64], scale: f64, x: &[(usize, f64)]) {
    for &(i, xi) in x {
        w[i] += scale * xi;
    }
}

/// A table written as features: `state[0]` is a state index, and its feature is 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OneHot {
    /// Number of states.
    pub n_states: usize,
}

impl FeatureMap for OneHot {
    fn dim(&self) -> usize {
        self.n_states
    }

    fn write(&self, state: &[f64], out: &mut FeatureVec) {
        out.clear();
        out.push((state[0] as usize, 1.0));
    }
}

/// State aggregation: `[lo, hi]` cut into equal groups, one feature per group.
/// States outside the interval belong to the nearest group.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aggregation {
    /// Lower end of the interval.
    pub lo: f64,
    /// Upper end of the interval.
    pub hi: f64,
    /// Number of groups.
    pub groups: usize,
}

impl FeatureMap for Aggregation {
    fn dim(&self) -> usize {
        self.groups
    }

    fn write(&self, state: &[f64], out: &mut FeatureVec) {
        let u = (state[0] - self.lo) / (self.hi - self.lo) * self.groups as f64;
        out.clear();
        // The cast saturates, so everything below `lo` lands in group 0.
        out.push(((u as usize).min(self.groups - 1), 1.0));
    }
}

/// All exponent (or frequency) vectors in `{0, …, order}^dims`, the first
/// dimension varying fastest.
fn exponents(dims: usize, order: usize) -> Vec<Vec<usize>> {
    let base = order + 1;
    let count = base.pow(u32::try_from(dims).expect("few dimensions"));
    (0..count)
        .map(|k| {
            (0..dims)
                .scan(k, |rest, _| {
                    let c = *rest % base;
                    *rest /= base;
                    Some(c)
                })
                .collect()
        })
        .collect()
}

/// Rescale `state` to the unit box spanned by `bounds`.
fn unit(bounds: &[(f64, f64)], state: &[f64]) -> impl Iterator<Item = f64> {
    bounds
        .iter()
        .zip(state)
        .map(|(&(lo, hi), &s)| (s - lo) / (hi - lo))
}

fn check_bounds(bounds: &[(f64, f64)]) {
    assert!(!bounds.is_empty(), "at least one dimension");
    assert!(
        bounds.iter().all(|&(lo, hi)| lo < hi),
        "every dimension needs lo < hi"
    );
}

/// The polynomial basis `x_i(s) = Π_j s_j^{c_ij}` with exponents up to `order`,
/// on states rescaled to `[0, 1]` in every dimension.
#[derive(Clone, Debug, PartialEq)]
pub struct Polynomial {
    bounds: Vec<(f64, f64)>,
    exponents: Vec<Vec<usize>>,
}

impl Polynomial {
    /// All `(order + 1)^d` products for states inside `bounds` (one `(lo, hi)` per dimension).
    ///
    /// # Panics
    ///
    /// If `bounds` is empty or an interval is.
    pub fn new(bounds: &[(f64, f64)], order: usize) -> Self {
        check_bounds(bounds);
        Self {
            bounds: bounds.to_vec(),
            exponents: exponents(bounds.len(), order),
        }
    }
}

impl FeatureMap for Polynomial {
    fn dim(&self) -> usize {
        self.exponents.len()
    }

    fn write(&self, state: &[f64], out: &mut FeatureVec) {
        out.clear();
        out.extend(self.exponents.iter().enumerate().map(|(i, c)| {
            let x = unit(&self.bounds, state)
                .zip(c)
                .map(|(u, &k)| u.powi(i32::try_from(k).expect("small exponent")))
                .product();
            (i, x)
        }));
    }
}

/// The Fourier cosine basis `x_i(s) = cos(π c_i · s)` with integer frequencies up
/// to `order`, on states rescaled to `[0, 1]` in every dimension.
#[derive(Clone, Debug, PartialEq)]
pub struct Fourier {
    bounds: Vec<(f64, f64)>,
    frequencies: Vec<Vec<usize>>,
}

impl Fourier {
    /// All `(order + 1)^d` cosines for states inside `bounds` (one `(lo, hi)` per dimension).
    ///
    /// # Panics
    ///
    /// If `bounds` is empty or an interval is.
    pub fn new(bounds: &[(f64, f64)], order: usize) -> Self {
        check_bounds(bounds);
        Self {
            bounds: bounds.to_vec(),
            frequencies: exponents(bounds.len(), order),
        }
    }

    /// Per-feature step sizes `α / ‖c_i‖` (and `α` for the constant), which
    /// Konidaris et al. (2011) recommend for this basis.
    pub fn step_sizes(&self, alpha: f64) -> Vec<f64> {
        self.frequencies
            .iter()
            .map(|c| {
                let norm = c.iter().map(|&k| (k * k) as f64).sum::<f64>().sqrt();
                if norm > 0.0 { alpha / norm } else { alpha }
            })
            .collect()
    }
}

impl FeatureMap for Fourier {
    fn dim(&self) -> usize {
        self.frequencies.len()
    }

    fn write(&self, state: &[f64], out: &mut FeatureVec) {
        out.clear();
        out.extend(self.frequencies.iter().enumerate().map(|(i, c)| {
            let phase: f64 = unit(&self.bounds, state)
                .zip(c)
                .map(|(u, &k)| u * k as f64)
                .sum();
            (i, (std::f64::consts::PI * phase).cos())
        }));
    }
}

/// Coarse coding: one binary feature per ball, on when the state is inside it.
/// In one dimension the balls are intervals.
#[derive(Clone, Debug, PartialEq)]
pub struct CoarseCoding {
    /// Centers of the receptive fields.
    pub centers: Vec<Vec<f64>>,
    /// Radius shared by all of them.
    pub radius: f64,
}

impl FeatureMap for CoarseCoding {
    fn dim(&self) -> usize {
        self.centers.len()
    }

    fn write(&self, state: &[f64], out: &mut FeatureVec) {
        out.clear();
        for (i, c) in self.centers.iter().enumerate() {
            let d2: f64 = c.iter().zip(state).map(|(a, b)| (a - b).powi(2)).sum();
            if d2 < self.radius * self.radius {
                out.push((i, 1.0));
            }
        }
    }
}

/// Tile coding: several grids over the same box, each shifted by a fraction of a
/// tile, with one active tile per grid.
///
/// Exactly [`tilings`](Self::tilings) features are 1, whatever the state, so the
/// natural step size is `α = 1 / (τ · tilings)` to learn a value in about `τ`
/// visits. The shifts are asymmetric, multiples of `(1, 3, 5, …)`, which avoids
/// the diagonal artifacts of shifting all dimensions alike. (Multiples that share a
/// factor with the number of tilings are left out, or some grids would coincide.)
/// Tiles are stored directly, without hashing. States outside the box count as the
/// nearest point of the box; in the unshifted grid, its upper end has a tile of its own.
#[derive(Clone, Debug, PartialEq)]
pub struct TileCoding {
    bounds: Vec<(f64, f64)>,
    tiles: Vec<usize>,
    tilings: usize,
    /// Per dimension, the shift from one tiling to the next in units of a tile over
    /// `tilings`.
    displacements: Vec<usize>,
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl TileCoding {
    /// `tilings` grids of `tiles[j]` tiles across dimension `j` of `bounds`.
    ///
    /// # Panics
    ///
    /// If the dimensions disagree, or a count or an interval is empty.
    pub fn new(bounds: &[(f64, f64)], tiles: &[usize], tilings: usize) -> Self {
        check_bounds(bounds);
        assert_eq!(bounds.len(), tiles.len(), "one tile count per dimension");
        assert!(
            tilings > 0 && tiles.iter().all(|&t| t > 0),
            "tile coding needs at least one tiling and one tile"
        );
        Self {
            bounds: bounds.to_vec(),
            tiles: tiles.to_vec(),
            tilings,
            displacements: (1..)
                .step_by(2)
                .filter(|&d| gcd(d, tilings) == 1)
                .take(tiles.len())
                .collect(),
        }
    }

    /// Number of tilings, which is the number of active features.
    pub fn tilings(&self) -> usize {
        self.tilings
    }

    /// Tiles in one tiling. The shift needs one more tile than the box in every dimension.
    fn tiling_size(&self) -> usize {
        self.tiles.iter().map(|t| t + 1).product()
    }
}

impl FeatureMap for TileCoding {
    fn dim(&self) -> usize {
        self.tilings * self.tiling_size()
    }

    fn write(&self, state: &[f64], out: &mut FeatureVec) {
        out.clear();
        let size = self.tiling_size();
        for t in 0..self.tilings {
            let mut index = 0;
            let scaled = unit(&self.bounds, state).zip(&self.tiles);
            for ((u, &n), &d) in scaled.zip(&self.displacements) {
                let shift = (t * d % self.tilings) as f64 / self.tilings as f64;
                let tile = (u.clamp(0.0, 1.0) * n as f64 + shift) as usize;
                index = index * (n + 1) + tile.min(n);
            }
            out.push((t * size + index, 1.0));
        }
    }
}

/// State–action features `x(s, a)`: a separate block of weights for every action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerAction<F> {
    /// The state features.
    pub states: F,
    /// Number of actions.
    pub n_actions: usize,
}

impl<F: FeatureMap> PerAction<F> {
    /// `n_actions` copies of `states`.
    pub fn new(states: F, n_actions: usize) -> Self {
        Self { states, n_actions }
    }

    /// Number of weights.
    pub fn dim(&self) -> usize {
        self.states.dim() * self.n_actions
    }

    /// The nonzero features of the pair `(state, action)`.
    pub fn features(&self, state: &[f64], action: usize) -> FeatureVec {
        let mut x = self.states.features(state);
        let offset = action * self.states.dim();
        for (i, _) in &mut x {
            *i += offset;
        }
        x
    }

    /// `q̂(s, a) = w · x(s, a)` for every action. Computes the state features once.
    pub fn values(&self, w: &[f64], state: &[f64]) -> Vec<f64> {
        let x = self.states.features(state);
        w.chunks_exact(self.states.dim())
            .take(self.n_actions)
            .map(|block| dot(block, &x))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn indices(x: &FeatureVec) -> Vec<usize> {
        x.iter().map(|&(i, _)| i).collect()
    }

    #[test]
    fn gradient_step_moves_the_value_by_the_squared_norm() {
        let map = Fourier::new(&[(-1.0, 1.0), (0.0, 5.0)], 3);
        let x = map.features(&[0.3, 1.2]);
        let norm2: f64 = x.iter().map(|(_, v)| v * v).sum();
        let mut w = vec![0.0; map.dim()];
        add_scaled(&mut w, 0.1, &x);
        assert!((dot(&w, &x) - 0.1 * norm2).abs() < 1e-12);
    }

    #[test]
    fn aggregation_covers_the_interval_and_clamps() {
        let map = Aggregation {
            lo: 0.0,
            hi: 10.0,
            groups: 5,
        };
        for (s, group) in [
            (-3.0, 0),
            (0.0, 0),
            (1.99, 0),
            (2.0, 1),
            (10.0, 4),
            (99.0, 4),
        ] {
            assert_eq!(indices(&map.features(&[s])), [group], "state {s}");
        }
    }

    #[test]
    fn polynomial_lists_every_product() {
        // On the unit square with order 1: 1, s1, s2, s1 s2.
        let map = Polynomial::new(&[(0.0, 1.0), (0.0, 1.0)], 1);
        let x: Vec<f64> = map.features(&[0.5, 0.2]).iter().map(|p| p.1).collect();
        for (a, b) in x.iter().zip([1.0, 0.5, 0.2, 0.1]) {
            assert!((a - b).abs() < 1e-12);
        }
        assert_eq!(x.len(), 4);
    }

    #[test]
    fn fourier_features_are_cosines_of_the_scaled_state() {
        let map = Fourier::new(&[(2.0, 4.0)], 2);
        let x = map.features(&[2.5]); // a quarter of the way
        for (k, &(i, v)) in x.iter().enumerate() {
            assert_eq!(i, k);
            let want = (std::f64::consts::PI * k as f64 * 0.25).cos();
            assert!((v - want).abs() < 1e-12);
        }
        assert_eq!(map.step_sizes(0.6), [0.6, 0.6, 0.3]);
    }

    #[test]
    fn coarse_coding_switches_on_the_balls_around_the_state() {
        let map = CoarseCoding {
            centers: vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![5.0, 0.0]],
            radius: 1.1,
        };
        assert_eq!(indices(&map.features(&[0.5, 0.0])), [0, 1]);
        assert_eq!(map.features(&[3.0, 0.0]), []);
    }

    #[test]
    fn tile_coding_activates_one_tile_per_tiling() {
        let map = TileCoding::new(&[(0.0, 1.0), (-1.0, 1.0)], &[4, 8], 8);
        assert_eq!(map.dim(), 8 * 5 * 9);
        for i in 0..=20 {
            for j in 0..=20 {
                let s = [f64::from(i) / 20.0, f64::from(j) / 10.0 - 1.0];
                let x = map.features(&s);
                assert_eq!(x.len(), 8);
                for (t, &(k, v)) in x.iter().enumerate() {
                    assert!((t * 45..(t + 1) * 45).contains(&k), "tiling {t}, index {k}");
                    assert!((v - 1.0).abs() < 1e-15);
                }
            }
        }
    }

    #[test]
    fn tile_coding_generalizes_less_with_distance() {
        let map = TileCoding::new(&[(0.0, 1.0)], &[5], 8);
        let here = indices(&map.features(&[0.42]));
        let shared = |s: f64| {
            let there = indices(&map.features(&[s]));
            here.iter().filter(|i| there.contains(i)).count()
        };
        // One tile is 0.2 wide, so 1/8 of a tile (0.025) changes one tiling.
        assert_eq!(shared(0.42), 8);
        assert_eq!(shared(0.42 + 0.025), 7);
        assert_eq!(shared(0.42 + 0.1), 4);
        assert_eq!(shared(0.42 + 0.21), 0);
    }

    #[test]
    fn every_tiling_has_its_own_shift_in_every_dimension() {
        for tilings in [1, 3, 6, 8, 9, 15] {
            let map = TileCoding::new(&[(0.0, 1.0); 3], &[1; 3], tilings);
            for j in 0..3 {
                // Moving across one tile, the tilings must switch one after the other.
                let on = |k: usize| {
                    let mut s = [0.0; 3];
                    s[j] = (k as f64 + 0.5) / tilings as f64;
                    let start = map.features(&[0.0; 3]);
                    let moved = map.features(&s);
                    start.iter().zip(&moved).filter(|(a, b)| a != b).count()
                };
                let switched: Vec<usize> = (0..tilings).map(on).collect();
                let want: Vec<usize> = (0..tilings).collect();
                assert_eq!(switched, want, "{tilings} tilings, dimension {j}");
            }
        }
    }

    #[test]
    fn per_action_blocks_do_not_overlap() {
        let map = PerAction::new(OneHot { n_states: 4 }, 3);
        assert_eq!(map.dim(), 12);
        assert_eq!(indices(&map.features(&[2.0], 1)), [6]);
        let mut w = vec![0.0; 12];
        add_scaled(&mut w, 2.0, &map.features(&[2.0], 1));
        assert_eq!(map.values(&w, &[2.0]), [0.0, 2.0, 0.0]);
    }
}
