//! Factors a symmetric matrix whose numbers lie close to the diagonal, as along a trajectory.
//!
//! Each step touches only its neighbors, so in a good order the band is narrow. Then nothing is faster than one dense row
//! after the other. For a wide band, and for pivots of 0, see [`super::factor`].

use std::collections::VecDeque;

use nalgebra::DVector;

use super::Entry;

/// An order of the unknowns that keeps neighbors together: reverse Cuthill–McKee, except that unknowns that touch
/// almost everything (such as the duration of a plan) come last, and those with a single neighbor
/// (such as slacks) right before it.
fn order(size: usize, entries: &[Entry]) -> Vec<usize> {
    let mut neighbors = vec![Vec::new(); size];
    for &(i, j, _) in entries.iter().filter(|(i, j, _)| i != j) {
        neighbors[i].push(j);
        neighbors[j].push(i);
    }
    for list in &mut neighbors {
        list.sort_unstable();
        list.dedup();
    }
    let many = 16.0_f64.max(4.0 * (size as f64).sqrt()) as usize;
    let is_dense = |i: usize| neighbors[i].len() > many;
    let is_leaf = |i: usize| neighbors[i].len() == 1 && neighbors[neighbors[i][0]].len() > 1;
    let mut left: Vec<bool> = (0..size).map(|i| !is_dense(i) && !is_leaf(i)).collect();
    let dense: Vec<usize> = (0..size).filter(|&i| is_dense(i)).collect();

    // Breadth first, neighbors with few neighbors first.
    let sweep = |start: usize, left: &mut [bool]| {
        let mut found = Vec::new();
        let mut queue = VecDeque::from([start]);
        left[start] = false;
        while let Some(i) = queue.pop_front() {
            found.push(i);
            let mut next: Vec<usize> = neighbors[i].iter().copied().filter(|&j| left[j]).collect();
            next.sort_by_key(|&j| neighbors[j].len());
            for j in next {
                left[j] = false;
                queue.push_back(j);
            }
        }
        found
    };
    let mut chain = Vec::with_capacity(size);
    while let Some(start) = (0..size)
        .filter(|&i| left[i])
        .min_by_key(|&i| neighbors[i].len())
    {
        // The last one found is at an end of the chain. Start again from there.
        let end = *sweep(start, &mut left.clone())
            .last()
            .expect("at least the start");
        chain.extend(sweep(end, &mut left));
    }
    chain.reverse();
    chain.extend(dense);
    let mut order = Vec::with_capacity(size);
    for i in chain {
        order.extend(neighbors[i].iter().copied().filter(|&j| is_leaf(j)));
        order.push(i);
    }
    order
}

/// A symmetric matrix, of which each row is stored from its first number to the diagonal (a skyline).
#[derive(Clone, Debug)]
pub(super) struct Skyline {
    /// Where each unknown is in the order of elimination.
    place: Vec<usize>,
    /// The column of the first number of each row.
    first: Vec<usize>,
    /// Where each row starts in `values`.
    start: Vec<usize>,
    values: Vec<f64>,
}

impl Skyline {
    /// Room for a matrix with these entries, each of which stands for `(i, j)` and `(j, i)`.
    pub(super) fn new(size: usize, entries: &[Entry]) -> Self {
        let mut place = vec![0; size];
        for (position, i) in order(size, entries).into_iter().enumerate() {
            place[i] = position;
        }
        let mut first: Vec<usize> = (0..size).collect();
        for &(i, j, _) in entries {
            let (low, high) = minmax(place[i], place[j]);
            first[high] = first[high].min(low);
        }
        let mut start = Vec::with_capacity(size + 1);
        let mut total = 0;
        for (i, first) in first.iter().enumerate() {
            start.push(total);
            total += i - first + 1;
        }
        start.push(total);
        Self {
            place,
            first,
            start,
            values: vec![0.0; total],
        }
    }

    /// Factors the matrix with these entries as `L D Lᵀ`, after adding `diagonal`. Returns the number of
    /// negative pivots, which is the number of its negative eigenvalues.
    ///
    /// It never swaps rows, so the matrix needs a diagonal that is not 0, if only by a little.
    pub(super) fn factor(&mut self, entries: &[Entry], diagonal: &DVector<f64>) -> usize {
        self.values.fill(0.0);
        for &(i, j, value) in entries {
            let (low, high) = minmax(self.place[i], self.place[j]);
            self.values[self.start[high] + low - self.first[high]] += value;
        }
        for (i, value) in diagonal.iter().enumerate() {
            let p = self.place[i];
            self.values[self.start[p + 1] - 1] += value;
        }
        let mut negative = 0;
        for i in 0..self.first.len() {
            let (done, rest) = self.values.split_at_mut(self.start[i]);
            let from = self.first[i];
            let row = &mut rest[..=i - from];
            // First L D, by which each number depends on those before it.
            for j in from..i {
                let shared = from.max(self.first[j]);
                let other = &done[self.start[j] + shared - self.first[j]..self.start[j + 1] - 1];
                row[j - from] -= dot(&row[shared - from..j - from], other);
            }
            let mut pivot = row[i - from];
            for j in from..i {
                let scaled = row[j - from];
                let lower = scaled / done[self.start[j + 1] - 1];
                pivot -= scaled * lower;
                row[j - from] = lower;
            }
            if pivot == 0.0 {
                pivot = f64::MIN_POSITIVE.sqrt();
            }
            row[i - from] = pivot;
            negative += usize::from(pivot < 0.0);
        }
        negative
    }

    /// Solves for the right side `b` with the last factorization.
    pub(super) fn solve(&self, b: &DVector<f64>) -> DVector<f64> {
        let size = self.first.len();
        let mut x = vec![0.0; size];
        for (i, value) in b.iter().enumerate() {
            x[self.place[i]] = *value;
        }
        for i in 0..size {
            let row = &self.values[self.start[i]..self.start[i + 1] - 1];
            x[i] -= dot(row, &x[self.first[i]..i]);
        }
        for i in (0..size).rev() {
            x[i] /= self.values[self.start[i + 1] - 1];
        }
        for i in (0..size).rev() {
            let row = &self.values[self.start[i]..self.start[i + 1] - 1];
            let value = x[i];
            for (x, l) in x[self.first[i]..i].iter_mut().zip(row) {
                *x -= l * value;
            }
        }
        DVector::from_fn(size, |i, _| x[self.place[i]])
    }

    /// About how many additions and multiplications a factorization takes.
    pub(super) fn work(&self) -> usize {
        self.start.windows(2).map(|w| (w[1] - w[0]).pow(2)).sum()
    }

    /// How many numbers are stored.
    #[cfg(test)]
    fn stored(&self) -> usize {
        self.values.len()
    }
}

fn minmax(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

/// The dot product, eight numbers at a time.
pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a8, a_rest) = a.as_chunks::<8>();
    let (b8, b_rest) = b.as_chunks::<8>();
    let mut sums = [0.0; 8];
    for (a, b) in a8.iter().zip(b8) {
        for k in 0..8 {
            sums[k] += a[k] * b[k];
        }
    }
    let rest: f64 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f64>() + rest
}

#[cfg(test)]
mod tests {
    use nalgebra::DMatrix;
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::*;

    #[test]
    fn it_solves_what_a_dense_solver_solves_and_counts_signs() {
        let mut rng = StdRng::seed_from_u64(3);
        for size in [1, 2, 7, 30] {
            let mut entries = Vec::new();
            for i in 0..size {
                for j in 0..i {
                    if rng.random_range(0.0..1.0) < 0.2 {
                        entries.push((i, j, rng.random_range(-1.0..1.0)));
                    }
                }
            }
            let diagonal = DVector::from_fn(size, |i, _| if i % 3 == 0 { -4.0 } else { 5.0 });
            let mut dense = DMatrix::from_diagonal(&diagonal);
            for &(i, j, v) in &entries {
                dense[(i, j)] += v;
                dense[(j, i)] += v;
            }
            let mut skyline = Skyline::new(size, &entries);
            let negative = skyline.factor(&entries, &diagonal);
            let eigenvalues = dense.clone().symmetric_eigenvalues();
            assert_eq!(
                negative,
                eigenvalues.iter().filter(|&&value| value < 0.0).count()
            );
            let b = DVector::from_fn(size, |_, _| rng.random_range(-1.0..1.0));
            assert!((dense * skyline.solve(&b) - b).amax() < 1e-12);
        }
    }

    #[test]
    fn a_chain_with_one_unknown_that_touches_all_stays_thin() {
        // Shuffled, so that only a good order can find the chain.
        let size = 201;
        let shuffled = |i: usize| (i * 67) % 200;
        let mut entries: Vec<Entry> = (1..200)
            .map(|i| (shuffled(i), shuffled(i - 1), 1.0))
            .collect();
        entries.extend((0..200).map(|i| (200, i, 1.0)));
        let skyline = Skyline::new(size, &entries);
        assert!(skyline.stored() <= 2 * 200 + 201, "{}", skyline.stored());
    }
}
