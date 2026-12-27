//! Factors the symmetric matrices of a planner, most of which are zeros.
//!
//! Along a trajectory, each step touches only its neighbors. In a good order, a factorization then costs time in
//! proportion to the number of steps instead of its cube. The same holds for a plan that branches like a tree.

use nalgebra::DVector;

use super::{
    Entry,
    band::{Skyline, dot},
    order::minimum_degree,
};

/// How large a pivot has to be, compared with the numbers that are divided by it. Each division can lose so many digits,
/// and refinement brings them back.
const THRESHOLD: f64 = 1e-5;

/// Some columns of the factor with their zeros in the same places, stored as one dense matrix.
#[derive(Clone, Debug)]
struct Front {
    /// The first unknown that it eliminates, in the order of elimination.
    first: usize,
    /// How many it eliminates.
    pivots: usize,
    /// The unknowns that it touches in rising order, starting with those that it eliminates.
    rows: Vec<usize>,
    /// Where its columns start in `values`.
    start: usize,
    /// The fronts whose rest is added to this one, last one first.
    children: Vec<usize>,
    /// Where each row beyond the pivots is in the next front.
    up: Vec<usize>,
}

/// One number of `D`.
#[derive(Clone, Copy, Debug, Default)]
struct Pivot {
    /// Which of the pivots of the front it is.
    row: usize,
    value: f64,
    /// The number between this pivot and the next one, if they form a pair, and 0 otherwise.
    beside: f64,
}

/// The factors `L D Lᵀ` of a symmetric matrix, most of which is 0 (the multifrontal method of Duff and Reid, which MUMPS
/// uses inside of IPOPT).
///
/// Unknowns that touch the same others are eliminated together, in a small dense matrix, the front. What is left of it
/// is added to the front of the next unknown that it touches. So nearly all work is on dense matrices, where a
/// processor is fast.
///
/// The diagonal of an equation is 0, and so is that of an unknown without a cost. Neither can be a pivot alone, but both
/// together can. So each front picks single pivots and pairs as it goes (Bunch and Kaufman).
#[derive(Clone, Debug)]
pub(super) struct Fronts {
    /// Where each unknown is in the order of elimination.
    place: Vec<usize>,
    /// In an order in which each front comes after its children.
    tree: Vec<Front>,
    /// The columns of `L`.
    values: Vec<f64>,
    /// `D`, in the order in which the fronts took the pivots.
    pivots: Vec<Pivot>,
    /// For each front, which entries of the matrix start there, and where in the front they go.
    entries: Vec<Vec<(usize, usize)>>,
    /// Room for the largest front, and for its `L D`.
    work: Vec<f64>,
    scaled: Vec<f64>,
    /// What the fronts left for those above them.
    left: Vec<f64>,
}

/// The tree of elimination: for each unknown, the next one that its column touches. `above` lists, for each
/// row, the columns before it that touch it.
fn parents(above: &[Vec<usize>]) -> Vec<Option<usize>> {
    let mut parent = vec![None; above.len()];
    // Shortcuts to the last row that was reached (path compression).
    let mut ancestor = vec![None; above.len()];
    for (i, columns) in above.iter().enumerate() {
        for &column in columns {
            let mut at = column;
            loop {
                match ancestor[at].replace(i) {
                    None => {
                        parent[at] = Some(i);
                        break;
                    }
                    Some(next) if next == i => break,
                    Some(next) => at = next,
                }
            }
        }
    }
    parent
}

/// An order in which all descendants of a node come right before it.
fn descendants_first(parent: &[Option<usize>]) -> Vec<usize> {
    let size = parent.len();
    let mut children = vec![Vec::new(); size];
    let mut stack = Vec::new();
    for (i, parent) in parent.iter().enumerate() {
        match parent {
            Some(p) => children[*p].push(i),
            None => stack.push(i),
        }
    }
    // Backwards, a node comes before its descendants.
    let mut order = Vec::with_capacity(size);
    while let Some(i) = stack.pop() {
        order.push(i);
        stack.append(&mut children[i]);
    }
    order.reverse();
    order
}

/// Unknowns that are eliminated together, while the fronts are still being put together. Numbers are places in the
/// first order.
struct Group {
    own: Vec<usize>,
    /// The later unknowns that these touch, in rising order.
    beyond: Vec<usize>,
    children: Vec<usize>,
}

impl Group {
    /// About how long it takes, in additions and multiplications: elimination, passing the rest on, and a fixed part
    /// for the bookkeeping.
    fn price(own: usize, beyond: usize) -> usize {
        const FIXED: usize = 600;
        let size = own + beyond;
        // The sum of the squares from `beyond + 1` to `size`.
        let squares = |n: usize| n * (n + 1) * (2 * n + 1) / 6;
        FIXED + squares(size) - squares(beyond) + 2 * beyond * beyond
    }
}

/// Finds the unknowns that touch the same later ones, in an order in which descendants come right before each unknown.
/// `below` lists the neighbors after each one.
fn groups(below: &[Vec<usize>]) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    // Those whose parent has not come yet.
    let mut waiting: Vec<usize> = Vec::new();
    for (column, below) in below.iter().enumerate() {
        let mut beyond = below.clone();
        let mut children = Vec::new();
        while let Some(&child) = waiting.last() {
            if groups[child].beyond.first() != Some(&column) {
                break;
            }
            beyond.extend(&groups[child].beyond[1..]);
            children.push(child);
            waiting.pop();
        }
        beyond.sort_unstable();
        beyond.dedup();
        if let Some(&last) = children.first()
            && groups[last].beyond.len() == beyond.len() + 1
        {
            groups[last].own.push(column);
            groups[last].beyond = beyond;
            groups[last].children.extend(&children[1..]);
            waiting.push(last);
        } else {
            waiting.push(groups.len());
            groups.push(Group {
                own: vec![column],
                beyond,
                children,
            });
        }
    }
    groups
}

/// Takes children into their parents where that saves time, although it stores zeros (relaxed amalgamation).
fn merge(groups: &mut [Group]) {
    for k in 0..groups.len() {
        let mut children = std::mem::take(&mut groups[k].children);
        let mut kept = Vec::new();
        while let Some(child) = children.pop() {
            let (own, beyond) = (groups[k].own.len(), groups[k].beyond.len());
            let (extra, rest) = (groups[child].own.len(), groups[child].beyond.len());
            let apart = Group::price(own, beyond) + Group::price(extra, rest);
            if Group::price(own + extra, beyond) < apart {
                let moved = std::mem::take(&mut groups[child].own);
                groups[k].own.extend(moved);
                kept.append(&mut groups[child].children);
            } else {
                kept.push(child);
            }
        }
        groups[k].children = kept;
    }
}

impl Fronts {
    /// Prepares for matrices with these entries, each of which stands for `(i, j)` and `(j, i)`.
    pub(super) fn new(size: usize, entries: &[Entry]) -> Self {
        let mut neighbors = vec![Vec::new(); size];
        for &(i, j, _) in entries.iter().filter(|(i, j, _)| i != j) {
            neighbors[i].push(j);
            neighbors[j].push(i);
        }
        for list in &mut neighbors {
            list.sort_unstable();
            list.dedup();
        }
        let place_in = |order: &[usize]| {
            let mut place = vec![0; order.len()];
            for (position, &i) in order.iter().enumerate() {
                place[i] = position;
            }
            place
        };
        let order = minimum_degree(neighbors.clone());
        let place = place_in(&order);
        let above: Vec<Vec<usize>> = order
            .iter()
            .enumerate()
            .map(|(position, &i)| {
                let all = neighbors[i].iter().map(|&j| place[j]);
                all.filter(|&j| j < position).collect()
            })
            .collect();
        // The same elimination, but with each branch of the tree in one piece.
        let order: Vec<usize> = descendants_first(&parents(&above))
            .into_iter()
            .map(|i| order[i])
            .collect();
        let place = place_in(&order);
        let below: Vec<Vec<usize>> = order
            .iter()
            .enumerate()
            .map(|(position, &i)| {
                let all = neighbors[i].iter().map(|&j| place[j]);
                all.filter(|&j| j > position).collect()
            })
            .collect();
        let mut groups = groups(&below);
        merge(&mut groups);

        // Merging changed the order once more.
        let mut parent = vec![None; groups.len()];
        for (k, group) in groups.iter().enumerate() {
            for &child in &group.children {
                parent[child] = Some(k);
            }
        }
        let mut sorted = descendants_first(&parent);
        sorted.retain(|&k| !groups[k].own.is_empty());
        let own = |&k: &usize| groups[k].own.iter().map(|&position| order[position]);
        let last: Vec<usize> = sorted.iter().flat_map(own).collect();
        let final_place = place_in(&last);
        let mut number = vec![0; groups.len()];
        let mut fronts = Vec::with_capacity(sorted.len());
        let mut front_of = Vec::with_capacity(size);
        for (at, &k) in sorted.iter().enumerate() {
            number[k] = at;
            let group = &groups[k];
            let (first, pivots) = (front_of.len(), group.own.len());
            let mut rows: Vec<usize> = (first..first + pivots).collect();
            rows.extend(group.beyond.iter().map(|&j| final_place[order[j]]));
            rows[pivots..].sort_unstable();
            front_of.resize(first + pivots, at);
            let mut children: Vec<usize> = group.children.iter().map(|&c| number[c]).collect();
            children.sort_unstable_by(|a, b| b.cmp(a));
            fronts.push(Front {
                first,
                pivots,
                rows,
                start: 0,
                children,
                up: Vec::new(),
            });
        }
        let fronts = Self::connect(fronts);
        let place = final_place;

        let mut sorted = vec![Vec::new(); fronts.len()];
        for (number, &(i, j, _)) in entries.iter().enumerate() {
            let (low, high) = minmax(place[i], place[j]);
            let front = &fronts[front_of[low]];
            let row = if high < front.first + front.pivots {
                high - front.first
            } else {
                let found = front.rows.binary_search(&high);
                found.expect("a front has every row that its columns touch")
            };
            sorted[front_of[low]].push((number, (low - front.first) * front.rows.len() + row));
        }
        let largest = fronts.iter().map(|f| f.rows.len()).max().unwrap_or(0);
        let total = fronts
            .last()
            .map_or(0, |f| f.start + f.rows.len() * f.pivots);
        Self {
            place,
            values: vec![0.0; total],
            pivots: vec![Pivot::default(); size],
            entries: sorted,
            work: vec![0.0; largest * largest],
            scaled: vec![0.0; largest * largest],
            left: Vec::new(),
            tree: fronts,
        }
    }

    /// Finds where each front is stored, and where its rest goes.
    fn connect(mut fronts: Vec<Front>) -> Vec<Front> {
        let mut start = 0;
        for k in 0..fronts.len() {
            fronts[k].start = start;
            start += fronts[k].rows.len() * fronts[k].pivots;
            for at in 0..fronts[k].children.len() {
                let child = &fronts[fronts[k].children[at]];
                // Both lists rise, so one walk finds all.
                let mut all = fronts[k].rows.iter().enumerate();
                let up = child.rows[child.pivots..]
                    .iter()
                    .map(|row| {
                        let found = all.find(|(_, other)| *other == row);
                        found.expect("a front has all rows of its children").0
                    })
                    .collect();
                let child = fronts[k].children[at];
                fronts[child].up = up;
            }
        }
        fronts
    }

    /// Factors the matrix with these entries, after adding `diagonal`. Returns the number of negative pivots, which is
    /// the number of its negative eigenvalues.
    ///
    /// It only swaps rows within a front. If the matrix is singular, or needs more than that, a tiny pivot remains,
    /// and [`solve`](Self::solve) is less accurate.
    pub(super) fn factor(&mut self, entries: &[Entry], diagonal: &DVector<f64>) -> usize {
        let mut own = vec![0.0; self.place.len()];
        for (value, &place) in diagonal.iter().zip(&self.place) {
            own[place] = *value;
        }
        let mut negative = 0;
        self.left.clear();
        for (front, sorted) in self.tree.iter().zip(&self.entries) {
            let size = front.rows.len();
            let work = &mut self.work[..size * size];
            work.fill(0.0);
            for &(number, at) in sorted {
                work[at] += entries[number].2;
            }
            for p in 0..front.pivots {
                work[p * size + p] += own[front.first + p];
            }
            for &child in &front.children {
                let up = &self.tree[child].up;
                let from = self.left.len() - up.len() * (up.len() + 1) / 2;
                let mut rest = &self.left[from..];
                for (a, &column) in up.iter().enumerate() {
                    let (values, next) = rest.split_at(up.len() - a);
                    rest = next;
                    let to = &mut work[column * size..(column + 1) * size];
                    for (value, &row) in values.iter().zip(&up[a..]) {
                        to[row] += value;
                    }
                }
                self.left.truncate(from);
            }
            let taken = &mut self.pivots[front.first..front.first + front.pivots];
            negative += eliminate(work, &mut self.scaled, size, taken);
            let columns = size * front.pivots;
            self.values[front.start..front.start + columns].copy_from_slice(&work[..columns]);
            for j in front.pivots..size {
                self.left
                    .extend_from_slice(&work[j * size + j..(j + 1) * size]);
            }
        }
        negative
    }

    /// Solves for the right side `b` with the last factorization.
    pub(super) fn solve(&self, b: &DVector<f64>) -> DVector<f64> {
        let mut x = vec![0.0; self.place.len()];
        for (value, &place) in b.iter().zip(&self.place) {
            x[place] = *value;
        }
        // The numbers of one front, with the pivots in the order in which it took them.
        let mut near = Vec::new();
        let gather = |near: &mut Vec<f64>, x: &[f64], front: &Front, taken: &[Pivot]| {
            near.clear();
            near.extend(taken.iter().map(|pivot| x[front.first + pivot.row]));
            near.extend(front.rows[front.pivots..].iter().map(|&row| x[row]));
        };
        for front in &self.tree {
            let taken = &self.pivots[front.first..front.first + front.pivots];
            gather(&mut near, &x, front, taken);
            for (p, column) in self.columns(front).enumerate() {
                let (done, rest) = near.split_at_mut(p + 1);
                let value = done[p];
                for (x, l) in rest.iter_mut().zip(&column[p + 1..]) {
                    *x -= l * value;
                }
            }
            for (pivot, value) in taken.iter().zip(&near) {
                x[front.first + pivot.row] = *value;
            }
            for (&row, value) in front.rows.iter().zip(&near).skip(front.pivots) {
                x[row] = *value;
            }
        }
        for front in self.tree.iter().rev() {
            let taken = &self.pivots[front.first..front.first + front.pivots];
            gather(&mut near, &x, front, taken);
            let mut p = 0;
            while p < front.pivots {
                if taken[p].beside == 0.0 {
                    near[p] /= taken[p].value;
                    p += 1;
                } else {
                    let inverse = invert(taken[p].value, taken[p].beside, taken[p + 1].value);
                    let (a, b) = (near[p], near[p + 1]);
                    near[p] = inverse.0 * a + inverse.1 * b;
                    near[p + 1] = inverse.1 * a + inverse.2 * b;
                    p += 2;
                }
            }
            for (p, column) in self.columns(front).enumerate().rev() {
                near[p] -= dot(&column[p + 1..], &near[p + 1..]);
            }
            for (pivot, value) in taken.iter().zip(&near) {
                x[front.first + pivot.row] = *value;
            }
        }
        DVector::from_iterator(x.len(), self.place.iter().map(|&place| x[place]))
    }

    fn columns(&self, front: &Front) -> std::slice::ChunksExact<'_, f64> {
        let size = front.rows.len();
        self.values[front.start..front.start + size * front.pivots].chunks_exact(size)
    }

    /// About how many additions and multiplications a factorization takes.
    fn work(&self) -> usize {
        let price = |front: &Front| Group::price(front.pivots, front.rows.len() - front.pivots);
        self.tree.iter().map(price).sum()
    }

    /// How many numbers are stored.
    #[cfg(test)]
    fn stored(&self) -> usize {
        self.values.len()
    }
}

/// Either way to factor a matrix.
#[derive(Clone, Debug)]
pub(super) enum Factors {
    Band(Skyline),
    Fronts(Fronts),
}

impl Factors {
    /// Prepares for matrices with these entries, in the way that takes less time.
    pub(super) fn new(size: usize, entries: &[Entry]) -> Self {
        // Below this work per unknown, a band wins without a look at the other order, which takes a while to find.
        const NARROW: usize = 2000;
        let band = Skyline::new(size, entries);
        if band.work() <= NARROW * size {
            return Self::Band(band);
        }
        let fronts = Fronts::new(size, entries);
        if band.work() <= fronts.work() {
            Self::Band(band)
        } else {
            Self::Fronts(fronts)
        }
    }

    /// See [`Fronts::factor`].
    pub(super) fn factor(&mut self, entries: &[Entry], diagonal: &DVector<f64>) -> usize {
        match self {
            Self::Band(band) => band.factor(entries, diagonal),
            Self::Fronts(fronts) => fronts.factor(entries, diagonal),
        }
    }

    /// Whether it avoids small pivots. Otherwise, an answer can be poor.
    pub(super) const fn has_pivoting(&self) -> bool {
        matches!(self, Self::Fronts(_))
    }

    /// Solves for the right side `b` with the last factorization.
    pub(super) fn solve(&self, b: &DVector<f64>) -> DVector<f64> {
        match self {
            Self::Band(band) => band.solve(b),
            Self::Fronts(fronts) => fronts.solve(b),
        }
    }
}

/// The inverse of `[a, b; b, c]`, which is symmetric as well.
fn invert(a: f64, b: f64, c: f64) -> (f64, f64, f64) {
    // In terms of a / b and c / b, so that nothing overflows.
    let (a, c) = (a / b, c / b);
    let scale = 1.0 / (b * (a * c - 1.0));
    (c * scale, -scale, a * scale)
}

/// Eliminates the first unknowns of a dense symmetric matrix, of which only the lower triangle counts: as many as
/// `taken` has room for. Leaves `L` in their columns, `D` in `taken`, and what remains of the matrix in the other columns.
/// Returns the number of negative eigenvalues of `D`.
///
/// `scaled` is room for `L D`.
fn eliminate(matrix: &mut [f64], scaled: &mut [f64], size: usize, taken: &mut [Pivot]) -> usize {
    let pivots = taken.len();
    for (row, pivot) in taken.iter_mut().enumerate() {
        pivot.row = row;
    }
    let mut negative = 0;
    let mut p = 0;
    while p < pivots {
        let (first, second) = choose(matrix, size, p, pivots);
        swap(matrix, taken, size, p, first);
        let width = if let Some(second) = second {
            // The first swap may have moved it.
            let second = if second == p { first } else { second };
            swap(matrix, taken, size, p + 1, second);
            2
        } else {
            1
        };
        let next = p + width;
        let columns = p * size..next * size;
        scaled[columns.clone()].copy_from_slice(&matrix[columns.clone()]);
        if width == 1 {
            let mut value = matrix[p * size + p];
            if value.abs() < 1e-150 {
                value = 1e-150;
            }
            negative += usize::from(value < 0.0);
            (taken[p].value, taken[p].beside) = (value, 0.0);
            for l in &mut matrix[p * size + next..(p + 1) * size] {
                *l /= value;
            }
        } else {
            let (a, b) = (matrix[p * size + p], matrix[p * size + p + 1]);
            let c = matrix[next * size - size + p + 1];
            negative += if (a / b) * (c / b) < 1.0 {
                1
            } else if a < 0.0 {
                2
            } else {
                0
            };
            (taken[p].value, taken[p].beside) = (a, b);
            (taken[p + 1].value, taken[p + 1].beside) = (c, 0.0);
            let inverse = invert(a, b, c);
            matrix[p * size + p + 1] = 0.0;
            let (x, y) = matrix[columns.clone()].split_at_mut(size);
            for (x, y) in x[next..].iter_mut().zip(&mut y[next..]) {
                let (a, b) = (*x, *y);
                *x = inverse.0 * a + inverse.1 * b;
                *y = inverse.1 * a + inverse.2 * b;
            }
        }
        // The next choice needs the columns of the other pivots. The rest can wait.
        let (done, rest) = matrix.split_at_mut(next * size);
        for (j, column) in (next..pivots).zip(rest.chunks_exact_mut(size)) {
            subtract(
                &done[columns.clone()],
                &scaled[columns.clone()],
                size,
                j,
                &mut column[j..],
            );
        }
        p = next;
    }
    let (done, rest) = matrix.split_at_mut(pivots * size);
    for (j, column) in (pivots..size).zip(rest.chunks_exact_mut(size)) {
        subtract(done, &scaled[..pivots * size], size, j, &mut column[j..]);
    }
    negative
}

/// Picks the next pivot, or two that go together, from `from..pivots`: the first ones that are large enough.
fn choose(matrix: &[f64], size: usize, from: usize, pivots: usize) -> (usize, Option<usize>) {
    let at = |i: usize, j: usize| matrix[i.min(j) * size + i.max(j)];
    // The largest number beside the diagonal in a column, except in row `not`, and the row of the largest one among the pivots.
    let largest = |column: usize, not: usize| {
        let (mut all, mut near, mut row) = (0.0_f64, 0.0_f64, column);
        for i in from..pivots {
            let value = at(i, column).abs();
            if i != column && i != not && value > near {
                (near, row) = (value, i);
            }
        }
        for value in &matrix[column * size + pivots..(column + 1) * size] {
            all = all.max(value.abs());
        }
        (all.max(near), row)
    };
    // Most of the time, the next one in line will do, and its column is in one piece.
    let column = &matrix[from * size + from..(from + 1) * size];
    let beside = column[1..]
        .iter()
        .fold(0.0_f64, |most, v| most.max(v.abs()));
    if column[0] != 0.0 && column[0].abs() >= THRESHOLD * beside {
        return (from, None);
    }
    // If none is large enough, the one that comes closest.
    let mut best = (f64::NEG_INFINITY, (from, None));
    for i in from..pivots {
        let (beside, j) = largest(i, i);
        let own = at(i, i).abs();
        if own > 0.0 && own >= THRESHOLD * beside {
            return (i, None);
        }
        let ratio = own / beside.max(f64::MIN_POSITIVE);
        if ratio > best.0 {
            best = (ratio, (i, None));
        }
        let b = at(i, j);
        if j != i && b != 0.0 {
            let inverse = invert(at(i, i), b, at(j, j));
            let (of_i, of_j) = (largest(i, j).0, largest(j, i).0);
            // How large L would become.
            let growth = (inverse.0.abs() * of_i + inverse.1.abs() * of_j)
                .max(inverse.1.abs() * of_i + inverse.2.abs() * of_j);
            if growth <= 1.0 / THRESHOLD {
                return (i, Some(j));
            }
            if 1.0 / growth > best.0 {
                best = (1.0 / growth, (i, Some(j)));
            }
        }
    }
    best.1
}

/// Swaps two of the unknowns that are not eliminated yet, `a ≤ b`.
fn swap(matrix: &mut [f64], taken: &mut [Pivot], size: usize, a: usize, b: usize) {
    if a == b {
        return;
    }
    for i in 0..a {
        matrix.swap(i * size + a, i * size + b);
    }
    for i in a + 1..b {
        matrix.swap(a * size + i, i * size + b);
    }
    for i in b + 1..size {
        matrix.swap(a * size + i, b * size + i);
    }
    matrix.swap(a * size + a, b * size + b);
    let row = taken[a].row;
    taken[a].row = taken[b].row;
    taken[b].row = row;
}

/// Subtracts `L (L D)ᵀ` from `target`, which is column `j` from its diagonal down.
fn subtract(l: &[f64], scaled: &[f64], size: usize, j: usize, target: &mut [f64]) {
    let part = |k: usize| (scaled[k * size + j], &l[k * size + j..(k + 1) * size]);
    let count = l.len() / size;
    // Four columns at a time, so that each number of the target is read and written less often.
    let fours = count - count % 4;
    for k in (0..fours).step_by(4) {
        let [(a, x), (b, y), (c, z), (d, w)] = [part(k), part(k + 1), part(k + 2), part(k + 3)];
        let all = target.iter_mut().zip(x).zip(y).zip(z).zip(w);
        for ((((t, x), y), z), w) in all {
            *t -= a * x + b * y + c * z + d * w;
        }
    }
    for k in fours..count {
        let (a, x) = part(k);
        for (t, x) in target.iter_mut().zip(x) {
            *t -= a * x;
        }
    }
}

fn minmax(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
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
            let mut factors = Fronts::new(size, &entries);
            let negative = factors.factor(&entries, &diagonal);
            let eigenvalues = dense.clone().symmetric_eigenvalues();
            assert_eq!(
                negative,
                eigenvalues.iter().filter(|&&value| value < 0.0).count()
            );
            let b = DVector::from_fn(size, |_, _| rng.random_range(-1.0..1.0));
            assert!((dense * factors.solve(&b) - b).amax() < 1e-12);
        }
    }

    #[test]
    fn a_chain_with_one_unknown_that_touches_all_stays_thin() {
        // Shuffled, so that only a good order can find the chain.
        let size = 2001;
        let shuffled = |i: usize| (i * 667) % 2000;
        let mut entries: Vec<Entry> = (1..2000)
            .map(|i| (shuffled(i), shuffled(i - 1), 1.0))
            .collect();
        entries.extend((0..2000).map(|i| (2000, i, 1.0)));
        let factors = Fronts::new(size, &entries);
        assert!(factors.stored() < 25 * size, "{}", factors.stored());
    }

    #[test]
    fn a_tree_stays_thin_as_well() {
        // Each node touches its parent. A band would be as wide as half of the tree.
        let entries: Vec<Entry> = (1..4095).map(|i| (i, (i - 1) / 2, 1.0)).collect();
        let mut factors = Fronts::new(4095, &entries);
        assert!(factors.stored() < 25 * 4095, "{}", factors.stored());
        let diagonal = DVector::repeat(4095, 4.0);
        assert_eq!(factors.factor(&entries, &diagonal), 0);
        let b = DVector::from_fn(4095, |i, _| (i as f64).sin());
        let x = factors.solve(&b);
        let gap = super::super::sparse::symmetric_times(&entries, &x) + &x * 4.0 - b;
        assert!(gap.amax() < 1e-14, "{}", gap.amax());
    }

    #[test]
    fn a_full_matrix_takes_more_than_one_panel() {
        let size = 27;
        let entry = |i: usize, j: usize| ((i * 7 + j * 3) as f64).sin();
        let mut entries: Vec<Entry> = (0..size)
            .flat_map(|i| (0..=i).map(move |j| (i, j, entry(i, j))))
            .collect();
        // Entries with the same place add up.
        entries.push((5, 2, 0.5));
        let diagonal = DVector::from_fn(size, |i, _| if i % 2 == 0 { 30.0 } else { -30.0 });
        let mut factors = Fronts::new(size, &entries);
        assert_eq!(factors.factor(&entries, &diagonal), size / 2);
        let b = DVector::from_fn(size, |i, _| i as f64 - 3.0);
        let x = factors.solve(&b);
        let gap =
            super::super::sparse::symmetric_times(&entries, &x) + diagonal.component_mul(&x) - b;
        assert!(gap.amax() < 1e-12, "{}", gap.amax());
    }

    #[test]
    fn badly_scaled_matrices_need_the_right_pivots() {
        let mut rng = StdRng::seed_from_u64(12);
        for round in 0..2000 {
            let size = 2 + round % 6;
            // Rows of very different size, and mostly nothing on the diagonal.
            let scales: Vec<f64> = (0..size)
                .map(|_| 10.0_f64.powf(rng.random_range(-4.0..4.0)))
                .collect();
            let mut entries: Vec<Entry> = Vec::new();
            for i in 0..size {
                for j in 0..=i {
                    if i != j || rng.random_range(0.0..1.0) < 0.3 {
                        let value: f64 = rng.random_range(-1.0..1.0);
                        entries.push((i, j, value * scales[i] * scales[j]));
                    }
                }
            }
            let known = DVector::from_fn(size, |i, _| rng.random_range(-1.0..1.0) / scales[i]);
            let b = super::super::sparse::symmetric_times(&entries, &known);
            let mut factors = Fronts::new(size, &entries);
            factors.factor(&entries, &DVector::zeros(size));
            let gap = super::super::sparse::symmetric_times(&entries, &factors.solve(&b)) - &b;
            // Relative to the size of what adds up in each row.
            let worst = (0..size)
                .map(|i| gap[i].abs() / scales[i])
                .fold(0.0, f64::max);
            assert!(worst < 1e-9, "{round}: {worst}");
        }
    }

    #[test]
    fn a_pair_may_go_back_to_a_pivot_that_was_passed_over() {
        // 0 wants 2, but 2 is tied much more strongly to 3, which belongs to the next front. So 1 takes 0.
        let mut matrix = vec![0.0; 16];
        for (i, j, value) in [(1, 0, 0.5), (2, 0, 1.0), (2, 1, 0.1), (3, 2, 1e9)] {
            matrix[j * 4 + i] = value;
        }
        assert_eq!(choose(&matrix, 4, 0, 3), (1, Some(0)));
        let mut taken = [Pivot::default(); 3];
        eliminate(&mut matrix, &mut [0.0; 16], 4, &mut taken);
        assert_eq!(taken.map(|pivot| pivot.row), [1, 0, 2]);
        assert_eq!((taken[0].value, taken[0].beside), (0.0, 0.5));
    }
}
