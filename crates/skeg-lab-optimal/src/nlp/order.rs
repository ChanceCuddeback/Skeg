//! In which order to eliminate unknowns, so that few zeros of a sparse matrix get lost.

use std::{cmp::Reverse, collections::BinaryHeap};

/// Eliminates the unknown with the fewest neighbors next, again and again (approximate minimum degree, as Clarabel
/// and OSQP do, after Amestoy, Davis and Duff).
///
/// To eliminate an unknown connects all of its neighbors with each other. Instead of storing these connections, which
/// would take a lot of room, each eliminated unknown becomes an *element*: the list of the neighbors that it connected.
/// Unknowns with the same neighbors stay together from then on.
///
/// `neighbors` has to be symmetric, without repetitions and without `i` in the list of `i`.
pub(super) fn minimum_degree(neighbors: Vec<Vec<usize>>) -> Vec<usize> {
    let size = neighbors.len();
    // Unknowns that touch almost everything, such as the duration of a plan, come last. They would only slow this down.
    let many = 16.0_f64.max(10.0 * (size as f64).sqrt()) as usize;
    let dense: Vec<usize> = (0..size).filter(|&i| neighbors[i].len() > many).collect();
    let mut graph = Graph::new(neighbors, &dense);
    let mut order = Vec::with_capacity(size);
    while let Some(next) = graph.pop() {
        graph.eliminate(next, &mut order);
    }
    order.extend(dense);
    order
}

struct Graph {
    /// The neighbors of each unknown that no element explains.
    direct: Vec<Vec<usize>>,
    /// The elements that each unknown is part of.
    elements: Vec<Vec<usize>>,
    /// The unknowns of each element, which has the number of the unknown that it was.
    members: Vec<Vec<usize>>,
    /// How many unknowns each element stands for.
    sizes: Vec<usize>,
    /// How many unknowns each one stands for, 0 if it is gone.
    weight: Vec<usize>,
    /// The unknowns that go together with each one.
    twins: Vec<Vec<usize>>,
    degree: Vec<usize>,
    queue: BinaryHeap<Reverse<(usize, usize)>>,
    /// Whoever carries the present stamp is part of what is looked at.
    mark: Vec<usize>,
    stamp: usize,
    /// For each element, how much of it lies outside of the newest one, if it carries the present stamp.
    outside: Vec<(usize, usize)>,
}

impl Graph {
    fn new(mut direct: Vec<Vec<usize>>, dense: &[usize]) -> Self {
        let size = direct.len();
        let mut weight = vec![1; size];
        for &i in dense {
            weight[i] = 0;
            direct[i] = Vec::new();
        }
        for list in &mut direct {
            list.retain(|&j| weight[j] > 0);
        }
        let degree: Vec<usize> = direct.iter().map(Vec::len).collect();
        let queue = (0..size)
            .filter(|&i| weight[i] > 0)
            .map(|i| Reverse((degree[i], i)))
            .collect();
        Self {
            direct,
            elements: vec![Vec::new(); size],
            members: vec![Vec::new(); size],
            sizes: vec![0; size],
            weight,
            twins: vec![Vec::new(); size],
            degree,
            queue,
            mark: vec![0; size],
            stamp: 0,
            outside: vec![(0, 0); size],
        }
    }

    /// The unknown with the fewest neighbors.
    fn pop(&mut self) -> Option<usize> {
        while let Some(Reverse((degree, i))) = self.queue.pop() {
            // The queue also holds what was true before.
            if self.weight[i] > 0 && self.degree[i] == degree {
                return Some(i);
            }
        }
        None
    }

    fn eliminate(&mut self, pivot: usize, order: &mut Vec<usize>) {
        order.push(pivot);
        order.append(&mut self.twins[pivot]);
        self.weight[pivot] = 0;

        // Its neighbors become the members of a new element, which takes in the elements that it was part of.
        self.stamp += 1;
        let mut members = std::mem::take(&mut self.direct[pivot]);
        for element in std::mem::take(&mut self.elements[pivot]) {
            members.append(&mut self.members[element]);
            self.sizes[element] = 0;
        }
        let (mark, weight, stamp) = (&mut self.mark, &self.weight, self.stamp);
        members.retain(|&i| {
            let is_new = weight[i] > 0 && mark[i] != stamp;
            mark[i] = stamp;
            is_new
        });
        let total: usize = members.iter().map(|&i| self.weight[i]).sum();

        // How much of the other elements lies outside of this one.
        for &i in &members {
            for &element in &self.elements[i] {
                if self.outside[element].0 != stamp {
                    self.outside[element] = (stamp, self.sizes[element]);
                }
                let left = &mut self.outside[element].1;
                *left = left.saturating_sub(self.weight[i]);
            }
        }

        let mut keys = Vec::with_capacity(members.len());
        for &i in &members {
            // What the new element explains does not have to be remembered twice.
            let (mark, weight) = (&self.mark, &self.weight);
            self.direct[i].retain(|&j| weight[j] > 0 && mark[j] != stamp);
            let (sizes, outside) = (&self.sizes, &self.outside);
            self.elements[i].retain(|&element| sizes[element] > 0 && outside[element].1 > 0);
            self.direct[i].sort_unstable();
            self.elements[i].sort_unstable();
            // The members of two elements can overlap, so this is an upper bound.
            let others: usize = self.elements[i].iter().map(|&e| outside[e].1).sum();
            let direct: usize = self.direct[i].iter().map(|&j| weight[j]).sum();
            self.degree[i] = total - weight[i] + direct + others;
            let key = self.direct[i]
                .iter()
                .chain(&self.elements[i])
                .fold(self.elements[i].len(), |sum, &j| {
                    sum.wrapping_mul(31).wrapping_add(j)
                });
            keys.push((key, i));
        }

        // Unknowns with the same neighbors are twins.
        keys.sort_unstable();
        for same in keys.chunk_by(|a, b| a.0 == b.0) {
            for (at, &(_, i)) in same.iter().enumerate() {
                if self.weight[i] == 0 {
                    continue;
                }
                for &(_, j) in &same[at + 1..] {
                    if self.weight[j] > 0
                        && self.elements[i] == self.elements[j]
                        && self.direct[i] == self.direct[j]
                    {
                        let weight = std::mem::take(&mut self.weight[j]);
                        self.weight[i] += weight;
                        self.degree[i] -= weight;
                        let mut twins = std::mem::take(&mut self.twins[j]);
                        self.twins[i].push(j);
                        self.twins[i].append(&mut twins);
                        (self.direct[j], self.elements[j]) = (Vec::new(), Vec::new());
                    }
                }
            }
        }
        members.retain(|&i| self.weight[i] > 0);
        for &i in &members {
            self.elements[i].push(pivot);
            self.queue.push(Reverse((self.degree[i], i)));
        }
        self.sizes[pivot] = total;
        self.members[pivot] = members;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How many entries elimination in this order adds, counted by doing it.
    fn fill(size: usize, edges: &[(usize, usize)], order: &[usize]) -> usize {
        let mut full = vec![vec![false; size]; size];
        for &(i, j) in edges {
            (full[i][j], full[j][i]) = (true, true);
        }
        let mut added = 0;
        let mut is_left = vec![true; size];
        for &p in order {
            is_left[p] = false;
            let near: Vec<usize> = (0..size).filter(|&i| is_left[i] && full[p][i]).collect();
            for (a, &i) in near.iter().enumerate() {
                for &j in &near[..a] {
                    if !full[i][j] {
                        (full[i][j], full[j][i]) = (true, true);
                        added += 1;
                    }
                }
            }
        }
        added
    }

    fn order_of(size: usize, edges: &[(usize, usize)]) -> Vec<usize> {
        let mut neighbors = vec![Vec::new(); size];
        for &(i, j) in edges {
            neighbors[i].push(j);
            neighbors[j].push(i);
        }
        let order = minimum_degree(neighbors);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert!(sorted.into_iter().eq(0..size), "each unknown comes once");
        order
    }

    #[test]
    fn trees_lose_no_zeros() {
        let edges: Vec<_> = (1..200).map(|i| (i, (i - 1) / 3)).collect();
        assert_eq!(fill(200, &edges, &order_of(200, &edges)), 0);
    }

    #[test]
    fn a_grid_loses_far_fewer_zeros_than_row_by_row() {
        let side = 20;
        let mut edges = Vec::new();
        for i in 0..side * side {
            if i % side > 0 {
                edges.push((i, i - 1));
            }
            if i >= side {
                edges.push((i, i - side));
            }
        }
        let good = fill(side * side, &edges, &order_of(side * side, &edges));
        let rows: Vec<usize> = (0..side * side).collect();
        let plain = fill(side * side, &edges, &rows);
        // The minimum degree order of SuperLU adds 2512.
        assert!(good < 2600 && plain == 6859, "{good} {plain}");
    }

    #[test]
    fn what_touches_everything_comes_last() {
        let mut edges: Vec<_> = (1..1000).map(|i| (i, i - 1)).collect();
        edges.extend((0..1000).map(|i| (1000, i)));
        assert_eq!(order_of(1001, &edges)[1000], 1000);
    }
}
