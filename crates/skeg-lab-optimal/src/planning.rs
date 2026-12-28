//! Sampling-based motion planning: RRT and PRM.
//!
//! These planners know the world only through a question: is this motion free? They throw random points at it
//! and connect them. That works in many dimensions and with obstacles of any shape, where a grid would be too large.
//!
//! - [`Rrt`] grows a tree from the start until it reaches the goal (rapidly-exploring random tree). It is for one question.
//! - [`Rrt::grow_with_dynamics`] does the same for a [`System`], which cannot move in just any direction. The tree then
//!   consists of motions that the system can make.
//! - [`Roadmap`] is a network of random points (probabilistic roadmap, PRM). It takes longer to make, and then answers
//!   many questions fast, by a [`shortest_path`] through the network (A*).
//!
//! The randomness comes from the generator that you hand over, so the same seed gives the same plan.
//!
//! # What they cannot do
//!
//! - **Say that there is no way.** They find one at some point if there is one that is not infinitely narrow, but until
//!   then they just do not know.
//! - **Find the best way.** An RRT finds some way, often a crooked one, and more points do not make it better. A roadmap comes
//!   closer to the shortest way the more points it has.
//! - **Follow the plan.** The motions of an RRT with dynamics are exact for the model, but unstable systems still need feedback along
//!   the way, such as a [funnel](crate::funnel).

use core::cmp::Ordering;
use std::collections::BinaryHeap;

use nalgebra::SVector;
use rand::{Rng, RngExt};

use crate::System;

/// A disk, ball, or whatever that is called in `N` dimensions, which is in the way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ball<const N: usize> {
    /// Its middle.
    pub center: SVector<f64, N>,
    /// Its radius.
    pub radius: f64,
}

impl<const N: usize> Ball<N> {
    /// Whether the straight line between two points goes through it. Touching does not count.
    pub fn blocks(&self, from: &SVector<f64, N>, to: &SVector<f64, N>) -> bool {
        let along = to - from;
        let length = along.norm_squared();
        let part = if length > 0.0 {
            ((self.center - from).dot(&along) / length).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (from + along * part - self.center).norm() < self.radius
    }
}

/// A box. Random points come from its inside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds<const N: usize> {
    /// The lowest value of each number.
    pub low: SVector<f64, N>,
    /// The highest value of each number.
    pub high: SVector<f64, N>,
}

impl<const N: usize> Bounds<N> {
    fn sample(&self, rng: &mut impl Rng) -> SVector<f64, N> {
        self.low.zip_map(&self.high, |low, high| {
            low + (high - low) * rng.random_range(0.0..1.0)
        })
    }
}

/// A point of a [`Tree`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node<const N: usize, E> {
    /// Where it is.
    pub point: SVector<f64, N>,
    /// The node that it was reached from, and how. `None` for the start.
    pub from: Option<(usize, E)>,
}

/// What an [`Rrt`] grows. `E` says how to get from one node to the next.
#[derive(Clone, Debug, PartialEq)]
pub struct Tree<const N: usize, E> {
    /// The nodes. The first is the start, and each comes after the one that it was reached from.
    pub nodes: Vec<Node<N, E>>,
    /// Which one is at the goal, if any.
    pub goal: Option<usize>,
}

impl<const N: usize, E: Copy> Tree<N, E> {
    fn new(start: SVector<f64, N>) -> Self {
        Self {
            nodes: vec![Node {
                point: start,
                from: None,
            }],
            goal: None,
        }
    }

    /// Adds a node and says which one it is.
    fn add(&mut self, point: SVector<f64, N>, from: usize, how: E) -> usize {
        self.nodes.push(Node {
            point,
            from: Some((from, how)),
        });
        self.nodes.len() - 1
    }

    /// The way from the start to a node, both included.
    ///
    /// # Panics
    ///
    /// If there is no such node.
    pub fn path(&self, node: usize) -> Vec<Node<N, E>> {
        let mut path = vec![self.nodes[node]];
        while let Some((from, _)) = path[path.len() - 1].from {
            path.push(self.nodes[from]);
        }
        path.reverse();
        path
    }

    /// The way to the goal, if there is one.
    pub fn solution(&self) -> Option<Vec<Node<N, E>>> {
        self.goal.map(|node| self.path(node))
    }

    fn nearest(&self, distance: impl Fn(&SVector<f64, N>) -> f64) -> usize {
        let distances = self.nodes.iter().map(|node| distance(&node.point));
        distances
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |(node, _)| node)
    }
}

/// Settings of a rapidly-exploring random tree.
///
/// Each time, it takes a random point, finds the nearest node of the tree, and goes from there towards the
/// point, but not too far. As most points are nearest to a node at the rim, the tree spreads out fast.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rrt<const N: usize> {
    /// Where the random points come from.
    pub bounds: Bounds<N>,
    /// The longest straight line to a new node. Not for [`grow_with_dynamics`](Self::grow_with_dynamics).
    pub reach: f64,
    /// How often it takes the goal instead of a random point, from 0 to 1. A bit helps, and with a lot it gets stuck.
    pub towards_goal: f64,
    /// It gives up after so many random points.
    pub most: usize,
}

/// The motions that a [`System`] can choose from at each node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motions<P, const M: usize> {
    /// The model.
    pub system: P,
    /// The allowed inputs.
    pub inputs: Bounds<M>,
    /// How long each input is held, in seconds.
    pub seconds: f64,
    /// Runge–Kutta steps in that time.
    pub steps: usize,
    /// How many random inputs it tries for each new node, to keep the best one.
    pub tries: usize,
}

impl<P, const M: usize> Motions<P, M> {
    /// The states that an input leads through, one for each step, without the first.
    pub fn states<const N: usize>(
        &self,
        from: &SVector<f64, N>,
        input: &SVector<f64, M>,
    ) -> Vec<SVector<f64, N>>
    where
        P: System<N, M>,
    {
        let dt = self.seconds / self.steps as f64;
        let mut states = self.system.simulate(from, dt, self.steps, |_, _| *input);
        states.remove(0);
        states
    }
}

impl<const N: usize> Rrt<N> {
    fn target(&self, goal: &SVector<f64, N>, rng: &mut impl Rng) -> SVector<f64, N> {
        if rng.random_range(0.0..1.0) < self.towards_goal {
            *goal
        } else {
            self.bounds.sample(rng)
        }
    }

    /// Looks for a way from `start` to `goal` in straight lines, each of which has to be `free`.
    pub fn grow(
        &self,
        start: &SVector<f64, N>,
        goal: &SVector<f64, N>,
        free: impl Fn(&SVector<f64, N>, &SVector<f64, N>) -> bool,
        rng: &mut impl Rng,
    ) -> Tree<N, ()> {
        let mut tree = Tree::new(*start);
        if !free(start, start) {
            return tree;
        }
        for _ in 0..self.most {
            let target = self.target(goal, rng);
            let nearest = tree.nearest(|x| (x - target).norm_squared());
            let from = tree.nodes[nearest].point;
            let way = target - from;
            let point = if way.norm() > self.reach {
                from + way.normalize() * self.reach
            } else {
                target
            };
            if point == from || !free(&from, &point) {
                continue;
            }
            let node = tree.add(point, nearest, ());
            if (goal - point).norm() <= self.reach && free(&point, goal) {
                tree.goal = Some(if point == *goal {
                    node
                } else {
                    tree.add(*goal, node, ())
                });
                return tree;
            }
        }
        tree
    }

    /// Looks for inputs that lead a system from `start` to a state with `arrived`. (A kinodynamic RRT.)
    ///
    /// The edges of the tree are the inputs. Repeat them with [`Motions::states`], and you get exactly the same states.
    ///
    /// `distance` says how far it is from one state to another. It decides how fast this works: something that knows about
    /// angles and speeds, such as a cost-to-go, beats a straight line. `aim` is a state where it is good to arrive.
    /// `free` gets each pair of neighboring states of a motion.
    pub fn grow_with_dynamics<const M: usize>(
        &self,
        motions: &Motions<impl System<N, M>, M>,
        (start, aim): (&SVector<f64, N>, &SVector<f64, N>),
        distance: impl Fn(&SVector<f64, N>, &SVector<f64, N>) -> f64,
        arrived: impl Fn(&SVector<f64, N>) -> bool,
        free: impl Fn(&SVector<f64, N>, &SVector<f64, N>) -> bool,
        rng: &mut impl Rng,
    ) -> Tree<N, SVector<f64, M>> {
        let mut tree = Tree::new(*start);
        if arrived(start) {
            tree.goal = Some(0);
            return tree;
        }
        for _ in 0..self.most {
            let target = self.target(aim, rng);
            let nearest = tree.nearest(|x| distance(x, &target));
            let from = tree.nodes[nearest].point;
            let best = (0..motions.tries)
                .filter_map(|_| {
                    let input = motions.inputs.sample(rng);
                    let mut before = from;
                    for x in motions.states(&from, &input) {
                        if !free(&before, &x) {
                            return None;
                        }
                        before = x;
                    }
                    Some((distance(&before, &target), before, input))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((_, point, input)) = best {
                let node = tree.add(point, nearest, input);
                if arrived(&point) {
                    tree.goal = Some(node);
                    return tree;
                }
            }
        }
        tree
    }
}

/// A node that a search still has to look at. The best one is the largest.
struct Open {
    /// At least so far to the goal through this node.
    total: f64,
    node: usize,
}

impl Ord for Open {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .total
            .total_cmp(&self.total)
            .then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for Open {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Open {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Open {}

/// The shortest way through a network of `count` nodes, and its length. (A*, or Dijkstra's algorithm if `guess` is
/// always 0.)
///
/// `neighbors` lists where one can go from a node, and how long that is, not below 0. `guess` says how far it is from a node
/// to the goal. The answer is the shortest way as long as it is never too high. The better the guess, the less there
/// is to look at.
///
/// `None` if there is no way.
///
/// # Panics
///
/// If a node is not below `count`.
pub fn shortest_path<I: IntoIterator<Item = (usize, f64)>>(
    count: usize,
    neighbors: impl Fn(usize) -> I,
    from: usize,
    to: usize,
    guess: impl Fn(usize) -> f64,
) -> Option<(f64, Vec<usize>)> {
    let mut length = vec![f64::INFINITY; count];
    let mut before = vec![usize::MAX; count];
    length[from] = 0.0;
    let mut open = BinaryHeap::from([Open {
        total: guess(from),
        node: from,
    }]);
    while let Some(Open { total, node }) = open.pop() {
        if node == to {
            let mut path = vec![to];
            while path[path.len() - 1] != from {
                path.push(before[path[path.len() - 1]]);
            }
            path.reverse();
            return Some((length[to], path));
        }
        // A shorter way to it was found after this entry.
        if total > length[node] + guess(node) {
            continue;
        }
        for (next, distance) in neighbors(node) {
            let through = length[node] + distance;
            if through < length[next] {
                length[next] = through;
                before[next] = node;
                open.push(Open {
                    total: through + guess(next),
                    node: next,
                });
            }
        }
    }
    None
}

/// A network of random points and the straight lines between them that are free. (A probabilistic roadmap.)
#[derive(Clone, Debug, PartialEq)]
pub struct Roadmap<const N: usize> {
    points: Vec<SVector<f64, N>>,
    /// For each point, the others that it is connected to, and how far they are.
    neighbors: Vec<Vec<(usize, f64)>>,
    reach: f64,
}

impl<const N: usize> Roadmap<N> {
    /// Takes `count` random points, leaves out those that are not free, and connects all that are at most `reach` apart.
    ///
    /// `free` says whether a straight line is, in both directions. For one point, it gets that twice.
    pub fn new(
        bounds: &Bounds<N>,
        count: usize,
        reach: f64,
        free: impl Fn(&SVector<f64, N>, &SVector<f64, N>) -> bool,
        rng: &mut impl Rng,
    ) -> Self {
        let mut map = Self {
            points: Vec::new(),
            neighbors: Vec::new(),
            reach,
        };
        for _ in 0..count {
            let point = bounds.sample(rng);
            if !free(&point, &point) {
                continue;
            }
            let node = map.points.len();
            let near = map.near(&point, &free);
            for &(other, distance) in &near {
                map.neighbors[other].push((node, distance));
            }
            map.points.push(point);
            map.neighbors.push(near);
        }
        map
    }

    /// The points.
    pub fn points(&self) -> &[SVector<f64, N>] {
        &self.points
    }

    /// The points that a point is connected to, and how far they are.
    ///
    /// # Panics
    ///
    /// If there is no such point.
    pub fn neighbors(&self, point: usize) -> &[(usize, f64)] {
        &self.neighbors[point]
    }

    fn near(
        &self,
        point: &SVector<f64, N>,
        free: impl Fn(&SVector<f64, N>, &SVector<f64, N>) -> bool,
    ) -> Vec<(usize, f64)> {
        self.points
            .iter()
            .enumerate()
            .map(|(node, other)| (node, (other - point).norm()))
            .filter(|&(node, distance)| distance <= self.reach && free(point, &self.points[node]))
            .collect()
    }

    /// The shortest way from `start` to `goal` over the points of the network, and its length.
    ///
    /// `free` has to be the same as for the network. `None` if the two are not connected, which can mean that there are
    /// too few points.
    pub fn path(
        &self,
        start: &SVector<f64, N>,
        goal: &SVector<f64, N>,
        free: impl Fn(&SVector<f64, N>, &SVector<f64, N>) -> bool,
    ) -> Option<(f64, Vec<SVector<f64, N>>)> {
        let (from, to) = (self.points.len(), self.points.len() + 1);
        let mut first = self.near(start, &free);
        let last = self.near(goal, &free);
        let direct = (goal - start).norm();
        if direct <= self.reach && free(start, goal) {
            first.push((to, direct));
        }
        let mut exits = vec![None; self.points.len()];
        for (node, distance) in last {
            exits[node] = Some((to, distance));
        }
        let point = |node: usize| match node {
            _ if node == from => start,
            _ if node == to => goal,
            _ => &self.points[node],
        };
        let neighbors = |node: usize| {
            let known = self.neighbors.get(node).unwrap_or(&first);
            let exit = exits.get(node).copied().flatten();
            known.iter().copied().chain(exit)
        };
        let straight = |node: usize| (goal - point(node)).norm();
        let (length, path) = shortest_path(to + 1, neighbors, from, to, straight)?;
        Some((length, path.into_iter().map(|node| *point(node)).collect()))
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::Vector2;
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    #[test]
    fn a_ball_blocks_what_goes_through_it() {
        let ball = Ball {
            center: Vector2::new(0.0, 1.0),
            radius: 1.0,
        };
        let left = Vector2::new(-3.0, 0.0);
        assert!(!ball.blocks(&left, &Vector2::new(3.0, 0.0)));
        assert!(ball.blocks(&left, &Vector2::new(3.0, 0.1)));
        // Ends before it gets there.
        assert!(!ball.blocks(&left, &Vector2::new(-1.5, 0.5)));
        assert!(ball.blocks(&ball.center, &ball.center));
    }

    #[test]
    fn a_wall_without_a_door_stops_both() {
        let mut rng = StdRng::seed_from_u64(1);
        let bounds = Bounds {
            low: Vector2::repeat(-1.0),
            high: Vector2::repeat(1.0),
        };
        let free = |a: &Vector2<f64>, b: &Vector2<f64>| a.x * b.x > 0.0;
        let (start, goal) = (Vector2::new(-0.5, 0.0), Vector2::new(0.5, 0.0));
        let rrt = Rrt {
            bounds,
            reach: 0.3,
            towards_goal: 0.1,
            most: 300,
        };
        assert!(rrt.grow(&start, &goal, free, &mut rng).solution().is_none());
        let map = Roadmap::new(&bounds, 200, 0.3, free, &mut rng);
        assert!(map.path(&start, &goal, free).is_none());
        assert!(map.path(&start, &Vector2::new(-0.5, 0.9), free).is_some());
    }
}
