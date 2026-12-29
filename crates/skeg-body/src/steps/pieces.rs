use num_traits::float::FloatCore;
use skeg::{
    nalgebra::{Matrix2, Matrix3, Vector2, Vector3},
    real::{Real, all_finite, real},
};

use super::{EDGES, Edge, Region};
use crate::{HeightMap, Spot, Terrain, small::Factors};

/// How often it looks again, from the middle of what it found, and with the plane through all of that.
const ROUNDS: usize = 3;
/// So many of the 8 cells around one that nobody saw have to be on a plane, so that it counts as well.
const FRIENDS: usize = 5;
/// The same for a cell that sticks out. Eyes sometimes see things in the air, and that is much more likely than a post that is as thin as one cell.
const MANY: usize = 8;
/// So often it cuts at most.
const TRIES: usize = 64;

/// Finds flat pieces of ground in a [`HeightMap`], such as the steps of a stair, so that a [`Planner`](super::Planner) can choose from them.
///
/// # How it works
///
/// It takes the closest cell that is flat with those around it, and a plane through them. All cells that are off that plane are in the way, and so are those that nobody knows. Then it cuts: the closest one
/// that is in the way gets a straight edge through its closest point, and everything behind that edge no longer matters. It goes on until nothing is in the way. Then it does the same again from the middle of what
/// is left, and what is close there depends on how long and wide that was, so a piece grows along a stair. (IRIS, as Deits and Tedrake, 2014, but with the ellipse of inertia instead of the largest one.) The next piece begins at the closest cell that is in no piece yet, so they may overlap.
///
/// It remembers where the middle of each piece was, and begins there the next time. So a piece stays the same as long as the map does, and the robot does not change its mind for nothing.
///
/// # What it cannot do
///
/// A piece has no holes and does not bend inwards. The inside of a corner becomes two pieces, and what is around a hole becomes some more.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pieces<S: Real, const N: usize> {
    found: [Option<Piece<S>>; N],
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Piece<S: Real> {
    region: Region<S>,
    middle: Vector2<S>,
}

/// The ground, as heights from some place: `height + rise · (place - from)`.
#[derive(Clone, Copy)]
struct Plane<S: Real> {
    from: Vector2<S>,
    height: S,
    rise: Vector2<S>,
}

/// Finds the plane that is closest to some points.
struct Fit<S: Real> {
    from: Vector2<S>,
    base: Option<S>,
    normal: Matrix3<S>,
    right: Vector3<S>,
}

impl<S: Real> Fit<S> {
    fn new(from: Vector2<S>) -> Self {
        Self {
            from,
            base: None,
            normal: Matrix3::zeros(),
            right: Vector3::zeros(),
        }
    }

    fn add(&mut self, place: &Vector2<S>, height: S) {
        // Numbers near 0 keep more digits.
        let base = *self.base.get_or_insert(height);
        let row = (place - self.from).insert_row(0, S::one());
        self.normal += row * row.transpose();
        self.right += row * (height - base);
    }

    fn plane(&self) -> Option<Plane<S>> {
        let its = Factors::of::<S>(&self.normal).solve(&self.right);
        all_finite(&its).then_some(Plane {
            from: self.from,
            height: self.base? + its.x,
            rise: its.yz(),
        })
    }
}

impl<S: Real> Plane<S> {
    fn at(&self, place: &Vector2<S>) -> S {
        self.height + self.rise.dot(&(place - self.from))
    }

    fn up(&self) -> Vector3<S> {
        Vector3::new(-self.rise.x, -self.rise.y, S::one()).normalize()
    }
}

/// Where it looks: a square with whole cells.
#[derive(Clone, Copy)]
struct Window {
    first: [i32; 2],
    last: [i32; 2],
}

impl Window {
    fn cells(self) -> impl Iterator<Item = [i32; 2]> {
        (self.first[0]..=self.last[0])
            .flat_map(move |i| (self.first[1]..=self.last[1]).map(move |j| [i, j]))
    }

    /// Where a cell is in [`Marks`]. There is room for one more on each side.
    fn slot(self, index: [i32; 2]) -> [usize; 2] {
        [0, 1].map(|axis| (index[axis] - self.first[axis] + 1) as usize)
    }

    /// The other way round.
    #[expect(clippy::cast_possible_wrap, reason = "a map is not that large")]
    fn index(self, slot: [usize; 2]) -> [i32; 2] {
        [0, 1].map(|axis| self.first[axis] + slot[axis] as i32 - 1)
    }

    /// The cell and the 8 around it.
    fn around([i, j]: [i32; 2]) -> impl Iterator<Item = [i32; 2]> {
        let own = Self {
            first: [i - 1, j - 1],
            last: [i + 1, j + 1],
        };
        own.cells()
    }
}

impl<S: Real, const N: usize> Default for Pieces<S, N> {
    fn default() -> Self {
        Self { found: [None; N] }
    }
}

impl<S: Real, const N: usize> Pieces<S, N> {
    /// Looks at the map around a place, up to so many m to each side. That takes much longer than a step of a controller, so do it a few times per second.
    pub fn look<const W: usize>(&mut self, map: &HeightMap<S, W>, around: &Vector2<S>, within: S) {
        let before = core::mem::replace(&mut self.found, [None; N]);
        let most = map.look().cell * real(W as f64 * 0.5 - 2.0);
        let within = FloatCore::min(within, most);
        let ends = [-within, within].map(|far| map.index(&around.add_scalar(far)));
        let ([Some(first), Some(last)], Some(center)) = (ends, map.index(around)) else {
            return;
        };
        let window = Window { first, last };
        // Where it already began, and found nothing.
        let mut tried: Marks<W> = [[false; W]; W];
        // Those that it knows come first, and then the closest ones.
        for piece in before.iter().flatten() {
            if let Some(index) = map.index(&piece.middle) {
                self.begin(map, window, index, &mut tried);
            }
        }
        let far = (0..2)
            .map(|i| (last[i] - center[i]).max(center[i] - first[i]))
            .max()
            .unwrap_or(0);
        for ring in 0..=far {
            for i in -ring..=ring {
                let is_side = i.abs() == ring;
                let mut j = -ring;
                while j <= ring {
                    self.begin(map, window, [center[0] + i, center[1] + j], &mut tried);
                    j += if is_side || ring == 0 { 1 } else { 2 * ring };
                }
            }
        }
    }

    /// Adds the piece around a cell, if there is a new one.
    fn begin<const W: usize>(
        &mut self,
        map: &HeightMap<S, W>,
        window: Window,
        index: [i32; 2],
        tried: &mut Marks<W>,
    ) {
        let is_in = (0..2).all(|i| (window.first[i]..=window.last[i]).contains(&index[i]));
        if !is_in || self.found.iter().all(Option::is_some) {
            return;
        }
        let [i, j] = window.slot(index);
        let place = map.middle(index);
        let is_old = |piece: &Piece<S>| piece.region.beyond(&place) < map.look().cell;
        if tried[i][j] || self.found.iter().flatten().any(is_old) {
            return;
        }
        // From some cell beside it, it may have found one that it already has.
        let near = map.look().cell * real(3.0);
        let found = grow(map, window, index).filter(|new| {
            let mut others = self.found.iter().flatten();
            others.all(|piece| (piece.middle - new.middle).norm() > near)
        });
        if let Some(piece) = found {
            if let Some(room) = self.found.iter_mut().find(|piece| piece.is_none()) {
                *room = Some(piece);
            }
        } else {
            // The ones next to it would hardly do better.
            for index in Window::around(index) {
                let [i, j] = window.slot(index);
                tried[i][j] = true;
            }
        }
    }

    /// All that it found.
    pub fn iter(&self) -> impl Iterator<Item = &Region<S>> {
        self.found.iter().flatten().map(|piece| &piece.region)
    }
}

/// Something about each cell of a window, and of those around it.
type Marks<const W: usize> = [[bool; W]; W];

/// The piece around a cell.
fn grow<S: Real, const W: usize>(
    map: &HeightMap<S, W>,
    window: Window,
    index: [i32; 2],
) -> Option<Piece<S>> {
    let rough = map.look().rough;
    let mut middle = map.middle(index);
    // Flat with all cells around it.
    let mut fit = Fit::new(middle);
    for index in Window::around(index) {
        fit.add(&map.middle(index), map.cell(index)?);
    }
    let mut plane = fit.plane()?;
    let is_on = |plane: &Plane<S>, index: [i32; 2]| {
        let height = map.cell(index)?;
        Some(FloatCore::abs(height - plane.at(&map.middle(index))) <= rough)
    };
    if !Window::around(index).all(|index| is_on(&plane, index) == Some(true)) {
        return None;
    }
    let mut region = None;
    // How far away something is: the root of `x · metric · x`.
    let mut metric = Matrix2::identity();
    for _ in 0..ROUNDS {
        if plane.up().z < map.upright() {
            return None;
        }
        let mut seen: Marks<W> = [[false; W]; W];
        for index in window.cells() {
            let [i, j] = window.slot(index);
            seen[i][j] = is_on(&plane, index) == Some(true);
        }
        let mut on = seen;
        for index in window.cells() {
            let [i, j] = window.slot(index);
            if !seen[i][j] {
                let friends = seen[i - 1..=i + 1]
                    .iter()
                    .flat_map(|row| &row[j - 1..=j + 1])
                    .filter(|is_on| **is_on)
                    .count();
                on[i][j] = friends >= FRIENDS && (friends >= MANY || map.cell(index).is_none());
            }
        }
        let edges = cut(map, window, &middle, &metric, &on)?;
        let its = Region {
            edges,
            at: middle.push(plane.at(&middle)),
            up: plane.up(),
        };
        // Where the middle of all that is, and the plane through it.
        let mut fit = Fit::new(middle);
        let (mut sum, mut square, mut count) = (Vector2::zeros(), Matrix2::zeros(), S::zero());
        for index in window.cells() {
            let [i, j] = window.slot(index);
            let place = map.middle(index);
            if seen[i][j]
                && its.beyond(&place) < S::zero()
                && let Some(height) = map.cell(index)
            {
                fit.add(&place, height);
                let away = place - middle;
                sum += away;
                square += away * away.transpose();
                count += S::one();
            }
        }
        if count < real(3.0) {
            return None;
        }
        plane = fit.plane()?;
        region = Some(Region {
            at: middle.push(plane.at(&middle)),
            up: plane.up(),
            ..its
        });
        let mean = sum / count;
        middle += mean;
        // Only its shape matters, and a cell is not a point.
        let cell = map.look().cell;
        let spread = square / count - mean * mean.transpose()
            + Matrix2::identity() * (cell * cell * real(1.0 / 12.0));
        metric = spread.try_inverse()?;
        metric /= metric.trace();
    }
    // No foot fits on a small one, and they would take the room of others.
    region
        .filter(|region| region.beyond(&middle) < map.look().foot * real(-0.5))
        .map(|region| Piece { region, middle })
}

/// Edges around a place, so that no cell that is not `on` its plane is inside of them. `None` if the place itself is not, or almost.
fn cut<S: Real, const W: usize>(
    map: &HeightMap<S, W>,
    window: Window,
    middle: &Vector2<S>,
    metric: &Matrix2<S>,
    on: &Marks<W>,
) -> Option<[Option<Edge<S>>; EDGES]> {
    let half = map.look().cell * real(0.5);
    // Those that are next to one that is on the plane. Nobody gets to any other one without crossing them. The cells around the window count as well, because nobody asked for those.
    let mut waits: Marks<W> = [[false; W]; W];
    let mut rows = [false; W];
    for index in window.cells() {
        let [i, j] = window.slot(index);
        if on[i][j] {
            for (i, j) in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)] {
                if !on[i][j] {
                    (waits[i][j], rows[i]) = (true, true);
                }
            }
        }
    }
    let [i, j] = window.slot(map.index(middle)?);
    if !on.get(i).and_then(|row| row.get(j)).is_some_and(|on| *on) {
        return None;
    }
    let mut edges = [None; EDGES];
    let mut last: Option<Edge<S>> = None;
    // Usually, it is done after a few times.
    for count in 0..TRIES {
        let mut closest: Option<(S, Vector2<S>, Vector2<S>)> = None;
        for (i, row) in waits.iter_mut().enumerate().filter(|(i, _)| rows[*i]) {
            for (j, waits) in row.iter_mut().enumerate().filter(|(_, waits)| **waits) {
                let its = map.middle(window.index([i, j]));
                // A cell is a square. An edge that cuts a corner off it is good enough, so that a line across the grid is one edge and not many.
                if last.is_some_and(|edge| edge.way.dot(&its) > edge.most) {
                    *waits = false;
                    continue;
                }
                let away = closest_in(&(its - middle), half, metric);
                let far = away.dot(&(metric * away));
                if closest.is_none_or(|(least, ..)| far < least) {
                    closest = Some((far, away, its));
                }
            }
        }
        let Some((far, away, its)) = closest else {
            return Some(edges);
        };
        if far <= S::zero() {
            return None;
        }
        if count < EDGES {
            // Along the ellipse that touches it.
            let way = (metric * away).normalize();
            last = Some(Edge {
                way,
                most: way.dot(&(middle + away)),
            });
            edges[count] = last;
            continue;
        }
        // There is no edge left, such as at the rim of a disc. So one of them has to move, the one for which that is the least.
        let far = |edge: &Edge<S>| edge.most - edge.way.dot(&its);
        let edge = edges.iter_mut().flatten().min_by(|a, b| {
            let order = far(a).partial_cmp(&far(b));
            order.unwrap_or(core::cmp::Ordering::Equal)
        })?;
        edge.most = edge.way.dot(&its) - half * real(0.01);
        if edge.most - edge.way.dot(middle) < half {
            return None;
        }
        last = Some(*edge);
    }
    None
}

/// The point of a square that is closest to 0.
fn closest_in<S: Real>(middle: &Vector2<S>, half: S, metric: &Matrix2<S>) -> Vector2<S> {
    if middle.amax() <= half {
        return Vector2::zeros();
    }
    let mut best = (<S as FloatCore>::infinity(), *middle);
    for axis in 0..2 {
        let other = 1 - axis;
        for side in [-half, half] {
            let mut place = *middle;
            place[axis] += side;
            // Somewhere on that side.
            place[other] = FloatCore::min(
                FloatCore::max(
                    -metric[(axis, other)] * place[axis] / metric[(other, other)],
                    middle[other] - half,
                ),
                middle[other] + half,
            );
            let far = place.dot(&(metric * place));
            if far < best.0 {
                best = (far, place);
            }
        }
    }
    best.1
}

/// Only its [`regions`](Terrain::regions). Ask the map for everything else.
impl<S: Real, const N: usize> Terrain<S> for Pieces<S, N> {
    fn spot(&self, _: &Vector2<S>) -> Option<Spot<S>> {
        None
    }

    fn regions(&self, place: &Vector2<S>, within: S, tell: &mut dyn FnMut(Region<S>)) {
        for region in self.iter().filter(|region| region.beyond(place) <= within) {
            tell(*region);
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::{collections::HashMap, vec::Vec};

    use super::*;
    use crate::Look;

    const WIDE: usize = 40;
    const CELL: f64 = 0.04;

    /// A map of this ground, which somebody saw with an error of up to so many m.
    fn map<S: Real>(height: impl Fn(&Vector2<f64>) -> Option<f64>, off: f64) -> HeightMap<S, WIDE> {
        let mut map = HeightMap::new(Look {
            cell: real(CELL),
            foot: real(0.1),
            rough: real(0.02),
            steep: real(0.35),
            wander: [real(0.0); 2],
            unsure: real(0.05),
        });
        assert!(map.go(&Vector2::zeros(), real(0.0)));
        let half = i32::try_from(WIDE).unwrap() / 2;
        for (i, j) in (-half..half).flat_map(|i| (-half..half).map(move |j| (i, j))) {
            let place = Vector2::new(f64::from(i) + 0.5, f64::from(j) + 0.5) * CELL;
            if let Some(height) = height(&place) {
                // As random as it has to be.
                let off = off * f64::from((i * 7919 + j * 104_729) % 11) / 10.0;
                let point = place.push(height + off).map(real::<S>);
                assert!(map.see(&point, real(0.01)) | map.see(&point, real(0.01)));
            }
        }
        map
    }

    fn found<S: Real>(map: &HeightMap<S, WIDE>) -> Pieces<S, 12> {
        let mut pieces = Pieces::default();
        pieces.look(map, &Vector2::zeros(), real(0.7));
        pieces
    }

    #[test]
    fn it_finds_each_stair() {
        for angle in [0.0_f64, 0.5, 1.2] {
            let way = Vector2::new(angle.cos(), angle.sin());
            let number = |place: &Vector2<f64>| ((way.dot(place) + 0.13) / 0.3).floor();
            let map = map::<f32>(|place| Some(number(place) * 0.1), 0.008);
            let pieces = found(&map);
            // Each of those that are well inside of the window.
            for stair in -1..=1 {
                let middle = way * (0.3 * f64::from(stair) + 0.02);
                let region = pieces
                    .iter()
                    .find(|region| region.beyond(&middle.map(|x| x as f32)) < -0.05)
                    .expect("there is a stair");
                let height = f64::from(region.height(&middle.map(|x| x as f32)));
                assert!((height - 0.1 * f64::from(stair)).abs() < 0.012, "{height}");
                assert!(region.up.z > 0.99);
                // Nothing of it is far beyond an edge, and it is long.
                let mut most = 0.0_f64;
                for i in 0..4000 {
                    let part = f64::from(i) / 4000.0;
                    let along = Vector2::new(-way.y, way.x) * (part * 57.0).fract() * 1.0;
                    let place = middle + along - Vector2::new(-way.y, way.x) * 0.5
                        + way * (part * 0.6 - 0.3);
                    if region.beyond(&place.map(|x| x as f32)) < 0.0 {
                        let from = way.dot(&place) + 0.13 - 0.3 * f64::from(stair);
                        most = most.max(-from).max(from - 0.3);
                    }
                }
                assert!(most < CELL, "{most} m beyond an edge at {angle}");
            }
        }
    }

    #[test]
    fn it_stays_with_what_it_found() {
        let height = |place: &Vector2<f64>| Some((place.x / 0.3).floor() * 0.1);
        let (first, second) = (map::<f64>(height, 0.004), map::<f64>(height, -0.004));
        let mut pieces = found(&first);
        let before = pieces;
        pieces.look(&second, &Vector2::new(0.05, 0.02), 0.7);
        for a in before.iter().filter(|a| a.at.xy().norm() < 0.6) {
            let middle = a.at.xy();
            let is_same = |b: &Region<f64>| {
                b.beyond(&middle) < 0.0 && (a.at.z - b.height(&middle)).abs() < 0.01
            };
            assert!(pieces.iter().any(is_same), "{middle}");
        }
        // A disc has no straight edges at all.
        let disc = found(&map::<f64>(
            |place| (place.norm() < 0.5).then_some(0.0),
            0.0,
        ));
        let ends = |far: f64| {
            let angles = (0..100).map(|i| f64::from(i) * 0.0628);
            angles.map(move |angle| Vector2::new(angle.cos(), angle.sin()) * far)
        };
        let has_most = |region: &Region<f64>| ends(0.4).all(|place| region.beyond(&place) < 0.0);
        assert!(disc.iter().any(has_most));
        for region in disc.iter() {
            assert!(ends(0.6).all(|place| region.beyond(&place) > 0.0));
        }
        // It knows nothing where nobody saw anything, and a hole of one cell does not matter.
        assert_eq!(found(&map::<f64>(|_| None, 0.0)).iter().count(), 0);
        let hole = |place: &Vector2<f64>| (place.norm() > 0.03).then_some(0.0);
        assert_eq!(found(&map::<f64>(hole, 0.0)).iter().count(), 1);
        // Neither does one that sticks out alone. But two next to each other are something.
        let post = |place: &Vector2<f64>, long: f64| {
            let is_there = place.x.abs() < long && (0.0..CELL).contains(&place.y);
            Some(if is_there { 0.8 } else { 0.0 })
        };
        let alone = found(&map::<f64>(
            |place| post(&(place - Vector2::new(0.02, 0.0)), 0.02),
            0.0,
        ));
        assert_eq!(alone.iter().count(), 1);
        assert!(alone.iter().all(|region| region.at.z.abs() < 1e-6));
        assert!(
            found(&map::<f64>(|place| post(place, 0.04), 0.0))
                .iter()
                .count()
                > 1
        );
        // Too steep for a foot.
        assert_eq!(
            found(&map::<f64>(|place| Some(place.x), 0.0))
                .iter()
                .count(),
            0
        );
        let slope = found(&map::<f64>(|place| Some(place.x * 0.2), 0.0));
        let region = slope.iter().next().unwrap();
        assert!((region.up.x / region.up.z + 0.2).abs() < 1e-6);
        assert!((region.height(&Vector2::new(0.3, 0.1)) - 0.06).abs() < 1e-6);
    }

    /// Compared to the regions of Drake's `Iris`, from `py/pieces_reference.py`.
    #[test]
    fn it_finds_almost_as_much_as_drake() {
        let text = include_str!("../../tests/reference/regions.txt");
        let answers: HashMap<&str, Vec<f64>> = text
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| {
                let (name, values) = line.split_once(" = ").unwrap();
                (
                    name,
                    values.split(' ').map(|x| x.parse().unwrap()).collect(),
                )
            })
            .collect();
        let (heights, seeds, areas) = (&answers["heights"], &answers["seeds"], &answers["areas"]);
        let mut parts = Vec::new();
        for (case, area) in areas.iter().enumerate() {
            let height = |place: &Vector2<f64>| {
                let [i, j] = [place.x, place.y].map(|x| (x / CELL).floor() as i32 + 20);
                Some(heights[(case * WIDE + i as usize) * WIDE + j as usize])
            };
            let map = map::<f64>(height, 0.0);
            let seed = Vector2::new(seeds[2 * case], seeds[2 * case + 1]);
            let pieces = found(&map);
            let region = pieces.iter().find(|region| region.beyond(&seed) < 0.0);
            let Some(region) = region else {
                // It may have found enough others that are closer.
                assert_eq!(pieces.iter().count(), 12);
                continue;
            };
            let on = height(&seed).unwrap();
            let mut own = 0.0;
            for i in 0..WIDE * WIDE * 16 {
                let place =
                    Vector2::new((i / 160) as f64, (i % 160) as f64).add_scalar(-79.5) * 0.01;
                if region.beyond(&place) < -0.005 {
                    // Nothing of it is on other ground. Only corners of cells may be.
                    let far = CELL * 0.71;
                    let is_here = [-far, 0.0, far].iter().any(|x| {
                        [-far, 0.0, far].iter().any(|y| {
                            let its = height(&(place + Vector2::new(*x, *y))).unwrap();
                            (its - on).abs() < 0.021
                        })
                    });
                    assert!(is_here, "{case}: {place}");
                    own += 1e-4;
                }
            }
            parts.push(own / area);
        }
        std::println!("{parts:.2?}");
        parts.sort_by(f64::total_cmp);
        let middle = parts[parts.len() / 2];
        std::println!(
            "as a part of what Drake finds: {:.2}, {middle:.2} and {:.2}",
            parts[0],
            parts[parts.len() - 1]
        );
        assert!(middle > 0.95 && parts[0] > 0.55);
    }
}
