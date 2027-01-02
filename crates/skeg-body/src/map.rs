//! What a robot remembers of the ground that it saw.

use num_traits::float::FloatCore;
use skeg::{
    nalgebra::{ComplexField, Matrix2, Matrix3, Vector2, Vector3},
    real::{Real, all_finite, real},
};

use crate::{Spot, Terrain, small::Factors};

/// What a [`HeightMap`] has to know: how fine it is, what a foot needs, and how fast it forgets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look<S> {
    /// How wide a cell is, in m. A third of a foot is good.
    pub cell: S,
    /// The radius of the circle that a foot needs, in m. At least 1.5 cells.
    pub foot: S,
    /// How far the ground may be off from a plane in that circle, in m, so that a foot can still stand there.
    pub rough: S,
    /// How steep it may be there, in rad.
    pub steep: S,
    /// How far off a height may be 1 s after somebody saw it, and 1 m further on, in m (one sigma). It grows with the root of both.
    /// That is how much the place of the robot drifts in its own eyes.
    pub wander: [S; 2],
    /// A height that may be off by more than that counts as unknown, in m (one sigma).
    pub unsure: S,
}

/// What the map knows about a square of the ground.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cell<S> {
    /// In m, in the axes of the room.
    height: S,
    /// How far off that may be, as a variance in m², without what [`HeightMap::faded`] adds to all of them. Infinite if nobody saw it.
    doubt: S,
    /// The last point that did not fit, if none did since then. Else, it is infinite.
    other: S,
}

/// The ground around a robot, as a grid of heights that goes along with it. (An elevation map, with a Kalman filter in each cell.)
///
/// It has `W * W` cells, and each takes three numbers. The cells do not move in the room. If the robot goes on, those that are too far behind it make room for new ones in front.
///
/// # How to use it
///
/// Everything is in the axes of the room, as the robot believes that they are, such as from [`Sense`](crate::Sense).
///
/// 1. Tell it where the robot is with [`go`](Self::go), at any rate.
/// 2. For each point that a camera or a lidar sees, call [`see`](Self::see). Leave out the robot itself, and what is above its head. Take the pose that the robot had **when it saw the point**.
/// 3. For each foot that stands, call [`feel`](Self::feel) once during a step. A foot knows best how high the ground is, and eyes do not see what is below the robot.
/// 4. Ask it as a [`Terrain`].
///
/// # How it works
///
/// Each new point moves the height of its cell, the more the less sure the cell is. One point alone is not enough, because eyes sometimes see things in the air: a second one has to agree.
///
/// All heights are in the axes that the robot believes in, and those drift. So a height that somebody saw a while ago is off by as much as the robot drifted since then, and that is the same for all
/// heights of that age. A foot that stands shows how much it is below the foot. The map then moves with it, and what is older moves more. (The gain of a Kalman filter in which all cells share
/// one random walk.)
///
/// At the edge of a step, a cell has two heights. It keeps the upper one, because that is what carries a foot. So two points in a row far above a cell are enough if they agree. One is not, so single
/// points that are wrong change nothing. Points far below a cell count only if many in a row say so.
///
/// # What it cannot know
///
/// - **What is below something else,** such as the floor below a table. It keeps the table.
/// - **Whether the ground is firm.** Only feet can tell.
/// - **Which way a foot looks.** So it wants a whole circle that is flat, and on narrow stairs it finds less room than there is.
#[derive(Clone, Debug, PartialEq)]
pub struct HeightMap<S, const W: usize> {
    look: Look<S>,
    /// The largest steepness, as the vertical part of the way that the ground pushes.
    upright: S,
    /// Where the robot is. `None` before somebody said so.
    place: Option<Vector2<S>>,
    /// The first row and the first column that it has. A cell is in the room at its index times its width.
    first: [i32; 2],
    /// A cell with the index `i` is at `i` modulo `W`, so it stays there as long as the map has it.
    cells: [[Cell<S>; W]; W],
    /// By how much all cells got less sure, as a variance in m². So nobody has to go through all of them in each step.
    faded: S,
}

/// A height that is off by more than so many sigmas is from something else.
const GATE: f64 = 3.0;
/// How little it takes to believe in a slope at first, in m²: feet that are off by 5 mm, compared to slopes of about 0.2.
const EASY: f64 = 6e-4;
/// So many points below a cell in a row outvote it.
const PATIENCE: f64 = 8.0;
/// How sure it has to be of a place for a foot, as a part of what counts as known.
const SURE: f64 = 0.7;
/// How much of the ground below a foot it has to know.
const KNOWN: f64 = 0.75;

/// The plane that is closest to the ground around a place.
struct Patch<S> {
    height: S,
    /// How much it rises for each m, along x and y.
    rise: Vector2<S>,
}

impl<S: Real, const W: usize> HeightMap<S, W> {
    #[expect(clippy::cast_possible_wrap, reason = "it is not that large")]
    const SIZE: i32 = {
        assert!(W > 0 && W < 1 << 15, "a map has some cells");
        W as i32
    };

    /// It knows nothing yet, and its middle is at the origin of the room.
    ///
    /// # Panics
    ///
    /// If a number is not finite or not above 0 (only `wander` may be 0), or if the circle of a foot is smaller than 1.5 cells or larger than the map.
    #[must_use]
    pub fn new(look: Look<S>) -> Self {
        let Look {
            cell,
            foot,
            rough,
            steep,
            wander,
            unsure,
        } = look;
        assert!(
            [cell, foot, rough, steep, unsure]
                .iter()
                .all(|x| FloatCore::is_finite(*x) && *x > S::zero())
                && wander
                    .iter()
                    .all(|x| FloatCore::is_finite(*x) && *x >= S::zero()),
            "sizes must be finite and above 0"
        );
        assert!(
            foot >= cell * real(1.5) && foot * real(2.0) <= cell * real(W as f64),
            "a foot needs some cells, and has to fit into the map"
        );
        Self {
            look,
            upright: ComplexField::cos(steep),
            place: None,
            first: Self::around([0; 2]),
            cells: [[Cell::unknown(); W]; W],
            faded: S::zero(),
        }
    }

    /// What it has to know about the robot.
    pub const fn look(&self) -> &Look<S> {
        &self.look
    }

    /// The robot is there now, and that took so many `seconds`. The map goes along.
    ///
    /// `false` if that made no sense: a number that is not finite, or a time below 0. Then it changes nothing.
    pub fn go(&mut self, to: &Vector2<S>, seconds: S) -> bool {
        let is_time = FloatCore::is_finite(seconds) && seconds >= S::zero();
        let Some(middle) = self.index(to).filter(|_| is_time) else {
            return false;
        };
        let way = self.place.map_or_else(S::zero, |from| (to - from).norm());
        let [by_time, by_way] = self.look.wander;
        let faded = self.faded + by_time * by_time * seconds + by_way * by_way * way;
        if !FloatCore::is_finite(faded) {
            return false;
        }
        let first = Self::around(middle);
        for axis in 0..2 {
            // Each new row or column gets the room of one on the other side.
            let far = first[axis].wrapping_sub(self.first[axis]);
            let next = if far > 0 {
                self.first[axis].wrapping_add(Self::SIZE)
            } else {
                first[axis]
            };
            for k in 0..far.saturating_abs().min(Self::SIZE) {
                let new = Self::slot(next.wrapping_add(k));
                for other in 0..W {
                    let [i, j] = [[new, other], [other, new]][axis];
                    self.cells[i][j] = Cell::unknown();
                }
            }
        }
        self.first = first;
        self.place = Some(*to);
        self.faded = faded;
        // Small numbers get lost next to a large one. By now, it forgot most of the cells anyway.
        if self.faded > self.look.unsure * self.look.unsure * real(64.0) {
            for cell in self.cells.iter_mut().flatten() {
                cell.doubt += self.faded;
            }
            self.faded = S::zero();
        }
        true
    }

    /// Somebody saw the ground there, and its height may be off by `noise` in m (one sigma). For a lidar or a camera, that is mostly how far off the distance may be, times how steep it looks down,
    /// and how far off the angle may be, times how far away it is.
    ///
    /// It passes over points that are not on the map. `false` if a number makes no sense. Then it changes nothing.
    pub fn see(&mut self, point: &Vector3<S>, noise: S) -> bool {
        let Some(noise) = Self::variance(point, noise) else {
            return false;
        };
        let (faded, unsure) = (self.faded, self.look.unsure * self.look.unsure);
        let Some(cell) = self.cell_mut(&point.xy()) else {
            return true;
        };
        let doubt = cell.doubt + faded;
        let gate = real::<S>(GATE * GATE);
        let [off, from_other] = [cell.height, cell.other].map(|height| point.z - height);
        let is_known = doubt <= unsure;
        if is_known && off * off <= (doubt + noise) * gate {
            let share = doubt / (doubt + noise);
            cell.height += off * share;
            cell.doubt = share * noise - faded;
            cell.other = FloatCore::infinity();
        } else if is_known && off < S::zero() {
            // So many of them make it as unsure as it takes to believe the next one.
            cell.doubt += FloatCore::min(off * off / gate, unsure) / real(PATIENCE);
        } else if from_other * from_other <= noise * gate * real(2.0) {
            // The last one said the same.
            *cell = Cell::at(point.z, noise - faded);
        } else {
            cell.other = point.z;
        }
        true
    }

    /// Nobody saw the ground around the feet, but it probably goes on like below their soles, up to so many m to each side, and off by `noise` in m (one sigma). That is for a robot that begins to walk:
    /// its eyes do not see what is next to its feet, and it has to step somewhere.
    ///
    /// `feet` are the points where it stands. If they do not say which way the ground goes up, it is level. What the map knows stays as it is, and one look later is enough to correct a guess. `false` if a number makes
    /// no sense, or if it does not stand. Then it changes nothing.
    pub fn guess(&mut self, feet: &[Vector3<S>], within: S, noise: S) -> bool {
        let Some(noise) = feet
            .iter()
            .try_fold(noise, |_, point| Self::variance(point, noise))
        else {
            return false;
        };
        let Some(first) = feet.first() else {
            return false;
        };
        let sum: Vector3<S> = feet.iter().map(|point| point - first).sum();
        let middle: Vector3<S> = first + sum / real::<S>(feet.len() as f64);
        // The plane through all of them. A steep one costs something, so that two points next to each other do not say much.
        let (mut square, mut along): (Matrix2<S>, Vector2<S>) =
            (Matrix2::identity() * real::<S>(EASY), Vector2::zeros());
        for point in feet {
            let away: Vector3<S> = point - middle;
            square += away.xy() * away.xy().transpose();
            along += away.xy() * away.z;
        }
        let Some(rise) = square.try_inverse().map(|inverse| inverse * along) else {
            return false;
        };
        for i in -Self::SIZE / 2..Self::SIZE / 2 {
            for j in -Self::SIZE / 2..Self::SIZE / 2 {
                let away: Vector2<S> =
                    Vector2::new(real(f64::from(i)), real(f64::from(j))) * self.look.cell;
                if away.amax() > within {
                    continue;
                }
                let index = self.index(&(middle.xy() + away));
                if let Some([i, j]) = index.and_then(|index| self.slots(index))
                    && self.known(&self.cells[i][j]).is_none()
                {
                    self.cells[i][j] = Cell::at(middle.z + rise.dot(&away), noise - self.faded);
                }
            }
        }
        true
    }

    /// A foot stands there with these points, and each may be off by `noise` in m (one sigma), as the robot knows its own legs. For a flat foot, they are its corners.
    ///
    /// Call it once when a foot stands firmly, and not in each step of the controller. The errors of a foot stay the same while it stands, so it would believe them too much, and it takes a while,
    /// because it goes through the whole map.
    ///
    /// It passes over points that are not on the map. `false` if a number makes no sense. Then it changes nothing.
    pub fn feel(&mut self, foot: &[Vector3<S>], noise: S) -> bool {
        let Some(noise) = foot
            .iter()
            .try_fold(noise * noise, |_, point| Self::variance(point, noise))
            .filter(|_| noise > S::zero())
        else {
            return false;
        };
        let faded = self.faded;
        // How far the map is off below the foot, and how far it may be, on average.
        let (mut off, mut doubt, mut count) = (S::zero(), S::zero(), S::zero());
        for point in foot {
            let Some(index) = self.index(&point.xy()).and_then(|index| self.slots(index)) else {
                continue;
            };
            let [i, j] = index;
            let known = self.known(&self.cells[i][j]);
            let its = known.map(|(height, doubt)| (point.z - height, doubt));
            match its {
                Some((its, doubts)) if its * its <= (doubts + noise) * real(GATE * GATE) => {
                    off += its;
                    doubt += doubts;
                    count += S::one();
                }
                // A part of a foot that is far above the ground hangs over an edge.
                Some((its, _)) if its > S::zero() => {}
                // But the ground cannot be above a foot.
                _ => {
                    self.cells[i][j] = Cell::at(point.z, noise - faded);
                }
            }
        }
        if count > S::zero() {
            let (off, doubt) = (off / count, doubt / count);
            let most = self.look.unsure * self.look.unsure;
            let part = S::one() / (doubt + noise);
            for cell in self.cells.iter_mut().flatten() {
                let its = cell.doubt + faded;
                if its <= most {
                    // They drifted together since somebody saw the one that is newer.
                    let both = FloatCore::min(its, doubt);
                    let share = both * part;
                    cell.height += off * share;
                    cell.doubt -= both * share;
                }
            }
        }
        true
    }

    /// How high the ground is in the cell at a place, and how far off that may be, both in m (one sigma). `None` if it does not know.
    ///
    /// A foot is larger than that. For where to put one, see [`Terrain::spot`] and [`Terrain::safe`].
    pub fn height(&self, place: &Vector2<S>) -> Option<(S, S)> {
        let [i, j] = self.slots(self.index(place)?)?;
        let (height, doubt) = self.known(&self.cells[i][j])?;
        Some((height, ComplexField::sqrt(doubt)))
    }

    /// How high the ground is in a cell. `None` if it does not know.
    pub(crate) fn cell(&self, index: [i32; 2]) -> Option<S> {
        let [i, j] = self.slots(index)?;
        self.known(&self.cells[i][j]).map(|(height, _)| height)
    }

    /// The least vertical part of the way that ground pushes if a foot can stand on it.
    pub(crate) const fn upright(&self) -> S {
        self.upright
    }

    /// Its height and its variance, if it is sure enough.
    fn known(&self, cell: &Cell<S>) -> Option<(S, S)> {
        let doubt = cell.doubt + self.faded;
        (doubt <= self.look.unsure * self.look.unsure).then_some((cell.height, doubt))
    }

    /// That of a noise, if both make sense.
    fn variance(point: &Vector3<S>, noise: S) -> Option<S> {
        let square = noise * noise;
        (all_finite(point) && noise > S::zero() && FloatCore::is_normal(square)).then_some(square)
    }

    fn index_of(&self, x: S) -> Option<i32> {
        FloatCore::floor(x / self.look.cell).to_i32()
    }

    pub(crate) fn index(&self, place: &Vector2<S>) -> Option<[i32; 2]> {
        Some([self.index_of(place.x)?, self.index_of(place.y)?])
    }

    /// The first row and column of a map with this cell in its middle.
    fn around(middle: [i32; 2]) -> [i32; 2] {
        middle.map(|i| i.wrapping_sub(Self::SIZE / 2))
    }

    fn slot(index: i32) -> usize {
        index.rem_euclid(Self::SIZE) as usize
    }

    /// Where a cell is kept, if the map has it.
    fn slots(&self, index: [i32; 2]) -> Option<[usize; 2]> {
        let is_here =
            (0..2).all(|axis| (index[axis].wrapping_sub(self.first[axis]) as u32) < W as u32);
        is_here.then(|| index.map(Self::slot))
    }

    fn cell_mut(&mut self, place: &Vector2<S>) -> Option<&mut Cell<S>> {
        let [i, j] = self.slots(self.index(place)?)?;
        Some(&mut self.cells[i][j])
    }

    /// The middle of a cell.
    pub(crate) fn middle(&self, index: [i32; 2]) -> Vector2<S> {
        Vector2::from(index.map(|i| (real::<S>(f64::from(i)) + real(0.5)) * self.look.cell))
    }

    /// All cells of the map with their middle at most so far from a place, as the way there and what it knows about them: the height and the variance.
    fn near(
        &self,
        place: &Vector2<S>,
        far: S,
    ) -> impl Iterator<Item = (Vector2<S>, Option<(S, S)>)> + '_ {
        let place = *place;
        let span = |axis: usize| {
            let ends = [place[axis] - far, place[axis] + far].map(|x| self.index_of(x));
            let first = self.first[axis];
            // Numbers that make no sense give no cells.
            match ends {
                [Some(from), Some(to)] => {
                    from.max(first)..to.saturating_add(1).min(first.saturating_add(Self::SIZE))
                }
                _ => 0..0,
            }
        };
        let columns = span(1);
        span(0)
            .flat_map(move |i| columns.clone().map(move |j| [i, j]))
            .filter_map(move |index| {
                let away = self.middle(index) - place;
                let [i, j] = self.slots(index)?;
                (away.norm_squared() <= far * far).then(|| (away, self.known(&self.cells[i][j])))
            })
    }

    /// The plane through what is known around a place, by least squares. Heights that are less sure count less.
    fn patch(&self, place: &Vector2<S>) -> Option<Patch<S>> {
        let own = self.look.rough * self.look.rough;
        let (mut normal, mut right) = (Matrix3::zeros(), Vector3::zeros());
        let (mut all, mut known, mut base) = (S::zero(), S::zero(), None);
        for (away, cell) in self.near(place, self.look.foot) {
            all += S::one();
            let Some((height, doubt)) = cell else {
                continue;
            };
            known += S::one();
            // Numbers near 0 keep more digits.
            let base = *base.get_or_insert(height);
            // The ground is not quite flat in itself, so no cell counts for much more than the others.
            let weight = S::one() / (doubt + own);
            let row = Vector3::new(S::one(), away.x, away.y);
            normal += row * row.transpose() * weight;
            right += row * ((height - base) * weight);
        }
        let base = base.filter(|_| known >= all * real(KNOWN))?;
        let plane = Factors::of::<S>(&normal).solve(&right);
        all_finite(&plane).then(|| Patch {
            height: base + plane.x,
            rise: plane.yz(),
        })
    }

    fn up(patch: &Patch<S>) -> Vector3<S> {
        Vector3::new(-patch.rise.x, -patch.rise.y, S::one()).normalize()
    }

    /// Whether a foot can stand there: it knows the ground well, it is not too steep, and nothing sticks out, no hole and no edge.
    ///
    /// It has to know that better than what still counts as known, so a [`guess`](Self::guess) with a `noise` close to `unsure` is not enough.
    pub fn is_good(&self, place: &Vector2<S>) -> bool {
        // All cells that the circle touches, and not only those with their middle in it. If one is unknown, that may be the hole behind an edge, which eyes cannot see from above.
        let far = self.look.foot + self.look.cell * real(0.5);
        self.patch(place).is_some_and(|patch| {
            Self::up(&patch).z >= self.upright
                && self.near(place, far).all(|(away, cell)| {
                    cell.is_some_and(|(height, doubt)| {
                        let sure = self.look.unsure * real(SURE);
                        let off = height - patch.height - patch.rise.dot(&away);
                        FloatCore::abs(off) <= self.look.rough && doubt <= sure * sure
                    })
                })
        })
    }
}

impl<S: Real> Cell<S> {
    fn unknown() -> Self {
        Self::at(S::zero(), FloatCore::infinity())
    }

    fn at(height: S, doubt: S) -> Self {
        Self {
            height,
            doubt,
            other: FloatCore::infinity(),
        }
    }
}

/// See [`HeightMap`].
impl<S: Real, const W: usize> Terrain<S> for HeightMap<S, W> {
    /// From the plane that is closest to what it knows within the circle of a foot. `None` if it knows less than three quarters of that.
    fn spot(&self, place: &Vector2<S>) -> Option<Spot<S>> {
        self.patch(place).map(|patch| Spot {
            height: patch.height,
            up: Self::up(&patch),
        })
    }

    /// The place itself if it [is good](HeightMap::is_good), or else the middle of the closest cell that is.
    fn safe(&self, place: &Vector2<S>, within: S) -> Option<Vector2<S>> {
        if self.is_good(place) {
            return Some(*place);
        }
        let mut best = None;
        for (away, _) in self.near(place, within) {
            let far = away.norm_squared();
            if best.is_none_or(|(_, least)| far < least) && self.is_good(&(place + away)) {
                best = Some((place + away, far));
            }
        }
        best.map(|(place, _)| place)
    }
}
