use rand::{RngExt, SeedableRng, rngs::StdRng};

/// What the ground can be like.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Soft waves, in all directions.
    Bumps,
    /// It goes down from the middle.
    Hill,
    /// It goes up from the middle.
    Hollow,
    /// Square stones, each at another height.
    Stones,
}

impl Kind {
    /// All of them.
    pub const ALL: [Self; 4] = [Self::Bumps, Self::Hill, Self::Hollow, Self::Stones];
}

/// How far two points of the map are apart, in m.
const CELL: f32 = 0.1;
/// How large a part of the ground with the same difficulty is, in m.
const PART: f32 = 8.0;
/// So much level ground is around all of them, in m.
const EDGE: f32 = 4.0;
/// A hill is level for so far around its middle, in m.
const TOP: f32 = 0.6;
/// The hardest of each: how far bumps and stones are above or below the middle, in m, and how steep hills are (15°).
const MOST: (f32, f32) = (0.06, 0.27);
/// How far the tops of two bumps are apart at least, and how large a stone is, in m.
const WIDE: (f32, f32) = (0.5, 0.4);

/// Rough ground as a map of heights: a course with many parts, each of its own kind and difficulty. (Height field.)
///
/// The robots never see it. The simulation and the teacher do.
#[derive(Clone, Debug, PartialEq)]
pub struct Ground {
    /// How many points it has from left to right (along x) and from front to back (along y).
    size: [usize; 2],
    heights: Vec<f32>,
    /// How many parts there are along x and y.
    parts: [usize; 2],
}

impl Ground {
    /// So many grades of difficulty has a [`Self::course`].
    pub const GRADES: usize = 10;

    /// A course to learn on: one row of parts for each kind, easy ones first. The last ones are so `hard`, see [`Self::only`].
    #[must_use]
    pub fn course(hard: f32, seed: u64) -> Self {
        Self::new([Kind::ALL.len(), Self::GRADES], seed, |[kind, grade]| {
            (
                Kind::ALL[kind],
                hard * grade as f32 / (Self::GRADES - 1) as f32,
            )
        })
    }

    /// The same everywhere, for an exam. `hard` is from 0 (level) to 1 (the hardest of a course), or more.
    #[must_use]
    pub fn only(kind: Kind, hard: f32, seed: u64) -> Self {
        Self::new([7, 7], seed, |_| (kind, hard))
    }

    fn new(parts: [usize; 2], seed: u64, what: impl Fn([usize; 2]) -> (Kind, f32)) -> Self {
        let size = parts.map(|n| ((n as f32 * PART + 2.0 * EDGE) / CELL).round() as usize + 1);
        let mut ground = Self {
            size,
            heights: vec![0.0; size[0] * size[1]],
            parts,
        };
        let mut rng = StdRng::seed_from_u64(seed);
        let (cells, edge) = (
            (PART / CELL).round() as usize,
            (EDGE / CELL).round() as usize,
        );
        for y in 0..parts[1] {
            for x in 0..parts[0] {
                let (kind, hard) = what([x, y]);
                let wide = if kind == Kind::Stones { WIDE.1 } else { WIDE.0 };
                let knots = (PART / wide).round() as usize + 1;
                // The height of each bump or stone. Those at the edge are level, so that one part goes over into the next.
                let random: Vec<f32> = (0..knots * knots)
                    .map(|k| {
                        let is_edge = |i: usize| i == 0 || i == knots - 1;
                        let high = rng.random_range(-1.0..1.0) * hard * MOST.0;
                        let edge =
                            kind == Kind::Bumps && (is_edge(k % knots) || is_edge(k / knots));
                        if edge { 0.0 } else { high }
                    })
                    .collect();
                for j in 0..=cells {
                    for i in 0..=cells {
                        let [a, b] = [i, j].map(|k| k as f32 * CELL);
                        // How far away the next edge is.
                        let inside = [a, b, PART - a, PART - b].into_iter().fold(PART, f32::min);
                        let high = match kind {
                            Kind::Bumps => smooth(&random, knots, a / wide, b / wide),
                            Kind::Hill => hard * MOST.1 * inside.min(PART / 2.0 - TOP),
                            Kind::Hollow => -hard * MOST.1 * inside.min(PART / 2.0 - TOP),
                            Kind::Stones if inside < CELL / 2.0 => 0.0,
                            Kind::Stones => {
                                let [a, b] = [a, b].map(|x| ((x + 1e-3) / wide) as usize);
                                random[b * knots + a]
                            }
                        };
                        let at = [edge + x * cells + i, edge + y * cells + j];
                        ground.heights[at[1] * size[0] + at[0]] = high;
                    }
                }
            }
        }
        ground
    }

    /// How many parts there are along x and y.
    #[must_use]
    pub fn parts(&self) -> [usize; 2] {
        self.parts
    }

    /// The middle of a part, in m.
    #[must_use]
    pub fn middle(&self, part: [usize; 2]) -> [f32; 2] {
        part.map(|k| EDGE + (k as f32 + 0.5) * PART)
    }

    /// Whether somebody there still has ground around them.
    #[must_use]
    pub fn has(&self, [x, y]: [f32; 2]) -> bool {
        let [a, b] = self.size.map(|n| (n - 1) as f32 * CELL - 1.0);
        (1.0..a).contains(&x) && (1.0..b).contains(&y)
    }

    /// How high the ground is there, in m. Each square of the map is two triangles, as in `MuJoCo`.
    #[must_use]
    pub fn at(&self, [x, y]: [f32; 2]) -> f32 {
        let find = |x: f32, n: usize| {
            let x = (x / CELL).clamp(0.0, (n - 1) as f32);
            let k = (x as usize).min(n - 2);
            (k, x - k as f32)
        };
        let ((i, a), (j, b)) = (find(x, self.size[0]), find(y, self.size[1]));
        let of = |i: usize, j: usize| self.heights[j * self.size[0] + i];
        let [right, front] = [of(i + 1, j), of(i, j + 1)];
        if a + b < 1.0 {
            let here = of(i, j);
            here + a * (right - here) + b * (front - here)
        } else {
            let far = of(i + 1, j + 1);
            far + (1.0 - a) * (front - far) + (1.0 - b) * (right - far)
        }
    }

    /// As a file for `py/train_worlds.py`: how many points along x and y (u32), how far they are apart, and their heights, one row along x after the other (f32).
    #[must_use]
    pub fn bytes(&self) -> Vec<u8> {
        let size = self.size.map(|n| n as u32);
        let mut bytes: Vec<u8> = size.iter().flat_map(|n| n.to_le_bytes()).collect();
        let numbers = std::iter::once(&CELL).chain(&self.heights);
        bytes.extend(numbers.flat_map(|x| x.to_le_bytes()));
        bytes
    }
}

/// Between the heights of four points, without any edges.
fn smooth(heights: &[f32], wide: usize, x: f32, y: f32) -> f32 {
    let find = |x: f32| {
        let k = (x as usize).min(wide - 2);
        let part = x - k as f32;
        (k, part * part * (3.0 - 2.0 * part))
    };
    let ((i, a), (j, b)) = (find(x), find(y));
    let of = |i: usize, j: usize| heights[j * wide + i];
    let between = |from: f32, to: f32, part: f32| from + part * (to - from);
    between(
        between(of(i, j), of(i + 1, j), a),
        between(of(i, j + 1), of(i + 1, j + 1), a),
        b,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_course_gets_harder() {
        let ground = Ground::course(1.0, 1);
        // How much higher or lower it gets within 2 m of the middle of a part.
        let rough = |part| {
            let [x, y] = ground.middle(part);
            let all = (-20..=20).flat_map(|i| (-20..=20).map(move |j| [i, j]));
            let all = all.map(|[i, j]| ground.at([x + 0.1 * i as f32, y + 0.1 * j as f32]));
            let (low, high) = all.fold((f32::MAX, f32::MIN), |(a, b), z| (a.min(z), b.max(z)));
            high - low
        };
        for (kind, most) in [0.12, 0.38, 0.38, 0.12].into_iter().enumerate() {
            let [easy, half, hard] = [0, 4, 9].map(|grade| rough([kind, grade]));
            assert!(easy < 1e-6 && half > 0.3 * most, "{kind}: {easy} {half}");
            assert!(hard > 1.5 * half && hard <= most + 1e-3, "{kind}: {hard}");
        }
        // Down from a hill, and up from a hollow.
        let [hill, hollow] = [1, 2].map(|kind| ground.middle([kind, 9]));
        let away = |[x, y]: [f32; 2]| ground.at([x + 2.0, y]) - ground.at([x, y]);
        assert!(away(hill) < -0.3 && away(hollow) > 0.3);
    }

    #[test]
    fn it_ends_somewhere() {
        let ground = Ground::only(Kind::Hill, 1.0, 1);
        assert!(ground.has(ground.middle([0, 0])) && ground.has(ground.middle([6, 6])));
        assert!(!ground.has([-1.0, 5.0]) && !ground.has([5.0, 64.0]));
    }
}
