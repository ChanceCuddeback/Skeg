use core::f32::consts::{PI, TAU};

use rand::{RngExt, SeedableRng, rngs::SmallRng};
use rand_distr::{Distribution, StandardNormal};
use skeg::nalgebra::{Matrix3, UnitQuaternion, Vector2, Vector3};
use skeg_body::{HeightMap, Look};

use crate::Ground;

/// 64 cells of 10 cm: 3.2 m to each side.
type Map = HeightMap<f32, 64>;

/// What a robot with eyes knows of the ground: how high it is at these places, so far ahead and to the left, in m.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Asks {
    ahead: &'static [f32],
    left: &'static [f32],
}

impl Asks {
    /// For somebody with two legs: where its next steps go.
    pub(crate) const TWO: Self = Self {
        ahead: &[-0.1, 0.05, 0.2, 0.35, 0.5, 0.65, 0.8],
        left: &[-0.25, -0.12, 0.0, 0.12, 0.25],
    };
    /// For a large robot with four legs: also where its hind legs go.
    pub(crate) const FOUR: Self = Self {
        ahead: &[-0.6, -0.45, -0.3, -0.1, 0.1, 0.3, 0.45, 0.6, 0.8],
        left: &[-0.36, -0.24, 0.0, 0.24, 0.36],
    };

    /// These places in the room, if the robot is there.
    pub(crate) fn places(self, at: &At) -> impl Iterator<Item = Vector2<f32>> {
        let (place, ahead) = (at.place.xy(), (at.turn * Vector3::x()).xy().normalize());
        let side = Vector2::new(-ahead.y, ahead.x);
        self.ahead.iter().flat_map(move |x| {
            self.left
                .iter()
                .map(move |y| place + ahead * *x + side * *y)
        })
    }

    /// How many numbers that are.
    pub(crate) fn count(&self) -> usize {
        self.ahead.len() * self.left.len()
    }
}

/// Kinds of eyes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sort {
    /// A lidar that hangs upside down in the head of a G1, a Livox MID-360. It looks down by up to 52°. The shoulders are in its way at the sides.
    Mid360,
    /// The lidar on the back of an `ANYmal`, a Velodyne Puck. It has 16 beams that go round, and they look up and down by 15° at most. Most of what is ahead, the robot hides with its own trunk.
    Puck,
    /// A depth camera, an Intel `RealSense` D435. It sees 87° from left to right and 58° up and down, from 0.3 to 3 m.
    Depth,
}

/// One eye, and where it is on the trunk.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Eye {
    pub(crate) sort: Sort,
    pub(crate) at: At,
}

impl Eye {
    /// From what [`Machine::eyes`](crate::Machine::eyes) says about it.
    pub(crate) fn read(sort: &str, at: &[f32; 12]) -> Option<Self> {
        let sort = match sort {
            "mid360" => Sort::Mid360,
            "puck" => Sort::Puck,
            "depth" => Sort::Depth,
            _ => return None,
        };
        let at = At {
            place: Vector3::new(at[0], at[1], at[2]),
            turn: turned(&at[3..]),
        };
        Some(Self { sort, at })
    }

    /// So many rays go to the ground around the robot in each look. Real ones have at least ten times as many.
    ///
    /// For a MID-360 with half of them, the map is twice as far off on slopes, and with 1000, it is a bit better.
    fn rays(&self) -> usize {
        match self.sort {
            Sort::Mid360 => 600,
            Sort::Puck | Sort::Depth => 100,
        }
    }

    /// The way of some ray in its own axes, or nothing if the robot itself is in the way.
    fn ray(&self, rng: &mut SmallRng) -> Option<Vector3<f32>> {
        let round = |around: f32, up: f32| {
            Vector3::new(up.cos() * around.cos(), up.cos() * around.sin(), up.sin())
        };
        match self.sort {
            Sort::Mid360 => {
                let around: f32 = rng.random_range(-PI..PI);
                // As far down as it can, and as little as it takes for the edge of what the robot wants to know. It hangs upside down, so down is up in its own axes.
                let down: f32 = rng.random_range(0.52..0.907);
                let sideways = (around.abs() - 0.25 * TAU).abs();
                (sideways > 0.52 || down < 0.73).then(|| round(around, down))
            }
            Sort::Puck => {
                let around: f32 = rng.random_range(-180.0..180.0);
                // Only beams that can meet the ground around it: the lowest four.
                let down = 15.0 - 2.0 * f32::from(rng.random_range(0..4_u8));
                let hides = if down > 14.0 { 45.0 } else { 25.0 };
                // It is mounted such that 0 is to the back. Somebody else may not do that.
                let ahead = (self.at.turn * round(around.to_radians(), 0.0)).xy();
                let off = ahead.y.atan2(ahead.x).abs().to_degrees();
                (off > hides).then(|| round(around.to_radians(), -down.to_radians()))
            }
            Sort::Depth => {
                // It does not see far to the side without seeing its own legs there.
                let looks = self.at.turn * Vector3::x();
                let hides = if looks.y.abs() > 0.5 { 0.23 } else { 0.03 };
                let ray = Vector3::new(
                    1.0,
                    rng.random_range(-0.954..0.954),
                    rng.random_range(-0.555..0.555),
                );
                (rng.random::<f32>() > hides).then(|| ray.normalize())
            }
        }
    }

    /// From where to where it sees something, in m.
    fn far(&self) -> [f32; 2] {
        match self.sort {
            Sort::Mid360 => [0.1, 4.0],
            Sort::Puck => [0.4, 5.0],
            Sort::Depth => [0.3, 3.0],
        }
    }

    /// How far off a distance is, in m, and how far off the way that a ray goes, in rad (one sigma). The lidars are from their data sheets. A camera compares two pictures, and the further away something is, the less those differ.
    fn noise(&self, far: f32) -> (f32, f32) {
        match self.sort {
            Sort::Mid360 => (0.02, 0.0026),
            Sort::Puck => (0.03, 0.002),
            Sort::Depth => (0.002 + 0.007 * far * far, 0.001),
        }
    }
}

/// It looks once in so many steps of the controller, and its points come so many steps later.
const EVERY: u32 = 5;
/// How far off its mounting and its feeling for what is up are, in rad (one sigma). They stay the same for a whole try.
const TILT: f32 = 0.005;
/// How fast it gets lost: what it believes about how fast it goes is off by so much of its speed, and by so many m/s ahead and to the side, and up. And about how fast it turns, in rad/s. (One sigma.) Our own estimator drifts by up
/// to 7 cm within 18 s on level ground, and its height by up to 16 cm on slopes.
const LOST: (f32, [f32; 3], f32) = (0.02, [0.01, 0.01, 0.006], 0.005);

/// Where a robot is, or where it believes that it is.
#[derive(Clone, Copy, Debug)]
pub(crate) struct At {
    pub(crate) place: Vector3<f32>,
    pub(crate) turn: UnitQuaternion<f32>,
}

/// What one robot sees with its eyes, and remembers. It never learns where it really is or what the ground is really like: it only has points, each with mistakes, and it puts them where it believes to be.
///
/// The map is the one that runs on a real robot, [`HeightMap`].
#[derive(Clone, Debug)]
pub(crate) struct Sight {
    map: Box<Map>,
    asks: Asks,
    /// Where it really was in the last step.
    was: At,
    /// Where it believes to be.
    believes: At,
    /// How far off it is all the time about where up is, how its eyes hang, and how it moves.
    tilt: UnitQuaternion<f32>,
    hangs: UnitQuaternion<f32>,
    drifts: (f32, Vector3<f32>, f32),
    /// By how much it is off about which way it looks, in rad.
    lost: f32,
    /// What it saw the last time, where it believed it to be.
    points: Vec<Vector3<f32>>,
    /// Which feet stood in the last step.
    stood: Vec<bool>,
    age: u32,
    rng: SmallRng,
}

impl Sight {
    pub(crate) fn new(asks: Asks, seed: u64) -> Self {
        let at = At {
            place: Vector3::zeros(),
            turn: UnitQuaternion::identity(),
        };
        Self {
            map: Box::new(HeightMap::new(Look {
                cell: 0.1,
                foot: 0.15,
                rough: 0.02,
                steep: 0.35,
                wander: [0.005, 0.02],
                unsure: 0.06,
            })),
            asks,
            was: at,
            believes: at,
            tilt: UnitQuaternion::identity(),
            hangs: UnitQuaternion::identity(),
            drifts: (0.0, Vector3::zeros(), 0.0),
            lost: 0.0,
            points: Vec::new(),
            stood: Vec::new(),
            age: 0,
            rng: SmallRng::seed_from_u64(seed),
        }
    }

    /// A number that is so large on average. (Normal distribution.)
    fn about(&mut self, size: f32) -> f32 {
        let x: f32 = StandardNormal.sample(&mut self.rng);
        size * x
    }

    /// A new try begins there. It forgets everything.
    pub(crate) fn begin(&mut self, at: At) {
        let mut wrong = |size: f32| Vector3::from_fn(|_, _| self.about(size));
        let [tilt, hangs] = [wrong(TILT), wrong(TILT)];
        self.tilt = UnitQuaternion::from_scaled_axis(Vector3::new(tilt.x, tilt.y, 0.0));
        self.hangs = UnitQuaternion::from_scaled_axis(hangs);
        let [x, y, z] = LOST.1.map(|size| self.about(size));
        self.drifts = (
            1.0 + self.about(LOST.0),
            Vector3::new(x, y, z),
            self.about(LOST.2),
        );
        self.was = at;
        self.believes = At {
            place: at.place,
            turn: self.tilt * at.turn,
        };
        let look = *self.map.look();
        *self.map = HeightMap::new(look);
        self.map.go(&at.place.xy(), 0.0);
        self.points.clear();
        self.stood.fill(false);
        (self.lost, self.age) = (0.0, 0);
    }

    /// A step later, it is there. `soles` are its feet: where the middle of each is, and whether it stands.
    pub(crate) fn step(
        &mut self,
        at: At,
        eyes: &[Eye],
        soles: &[(Vector3<f32>, bool)],
        ground: Option<&Ground>,
        seconds: f32,
    ) {
        // Where it believes to be now, from how it moved.
        let turn = |angle| UnitQuaternion::from_axis_angle(&Vector3::z_axis(), angle);
        let way = turn(self.lost) * (at.place - self.was.place);
        self.believes.place += way * self.drifts.0 + self.drifts.1 * seconds;
        self.lost += self.drifts.2 * seconds;
        self.believes.turn = turn(self.lost) * self.tilt * at.turn;
        self.was = at;
        self.map.go(&self.believes.place.xy(), seconds);
        self.age += 1;

        // It knows where its feet are below it, and what stands on the ground is where that is.
        let feet = soles.iter().map(|(sole, _)| {
            self.believes.place + self.believes.turn * (at.turn.inverse() * (sole - at.place))
        });
        let feet: Vec<_> = feet.collect();
        self.stood.resize(feet.len(), false);
        if self.age == EVERY {
            // At first, it only knows what it stands on. That probably goes on.
            self.map.guess(&feet, 1.2, 0.04);
        }
        for ((foot, (_, stands)), stood) in feet.iter().zip(soles).zip(&mut self.stood) {
            if *stands && !*stood && self.age > EVERY {
                self.map.feel(&[*foot], 0.01);
            }
            *stood = *stands;
        }
        if self.age.is_multiple_of(EVERY) {
            // What it saw the last time only comes now.
            for point in core::mem::take(&mut self.points) {
                let away = (point - self.believes.place).xy().norm();
                self.map.see(&point, 0.015 + 0.01 * away);
            }
            for eye in eyes {
                self.look(at, eye, ground);
            }
        }
    }

    /// Casts some rays, and keeps where it believes that they ended.
    fn look(&mut self, at: At, eye: &Eye, ground: Option<&Ground>) {
        let start = at.place + at.turn * eye.at.place;
        let (really, believed) = (
            at.turn * self.hangs * eye.at.turn,
            self.believes.turn * eye.at.turn,
        );
        let from = self.believes.place + self.believes.turn * eye.at.place;
        let [near, most] = eye.far();
        for _ in 0..eye.rays() {
            let Some(ray) = eye.ray(&mut self.rng) else {
                continue;
            };
            let Some(far) = hits(ground, &start, &(really * ray), most) else {
                continue;
            };
            if far < near {
                continue;
            }
            let noise = eye.noise(far);
            let far = far + self.about(noise.0);
            let ray = ray + Vector3::from_fn(|_, _| self.about(noise.1));
            self.points.push(from + believed * ray * far);
        }
    }

    /// How high the ground is around it as it remembers that, compared with where it would be if the robot just stood with its base so `high`. 0 where it knows nothing.
    pub(crate) fn sees(&self, high: f32, out: &mut Vec<f32>) {
        let At { place, .. } = self.believes;
        out.extend(self.asks.places(&self.believes).map(|at| {
            let height = self.map.height(&at);
            height.map_or(0.0, |(height, _)| height - (place.z - high))
        }));
    }

    /// How much the ground around it goes up and down in what it sees, in m. `high` is as for [`Self::sees`].
    pub(crate) fn rough(&self, high: f32) -> f32 {
        let mut seen = Vec::with_capacity(self.asks.count());
        // Where it knows nothing, it expects the ground below its feet.
        self.sees(high, &mut seen);
        let ends = seen
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(*x), b.max(*x)));
        ends.1 - ends.0
    }
}

/// How far a ray goes until it hits the ground, in m. Nothing if that is too far away.
fn hits(
    ground: Option<&Ground>,
    from: &Vector3<f32>,
    ray: &Vector3<f32>,
    most: f32,
) -> Option<f32> {
    let Some(ground) = ground else {
        let far = (ray.z < 0.0).then(|| -from.z / ray.z);
        return far.filter(|far| *far < most);
    };
    let above = |far: f32| {
        let point = from + ray * far;
        point.z - ground.at([point.x, point.y])
    };
    // The higher it still is, the further it can go without jumping over something.
    let (mut before, mut far) = (0.0, 0.0);
    loop {
        let high = above(far);
        if high <= 0.0 {
            break;
        }
        before = far;
        far += (0.6 * high).max(0.02);
        if far > most {
            return None;
        }
    }
    for _ in 0..5 {
        let middle = 0.5 * (before + far);
        if above(middle) > 0.0 {
            before = middle;
        } else {
            far = middle;
        }
    }
    Some(far)
}

/// How something is turned, from the rows of its matrix.
pub(crate) fn turned(rows: &[f32]) -> UnitQuaternion<f32> {
    UnitQuaternion::from_matrix(&Matrix3::from_row_slice(rows))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Kind;

    /// The one of a G1, above its pelvis.
    fn lidar() -> [Eye; 1] {
        let at = At {
            place: Vector3::new(-0.004, 0.0, 0.472),
            turn: UnitQuaternion::from_euler_angles(PI, 0.051, 0.0),
        };
        [Eye {
            sort: Sort::Mid360,
            at,
        }]
    }

    /// The lidar and the cameras of an `ANYmal`, as in `ua_legs::anymal::eyes`.
    fn anymal() -> Vec<Eye> {
        let eye = |sort, [x, y, z]: [f32; 3], down: f32, left: f32| Eye {
            sort,
            at: At {
                place: Vector3::new(x, y, z),
                turn: UnitQuaternion::from_euler_angles(0.0, down, left),
            },
        };
        let (half, quarter) = (PI, 0.5 * PI);
        vec![
            eye(Sort::Puck, [-0.31, 0.0, 0.1585], 0.0, half),
            eye(Sort::Depth, [0.368, -0.025, -0.06], 1.047, 0.0),
            eye(Sort::Depth, [0.399, -0.025, -0.02], 0.262, 0.0),
            eye(Sort::Depth, [-0.368, 0.025, -0.06], 1.047, half),
            eye(Sort::Depth, [-0.399, 0.025, -0.02], 0.262, half),
            eye(Sort::Depth, [-0.025, 0.092, 0.012], 0.733, quarter),
            eye(Sort::Depth, [0.025, -0.092, 0.012], 0.733, -quarter),
        ]
    }

    /// A robot goes ahead over rough ground for some s. How far off what it sees is from the ground as it is, in m (root mean square), and how much the ground itself goes up and down there. Its base is usually so high.
    fn walks(usual: f32, eyes: &[Eye], asks: Asks, kind: Kind, hard: f32, seed: u64) -> (f32, f32) {
        let ground = Ground::only(kind, hard, seed);
        let [x, y] = ground.middle([3, 3]);
        let mut sight = Sight::new(asks, seed);
        let at = |time: f32| {
            let place = Vector2::new(x + 0.7 * time, y);
            At {
                place: place.push(usual + ground.at([place.x, place.y])),
                turn: UnitQuaternion::from_euler_angles(0.0, 0.05 * (8.0 * time).sin(), 0.0),
            }
        };
        sight.begin(at(0.0));
        let (mut off, mut rough, mut count) = (0.0, 0.0, 0.0);
        for k in 1..400_u16 {
            let now = at(0.02 * f32::from(k));
            let soles = [0.12, -0.12].map(|y| {
                let sole = now.place.xy() + Vector2::new(0.0, y);
                let stands = (k / 20 + u16::from(y > 0.0)).is_multiple_of(2);
                (sole.push(ground.at([sole.x, sole.y])), stands)
            });
            sight.step(now, eyes, &soles, Some(&ground), 0.02);
            if k > 150 {
                let mut seen = Vec::new();
                sight.sees(usual, &mut seen);
                for (seen, place) in seen.iter().zip(asks.places(&now)) {
                    let right = ground.at([place.x, place.y]) - (now.place.z - usual);
                    off += (seen - right).powi(2);
                    rough += right.powi(2);
                    count += 1.0;
                }
            }
        }
        ((off / count).sqrt(), (rough / count).sqrt())
    }

    #[test]
    fn an_anymal_needs_its_cameras_and_not_its_lidar() {
        // How far off it is, compared with how much the ground goes up and down.
        let off = |eyes: &[Eye], kind| {
            let found = [1, 2, 3, 4].map(|seed| walks(0.57, eyes, Asks::FOUR, kind, 1.0, seed));
            let [off, rough] = [0, 1].map(|k| found.iter().map(|x| [x.0, x.1][k]).sum::<f32>());
            off / rough
        };
        let all = anymal();
        for kind in Kind::ALL {
            // The lidar does not look down far enough, and its own trunk hides what is ahead. That is as if it had no eyes: what it does not know, it takes for level.
            assert!(off(&all[..1], kind) > 0.9, "{kind:?}");
            assert!(off(&all[1..], kind) < 0.33, "{kind:?}");
            assert!(off(&all, kind) < 0.33, "{kind:?}");
        }
    }

    #[test]
    fn it_remembers_the_ground_about_as_it_is() {
        for kind in Kind::ALL {
            let all = [1, 2, 3, 4].map(|seed| walks(0.75, &lidar(), Asks::TWO, kind, 1.0, seed));
            let [off, rough] = [0, 1].map(|k| {
                let sum: f32 = all.iter().map(|all| [all.0, all.1][k]).sum();
                sum / all.len() as f32
            });
            assert!(off < 0.45 * rough && off < 0.025, "{kind:?}: {off} {rough}");
        }
    }

    #[test]
    fn nobody_tells_it_where_it_is() {
        // It believes to be somewhere else, higher up, and that it looks another way. Everything that it sees has to be the same: if it knew anything about where it really is, that would not fit any more.
        let ground = Ground::only(Kind::Stones, 1.0, 1);
        let [x, y] = ground.middle([3, 3]);
        let seen = |is_wrong: bool| {
            let mut sight = Sight::new(Asks::TWO, 5);
            let at = |k: u16| At {
                place: Vector3::new(x + 0.014 * f32::from(k), y, 0.75),
                turn: UnitQuaternion::identity(),
            };
            sight.begin(at(0));
            if is_wrong {
                // A quarter to the left, so that the cells of its map are in the same places.
                sight.lost = 0.25 * TAU;
                sight.believes.place += Vector3::new(5.0, -3.0, 1.0);
            }
            for k in 1..=300 {
                let feet = [0.1, -0.1].map(|y| {
                    let sole = at(k).place + Vector3::new(0.0, y, 0.0);
                    let stands = (k / 20 + u16::from(y > 0.0)).is_multiple_of(2);
                    (sole.xy().push(ground.at([sole.x, sole.y])), stands)
                });
                sight.step(at(k), &lidar(), &feet, Some(&ground), 0.02);
            }
            let mut seen = Vec::new();
            sight.sees(0.75, &mut seen);
            seen
        };
        let (right, wrong) = (seen(false), seen(true));
        let off = right.iter().zip(&wrong).map(|(a, b)| (a - b).powi(2));
        let off = (off.sum::<f32>() / right.len() as f32).sqrt();
        assert!(off < 0.015, "{off}\n{right:?}\n{wrong:?}");
        // There is something to see.
        assert!(right.iter().any(|x| x.abs() > 0.03), "{right:?}");
    }

    #[test]
    fn it_gets_lost_slowly() {
        // After 20 s and 14 m: how far off it is ahead or to the side, up or down, and about which way it looks. On average (root mean square) over many tries.
        let mut off = [0.0; 3];
        let mut sight = Sight::new(Asks::TWO, 1);
        for _ in 0..50 {
            let at = |k: u16| At {
                place: Vector3::new(0.014 * f32::from(k), 0.0, 0.75),
                turn: UnitQuaternion::identity(),
            };
            sight.begin(at(0));
            for k in 1..=1000 {
                let feet = [(at(k).place - Vector3::z() * 0.75, false); 2];
                sight.step(at(k), &lidar(), &feet, None, 0.02);
            }
            let away = sight.believes.place - at(1000).place;
            let looks = sight.believes.turn * Vector3::x();
            for (off, x) in off.iter_mut().zip([away.xy().norm(), away.z, looks.y]) {
                *off += x * x / 50.0;
            }
        }
        let [place, high, looks] = off.map(f32::sqrt);
        assert!((0.3..1.5).contains(&place), "{place}");
        assert!((0.06..0.25).contains(&high), "{high}");
        assert!((0.05..0.2).contains(&looks), "{looks}");
    }

    #[test]
    fn rays_end_on_the_ground() {
        let ground = Ground::only(Kind::Stones, 1.0, 1);
        let [x, y] = ground.middle([3, 3]);
        let eye = Vector3::new(x, y, 1.2);
        for k in 0..50_u8 {
            let around = 0.13 * f32::from(k);
            let ray = Vector3::new(0.8 * around.cos(), 0.8 * around.sin(), -0.6);
            let far = hits(Some(&ground), &eye, &ray, 4.0).unwrap();
            let end = eye + ray * far;
            assert!((end.z - ground.at([end.x, end.y])).abs() < 2e-3, "{end}");
            // And on level ground, where anybody can work it out.
            assert!((hits(None, &eye, &ray, 4.0).unwrap() - 2.0).abs() < 1e-6);
        }
        assert!(hits(Some(&ground), &eye, &Vector3::x(), 4.0).is_none());
    }
}
