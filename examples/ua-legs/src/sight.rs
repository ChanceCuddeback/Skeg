//! Eyes for robots with legs: a lidar and a depth camera that fill a [`HeightMap`].

use std::collections::VecDeque;

use anyhow::{Context, ensure};
use skeg::{
    nalgebra::{Matrix3, UnitQuaternion, Vector2, Vector3},
    real::Real,
};
use skeg_body::{Floating, Foot, HeightMap, Pose, State, Terrain};

/// 64 cells of 4 cm: 1.28 m to each side.
pub type Map = HeightMap<f32, 64>;

/// How long somebody may take to tell what an eye saw, in s.
const LONGEST: f32 = 0.5;
/// How long a foot has to stand before it tells the height of the ground, in s.
const SETTLED: f32 = 0.1;
/// How far off a corner of a foot may be, in m, as the robot knows its own legs.
const FOOT: f32 = 0.01;
/// How far off the robot may be about what is up, together with how somebody mounted the eye, in rad.
const TILT: f32 = 0.01;

/// Something that sees how far away the ground is.
#[derive(Clone, Copy, Debug)]
pub struct Eye<S: Real> {
    /// The link that carries it, or `None` for the base.
    pub link: Option<usize>,
    /// Where it is on that link. It looks along its x axis, and z is up for it.
    pub pose: Pose<S>,
    /// How far off a distance may be, in m (one sigma), and how much more for the square of the distance, in 1/m.
    pub noise: [S; 2],
}

impl Eye<f64> {
    fn cast(&self) -> Eye<f32> {
        Eye {
            link: self.link,
            pose: self.pose.cast(),
            noise: self.noise.map(|x| x as f32),
        }
    }
}

impl Eye<f32> {
    /// Where it is in the room.
    fn place<const N: usize>(&self, robot: &Floating<f32, N>, state: &State<f32, N>) -> Pose<f32> {
        let at = |point: Vector3<f32>| {
            robot.point(
                state,
                self.link,
                &(self.pose.place + self.pose.turn * point),
            )
        };
        let place = at(Vector3::zeros());
        let axes = [Vector3::x(), Vector3::y(), Vector3::z()].map(|axis| at(axis) - place);
        Pose {
            place,
            turn: UnitQuaternion::from_matrix(&Matrix3::from_columns(&axes)),
        }
    }

    /// How far off the height of a point may be that it sees so far `away`, in the axes of the room.
    fn doubt(&self, away: &Vector3<f32>) -> f32 {
        let far = away.norm().max(1e-3);
        let along = (self.noise[0] + self.noise[1] * far * far) * away.z / far;
        // If it looks a bit too far up, everything seems higher, the more the farther it is.
        along.hypot(TILT * away.xy().norm())
    }
}

/// Keeps a map of the ground while a robot walks, from its eyes and its feet.
#[derive(Clone, Debug)]
pub struct Watch<const N: usize, const F: usize> {
    robot: Floating<f32, N>,
    feet: [Foot<f32>; F],
    /// Of the balls that are its feet, or 0.
    radius: f32,
    eyes: Vec<Eye<f32>>,
    /// Where each eye was, and when.
    past: VecDeque<(f32, Vec<Pose<f32>>)>,
    /// Since when each foot stands, and whether it already said how high the ground is.
    since: [Option<(f32, bool)>; F],
    /// Whether its feet may correct the map.
    feels: bool,
    now: Option<f32>,
    /// How high its standing feet are, as it believes.
    stands: f32,
    /// What it knows about the ground.
    pub map: Map,
}

impl<const N: usize, const F: usize> Watch<N, F> {
    /// `radius` is that of feet that are balls, or 0. If it does not feel, only its eyes fill the map.
    pub fn new(
        robot: &Floating<f64, N>,
        feet: [Foot<f32>; F],
        radius: f32,
        eyes: &[Eye<f64>],
        map: Map,
        feels: bool,
    ) -> Self {
        Self {
            robot: robot.cast(),
            feet,
            radius,
            eyes: eyes.iter().map(Eye::cast).collect(),
            past: VecDeque::new(),
            since: [None; F],
            feels,
            now: None,
            stands: 0.0,
            map,
        }
    }

    /// The robot believes that it is there now, and that these feet stand. `None` if that makes no sense.
    pub fn step(&mut self, now: f32, state: &State<f32, N>, standing: &[bool; F]) -> Option<()> {
        let seconds = now - self.now.replace(now).unwrap_or(now);
        let is_fine = self.map.go(&state.pose.place.xy(), seconds);
        let places = self
            .eyes
            .iter()
            .map(|eye| eye.place(&self.robot, state))
            .collect();
        self.past.push_back((now, places));
        while self
            .past
            .front()
            .is_some_and(|(then, _)| now - then > LONGEST)
        {
            self.past.pop_front();
        }
        let points = self.feet.map(|foot| {
            let point = self.robot.point(state, foot.link, &foot.at);
            point - Vector3::z() * self.radius
        });
        let (mut sum, mut count) = (0.0, 0.0);
        for ((point, stands), since) in points.iter().zip(standing).zip(&mut self.since) {
            if *stands {
                since.get_or_insert((now, false));
                sum += point.z;
                count += 1.0;
            } else {
                *since = None;
            }
        }
        // All points of a link are one foot.
        for f in 0..F {
            let link = self.feet[f].link;
            let is_new = |since: &Option<(f32, bool)>| {
                since.is_some_and(|(then, said)| !said && now - then >= SETTLED)
            };
            if !self.feels || !is_new(&self.since[f]) {
                continue;
            }
            let its: Vec<_> = (0..F)
                .filter(|g| self.feet[*g].link == link && self.since[*g].is_some())
                .collect();
            let sole: Vec<_> = its.iter().map(|g| points[*g]).collect();
            self.map.feel(&sole, FOOT);
            for g in its {
                self.since[g] = self.since[g].map(|(then, _)| (then, true));
            }
        }
        if count > 0.0 {
            self.stands = sum / count;
        }
        is_fine.then_some(())
    }

    /// One of its eyes saw these points at that time, in its own axes. The map gets them from where the robot believes that the eye was.
    pub fn see(&mut self, which: usize, when: f32, points: impl Iterator<Item = Vector3<f32>>) {
        // The closest moment that it remembers.
        let closest = self
            .past
            .iter()
            .min_by(|a, b| (a.0 - when).abs().total_cmp(&(b.0 - when).abs()));
        let Some((eye, pose)) = self
            .eyes
            .get(which)
            .zip(closest.and_then(|(_, poses)| poses.get(which)))
        else {
            return;
        };
        for point in points {
            let away = pose.turn * point;
            // What is above its head is no ground.
            if away.z < 0.0 {
                self.map.see(&(pose.place + away), eye.doubt(&away));
            }
        }
    }

    /// Understands a line that is not about the next step, and says whether it was one.
    ///
    /// - `points <which eye> <when> <x y z>...` in the axes of that eye. No answer.
    /// - `ask <x y>...` where it is in the room, as the robot believes. The answer is `map`, how high the standing feet are, and for each place the height, the way that the ground pushes (3
    ///   numbers), how far off the cell there may be, and the closest place that is safe within 0.2 m (2 numbers). What it does not know is `NaN`.
    ///
    /// # Errors
    ///
    /// If a number is not a number, or if some are missing.
    pub fn listen(&mut self, line: &str) -> anyhow::Result<bool> {
        let mut words = line.split_whitespace();
        let what = words.next().unwrap_or_default();
        if what != "points" && what != "ask" {
            return Ok(false);
        }
        let numbers: Result<Vec<f32>, _> = words.map(str::parse).collect();
        let numbers = numbers.context("a number is not a number")?;
        if what == "points" {
            ensure!(numbers.len() % 3 == 2, "an eye, a time and points");
            let points = numbers[2..].chunks_exact(3);
            self.see(
                numbers[0] as usize,
                numbers[1],
                points.map(|x| Vector3::new(x[0], x[1], x[2])),
            );
            return Ok(true);
        }
        ensure!(numbers.len() % 2 == 0, "two numbers for each place");
        print!("map {:?}", self.stands);
        for place in numbers.chunks_exact(2) {
            let place = Vector2::new(place[0], place[1]);
            let [mut height, mut sigma] = [f32::NAN; 2];
            let mut up = Vector3::repeat(f32::NAN);
            if let Some(spot) = self.map.spot(&place) {
                (height, up) = (spot.height, spot.up);
            }
            if let Some((_, its)) = self.map.height(&place) {
                sigma = its;
            }
            let safe = self.map.safe(&place, 0.2);
            let safe = safe.unwrap_or_else(|| Vector2::repeat(f32::NAN));
            for x in [height, up.x, up.y, up.z, sigma, safe.x, safe.y] {
                print!(" {x:?}");
            }
        }
        println!();
        Ok(true)
    }
}
