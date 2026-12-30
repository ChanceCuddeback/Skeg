//! A robot that sees: its eyes and its feet fill a [`HeightMap`](skeg_body::HeightMap).

use std::collections::VecDeque;

use anyhow::{Context, ensure};
use skeg::nalgebra::{Matrix, Vector2, Vector3};
use skeg_body::{
    Floating, Foot, Limb, Pose, Spot, State, Terrain,
    steps::{Pieces, Region},
};

use crate::eye::{Eye, Map};

/// How long somebody may take to tell what an eye saw, in s.
const LONGEST: f32 = 0.5;
/// How long a foot has to stand before it tells the height of the ground, in s.
const SETTLED: f32 = 0.1;
/// How far off a corner of a foot may be, in m, as the robot knows its own legs.
const FOOT: f32 = 0.01;
/// How often it looks for flat pieces in its map, in s, and how far around itself, in m.
const EACH: f32 = 0.1;
const AROUND: f32 = 1.0;
/// It believes that the floor goes on as below its soles so far around itself when it begins, in m, and how far off that may be.
const FLOOR: [f32; 2] = [0.6, 0.04];
/// What is that close to a part of itself is itself, in m. A picture comes from a moment that it only knows roughly.
const SELF: f32 = 0.03;
/// A point of the ground has so many others in the same picture that are no further away than this, as a part of how far the eye is. One that is alone is somewhere in the air: near edges, cameras mix what is near and
/// far.
const OTHERS: usize = 3;
const TOGETHER: f32 = 0.15;

/// Keeps a map of the ground while a robot walks, from its eyes and its feet.
#[derive(Clone, Debug)]
pub struct Watch<const N: usize, const F: usize> {
    robot: Floating<f32, N>,
    feet: [Foot<f32>; F],
    /// Of the balls that are its feet, or 0.
    radius: f32,
    eyes: Vec<Eye<f32>>,
    /// When, where each eye was, and where its own parts were.
    past: VecDeque<(f32, Vec<Pose<f32>>, Vec<Part>)>,
    /// Its own shape.
    shape: Vec<Limb<f32>>,
    /// Since when each foot stands, and whether it already said how high the ground is.
    since: [Option<(f32, bool)>; F],
    /// Whether its feet may correct the map.
    feels: bool,
    now: Option<f32>,
    /// How high its standing feet are, as it believes.
    stands: f32,
    /// What it knows about the ground.
    pub map: Map,
    /// The flat pieces of that, and when it looked for them.
    pieces: Pieces<f32, 16>,
    looked: f32,
    /// Whether it already believed in a floor.
    guessed: bool,
    /// What the camera saw lately and when, if somebody wants to know.
    points: Option<VecDeque<(f32, Vector3<f32>)>>,
}

/// Where a part of the robot is in the room.
#[derive(Clone, Copy, Debug)]
struct Part {
    ends: [Vector3<f32>; 2],
    radius: f32,
}

impl Part {
    /// Whether a place is not further away from it than `near`.
    fn is_at(&self, place: &Vector3<f32>, near: f32) -> bool {
        let [from, to] = self.ends;
        let (line, away) = (to - from, place - from);
        let part = away.dot(&line) / line.norm_squared().max(1e-9);
        (away - line * part.clamp(0.0, 1.0)).norm() < self.radius + near
    }
}

impl<const N: usize, const F: usize> Watch<N, F> {
    /// `radius` is that of feet that are balls, or 0. If it does not feel, only its eyes fill the map.
    pub fn new(
        robot: &Floating<f64, N>,
        feet: [Foot<f32>; F],
        radius: f32,
        eyes: &[Eye<f64>],
        shape: &[Limb<f64>],
        map: Map,
        feels: bool,
    ) -> Self {
        Self {
            robot: robot.cast(),
            feet,
            radius,
            eyes: eyes.iter().map(Eye::cast).collect(),
            past: VecDeque::new(),
            shape: shape
                .iter()
                .map(|limb| Limb {
                    link: limb.link,
                    ends: limb.ends.map(Matrix::cast),
                    radius: limb.radius as f32,
                })
                .collect(),
            since: [None; F],
            feels,
            now: None,
            stands: 0.0,
            map,
            pieces: Pieces::default(),
            looked: f32::NEG_INFINITY,
            guessed: false,
            points: None,
        }
    }

    /// From now on, it remembers for a while where in the room its camera saw something, and not only how high the ground is.
    pub fn keeps_points(&mut self) {
        self.points.get_or_insert_default();
    }

    /// What its camera saw within the last 0.5 s, in the room: when, and where. Without its own body and without single points in the air.
    pub fn points(&self) -> impl Iterator<Item = &(f32, Vector3<f32>)> {
        self.points.iter().flatten()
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
        let parts = self.shape.iter().map(|limb| Part {
            ends: limb
                .ends
                .map(|end| self.robot.point(state, limb.link, &end)),
            radius: limb.radius,
        });
        self.past.push_back((now, places, parts.collect()));
        while self
            .past
            .front()
            .is_some_and(|(then, ..)| now - then > LONGEST)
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
            if !self.guessed {
                self.guessed = true;
                let sole: Vec<_> = (0..F).filter(|f| standing[*f]).map(|f| points[f]).collect();
                self.map.guess(&sole, FLOOR[0], FLOOR[1]);
            }
        }
        if now - self.looked >= EACH {
            self.looked = now;
            let around = state.pose.place.xy();
            self.pieces.look(&self.map, &around, AROUND);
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
        let Some((eye, (_, poses, parts))) = self.eyes.get(which).zip(closest) else {
            return;
        };
        let pose = poses[which];
        // What is above its head is no ground, and neither are its own legs.
        let ground: Vec<_> = points
            .map(|point| pose.turn * point)
            .filter(|away| {
                let place = pose.place + away;
                let noise = 3.0 * (eye.noise[0] + eye.noise[1] * away.norm_squared());
                away.z < 0.0 && !parts.iter().any(|part| part.is_at(&place, SELF + noise))
            })
            .collect();
        if let Some(points) = &mut self.points {
            while points
                .front()
                .is_some_and(|(then, _)| when - then > LONGEST)
            {
                points.pop_front();
            }
        }
        for away in &ground {
            let near = TOGETHER * away.norm();
            let others = ground.iter().filter(|other| (*other - away).norm() < near);
            // It is one of them itself.
            if others.take(OTHERS + 1).count() > OTHERS {
                self.map.see(&(pose.place + away), eye.doubt(away));
                // The lidar is too far off for shapes.
                if let Some(points) = self.points.as_mut().filter(|_| which == 1) {
                    points.push_back((when, pose.place + away));
                }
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

/// The map, but with heights as those of the points of its feet. For balls, that is their middle.
impl<const N: usize, const F: usize> Terrain<f32> for Watch<N, F> {
    fn spot(&self, place: &Vector2<f32>) -> Option<Spot<f32>> {
        let mut spot = self.map.spot(place)?;
        spot.height += self.radius;
        Some(spot)
    }

    fn safe(&self, place: &Vector2<f32>, within: f32) -> Option<Vector2<f32>> {
        self.map.safe(place, within)
    }

    fn regions(&self, place: &Vector2<f32>, within: f32, tell: &mut dyn FnMut(Region<f32>)) {
        self.pieces.regions(place, within, &mut |mut region| {
            region.at.z += self.radius;
            tell(region);
        });
    }
}
