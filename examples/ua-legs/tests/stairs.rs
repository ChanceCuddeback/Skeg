//! Robots on stairs that somebody told them about: a [`Planner`](skeg_body::steps::Planner) chooses each foothold.

mod floor;

use floor::{FIRM, Ground, STEP, World};
use skeg::{
    Elapsed,
    nalgebra::{Vector2, Vector3},
};
use skeg_body::{
    Aim, Effort, Floating, Foot, Seen, Spot, State, Terrain, Walk, Wish,
    steps::{EDGES, Edge, Region},
};
use ua_legs::{choose::Chooser, four_legs, g1};

/// What the robot knows about the ground: all of it, but as a whole, it is so many m too high.
struct Map {
    ground: Ground,
    off: f32,
}

impl Terrain<f32> for Map {
    fn spot(&self, place: &Vector2<f32>) -> Option<Spot<f32>> {
        let Spot { height, up } = self.ground.spot(place)?;
        Some(Spot {
            height: height + self.off,
            up,
        })
    }

    fn regions(&self, place: &Vector2<f32>, within: f32, tell: &mut dyn FnMut(Region<f32>)) {
        let [rise, deep] = self.ground.stairs.map(|x| x as f32);
        for stair in 0_i8..=20 {
            let from = 0.4 + deep * (f32::from(stair) - 1.0);
            // The floor before them is longer.
            let ends = [if stair == 0 { -5.0 } else { from }, from + deep];
            let mut edges = [None; EDGES];
            edges[0] = Some(Edge {
                way: Vector2::x(),
                most: ends[1],
            });
            edges[1] = Some(Edge {
                way: -Vector2::x(),
                most: -ends[0],
            });
            let region = Region {
                edges,
                at: Vector3::new(from, 0.0, rise * f32::from(stair) + self.off),
                up: Vector3::z(),
            };
            if region.beyond(place) <= within {
                tell(region);
            }
        }
    }
}

/// How far it gets in so many s, or when it falls.
fn climbs<const N: usize, const F: usize>(
    (robot, feet, start): (Floating<f64, N>, [Foot<f64>; F], State<f64, N>),
    mut walk: Walk<f32, N, F>,
    effort: impl Fn(&State<f32, N>, &Aim<f32, N, F>) -> Option<Effort<f32, N, F>>,
    (stairs, off): ([f64; 2], f32),
    mut chooser: Option<Chooser>,
    seconds: f64,
) -> Result<f64, f64> {
    let ground = Ground { stairs, ..FIRM };
    let map = Map { ground, off };
    let mut world = World::on(ground, robot, feet, start);
    for k in 0..(seconds / STEP) as usize {
        let time = k as f64 * STEP;
        let seen = Seen {
            state: world.state.cast::<f32>(),
            touching: world.touching(),
            wish: Wish {
                moving: Vector2::new(if time < 0.3 { 0.0 } else { 0.4 }, 0.0),
                turning: 0.0,
            },
        };
        let time_step = Elapsed::seconds(STEP as f32);
        let aim = match &mut chooser {
            Some(chooser) => walk.step_by(&seen, &map, chooser, time_step),
            None => walk.step_on(&seen, &map, time_step),
        };
        let effort = effort(&seen.state, &aim.unwrap()).unwrap();
        world.step(&effort.torques, &Vector3::zeros());
        let pose = &world.state.pose;
        let above = pose.place.z - ground.height(pose.place.x);
        if above < 0.6 * start.pose.place.z || (pose.turn * Vector3::z()).z < 0.8 {
            return Err(time);
        }
    }
    Ok(world.state.pose.place.x)
}

fn humanoid(stairs: ([f64; 2], f32), planner: &str) -> Result<f64, f64> {
    humanoid_from(0.0, stairs, planner)
}

/// It starts so many m further back, so it gets to the stairs with another part of its step.
fn humanoid_from(back: f64, stairs: ([f64; 2], f32), planner: &str) -> Result<f64, f64> {
    let (control, limbs) = (g1::control(0.4), g1::limbs());
    let mut start = g1::standing();
    start.pose.place.x -= back;
    climbs(
        (g1::robot(), g1::feet(1.0), start),
        g1::walk(),
        |state, aim| g1::effort_climb(&control, &limbs, state, aim),
        stairs,
        Chooser::new(planner),
        6.0,
    )
}

fn on_four_legs(stairs: ([f64; 2], f32), planner: &str) -> Result<f64, f64> {
    let control = four_legs::control(0.4);
    climbs(
        (
            four_legs::robot(),
            four_legs::feet(1.0),
            four_legs::standing(),
        ),
        four_legs::walk(),
        |state, aim| control.step(state, aim),
        stairs,
        Chooser::new(planner),
        6.0,
    )
}

/// The map may be off as a whole. Only differences matter.
#[test]
fn a_humanoid_goes_up_and_down_stairs() {
    for (rise, off) in [(0.05, 0.0), (-0.05, 0.05), (0.1, 0.05), (0.1, 0.0)] {
        let far = humanoid(([rise, 0.3], off), "exact");
        println!("{rise} m: {far:.2?} m, or the time when it fell");
        // That is at least 5 stairs.
        assert!(far.is_ok_and(|far| far > 1.8), "{rise}: {far:?}");
    }
    // Without a choice, its feet land on edges.
    assert!(humanoid(([0.1, 0.3], 0.0), "none").is_err());
}

/// If it also had to keep still in pitch, it would fall on most of these. If it did not care at all how it turns, too.
#[test]
fn a_humanoid_goes_up_high_stairs_from_anywhere() {
    for back in [0.07, 0.14, 0.21] {
        let far = humanoid_from(back, ([0.13, 0.3], 0.0), "exact");
        println!("from {back} m: {far:.2?} m, or the time when it fell");
        assert!(far.is_ok_and(|far| far > 1.8), "{back}: {far:?}");
    }
}

/// Two feet land at the same time there, and each needs a stair. (On these stairs, it also gets up without a planner, but on shorter ones, that helps.)
#[test]
fn four_legs_go_up_stairs() {
    for off in [0.0, 0.05] {
        let far = on_four_legs(([0.1, 0.3], off), "exact");
        println!("{far:.2?} m, or the time when it fell");
        assert!(far.is_ok_and(|far| far > 1.6), "{far:?}");
    }
}

/// If there is only one floor, a planner changes little.
#[test]
fn a_floor_is_a_floor() {
    for name in Chooser::NAMES {
        // The grid is for the next step only, and too coarse for a trot.
        let far = [humanoid(([0.0, 40.0], 0.0), name)]
            .into_iter()
            .chain((name != "grid").then(|| on_four_legs(([0.0, 40.0], 0.0), name)));
        for far in far {
            println!("{name}: {far:.2?} m");
            assert!(far.is_ok_and(|far| far > 1.7 && far < 3.0));
        }
    }
}
