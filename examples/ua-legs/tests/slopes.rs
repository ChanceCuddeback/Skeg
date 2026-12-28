//! `Walk` on ground that somebody told it about: slopes, an edge, and shoves, with one step or three planned at a time.

mod floor;

use core::f64::consts::PI;

use floor::{FIRM, Ground, STEP, World};
use skeg::{
    Elapsed,
    nalgebra::{Vector2, Vector3},
};
use skeg_body::{Aim, Effort, Floating, Foot, Seen, Spot, State, Terrain, Walk, Wish};
use ua_legs::{four_legs, g1};

/// Where somebody wants it to go at a time, in s, and who pushes it with how many N then.
type Story = fn(f64) -> (Wish<f32>, f64);

const fn wish(ahead: f32, left: f32, turning: f32) -> Wish<f32> {
    Wish {
        moving: Vector2::new(ahead, left),
        turning,
    }
}

/// Ahead onto the slope, and then round in a curve, so that each leg is once above the others and once below. That is the hardest part.
fn round(time: f64) -> (Wish<f32>, f64) {
    let wish = match time {
        t if t < 0.3 => wish(0.0, 0.0, 0.0),
        t if t < 4.0 => wish(0.4, 0.0, 0.0),
        _ => wish(0.3, 0.0, 0.4),
    };
    (wish, 0.0)
}

fn sideways(time: f64) -> (Wish<f32>, f64) {
    let wish = match time {
        t if t < 0.3 => wish(0.0, 0.0, 0.0),
        t if t < 4.0 => wish(0.4, 0.0, 0.0),
        _ => wish(0.0, 0.15, 0.0),
    };
    (wish, 0.0)
}

fn ahead(time: f64) -> (Wish<f32>, f64) {
    (wish(if time < 0.3 { 0.0 } else { 0.3 }, 0.0, 0.0), 0.0)
}

fn shoved(time: f64) -> (Wish<f32>, f64) {
    let push = if (3.0..3.1).contains(&time) {
        300.0
    } else {
        0.0
    };
    (ahead(time).0, push)
}

/// What the robot knows about the ground: all of it, but as a whole, it is 5 cm too high. Only differences should matter.
struct Map(Ground);

impl Terrain<f32> for Map {
    fn spot(&self, place: &Vector2<f32>) -> Option<Spot<f32>> {
        let Spot { height, up } = self.0.spot(place)?;
        Some(Spot {
            height: height + 0.05,
            up,
        })
    }
}

/// Where it is after so many s, or when it fell. Somebody pushes it in the direction `towards`, in rad.
fn goes<const N: usize, const F: usize>(
    (robot, feet, start): (Floating<f64, N>, [Foot<f64>; F], State<f64, N>),
    mut walk: Walk<f32, N, F>,
    effort: impl Fn(&State<f32, N>, &Aim<f32, N, F>) -> Option<Effort<f32, N, F>>,
    ground: Ground,
    story: Story,
    towards: f64,
    seconds: f64,
) -> Result<Vector3<f64>, f64> {
    let mut world = World::on(ground, robot, feet, start);
    for k in 0..(seconds / STEP) as usize {
        let time = k as f64 * STEP;
        let (wish, push) = story(time);
        let seen = Seen {
            state: world.state.cast::<f32>(),
            touching: world.touching(),
            wish,
        };
        let aim = walk
            .step_on(&seen, &Map(ground), Elapsed::seconds(STEP as f32))
            .unwrap();
        let effort = effort(&seen.state, &aim).unwrap();
        let push = Vector3::new(towards.cos(), towards.sin(), 0.0) * push;
        world.step(&effort.torques, &push);
        let pose = &world.state.pose;
        let above = pose.place.z - ground.height(pose.place.x);
        if above < 0.75 * start.pose.place.z || (pose.turn * Vector3::z()).z < 0.8 {
            return Err(time);
        }
    }
    Ok(world.state.pose.place)
}

fn humanoid(
    plans: bool,
    ground: Ground,
    story: Story,
    towards: f64,
    seconds: f64,
) -> Result<Vector3<f64>, f64> {
    let (control, limbs) = (g1::control(0.5), g1::limbs());
    let walk = if plans {
        g1::walk().with_plan()
    } else {
        g1::walk()
    };
    goes(
        (g1::robot(), g1::feet(1.0), g1::standing()),
        walk,
        |state, aim| g1::effort(&control, &limbs, state, aim),
        ground,
        story,
        towards,
        seconds,
    )
}

fn legs(plans: bool, ground: Ground, story: Story, seconds: f64) -> Result<Vector3<f64>, f64> {
    let control = four_legs::control(0.5);
    let walk = if plans {
        four_legs::walk().with_plan()
    } else {
        four_legs::walk()
    };
    goes(
        (
            four_legs::robot(),
            four_legs::feet(1.0),
            four_legs::standing(),
        ),
        walk,
        |state, aim| control.step(state, aim),
        ground,
        story,
        0.0,
        seconds,
    )
}

/// It goes the same way as on level ground, as seen from above.
#[test]
fn slopes_do_not_lead_a_humanoid_astray() {
    for plans in [false, true] {
        let level = humanoid(plans, FIRM, round, 0.0, 10.0).unwrap();
        for slope in [10.0, -10.0] {
            let place = humanoid(plans, Ground { slope, ..FIRM }, round, 0.0, 10.0);
            println!("plans: {plans}, {slope}°: {place:.2?} instead of {level:.2?}");
            assert!((place.unwrap() - level).xy().norm() < 0.45);
        }
    }
    for slope in [10.0, -10.0] {
        let level = humanoid(true, FIRM, sideways, 0.0, 8.0).unwrap();
        let place = humanoid(true, Ground { slope, ..FIRM }, sideways, 0.0, 8.0);
        println!("sideways, {slope}°: {place:.2?} instead of {level:.2?}");
        assert!((place.unwrap() - level).xy().norm() < 0.2);
    }
}

#[test]
fn slopes_do_not_lead_a_trot_astray() {
    for plans in [false, true] {
        let level = legs(plans, FIRM, round, 10.0).unwrap();
        for slope in [15.0, -15.0] {
            let place = legs(plans, Ground { slope, ..FIRM }, round, 10.0);
            println!("plans: {plans}, {slope}°: {place:.2?} instead of {level:.2?}");
            assert!((place.unwrap() - level).xy().norm() < 0.45);
        }
    }
}

/// The feet go up before they go over the edge, and do not come down before it.
#[test]
fn a_humanoid_goes_up_and_down_an_edge() {
    for rise in [0.06, -0.1] {
        let ground = Ground {
            stairs: [rise, 10.0],
            ..FIRM
        };
        let place = humanoid(true, ground, ahead, 0.0, 6.0);
        println!("{rise} m: {place:.2?}");
        assert!((place.unwrap().x - 1.7).abs() < 0.15);
    }
}

/// How it falls after a hard shove is chaotic, so only how often it does means something. With one step at a time, it is still up after 10 of these 16.
#[test]
fn a_humanoid_that_plans_catches_itself() {
    let mut good = 0;
    for i in 0..16 {
        let towards = f64::from(i) * PI / 8.0;
        let place = humanoid(true, FIRM, shoved, towards, 5.0);
        println!("pushed towards {towards:.2} rad: {place:.2?}");
        good += u32::from(place.is_ok());
    }
    assert!(good >= 12, "{good} of 16");
}
