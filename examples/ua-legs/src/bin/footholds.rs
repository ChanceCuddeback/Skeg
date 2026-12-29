//! Compares all planners for footholds on ground with stairs, gaps and stones, in seconds instead of hours.
//!
//! The robot here is only a point that falls over, at the end of a leg without mass. That leaves out all that a real robot has to do with its legs and arms, so a planner that works here may still fail with
//! `in_mujoco`, but one that fails here has no chance there. Everybody gets the same grounds and the same shoves.
//!
//! `cargo run --release -p ua-legs --bin footholds [grounds per kind]`

use std::time::Instant;

use skeg::nalgebra::{Vector2, Vector3};
use skeg_body::steps::{
    Choices, EDGES, Edge, Falling, PAIRS, PIECES, Pair, Planner, Region, STEPS, Situation,
};
use ua_legs::choose::Chooser;

/// How often it plans, in s.
const TICK: f32 = 0.02;
/// How long each walk is, in s.
const SECONDS: f32 = 12.0;
/// How long a step usually takes, and how short and long it can be, in s.
const STEP: [f32; 3] = [0.4, 0.2, 0.56];
/// How far the feet are from the middle, half of a foot, and how far that has to be inside of a piece of ground, in m.
const ASIDE: f32 = 0.12;
const FOOT: [f32; 2] = [0.085, 0.03];
const MARGIN: f32 = 0.01;
/// How far legs reach, in m.
const REACH: [f32; 2] = [0.4, 0.3];
/// If the point of rest is so far from the feet, no step can catch it, in m.
const LOST: f32 = 0.7;

/// Numbers that look random, but are the same each time (`SplitMix64`).
struct Dice(u64);

impl Dice {
    /// From 0 to 1.
    fn roll(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        #[expect(clippy::cast_precision_loss, reason = "a few digits are enough")]
        let part = ((x ^ (x >> 31)) >> 40) as f32 / (1_u32 << 24) as f32;
        part
    }

    fn between(&mut self, least: f32, most: f32) -> f32 {
        least + (most - least) * self.roll()
    }
}

/// A rectangle.
fn piece(x: [f32; 2], y: [f32; 2], height: f32) -> Region<f32> {
    let mut edges = [None; EDGES];
    let sides = [
        (Vector2::x(), x[1]),
        (-Vector2::x(), -x[0]),
        (Vector2::y(), y[1]),
        (-Vector2::y(), -y[0]),
    ];
    for (edge, (way, most)) in edges.iter_mut().zip(sides) {
        *edge = Some(Edge { way, most });
    }
    Region {
        edges,
        at: Vector3::new(x[0], y[0], height),
        up: Vector3::z(),
    }
}

const KINDS: [&str; 5] = ["level", "stairs", "short stairs", "gaps", "stones"];

/// Some ground, 9 m long, that begins with a floor where it stands.
fn ground(kind: &str, dice: &mut Dice) -> Vec<Region<f32>> {
    let wide = [-3.0, 3.0];
    let begins = dice.between(0.35, 0.65);
    let mut pieces = vec![piece([-3.0, begins], wide, 0.0)];
    let mut x = begins;
    let mut height = 0.0;
    while x < 9.0 {
        match kind {
            "level" => {
                pieces[0] = piece([-3.0, 20.0], wide, 0.0);
                break;
            }
            "stairs" | "short stairs" => {
                let deep = if kind == "stairs" { 0.3 } else { 0.24 };
                height += 0.1;
                pieces.push(piece([x, x + deep], wide, height));
                x += deep;
            }
            "gaps" => {
                x += dice.between(0.05, 0.3);
                let deep = dice.between(0.25, 0.6);
                pieces.push(piece([x, x + deep], wide, 0.0));
                x += deep;
            }
            _ => {
                // Stones in rows, and some are missing.
                for row in -4_i8..4 {
                    if dice.roll() < 0.8 {
                        let y = f32::from(row) * 0.32 + dice.between(0.0, 0.06);
                        let near = x + dice.between(0.0, 0.06);
                        pieces.push(piece([near, near + 0.26], [y, y + 0.26], 0.0));
                    }
                }
                x += 0.32;
            }
        }
    }
    pieces
}

/// How a planner did.
#[derive(Clone, Default)]
struct Score {
    walks: u32,
    fell: u32,
    /// How far it came, in m.
    far: f32,
    /// How much more the best plan that begins with the same step costs than the best of all, as a part of that.
    worse: Vec<f32>,
    micros: Vec<f32>,
    solved: Vec<f32>,
}

/// What the robot can choose from.
fn choices(pieces: &[Region<f32>], expected: &[Vector2<f32>; STEPS]) -> Choices<f32> {
    let corners = [1.0, -1.0].map(|x| [1.0, -1.0].map(|y| Vector2::new(FOOT[0] * x, FOOT[1] * y)));
    let points = corners.into_iter().flatten();
    let regions = expected.map(|place| {
        let mut close: Vec<(f32, Region<f32>)> = pieces
            .iter()
            .map(|region| region.for_foot(&points, 0.0, MARGIN))
            .map(|region| (region.beyond(&place), region))
            .collect();
        close.sort_by(|a, b| a.0.total_cmp(&b.0));
        core::array::from_fn::<_, PIECES, _>(|i| close.get(i).map(|(_, region)| *region))
    });
    Choices {
        regions,
        kept: None,
        switch: 0.01,
    }
}

/// Walks over some ground, and says how that went.
fn walk(pieces: &[Region<f32>], dice: &mut Dice, chooser: &mut Chooser, score: &mut Score) {
    let homes = [Vector2::new(0.0, ASIDE), Vector2::new(0.0, -ASIDE)];
    let pair = |other: usize, side: f32| Pair {
        other,
        side: Vector2::new(0.0, side),
        least: 0.14,
    };
    let mut pairs = [[None; PAIRS]; 2];
    pairs[0][0] = Some(pair(1, 1.0));
    pairs[1][0] = Some(pair(0, -1.0));
    let fall = Falling { rate: 3.8_f32 };
    let mut places = homes;
    let (mut center, mut speed) = (Vector2::new(0.0, -0.06), Vector2::zeros());
    let (mut group, mut since) = (0, 0.0);
    let mut kept: Option<Vector2<f32>> = None;
    let mut next_shove = dice.between(1.0, 3.0);
    let moving = Vector2::new(dice.between(0.3, 0.7), 0.0);
    score.walks += 1;
    let mut time = 0.0;
    while time < SECONDS && center.x < 8.0 {
        time += TICK;
        if time > next_shove {
            next_shove += dice.between(1.0, 3.0);
            speed += Vector2::new(dice.between(-0.3, 0.3), dice.between(-0.2, 0.2));
        }
        let rest = center + speed / fall.rate;
        // Numbers near 0 keep more digits.
        let origin = center;
        let near = places.map(|place| place - origin);
        let least = (STEP[1] - since).max(0.0);
        let situation = Situation {
            center: Vector2::zeros(),
            rest: rest - origin,
            fall,
            group,
            left: (STEP[0] - since).max(0.05),
            seconds: STEP[0],
            count: 2,
            sizes: &[4.0, 4.0],
            places: &near,
            homes: &homes,
            heading: 0.0,
            turning: 0.0,
            moving,
            reach: REACH,
            pairs: &pairs,
            time: Some([least, (STEP[2] - since).max(least)]),
            ankle: FOOT,
        };
        let plan = situation.solve().and_then(|free| {
            let mut choices = choices(pieces, &free.places.map(|place| place + origin));
            for region in choices.regions.iter_mut().flatten().flatten() {
                region.shift(&-origin);
            }
            choices.kept = kept.map(|kept| kept - origin);
            let begins = Instant::now();
            let its = chooser.plan(&situation, &choices);
            score.micros.push(begins.elapsed().as_secs_f32() * 1e6);
            #[expect(clippy::cast_precision_loss, reason = "a few")]
            score.solved.push(chooser.solved() as f32);
            let (planned, region) = its?;
            let mut best = Chooser::new("exact")?;
            let (least, at) = best.plan(&situation, &choices)?;
            let price = |region: Option<Region<f32>>| {
                region.map_or(0.0, |region| choices.price(0, &region))
            };
            // Only the first step counts, because it plans again before the next one. So this is the best plan that begins with the same step.
            let mut same = choices;
            let only = region.map(|region| region.only(&planned.places[0]));
            same.regions[0] = [None; PIECES];
            same.regions[0][0] = only;
            let (then, _) = best.plan(&situation, &same)?;
            let (cost, least) = (then.cost + price(region), least.cost + price(at));
            score.worse.push((cost - least) / least.max(1e-2));
            Some(planned)
        });
        let Some(plan) = plan else {
            score.fell += 1;
            break;
        };
        let stands = places[1 - group];
        kept = Some(plan.places[0] + origin);
        // Where the point of rest should be now, and how to push it there with the foot.
        let wanted = stands + (plan.rest + origin - stands) / fall.growth(plan.left);
        let push = (rest - wanted) * 3.5;
        let push = stands
            + Vector2::new(
                push.x.clamp(-FOOT[0], FOOT[0]),
                push.y.clamp(-FOOT[1], FOOT[1]),
            );
        let (away, calms) = (rest - push, center * 2.0 - rest - push);
        let growth = fall.growth(TICK);
        center = push + (away * growth + calms / growth) / 2.0;
        speed = (away * growth - calms / growth) * fall.rate / 2.0;
        since += TICK;
        if plan.left <= TICK {
            places[group] = plan.places[0] + origin;
            let is_on = choices(pieces, &[places[group]; STEPS]).regions[0]
                .iter()
                .flatten()
                .any(|region| region.beyond(&places[group]) < 0.01);
            if !is_on {
                score.fell += 1;
                break;
            }
            (group, since, kept) = (1 - group, 0.0, None);
        }
        if (rest - stands).norm() > LOST {
            score.fell += 1;
            break;
        }
    }
    score.far += center.x;
}

/// The one that is larger than this part of them.
fn part(numbers: &mut [f32], part: f32) -> f32 {
    numbers.sort_by(f32::total_cmp);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "a place in the list"
    )]
    let at = ((numbers.len() - 1) as f32 * part) as usize;
    numbers[at]
}

fn main() -> anyhow::Result<()> {
    let count = std::env::args().nth(1).map_or(Ok(100), |x| x.parse())?;
    println!(
        "{:<13} {:<8} {:>7} {:>7} {:>16} {:>16} {:>18}",
        "ground", "planner", "falls", "m", "worse %: 50 95", "problems: 50 max", "µs: 50 99 max"
    );
    for (i, kind) in (0_u64..).zip(KINDS) {
        for name in Chooser::NAMES {
            let mut score = Score::default();
            let Some(chooser) = Chooser::new(name) else {
                continue;
            };
            for seed in 0..count {
                let mut dice = Dice(1000 * i + seed);
                let pieces = ground(kind, &mut dice);
                walk(&pieces, &mut dice, &mut chooser.clone(), &mut score);
            }
            #[expect(clippy::cast_precision_loss, reason = "a few hundred")]
            let far = score.far / score.walks as f32;
            println!(
                "{kind:<13} {name:<8} {:>3}/{:<3} {far:>7.2} {:>8.1} {:>7.0} {:>9} {:>6} {:>6.0} {:>5.0} {:>5.0}",
                score.fell,
                score.walks,
                100.0 * part(&mut score.worse, 0.5),
                100.0 * part(&mut score.worse, 0.95),
                part(&mut score.solved, 0.5),
                part(&mut score.solved, 1.0),
                part(&mut score.micros, 0.5),
                part(&mut score.micros, 0.99),
                part(&mut score.micros, 1.0),
            );
        }
    }
    Ok(())
}
