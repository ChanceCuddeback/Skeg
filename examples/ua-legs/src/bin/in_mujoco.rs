//! The controllers of robots with legs, for a simulation by somebody else.
//!
//! `py/mujoco_legs.py` starts this, and simulates the robot in `MuJoCo`. First, this writes down the robot: its links, its base, and where its feet are.
//! Then it reads one line for each step: the time, where everything is, how it moves, which feet touch the ground, and what a gyroscope and an accelerometer say. It answers with the torques
//! of the motors, what it wants the ground to do to each foot, whether that was the best that there is, and where it thinks that it is and how fast it moves.
//!
//! The first argument is what to do: `stand`, `trot` or `leap` for the robot with four legs, `walk`, `reach` or `jump` for the humanoid, and `go2` or `go2-leap` for a Go2 that trots or jumps. The second one is the friction that it believes in. If there is a third one,
//! `alone`, it does not look at where it is and how it moves, but works that out from its gyroscope, its accelerometer, its joints and its feet. With `numb`, it does not even have switches in its
//! feet, and works out which of them stand from what its motors have to do.
//!
//! With `told`, it looks at both all the same. That is for those who want to give it one of the words below, and nothing else.
//!
//! It can also have more than that. All of these are `alone`, too, and a `+` puts them together, as in `feels+looks`:
//!
//! - `knows:10`: somebody told it that the ground goes up by 10° after the first 0.4 m.
//! - `feels`: it feels with its feet how steep and how slippery the ground is. Then, the friction is only what it believes at first. At the end of each answer, it also says what it feels.
//! - `looks`: it has eyes, and walks by the map that they and its feet make. Then, there are more kinds of lines, see [`Watch::listen`], and it also writes down its eyes.
//! - `sees`: the same, but the map does not change how it walks. With `sees-only`, its feet do not correct the map.
//! - `plans`: it plans three steps ahead instead of one.
//! - `exact`, `nearest`, `sparse`, `grid`, `route`, `tree`: that [`Planner`](skeg_body::steps::Planner) chooses where to step, so that no foot lands on an edge. With `knows:0.1/0.3/0.4`, somebody told it that stairs of 10 cm, 30 cm deep, begin after 0.4 m.
//! - `motors`: it knows how strong its motors are at each speed, and does not ask them for more, see [`WholeBody::with_motors`].
//! - `plan:NAME`: for `go2-leap`, which of the plans in `tests/reference/go2_jump.txt` a Go2 follows.

use std::io::{BufRead, Write, stdin, stdout};

use anyhow::Context;
use skeg::{
    Controller, Elapsed,
    nalgebra::{Quaternion, SVector, UnitQuaternion, Vector2, Vector3},
};
use skeg_body::{
    Aim, Effort, Feel, Felt, Floating, Foot, Footing, Joints, Motor, Pose, Seen, Sense, Spot,
    State, Step, Strained, Terrain, Touch, Trodden, Walk, Whole, WholeBody, Wish,
    steps::{EDGES, Edge, Region},
};
use ua_legs::{
    choose::Chooser,
    eye::{Eye, Map},
    four_legs, g1, go2,
    jump::Planned,
    sight::Watch,
};

fn write(name: &str, numbers: impl IntoIterator<Item = f64>) {
    let numbers: Vec<String> = numbers.into_iter().map(|x| format!("{x:?}")).collect();
    println!("{name} {}", numbers.join(" "));
}

/// Says what to do at a time, from where the robot is, which feet touch the ground, and what it knows about that.
trait Plan<const N: usize, const F: usize>:
    FnMut(f32, State<f32, N>, [bool; F], &Ground<N, F>, Elapsed<f32>) -> Option<Aim<f32, N, F>>
{
}

impl<const N: usize, const F: usize, T> Plan<N, F> for T where
    T: FnMut(f32, State<f32, N>, [bool; F], &Ground<N, F>, Elapsed<f32>) -> Option<Aim<f32, N, F>>
{
}

/// What the simulation has to know about a robot.
struct Machine<const N: usize, const F: usize> {
    robot: Floating<f64, N>,
    feet: [Foot<f64>; F],
    /// Of the balls that are its feet. 0 if they have flat soles, with a point at each corner.
    radius: f64,
    ends: [[f64; 2]; N],
    start: State<f64, N>,
    /// Where its gyroscope and its accelerometer are on the base.
    sensor: [f64; 3],
    /// Friction in each joint, in N m. The controller does not know about it.
    sticky: f64,
    /// What its motors can really do. The controller does not know about that either.
    motors: [Motor<f64>; N],
    eyes: [Eye<f64>; 2],
}

impl<const N: usize, const F: usize> Machine<N, F> {
    fn describe(&self) {
        let links = self.robot.tree().links().iter().flat_map(|link| {
            let mut row = vec![link.parent.map_or(-1.0, |parent| parent as f64), 0.0];
            row.extend(link.place.iter());
            row.extend(link.turn.matrix().transpose().iter());
            row.push(link.mass);
            row.extend(link.center.iter());
            row.extend([(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].map(|at| link.inertia[at]));
            row.push(link.rotor);
            row
        });
        write("links", links);
        let base = self.robot.base();
        let inertia = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].map(|at| base.inertia[at]);
        write(
            "base",
            [base.mass]
                .into_iter()
                .chain(base.center.iter().copied())
                .chain(inertia),
        );
        let feet = self.feet.iter().flat_map(|foot| {
            let link = foot.link.map_or(-1.0, |link| link as f64);
            [link, foot.at.x, foot.at.y, foot.at.z]
        });
        write("feet", feet);
        write("ends", self.ends.into_iter().flatten());
        let start = &self.start;
        write(
            "start",
            start
                .pose
                .place
                .iter()
                .chain(start.positions.iter())
                .copied(),
        );
        write(
            "more",
            [self.radius, self.sticky]
                .into_iter()
                .chain(self.sensor)
                .chain(self.motors.iter().flat_map(Motor::numbers)),
        );
    }

    /// Whoever sees also says where its eyes are: for each, its link, its place there, and its turn, row by row.
    fn watch(&self, map: Map, feels: bool) -> Watch<N, F> {
        let feet = self.feet.map(|foot| Foot {
            link: foot.link,
            at: foot.at.cast(),
            friction: foot.friction as f32,
            strongest: foot.strongest as f32,
        });
        let radius = self.radius as f32;
        Watch::new(&self.robot, feet, radius, &self.eyes, map, feels)
    }

    fn describe_eyes(&self) {
        let eyes = self.eyes.iter().flat_map(|eye| {
            let mut row = vec![eye.link.map_or(-1.0, |link| link as f64)];
            row.extend(eye.pose.place.iter());
            row.extend(
                eye.pose
                    .turn
                    .to_rotation_matrix()
                    .matrix()
                    .transpose()
                    .iter(),
            );
            row
        });
        write("eyes", eyes);
    }

    /// `aim` says what to do at a time, and `effort` finds the torques for that.
    fn run<const U: usize>(
        &self,
        mut sense: Option<Sense<f32, N, F>>,
        mut touch: Option<Touch<f32, N, F, U>>,
        mut ground: Ground<N, F>,
        mut aim: impl Plan<N, F>,
        effort: impl Fn(f32, &State<f32, N>, &Aim<f32, N, F>, Option<f32>) -> Option<Effort<f32, N, F>>,
    ) -> anyhow::Result<()> {
        self.describe();
        if ground.watch.is_some() {
            self.describe_eyes();
        }
        let robot = self.robot.cast::<f32>();
        let mut last = None;
        let (mut torques, mut planned) = (SVector::zeros(), [true; F]);
        let (mut last_effort, mut pushes) = (None, [Vector3::zeros(); F]);
        for line in stdin().lock().lines() {
            let line = line?;
            let is_other = ground
                .watch
                .as_mut()
                .map_or(Ok(false), |watch| watch.listen(&line))?;
            if is_other {
                stdout().flush()?;
                continue;
            }
            let numbers: Result<Vec<f32>, _> = line.split_whitespace().map(str::parse).collect();
            let x = numbers.context("a number is not a number")?;
            let size = 1 + 7 + N + 6 + N + F + 6;
            anyhow::ensure!(x.len() == size, "{size} numbers for each step");
            let vector = |i: usize| Vector3::new(x[i], x[i + 1], x[i + 2]);
            let turn = Quaternion::new(x[4], x[5], x[6], x[7]);
            let mut state = State {
                pose: Pose {
                    place: vector(1),
                    turn: UnitQuaternion::new_normalize(turn),
                },
                positions: SVector::from_column_slice(&x[8..8 + N]),
                speeds: Whole {
                    moving: vector(8 + N),
                    turning: vector(11 + N),
                    joints: SVector::from_column_slice(&x[14 + N..14 + 2 * N]),
                },
            };
            let mut touching = core::array::from_fn(|f| x[14 + 2 * N + f] > 0.5);
            let time = Elapsed::seconds(x[0] - last.replace(x[0]).unwrap_or(x[0]));
            if let Some(sense) = sense.as_mut() {
                let mut felt = Felt {
                    turning: vector(14 + 2 * N + F),
                    acceleration: vector(17 + 2 * N + F),
                    joints: Joints {
                        positions: state.positions,
                        speeds: state.speeds.joints,
                    },
                    standing: touching,
                };
                if let Some(touch) = touch.as_mut() {
                    let touched = touch
                        .step(
                            &Strained {
                                felt,
                                torques,
                                planned,
                            },
                            time,
                        )
                        .context("it feels nonsense")?;
                    pushes = touched.pushes;
                    // Somebody who feels the ground also has switches in the feet.
                    if ground.feel.is_none() {
                        (felt.standing, touching) = (touched.standing, touched.standing);
                    }
                }
                state = sense.step(&felt, time).context("it feels nonsense")?;
                pushes = pushes.map(|push| state.pose.turn * push);
            }
            // What the ground did when it wanted to push like in the last step.
            let mut footing = None;
            if let Some(feel) = ground.feel.as_mut() {
                let trodden = Trodden {
                    state,
                    touching,
                    planned,
                    effort: last_effort,
                    pushes,
                    corrected: sense.as_ref().map_or_else(Vector3::zeros, Sense::corrected),
                };
                footing = Some(feel.step(&trodden, time).context("it feels nonsense")?);
            }
            let friction = footing.map(|footing| footing.friction);
            if let Some(watch) = ground.watch.as_mut() {
                watch
                    .step(x[0], &state, &touching)
                    .context("it is nowhere")?;
            }
            ground.stands = core::array::from_fn(|f| {
                let Foot { link, at, .. } = self.feet[f];
                let point = robot.point(&state, link, &at.cast());
                touching[f].then(|| point.xy())
            });
            let aim = aim(x[0], state, touching, &ground, time).context("it makes no sense")?;
            let effort =
                effort(x[0], &state, &aim, friction).context("a state that makes no sense")?;
            last_effort = Some(effort);
            torques = effort.torques;
            planned = aim.feet.map(|step| matches!(step, Step::Stands(_)));
            let answers = effort.pushes.iter().flat_map(|push| push.iter().copied());
            let turn = state.pose.turn;
            let answer = effort
                .torques
                .iter()
                .copied()
                .chain(answers)
                .chain([if effort.is_best { 1.0 } else { 0.0 }])
                .chain(state.pose.place.iter().copied())
                .chain([turn.w, turn.i, turn.j, turn.k])
                .chain(state.speeds.moving.iter().copied())
                .chain(touching.map(|touches| if touches { 1.0 } else { 0.0 }));
            // Nobody has to read these: how slippery and how soft the ground is, and which way it pushes where the robot is.
            let feels = ground.feel.iter().zip(footing).flat_map(|(feel, footing)| {
                let spot = feel.spot(&state.pose.place.xy());
                let up = spot.map_or_else(Vector3::zeros, |spot| spot.up);
                let Footing {
                    friction,
                    sink,
                    uneven,
                } = footing;
                [friction, sink, uneven, up.x, up.y, up.z]
            });
            write("do", answer.chain(feels).map(f64::from));
            stdout().flush()?;
        }
        Ok(())
    }
}

/// What somebody told it about the ground.
enum Told {
    /// It goes up after the first 0.4 m by so much for each m.
    Slope(f32),
    /// Some stairs begin after so many m, each so high and so deep.
    Stairs { rise: f32, depth: f32, edge: f32 },
}

/// How many stairs there are.
const STAIRS: u8 = 12;

impl Told {
    /// `10`, or `0.1/0.3/0.4`.
    fn read(what: &str) -> anyhow::Result<Self> {
        let numbers: Result<Vec<f32>, _> = what.split('/').map(str::parse).collect();
        Ok(match numbers?[..] {
            [slope] => Self::Slope(slope.to_radians().tan()),
            [rise, depth, edge] => Self::Stairs { rise, depth, edge },
            _ => anyhow::bail!("a slope, or three numbers for stairs"),
        })
    }
}

impl Terrain<f32> for Told {
    fn spot(&self, place: &Vector2<f32>) -> Option<Spot<f32>> {
        Some(match self {
            Self::Slope(rise) => {
                let far = place.x - 0.4;
                let rise = if far > 0.0 { *rise } else { 0.0 };
                Spot {
                    height: rise * far,
                    up: Vector3::new(-rise, 0.0, 1.0).normalize(),
                }
            }
            Self::Stairs { rise, depth, edge } => {
                let stair = ((place.x - edge) / depth + 1.0).floor();
                Spot {
                    height: rise * stair.clamp(0.0, f32::from(STAIRS)),
                    up: Vector3::z(),
                }
            }
        })
    }

    fn regions(&self, place: &Vector2<f32>, within: f32, tell: &mut dyn FnMut(Region<f32>)) {
        let Self::Stairs { rise, depth, edge } = self else {
            return;
        };
        for stair in 0..=STAIRS {
            let number = f32::from(stair);
            // The floor before and behind them goes on for a while.
            let from = if stair > 0 {
                edge + depth * (number - 1.0)
            } else {
                -10.0
            };
            let to = if stair < STAIRS {
                edge + depth * number
            } else {
                20.0
            };
            if place.x < from - within || place.x > to + within {
                continue;
            }
            let mut region = Region {
                edges: [None; EDGES],
                at: Vector3::new(from, 0.0, rise * number),
                up: Vector3::z(),
            };
            region.edges[0] = Some(Edge {
                way: Vector2::x(),
                most: to,
            });
            region.edges[1] = Some(Edge {
                way: -Vector2::x(),
                most: -from,
            });
            tell(region);
        }
    }
}

/// All that the robot has to find out about the ground.
struct Ground<const N: usize, const F: usize> {
    told: Option<Told>,
    watch: Option<Watch<N, F>>,
    /// Whether it walks by the map of the one who watches.
    looks: bool,
    feel: Option<Feel<f32, N, F>>,
    /// Where its standing feet are.
    stands: [Option<Vector2<f32>>; F],
}

/// What is closer than that to a point of a foot is below that foot, in m.
const BELOW: f32 = 0.05;

impl<const N: usize, const F: usize> Terrain<f32> for Ground<N, F> {
    fn spot(&self, place: &Vector2<f32>) -> Option<Spot<f32>> {
        if let Some(told) = &self.told {
            return told.spot(place);
        }
        let seen = || self.watch.as_ref().filter(|_| self.looks)?.spot(place);
        let felt = || self.feel.as_ref()?.spot(place);
        // Feet know best what is below them, and eyes what comes.
        let is_below = self
            .stands
            .iter()
            .flatten()
            .any(|foot| (foot - place).norm() < BELOW);
        if is_below {
            felt().or_else(seen)
        } else {
            seen().or_else(felt)
        }
    }

    fn safe(&self, place: &Vector2<f32>, within: f32) -> Option<Vector2<f32>> {
        let seen = self.watch.as_ref().filter(|_| self.looks);
        seen?.safe(place, within)
    }

    fn regions(&self, place: &Vector2<f32>, within: f32, tell: &mut dyn FnMut(Region<f32>)) {
        if let Some(told) = &self.told {
            told.regions(place, within, tell);
        } else if let Some(watch) = self.watch.as_ref().filter(|_| self.looks) {
            watch.regions(place, within, tell);
        }
    }
}

/// Walks where somebody wants it to go.
fn walks<const N: usize, const F: usize>(
    mut walk: Walk<f32, N, F>,
    chooses: Option<Chooser>,
    wish: impl Fn(f32) -> Wish<f32>,
) -> impl Plan<N, F> {
    let mut planner = chooses;
    move |now, state, touching, ground, time| {
        let seen = Seen {
            state,
            touching,
            wish: wish(now),
        };
        if let Some(planner) = &mut planner {
            walk.step_by(&seen, ground, planner, time)
        } else {
            walk.step_on(&seen, ground, time)
        }
    }
}

fn planning<const N: usize, const F: usize>(walk: Walk<f32, N, F>, plans: bool) -> Walk<f32, N, F> {
    if plans { walk.with_plan() } else { walk }
}

/// The same controller on ground that is as slippery as that, if somebody knows.
fn believing<const N: usize, const F: usize, const U: usize, const K: usize, const C: usize>(
    control: &WholeBody<f32, N, F, U, K, C>,
    friction: Option<f32>,
) -> WholeBody<f32, N, F, U, K, C> {
    let mut control = *control;
    if let Some(friction) = friction {
        control.believe(&[friction; F]);
    }
    control
}

/// It stands for a while before it jumps, in s.
const WAITS: f64 = 0.5;

/// Nobody wants it to go anywhere.
const STAYS: Wish<f32> = Wish {
    moving: Vector2::new(0.0, 0.0),
    turning: 0.0,
};

/// A jump that the example `jump` has planned.
fn planned<const N: usize>(who: &str) -> anyhow::Result<Planned<f32, N>> {
    let plan = Planned::read(include_str!("../../tests/reference/jump.txt"), who);
    Ok(plan.context("nobody planned that")?.cast())
}

fn main() -> anyhow::Result<()> {
    let mut arguments = std::env::args().skip(1);
    let what = arguments.next().context("what should it do?")?;
    let friction = arguments.next().map_or(Ok(0.3), |x| x.parse())?;
    let how = arguments.next().unwrap_or_default();
    let has = |what: &str| how.split('+').any(|word| word == what);
    let chooser = how.split('+').find_map(Chooser::new);
    // Somebody told it how steep the ground is, in degrees, or how high and deep stairs are and where they begin, in m.
    let told = how
        .split('+')
        .find_map(|word| word.strip_prefix("knows:"))
        .map(Told::read)
        .transpose()?;
    // It does not care whether its limbs hit each other.
    let is_careless = arguments.next().is_some_and(|how| how == "careless");
    // Without switches in its feet, it also has to work out which of them stand.
    let (is_alone, is_numb, feels) = (!how.is_empty() && !has("told"), has("numb"), has("feels"));
    let watches = has("sees") || has("sees-only") || has("looks");
    if ["walk", "reach", "jump"].contains(&what.as_str()) {
        let robot = Machine {
            robot: g1::robot(),
            feet: g1::feet(1.0),
            radius: 0.0,
            ends: g1::PARTS.map(|part| part.ends),
            start: g1::standing(),
            sensor: g1::SENSOR,
            sticky: 0.3,
            motors: g1::motors(),
            eyes: g1::eyes(),
        };
        let (mut control, limbs) = (g1::control::<f32>(friction), g1::limbs());
        if has("motors") {
            control = control.with_motors(robot.motors.map(|motor| motor.cast()));
        }
        let ground = Ground {
            told,
            watch: watches.then(|| robot.watch(g1::map(), !has("sees-only"))),
            looks: has("looks"),
            feel: feels.then(|| g1::feel(friction)),
            stands: [None; _],
        };
        if what == "jump" {
            let (robot_, feet) = (g1::robot().cast(), g1::feet(1.0));
            let plan = planned("humanoid")?;
            let mut control = g1::follower::<f32>(friction);
            if has("motors") {
                control = control.with_motors(robot.motors.map(|motor| motor.cast()));
            }
            return robot.run(
                is_alone.then(g1::sense),
                (is_numb || feels).then(g1::touch),
                ground,
                |now, state, _, _: &_, _| {
                    Some(plan.follow(&robot_, &feet, f64::from(now) - WAITS, &state))
                },
                |_, state, aim, _| g1::effort(&control, &limbs, state, aim),
            );
        }
        if what == "reach" {
            return robot.run(
                is_alone.then(g1::sense),
                (is_numb || feels).then(g1::touch),
                ground,
                walks(g1::walk(), None, |_| STAYS),
                |now, state, aim, friction| {
                    let control = believing(&control, friction);
                    let pulls = g1::hand(1).pulls(control.robot(), state, &g1::circle(now), 200.0);
                    g1::effort_towards(&control, &limbs, state, aim, &pulls)
                },
            );
        }
        return robot.run(
            is_alone.then(g1::sense),
            (is_numb || feels).then(g1::touch),
            ground,
            walks(planning(g1::walk(), has("plans")), chooser, g1::stroll),
            |_, state, aim, friction| {
                let control = believing(&control, friction);
                if is_careless {
                    control.step(state, aim)
                } else {
                    g1::effort(&control, &limbs, state, aim)
                }
            },
        );
    }
    if what == "go2" || what == "go2-leap" {
        anyhow::ensure!(
            !watches && !feels,
            "nobody has given the Go2 eyes, or feet that feel the ground"
        );
        let robot = Machine {
            robot: go2::robot(),
            feet: go2::feet(1.0),
            radius: go2::RADIUS,
            ends: go2::ends(),
            start: go2::standing(),
            sensor: go2::sensor().place.into(),
            sticky: go2::STICKY,
            motors: go2::motors(),
            // It never uses them.
            eyes: four_legs::eyes(),
        };
        let mut control = go2::control::<f32>(friction);
        if has("motors") {
            control = control.with_motors(robot.motors.map(|motor| motor.cast()));
        }
        let ground = Ground {
            told,
            watch: None,
            looks: false,
            feel: None,
            stands: [None; _],
        };
        if what == "go2-leap" {
            let (robot_, feet) = (go2::robot().cast(), go2::feet(1.0));
            let name = how.split('+').find_map(|word| word.strip_prefix("plan:"));
            let plan = Planned::read(
                include_str!("../../tests/reference/go2_jump.txt"),
                name.context("which plan?")?,
            );
            let plan = plan.context("nobody planned that")?.cast();
            let control = control.with_center([true; 3]);
            return robot.run(
                is_alone.then(go2::sense),
                is_numb.then(go2::touch),
                ground,
                |now, state, _, _: &_, _| {
                    Some(plan.follow(&robot_, &feet, f64::from(now) - WAITS, &state))
                },
                |_, state, aim, _| control.step(state, aim),
            );
        }
        return robot.run(
            is_alone.then(go2::sense),
            is_numb.then(go2::touch),
            ground,
            walks(
                planning(go2::walk(), has("plans")),
                chooser,
                four_legs::stroll,
            ),
            |_, state, aim, _| control.step(state, aim),
        );
    }
    let robot = Machine {
        robot: four_legs::robot(),
        feet: four_legs::feet(1.0),
        radius: 0.02,
        ends: core::array::from_fn(|i| four_legs::ENDS[i % 3]),
        start: four_legs::standing(),
        sensor: [0.02, 0.0, 0.03],
        sticky: 0.0,
        motors: four_legs::motors(),
        eyes: four_legs::eyes(),
    };
    let mut control = four_legs::control::<f32>(friction);
    if has("motors") {
        control = control.with_motors(robot.motors.map(|motor| motor.cast()));
    }
    let effort = |_, state: &_, aim: &_, friction| believing(&control, friction).step(state, aim);
    let (sense, touch) = (
        is_alone.then(four_legs::sense),
        (is_numb || feels).then(four_legs::touch),
    );
    let ground = Ground {
        told,
        watch: watches.then(|| robot.watch(four_legs::map(), !has("sees-only"))),
        looks: has("looks"),
        feel: feels.then(|| four_legs::feel(friction)),
        stands: [None; _],
    };
    if what == "leap" {
        let (robot_, feet) = (four_legs::robot().cast(), four_legs::feet(1.0));
        let plan = planned("legs")?;
        let control = control.with_center([true; 3]);
        robot.run(
            sense,
            touch,
            ground,
            |now, state, _, _: &_, _| {
                Some(plan.follow(&robot_, &feet, f64::from(now) - WAITS, &state))
            },
            |_, state, aim, _| control.step(state, aim),
        )
    } else if what == "trot" {
        robot.run(
            sense,
            touch,
            ground,
            walks(
                planning(four_legs::walk(), has("plans")),
                chooser,
                four_legs::stroll,
            ),
            effort,
        )
    } else {
        let story = |now, state, _, _: &_, _| Some(four_legs::story(now, &state));
        robot.run(sense, touch, ground, story, effort)
    }
}
