//! The controllers of robots with legs, for a simulation by somebody else.
//!
//! `py/mujoco_legs.py` starts this, and simulates the robot in `MuJoCo`. First, this writes down the robot: its links, its base, and where its feet are.
//! Then it reads one line for each step: the time, how each joint is, how fast it moves and what its motor did since the last step, whether each foot touches the ground, and what a gyroscope and an accelerometer say. A foot without a switch
//! says `NaN`. If one does, the robot works out which of them stand from what its motors have to do. It answers with the torques of the motors, what it wants the ground to do to each foot, whether that was the
//! best that there is, and where it thinks that it is and how fast it moves.
//!
//! **Nobody tells it more than that.** Where it is, how steep and how slippery the ground is, and where stairs are, it has to find out with its own sensors.
//!
//! The first argument is what to do: `stand`, `trot` or `leap` for the robot with four legs, `walk`, `reach` or `jump` for the humanoid, `atlas` for the hydraulic Atlas, which walks and, with `ahead`, also jogs and leaps, and `go2` or `go2-leap` for a Go2 that trots or jumps. The second one is the friction that it believes in at first. The third
//! one is what it does with its sensors. A `+` puts these together, as in `feels+looks`:
//!
//! - `feels`: it feels with its feet how steep and how slippery the ground is. At the end of each answer, it also says what it feels.
//! - `looks`: it has eyes, and walks by the map that they and its feet make. Then, there are more kinds of lines, see [`Watch::listen`], and it also writes down its eyes.
//! - `sees`: the same, but the map does not change how it walks. With `sees-only`, its feet do not correct the map.
//! - `plans`: it plans three steps ahead instead of one.
//! - `exact`, `nearest`, `sparse`, `grid`, `route`, `tree`: that [`Planner`](skeg_body::steps::Planner) chooses where to step, so that no foot lands on an edge.
//! - `unoiled`: a G1 does not know how much its joints rub, see [`Rub`].
//! - `unweighed`: a humanoid that walks does not know that its battery is there, see [`g1::without_battery`].
//! - `motors`: it knows how strong its motors are at each speed, and does not ask them for more, see [`WholeBody::with_motors`].
//! - `ahead`: another controller, which looks 0.8 s ahead with the momentum of the whole robot, see [`Stride`](skeg_body::stride::Stride). With `jogs`, it goes for an outing in which it walks and jogs. With `jumps`, `turns`, `climbs`, `hops-back`, `hops-up` or `drops`, it stands and leaps once: ahead, with a quarter turn, onto what is in front of it, back, as high as it can, or down from where it is.
//! - `plan:NAME`: for `go2-leap`, which of the plans in `tests/reference/go2_jump.txt` a Go2 follows.

use std::{
    cell::RefCell,
    io::{BufRead, Write, stdin, stdout},
};

use anyhow::Context;
use skeg::{
    Controller, Elapsed,
    nalgebra::{SVector, Vector2, Vector3},
};
use skeg_body::{
    Aim, Effort, Feel, Felt, Floating, Foot, Footing, Joints, Limb, Motor, Rub, Seen, Sense, Spot,
    State, Step, Strained, Terrain, Touch, Trodden, Walk, WholeBody, Wish, steps::Region,
    stride::Want,
};
use ua_legs::{
    anymal, atlas,
    carry::{self, Carrier},
    choose::Chooser,
    explore::{Explorer, Limits},
    eye::{Eye, Map},
    fingers::{self, FINGERS, Picker},
    four_legs, g1, go2, humanoid,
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

/// What is known about the friction in its joints.
enum Sticky<const N: usize> {
    /// The same for all, as a guess.
    Guess(f64),
    /// Somebody measured each joint. The pairs share two motors, as in [`g1::SHARED`].
    Known([f64; N], Vec<[usize; 2]>),
}

/// Slower than that, in rad/s, a joint may just as well rest.
const SLOW: f32 = 0.2;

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
    /// Friction in each joint, in N m.
    sticky: Sticky<N>,
    /// How much of that the robot knows about itself.
    rub: Rub<f32, N>,
    /// What its motors can really do. The controller does not know about that either.
    motors: [Motor<f64>; N],
    eyes: [Eye<f64>; 2],
    /// Its shape, so that it does not take itself for ground.
    shape: Vec<Limb<f64>>,
    /// Whether a foot that comes down has only landed if the ground has stopped it. Legs that swing hard feel like that to the motors, too. For robots that leap.
    is_wary: bool,
}

/// A foot that is faster than this has not landed, in m/s.
const STOPPED: f32 = 0.6;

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
        let (guess, known) = match &self.sticky {
            Sticky::Guess(guess) => (*guess, vec![]),
            Sticky::Known(each, pairs) => {
                let pairs = pairs.iter().flatten().map(|joint| *joint as f64);
                (0.0, each.iter().copied().chain(pairs).collect())
            }
        };
        write(
            "more",
            [self.radius, guess]
                .into_iter()
                .chain(self.sensor)
                .chain(self.motors.iter().flat_map(Motor::numbers))
                .chain(known),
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
        Watch::new(
            &self.robot,
            feet,
            radius,
            &self.eyes,
            &self.shape,
            map,
            feels,
        )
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
    ///
    /// `touch` may feel more than feet, such as hands. Its first points are the feet.
    fn run<const T: usize, const U: usize>(
        &self,
        mut sense: Sense<f32, N, F>,
        mut touch: Touch<f32, N, T, U>,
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
        let mut planned = [true; F];
        let mut last_effort = None;
        let mut last_state: Option<State<f32, N>> = None;
        for line in stdin().lock().lines() {
            let line = line?;
            let is_other = ground
                .watch
                .as_mut()
                .map_or(Ok(false), |watch| watch.listen(&line))?;
            if let Some(bent) = line.strip_prefix("fingers ") {
                let numbers: Result<_, _> = bent.split_whitespace().map(str::parse).collect();
                ground.fingers = numbers.context("a number is not a number")?;
                continue;
            }
            if is_other {
                stdout().flush()?;
                continue;
            }
            let numbers: Result<Vec<f32>, _> = line.split_whitespace().map(str::parse).collect();
            let x = numbers.context("a number is not a number")?;
            let size = 1 + 3 * N + F + 6;
            anyhow::ensure!(x.len() == size, "{size} numbers for each step");
            let time = Elapsed::seconds(x[0] - last.replace(x[0]).unwrap_or(x[0]));
            let (joints, others) = x[1..].split_at(2 * N);
            let (torques, x_feet) = others.split_at(N);
            let (switches, inertial) = x_feet.split_at(F);
            let mut felt = Felt {
                turning: Vector3::from_column_slice(&inertial[..3]),
                acceleration: Vector3::from_column_slice(&inertial[3..]),
                joints: Joints {
                    positions: SVector::from_column_slice(&joints[..N]),
                    speeds: SVector::from_column_slice(&joints[N..]),
                },
                standing: core::array::from_fn(|f| switches[f] > 0.5),
            };
            let strained = Strained {
                felt: Felt {
                    turning: felt.turning,
                    acceleration: felt.acceleration,
                    joints: felt.joints,
                    standing: [false; T],
                },
                // What arrives at the joints, and not what the motors give.
                torques: SVector::from_column_slice(torques) - self.rub.takes(&felt.joints.speeds),
                planned: core::array::from_fn(|f| f < F && planned[f]),
            };
            let touched = touch.step(&strained, time).context("it feels nonsense")?;
            if switches.iter().any(|x| x.is_nan()) {
                felt.standing = core::array::from_fn(|f| touched.standing[f]);
            }
            if let Some(before) = last_state.filter(|_| self.is_wary) {
                let mut now = before;
                (now.positions, now.speeds.joints) = (felt.joints.positions, felt.joints.speeds);
                felt.standing = core::array::from_fn(|f| {
                    let foot = &self.feet[f];
                    let (_, speed) = robot.moving_point(&now, foot.link, &foot.at.cast());
                    felt.standing[f] && (planned[f] || speed.norm() < STOPPED)
                });
            }
            let touching = felt.standing;
            let state = sense.step(&felt, time).context("it feels nonsense")?;
            last_state = Some(state);
            let pushes = touched.pushes.map(|push| state.pose.turn * push);
            ground.grips = pushes[F..].to_vec();
            let pushes = core::array::from_fn(|f| pushes[f]);
            // What the ground did when it wanted to push like in the last step.
            let mut footing = None;
            if let Some(feel) = ground.feel.as_mut() {
                let trodden = Trodden {
                    state,
                    touching,
                    planned,
                    effort: last_effort,
                    pushes,
                    corrected: sense.corrected(),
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
            planned = aim.feet.map(|step| matches!(step, Step::Stands(_)));
            let answers = effort.pushes.iter().flat_map(|push| push.iter().copied());
            let turn = state.pose.turn;
            let torques = effort.torques + self.rub.takes(&felt.joints.speeds);
            let answer = torques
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
            let pulls = ground.pulls.take();
            write("do", answer.chain(feels).chain(pulls).map(f64::from));
            stdout().flush()?;
        }
        Ok(())
    }
}

/// All that the robot has to find out about the ground.
struct Ground<const N: usize, const F: usize> {
    watch: Option<Watch<N, F>>,
    /// Whether it walks by the map of the one who watches.
    looks: bool,
    feel: Option<Feel<f32, N, F>>,
    /// Where its standing feet are.
    stands: [Option<Vector2<f32>>; F],
    /// What pushes its hands, in N, if it feels that.
    grips: Vec<Vector3<f32>>,
    /// If it has fingers: how far each joint of them is bent, and how fast that changes. What they do is the answer.
    fingers: Vec<f32>,
    pulls: RefCell<Vec<f32>>,
}

/// The same ground with more digits.
struct Finer<'a, T>(&'a T);

impl<T: Terrain<f32>> Terrain<f64> for Finer<'_, T> {
    fn spot(&self, place: &Vector2<f64>) -> Option<Spot<f64>> {
        let spot = self.0.spot(&place.cast())?;
        Some(Spot {
            height: spot.height.into(),
            up: spot.up.cast(),
        })
    }

    fn safe(&self, place: &Vector2<f64>, within: f64) -> Option<Vector2<f64>> {
        Some(self.0.safe(&place.cast(), within as f32)?.cast())
    }
}

/// What is closer than that to a point of a foot is below that foot, in m.
const BELOW: f32 = 0.05;

impl<const N: usize, const F: usize> Terrain<f32> for Ground<N, F> {
    fn spot(&self, place: &Vector2<f32>) -> Option<Spot<f32>> {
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
        // Whoever only feels the ground knows no edges, so every place is fine.
        match self.watch.as_ref().filter(|_| self.looks) {
            Some(watch) => watch.safe(place, within),
            None => self.feel.as_ref()?.spot(place).map(|_| *place),
        }
    }

    fn regions(&self, place: &Vector2<f32>, within: f32, tell: &mut dyn FnMut(Region<f32>)) {
        if let Some(watch) = self.watch.as_ref().filter(|_| self.looks) {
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

/// A humanoid that looks ahead: it walks, jogs, leaps once or explores, as `how` says. `effort` gets what its plan says, how it should turn as a whole, and [`Go::leaps`](skeg_body::stride::Go::leaps).
fn strides_on<const T: usize, const U: usize>(
    robot: &Machine<{ humanoid::JOINTS }, { humanoid::CORNERS }>,
    (sense, touch, ground): (
        Sense<f32, { humanoid::JOINTS }, { humanoid::CORNERS }>,
        Touch<f32, { humanoid::JOINTS }, T, U>,
        Ground<{ humanoid::JOINTS }, { humanoid::CORNERS }>,
    ),
    strides: humanoid::Strides,
    (how, limits): (&str, Limits),
    effort: impl Fn(
        &State<f32, { humanoid::JOINTS }>,
        &Aim<f32, { humanoid::JOINTS }, { humanoid::CORNERS }>,
        Option<f32>,
        &Vector3<f32>,
        Option<f64>,
    ) -> Option<Effort<f32, { humanoid::JOINTS }, { humanoid::CORNERS }>>,
) -> anyhow::Result<()> {
    let has = |what: &str| how.split('+').any(|word| word == what);
    let mut strides = Box::new(strides);
    let turning = RefCell::new((Vector3::zeros(), None));
    let goes_out = has("jogs");
    let leaps = ["jumps", "turns", "climbs", "hops-back", "hops-up", "drops"]
        .iter()
        .position(|x| has(x));
    let leaps = leaps.map(|number| number + 2);
    let mut has_leapt = false;
    let mut explorer = has("explores").then(|| Explorer::new(limits));
    let mut is_leaping = false;
    robot.run(
        sense,
        touch,
        ground,
        |now, state, touching, ground: &_, time| {
            let seen = Seen {
                state: state.cast(),
                touching,
                wish: Wish {
                    moving: Vector2::zeros(),
                    turning: 0.0,
                },
            };
            let explores = explorer.as_mut().filter(|_| now > 1.0).map(|explorer| {
                let time = f64::from(now);
                explorer.wants(time, &seen.state.pose, &Finer(ground), is_leaping)
            });
            let wants = |later: f64| {
                let then = f64::from(now) + later;
                if let Some(explores) = explores {
                    explores
                } else if let Some(what) = leaps {
                    humanoid::once(what, then, has_leapt)
                } else if goes_out {
                    humanoid::outing(then)
                } else {
                    Want {
                        what: 0,
                        wish: humanoid::stroll(then),
                    }
                }
            };
            let time = Elapsed::seconds(f64::from(time.since_last));
            let go = strides.step(&seen, wants, &Finer(ground), time)?;
            has_leapt |= go.leaps.is_some();
            is_leaping = go.leaps.is_some();
            let (aim, turns) = go.cast();
            *turning.borrow_mut() = (turns, go.leaps);
            Some(aim)
        },
        |_, state, aim, friction| {
            let (turning, leaps) = &*turning.borrow();
            effort(state, aim, friction, turning, *leaps)
        },
    )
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
    // It does not care whether its limbs hit each other.
    let is_careless = arguments.next().is_some_and(|how| how == "careless");
    let feels = has("feels");
    let watches = has("sees") || has("sees-only") || has("looks");
    if ["walk", "reach", "jump", "carry", "pick"].contains(&what.as_str()) {
        let mut shape = g1::shape().to_vec();
        if what == "carry" {
            shape.extend(carry::hands());
        }
        if what == "pick" {
            shape.extend(fingers::hands());
        }
        let robot = Machine {
            robot: if what == "pick" {
                fingers::without_fingers()
            } else {
                g1::robot()
            },
            feet: g1::feet(1.0),
            radius: 0.0,
            ends: g1::PARTS.map(|part| part.ends),
            start: g1::standing(),
            sensor: g1::SENSOR,
            sticky: Sticky::Known(g1::sticky(), g1::SHARED.to_vec()),
            rub: if has("unoiled") {
                Rub::none()
            } else {
                Rub::new(g1::sticky().map(|x| x as f32), SLOW)
            },
            motors: g1::motors(),
            eyes: g1::eyes(),
            shape,
            is_wary: has("ahead"),
        };
        // What it believes that it is.
        let body = if has("unweighed") {
            g1::without_battery(&g1::PARTS)
        } else {
            g1::robot()
        };
        let (mut control, limbs) = (g1::control_of::<f32>(&body, friction), g1::limbs());
        if has("motors") {
            control = control.with_motors(robot.motors.map(|motor| motor.cast()));
        }
        let ground = Ground {
            watch: watches.then(|| robot.watch(g1::map(), !has("sees-only"))),
            looks: has("looks"),
            feel: feels.then(|| g1::feel_of(&body, friction)),
            stands: [None; _],
            grips: vec![],
            fingers: vec![],
            pulls: RefCell::default(),
        };
        if what == "carry" {
            let mut ground = ground;
            let watch = ground.watch.as_mut().context("it has to see the box")?;
            watch.keeps_points();
            // Both parts below need to know what it is doing.
            let carrier = RefCell::new(Carrier::new());
            let mut walk = g1::walk();
            return robot.run(
                g1::sense(),
                carry::touch(),
                ground,
                |now, state, touching, ground: &_, time| {
                    let points = ground.watch.as_ref()?.points();
                    let mut carrier = carrier.borrow_mut();
                    let wish = carrier.step(now, &state, points, &ground.grips, time);
                    let seen = Seen {
                        state,
                        touching,
                        wish,
                    };
                    walk.carry(carrier.load(&state));
                    walk.step_on(&seen, ground, time)
                },
                |_, state, aim, friction| {
                    let control = believing(&control, friction);
                    carrier.borrow().effort(control, &limbs, state, aim)
                },
            );
        }
        if what == "pick" {
            let mut ground = ground;
            let watch = ground.watch.as_mut().context("it has to see the thing")?;
            watch.keeps_points();
            let whole = fingers::robot();
            let control = g1::control_of::<f32>(&whole, friction);
            // Both parts below need to know what it is doing.
            let picker = RefCell::new(if has("far") {
                Picker::new().walks_on(60.0)
            } else {
                Picker::new()
            });
            let mut walk = g1::walk_of(&whole);
            return robot.run(
                g1::sense_of(&whole),
                g1::touch_of(&whole),
                ground,
                |now, state, touching, ground: &_, time| {
                    let points = ground.watch.as_ref()?.points();
                    let bent = ground.fingers.get(..2 * FINGERS)?;
                    let bent = Joints {
                        positions: SVector::from_column_slice(&bent[..FINGERS]),
                        speeds: SVector::from_column_slice(&bent[FINGERS..]),
                    };
                    let mut picker = picker.borrow_mut();
                    let wish = picker.step(now, time.since_last, &state, points, &bent);
                    let pulls = picker.grip(&bent);
                    *ground.pulls.borrow_mut() = pulls.iter().copied().collect();
                    let seen = Seen {
                        state,
                        touching,
                        wish,
                    };
                    walk.step_on(&seen, ground, time)
                },
                |_, state, aim, friction| {
                    let control = believing(&control, friction);
                    picker.borrow().effort(&control, &limbs, state, aim)
                },
            );
        }
        if what == "jump" {
            let (robot_, feet) = (g1::robot().cast(), g1::feet(1.0));
            let plan = planned("humanoid")?;
            let mut control = g1::follower::<f32>(friction);
            if has("motors") {
                control = control.with_motors(robot.motors.map(|motor| motor.cast()));
            }
            return robot.run(
                g1::sense(),
                g1::touch(),
                ground,
                |now, state, _, _: &_, _| {
                    Some(plan.follow(&robot_, &feet, f64::from(now) - WAITS, &state))
                },
                |_, state, aim, _| g1::effort(&control, &limbs, state, aim),
            );
        }
        if what == "reach" {
            return robot.run(
                g1::sense(),
                g1::touch(),
                ground,
                walks(g1::walk(), None, |_| STAYS),
                |now, state, aim, friction| {
                    let control = believing(&control, friction);
                    let pulls = g1::hand(1).pulls(control.robot(), state, &g1::circle(now), 200.0);
                    g1::effort_towards(&control, &limbs, state, aim, &pulls)
                },
            );
        }
        if has("ahead") {
            return strides_on(
                &robot,
                (g1::sense_of(&body), g1::touch_of(&body), ground),
                g1::strides(&body, friction),
                (&how, g1::LIMITS),
                |state, aim, friction, turning, leaps| {
                    let control = believing(&g1::strider(&control), friction);
                    g1::effort_ahead(&control, &limbs, state, aim, turning, leaps)
                },
            );
        }
        // Whoever chooses where to step may have to get up high stairs.
        let climbs = chooser.is_some();
        return robot.run(
            g1::sense_of(&body),
            g1::touch_of(&body),
            ground,
            walks(
                planning(g1::walk_of(&body), has("plans")),
                chooser,
                g1::stroll,
            ),
            |_, state, aim, friction| {
                let control = believing(&control, friction);
                if is_careless {
                    control.step(state, aim)
                } else if climbs {
                    g1::effort_climb(&control, &limbs, state, aim)
                } else {
                    g1::effort_calm(&control, &limbs, state, aim)
                }
            },
        );
    }
    if what == "atlas" {
        let robot = Machine {
            robot: atlas::robot(),
            feet: atlas::feet(1.0),
            radius: 0.0,
            ends: atlas::PARTS.map(|part| part.ends),
            start: atlas::standing(),
            sensor: atlas::SENSOR,
            sticky: Sticky::Guess(atlas::STICKY),
            rub: Rub::none(),
            motors: atlas::motors(),
            eyes: atlas::eyes(),
            shape: atlas::shape().to_vec(),
            is_wary: has("ahead"),
        };
        let (mut control, limbs) = (atlas::control::<f32>(friction), atlas::limbs());
        if has("motors") {
            control = control.with_motors(robot.motors.map(|motor| motor.cast()));
        }
        let ground = Ground {
            watch: watches.then(|| robot.watch(atlas::map(), !has("sees-only"))),
            looks: has("looks"),
            feel: feels.then(|| atlas::feel(friction)),
            stands: [None; _],
            grips: vec![],
            fingers: vec![],
            pulls: RefCell::default(),
        };
        let senses = (atlas::sense(), atlas::touch(), ground);
        if has("ahead") {
            return strides_on(
                &robot,
                senses,
                atlas::strides(&atlas::robot(), friction),
                (&how, atlas::LIMITS),
                |state, aim, friction, turning, leaps| {
                    let control = believing(&atlas::strider(&control), friction);
                    atlas::effort_ahead(&control, &limbs, state, aim, turning, leaps)
                },
            );
        }
        let (sense, touch, ground) = senses;
        return robot.run(
            sense,
            touch,
            ground,
            walks(
                planning(atlas::walk(), has("plans")),
                chooser,
                atlas::stroll,
            ),
            |_, state, aim, friction| {
                atlas::effort_calm(&believing(&control, friction), &limbs, state, aim)
            },
        );
    }
    if what == "anymal" {
        // No controller here steers it. This is for `py/train_robots.py`, which wants to know what it is like.
        let at = anymal::inertial::<f64>().pose;
        let nobody = Eye {
            link: None,
            pose: at,
            noise: [0.0; 2],
        };
        let robot = Machine {
            robot: anymal::robot(),
            feet: anymal::feet(),
            radius: anymal::RADIUS,
            ends: anymal::ends(),
            start: anymal::standing(),
            sensor: at.place.into(),
            sticky: Sticky::Guess(anymal::STICKY),
            rub: Rub::none(),
            motors: anymal::motors(),
            eyes: [nobody; 2],
            shape: vec![],
            is_wary: false,
        };
        robot.describe();
        return Ok(());
    }
    if what == "go2" || what == "go2-leap" {
        let robot = Machine {
            robot: go2::robot(),
            feet: go2::feet(1.0),
            radius: go2::RADIUS,
            ends: go2::ends(),
            start: go2::standing(),
            sensor: go2::sensor().place.into(),
            sticky: Sticky::Guess(go2::STICKY),
            rub: Rub::none(),
            motors: go2::motors(),
            eyes: go2::eyes(),
            shape: go2::shape().to_vec(),
            is_wary: false,
        };
        let mut control = go2::control::<f32>(friction);
        if has("motors") {
            control = control.with_motors(robot.motors.map(|motor| motor.cast()));
        }
        let ground = Ground {
            watch: watches.then(|| robot.watch(four_legs::map(), !has("sees-only"))),
            looks: has("looks"),
            feel: feels.then(|| go2::feel(friction)),
            stands: [None; _],
            grips: vec![],
            fingers: vec![],
            pulls: RefCell::default(),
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
                go2::sense(),
                go2::touch(),
                ground,
                |now, state, _, _: &_, _| {
                    Some(plan.follow(&robot_, &feet, f64::from(now) - WAITS, &state))
                },
                |_, state, aim, _| control.step(state, aim),
            );
        }
        return robot.run(
            go2::sense(),
            go2::touch(),
            ground,
            walks(
                planning(go2::walk(), has("plans")),
                chooser,
                four_legs::stroll,
            ),
            |_, state, aim, friction| believing(&control, friction).step(state, aim),
        );
    }
    let robot = Machine {
        robot: four_legs::robot(),
        feet: four_legs::feet(1.0),
        radius: 0.02,
        ends: core::array::from_fn(|i| four_legs::ENDS[i % 3]),
        start: four_legs::standing(),
        sensor: [0.02, 0.0, 0.03],
        sticky: Sticky::Guess(0.0),
        rub: Rub::none(),
        motors: four_legs::motors(),
        eyes: four_legs::eyes(),
        shape: four_legs::shape().to_vec(),
        is_wary: false,
    };
    let mut control = four_legs::control::<f32>(friction);
    if has("motors") {
        control = control.with_motors(robot.motors.map(|motor| motor.cast()));
    }
    let effort = |_, state: &_, aim: &_, friction| believing(&control, friction).step(state, aim);
    let (sense, touch) = (four_legs::sense(), four_legs::touch());
    let ground = Ground {
        watch: watches.then(|| robot.watch(four_legs::map(), !has("sees-only"))),
        looks: has("looks"),
        feel: feels.then(|| four_legs::feel(friction)),
        stands: [None; _],
        grips: vec![],
        fingers: vec![],
        pulls: RefCell::default(),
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
