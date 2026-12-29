//! Plans a jump for any robot with legs, with its whole body.
//!
//! Nothing here is about one robot. It gets one, with its feet and how it stands, and says which torques bring it through the air. The planner is
//! [`Ilqr`], and what it plans with is the full model of the robot, with a base that is free to turn.

use skeg::{
    Controller, Elapsed,
    manifold::{Manifold, Noted, Space},
    nalgebra::{Quaternion, SMatrix, SVector, Scalar, UnitQuaternion, Vector3, Vector4},
    optimize::{
        AnyTask, Decision, Limit, Number, Status,
        ilqr::Ilqr,
        sets::{Range, Set},
    },
    real::{Real, real},
};
use skeg_body::{Aim, Effort, Floating, Foot, Hold, Motor, Pose, State, Step, Whole};

/// How long a step of the plan is while it stands, in s.
pub const STEP: f64 = 0.02;
/// How soon a foot that lands a bit too high or too low goes to the ground, in 1/s.
const SETTLE: f64 = 5.0;

/// How much the ground gives way, in m/s² per N. The corners of a foot that lands do not fit exactly.
const GIVE: f64 = 1e-3;

/// How bad it is if a joint moves with 1 rad/s in a step. Four times as much with twice the speed. Without that, a planner lets a hip kick with 40 rad/s in the last step on the ground. That is so far
/// for a step of 20 ms that the step makes no sense any more, and the robot gets speed from nowhere.
const HASTE: f64 = 1e-3;
/// How long the first hop is, and by how much each one is longer, in s.
const HOP: f64 = 0.1;
const MORE: f64 = 0.02;
/// A hop that breaks a limit by more than this is worse than none.
const BAD: f64 = 0.5;
/// How much it thinks about each hop, and about the last one.
const ROUNDS: u32 = 12;
const LAST_ROUNDS: u32 = 100;
const LAST_TRIES: u32 = 6;

/// A robot in the plan, and the notes about its last step: how the ground pushed each foot, or how high the foot was in the air.
type Moving<T, const N: usize, const R: usize> = Noted<State<T, N>, SVector<T, R>>;

/// A jump: the robot stands for a while, flies, and stands again.
///
/// `N` is the number of joints and `F` that of feet, and `R` is `3 * F`.
#[derive(Clone, Copy, Debug)]
pub struct Jump<const N: usize, const F: usize, const R: usize> {
    /// The robot.
    pub robot: Floating<f64, N>,
    /// Its feet, or the corners of them.
    pub feet: [Foot<f64>; F],
    /// The most that each motor can do, in N m. The inputs of the plan are parts of this, from -1 to 1.
    pub strongest: SVector<f64, N>,
    /// What each motor has left at which speed, if the plan should count on that. Then 1 means all that it has just then. To be safe, it only counts on how hard they push, and not on that they brake harder.
    pub motors: Option<[Motor<f64>; N]>,
    /// Between which positions each joint can be, in rad.
    pub ends: [SVector<f64, N>; 2],
    /// How it stands before.
    pub start: State<f64, N>,
    /// How it should stand after that.
    pub goal: State<f64, N>,
    /// In which step its feet leave the ground, and in which they are back.
    pub air: [usize; 2],
    /// For how long, in s. The steps in the air are as long as it takes.
    pub flight: f64,
}

impl<const N: usize, const F: usize, const R: usize> Jump<N, F, R> {
    /// Whether its feet are in the air during a step.
    pub const fn flies(&self, step: usize) -> bool {
        self.air[0] <= step && step < self.air[1]
    }

    /// A first idea: its center of mass goes down a bit and then straight up, flies like a stone, and brakes in the same way. The planner has to find out how to get ahead. `effort` finds the torques while it stands, such as a
    /// [`WholeBody`](skeg_body::WholeBody) whose aim is about the center of mass.
    ///
    /// A planner needs that. It only finds what is close to something that works already.
    ///
    /// # Panics
    ///
    /// If `effort` has no answer.
    pub fn idea<const H: usize>(
        &self,
        effort: impl Fn(&State<f64, N>, &Aim<f64, N, F>) -> Option<Effort<f64, N, F>>,
    ) -> SMatrix<f64, N, H> {
        let [before, after] = [self.air[0], H - self.air[1]].map(|n| n as f64 * STEP);
        let flight = self.flight;
        let [from, to] = [&self.start, &self.goal].map(|state| self.robot.center_of_mass(state));
        let gravity = self.robot.tree().gravity();
        let to = Vector3::new(from.x, from.y, to.z);
        // How fast it has to leave to come down there, and how fast it is then.
        let up = (to - from) / flight - gravity * (flight / 2.0);
        let down = up + gravity * flight;
        let mut now = Noted(self.start, SVector::zeros());
        SMatrix::from_columns(&core::array::from_fn::<_, H, _>(|k| {
            let state = &now.0;
            // Softer after it lands, because everything still shakes then.
            let (spring, damper) = if k < self.air[1] {
                (400.0, 40.0)
            } else {
                (100.0, 20.0)
            };
            let time: f64 = (0..k).map(|k| self.seconds(k)).sum();
            let joints =
                (self.goal.positions - state.positions) * spring - state.speeds.joints * damper;
            let torques = if self.flies(k) {
                self.robot.torques(state, &joints, &[Vector3::zeros(); 2]).0
            } else {
                // Cubic curves that start or end at rest.
                let (place, speed, change) = if k < self.air[0] {
                    let (x, t) = (time / before, before);
                    (
                        from + up * (t * (x * x * x - x * x)),
                        up * (3.0 * x * x - 2.0 * x),
                        up * ((6.0 * x - 2.0) / t),
                    )
                } else {
                    let (x, t) = ((time - before - flight) / after, after);
                    (
                        to + down * (t * (x * x * x - 2.0 * x * x + x)),
                        down * (3.0 * x * x - 4.0 * x + 1.0),
                        down * ((6.0 * x - 4.0) / t),
                    )
                };
                let center = self.robot.center_of_mass(state);
                let moves = self.robot.momentum(state)[0] / self.robot.total_mass();
                let upright = self.goal.pose.minus(&state.pose);
                let aim = Aim {
                    accelerations: Whole {
                        moving: change + (place - center) * spring + (speed - moves) * damper,
                        turning: upright.fixed_rows::<3>(3) * spring
                            - state.speeds.turning * damper,
                        joints,
                    },
                    feet: [Step::Stands(Vector3::z()); F],
                };
                effort(state, &aim).expect("a robot that stands").torques
            };
            let speeds = &state.speeds.joints;
            let input = SVector::from_fn(|i, _| {
                // At the end of its speed, a motor has nothing left.
                let most = self.most(i, speeds[i]).max(1e-3 * self.strongest[i]);
                (torques[i] / most).clamp(-1.0, 1.0)
            });
            now = self.go(k, &now, &input);
            input
        }))
    }

    /// What a motor has left while its joint moves with this speed, in N m.
    fn most<T: Number<f64>>(&self, i: usize, speed: T) -> T {
        let strongest = self.strongest[i];
        let Some(motors) = &self.motors else {
            return T::from(strongest);
        };
        let [pushing, _, full, fastest] = motors[i].numbers();
        let pushing = T::from(pushing.min(strongest));
        let speed = if speed.value() < 0.0 { -speed } else { speed };
        if speed.value() < full {
            pushing
        } else if speed.value() < fastest {
            pushing * ((-speed + fastest) / (fastest - full))
        } else {
            T::zero()
        }
    }

    /// One step of the model.
    fn go<T: Number<f64>>(
        &self,
        step: usize,
        Noted(state, _): &Moving<T, N, R>,
        input: &SVector<T, N>,
    ) -> Moving<T, N, R> {
        let motors = Whole {
            joints: SVector::from_fn(|i, _| input[i] * self.most(i, state.speeds.joints[i])),
            ..Whole::zeros()
        };
        if self.flies(step) {
            // Nothing pushes it, so its center of mass has to fly like a stone, however its limbs move. A coarse step would not get that right.
            let next = self.robot.step(state, &motors, self.seconds(step));
            let heights = self
                .feet
                .map(|foot| self.robot.point(&next, foot.link, &foot.at).z);
            let notes = |i: usize| {
                if i % 3 == 2 {
                    heights[i / 3]
                } else {
                    T::zero()
                }
            };
            return Noted(next, SVector::from_fn(|i, _| notes(i)));
        }
        let holds = self.feet.map(|foot| {
            // It stops within this step, also if it has just landed.
            let (place, speed) = self.robot.moving_point(state, foot.link, &foot.at);
            let mut speeding = speed.map(|speed| speed * (-1.0 / STEP));
            speeding.z -= place.z * (SETTLE / STEP);
            Some(Hold {
                link: foot.link,
                at: foot.at,
                speeding,
                give: GIVE,
            })
        });
        let held = self.robot.held::<T, F, R>(state, &motors, &holds);
        let next = state.coast(&held.accelerations, STEP);
        let push = |i: usize| held.pushes[i / 3][i % 3] / self.weight();
        Noted(next, SVector::from_fn(|i, _| push(i)))
    }

    fn weight(&self) -> f64 {
        self.robot.total_mass() * self.robot.tree().gravity().norm()
    }

    /// How long a step is, in s.
    pub fn seconds(&self, step: usize) -> f64 {
        if self.flies(step) {
            self.flight / (self.air[1] - self.air[0]) as f64
        } else {
            STEP
        }
    }

    /// How far it is from the goal, and how fast it moves.
    fn off<T: Number<f64>>(&self, state: &State<T, N>, [far, fast]: [f64; 2]) -> T {
        let square = |x: T| x.squared();
        let goal = &self.goal;
        let joints = (0..N).fold(T::zero(), |sum, i| {
            sum + square(state.positions[i] - goal.positions[i])
        });
        let place = (0..3).fold(T::zero(), |sum, i| {
            sum + square(state.pose.place[i] - goal.pose.place[i])
        });
        // How different two turns are, without any jump: 1 minus the square of the cosine of half the angle.
        let alike = state
            .pose
            .turn
            .coords
            .iter()
            .zip(goal.pose.turn.coords.iter())
            .fold(T::zero(), |sum, (a, b)| sum + *a * *b);
        let speeds = &state.speeds;
        let base = speeds.moving.iter().chain(speeds.turning.iter());
        let base = base.fold(T::zero(), |sum, x| sum + square(*x));
        let moves = speeds
            .joints
            .iter()
            .fold(T::zero(), |sum, x| sum + square(*x) * 0.1);
        (joints + place * 10.0 + (T::one() - square(alike)) * 40.0) * far + (base + moves) * fast
    }
}

/// Plans a jump in `H` steps. It begins with a hop, and lets that grow until it is as long as it should be, because a robot that has just learned to hop knows nearly how to jump.
///
/// `effort` is as for [`Jump::idea`], and `tell` hears how long the flight is after each try, and what came out. `D` is `2 * N + 12`, and `C` is `2 * N + 5 * F`.
///
/// All of it is on the stack. For a humanoid, that takes a thread with a few GB of it, of which it uses some 100 MB.
pub fn find<
    const N: usize,
    const F: usize,
    const R: usize,
    const D: usize,
    const C: usize,
    const H: usize,
>(
    jump: &Jump<N, F, R>,
    effort: impl Fn(&State<f64, N>, &Aim<f64, N, F>) -> Option<Effort<f64, N, F>>,
    mut tell: impl FnMut(f64, Option<&Decision<f64, N>>),
) -> Option<Box<Ilqr<f64, Jump<N, F, R>, D, N, H, C>>> {
    let mut hop = *jump;
    let mut more = MORE;
    hop.flight = HOP.min(jump.flight);
    let mut planner = Box::new(
        Ilqr::new(hop, STEP)
            .with_iterations(ROUNDS)
            .with_limits(0.005, 100.0),
    );
    planner.suggest(hop.idea(effort));
    let start = Noted(jump.start, SVector::zeros());
    let (mut good, mut tries) = (None, 0);
    loop {
        let is_last = hop.flight >= jump.flight - 1e-9;
        planner.task_mut().flight = hop.flight;
        if is_last {
            planner = Box::new(planner.with_iterations(LAST_ROUNDS));
        }
        let decision = planner.step(&start, Elapsed::seconds(0.0));
        tell(hop.flight, decision.as_ref());
        if let Some(decision) = decision.filter(|decision| decision.excess < BAD) {
            if is_last && decision.status == Status::Solved {
                return Some(planner);
            }
            good = Some((hop.flight, planner.state()));
        } else {
            // It grew too fast, so go back to the last one that was fine.
            more *= 0.5;
            if more < 1e-3 {
                return None;
            }
            let (flight, state) = good?;
            hop.flight = flight;
            planner.restore(state);
        }
        if is_last {
            tries += 1;
            if tries > LAST_TRIES {
                return None;
            }
        }
        hop.flight = (hop.flight + more).min(jump.flight);
    }
}

/// `D` is `2 * N + 12`, and `C` is `2 * N + 5 * F`.
impl<const N: usize, const F: usize, const R: usize, const D: usize, const C: usize>
    AnyTask<f64, D, N, C> for Jump<N, F, R>
{
    type State = Moving<f64, N, R>;

    fn next<T: Number<f64>>(
        &self,
        step: usize,
        before: &Moving<T, N, R>,
        input: &SVector<T, N>,
    ) -> Moving<T, N, R> {
        self.go(step, before, input)
    }

    fn cost<T: Number<f64>>(
        &self,
        step: usize,
        Noted(state, _): &Moving<T, N, R>,
        input: &SVector<T, N>,
    ) -> T {
        let effort = input.iter().fold(T::zero(), |sum, x| sum + x.squared());
        let haste = state.speeds.joints.iter();
        let haste = haste.fold(T::zero(), |sum, x| sum + x.squared());
        let after = if step < self.air[1] { 0.02 } else { 1.0 };
        effort * 0.05 + haste * HASTE + self.off(state, [0.1 * after, 0.002 * after])
    }

    fn final_cost<T: Number<f64>>(&self, Noted(state, _): &Moving<T, N, R>) -> T {
        self.off(state, [10.0, 1.0])
    }

    fn allowed(&self) -> impl Set<f64, N> {
        Range::within(1.0)
    }

    fn excess<T: Number<f64>>(
        &self,
        step: usize,
        Noted(state, notes): &Moving<T, N, R>,
        _: &SVector<T, N>,
    ) -> SVector<T, C> {
        const { assert!(C == 2 * N + 5 * F) };
        SVector::from_fn(|i, _| {
            if i < 3 * F {
                // The ground cannot pull, and a foot slides if it pushes too much sideways. In the air, feet stay above the ground.
                let friction = self.feet[i / 3].friction;
                let share = if i % 3 == 2 && !self.flies(step) {
                    friction
                } else {
                    1.0
                };
                notes[i] * share
            } else if i < 4 * F {
                // When it lands, all feet are on the ground.
                if step + 1 == self.air[1] {
                    notes[3 * (i - 3 * F) + 2]
                } else {
                    T::zero()
                }
            } else if i < 5 * F {
                let f = i - 4 * F;
                // No foot can take more than that.
                if self.flies(step) {
                    T::zero()
                } else {
                    notes[3 * f + 2] - self.feet[f].strongest / self.weight()
                }
            } else {
                let i = i - 5 * F;
                if i < N {
                    -state.positions[i] + self.ends[0][i]
                } else {
                    state.positions[i - N] - self.ends[1][i - N]
                }
            }
        })
    }

    fn limit(&self, row: usize) -> Limit {
        if row >= 4 * F {
            Limit::NotAbove
        } else if row >= 3 * F {
            Limit::Zero
        } else if row % 3 == 2 {
            Limit::Axis
        } else {
            Limit::Side
        }
    }
}

/// A jump that somebody has planned, to write down and to follow.
#[derive(Clone, Debug)]
pub struct Planned<S: Scalar, const N: usize> {
    /// Where the robot is before each step, and after the last one.
    pub states: Vec<State<S, N>>,
    /// What its motors do in each step, in N m.
    pub torques: Vec<SVector<S, N>>,
    /// In which step its feet leave the ground, and in which they are back.
    pub air: [usize; 2],
}

impl<const N: usize> Planned<f64, N> {
    /// What a planner has found.
    pub fn new<const F: usize, const R: usize, const D: usize, const C: usize, const H: usize>(
        planner: &Ilqr<f64, Jump<N, F, R>, D, N, H, C>,
    ) -> Self {
        let plan = planner.plan();
        let jump = planner.task();
        let at = |x: &SVector<f64, D>| Moving::<f64, N, R>::at(x).0;
        let before = plan.states().column_iter().map(|x| at(&x.into_owned()));
        Self {
            states: before.chain([at(plan.end())]).collect(),
            torques: plan
                .inputs()
                .column_iter()
                .zip(plan.states().column_iter())
                .map(|(u, x)| {
                    let speeds = at(&x.into_owned()).speeds.joints;
                    SVector::from_fn(|i, _| u[i] * jump.most(i, speeds[i]))
                })
                .collect(),
            air: jump.air,
        }
    }

    /// As lines of text: `name.states` with 13 + 2 `N` numbers for each, `name.torques` and `name.air`.
    pub fn write(&self, name: &str) -> String {
        let line = |part: &str, numbers: Vec<f64>| {
            let numbers: Vec<String> = numbers.iter().map(|x| format!("{x:.9}")).collect();
            format!("{name}.{part} = {}\n", numbers.join(" "))
        };
        let states = self.states.iter().flat_map(|state| {
            let State {
                pose,
                positions,
                speeds,
            } = state;
            let turn = pose.turn.coords;
            let mut row: Vec<f64> = pose.place.iter().chain(turn.iter()).copied().collect();
            row.extend(positions.iter());
            row.extend(speeds.moving.iter().chain(speeds.turning.iter()));
            row.extend(speeds.joints.iter());
            row
        });
        let torques = self.torques.iter().flat_map(|x| x.iter().copied());
        [
            line("states", states.collect()),
            line("torques", torques.collect()),
            line("air", self.air.map(|k| k as f64).to_vec()),
        ]
        .concat()
    }

    /// What [`write`](Self::write) wrote. `None` if it is not there.
    pub fn read(text: &str, name: &str) -> Option<Self> {
        let numbers = |part: &str| -> Option<Vec<f64>> {
            let start = format!("{name}.{part} = ");
            let line = text.lines().find_map(|line| line.strip_prefix(&start))?;
            line.split(' ').map(|x| x.parse().ok()).collect()
        };
        let states = numbers("states")?;
        let states = states.chunks_exact(13 + 2 * N).map(|x| {
            let turn = Quaternion::from(Vector4::from_column_slice(&x[3..7]));
            State {
                pose: Pose {
                    place: Vector3::from_column_slice(&x[..3]),
                    turn: UnitQuaternion::new_normalize(turn),
                },
                positions: SVector::from_column_slice(&x[7..7 + N]),
                speeds: Whole {
                    moving: Vector3::from_column_slice(&x[7 + N..10 + N]),
                    turning: Vector3::from_column_slice(&x[10 + N..13 + N]),
                    joints: SVector::from_column_slice(&x[13 + N..]),
                },
            }
        });
        let air = numbers("air")?;
        Some(Self {
            states: states.collect(),
            torques: numbers("torques")?
                .chunks_exact(N)
                .map(SVector::from_column_slice)
                .collect(),
            air: [air[0] as usize, air[1] as usize],
        })
    }

    /// The same for a controller with other numbers.
    pub fn cast<S: Real>(&self) -> Planned<S, N> {
        Planned {
            states: self.states.iter().map(State::cast).collect(),
            torques: self.torques.iter().map(|x| x.map(real)).collect(),
            air: self.air,
        }
    }
}

impl<S: Real, const N: usize> Planned<S, N> {
    /// How the robot should speed up at some time to stay on the plan: as planned, and springs and dampers pull it back. The aim is about its center of mass.
    ///
    /// It never lands just where it should. So what counts is where it is compared to its feet while it stands, and where its feet are compared to the rest while it flies.
    pub fn follow<const F: usize>(
        &self,
        robot: &Floating<S, N>,
        feet: &[Foot<S>; F],
        time: f64,
        state: &State<S, N>,
    ) -> Aim<S, N, F> {
        let steps = self.torques.len();
        let k = ((time / STEP) as usize).min(steps);
        let from = &self.states[k];
        // Before the start and after the end, it stays there.
        let moves_on = time >= 0.0 && k < steps;
        let to = &self.states[if moves_on { k + 1 } else { k }];
        let part: S = real(if moves_on {
            time / STEP - k as f64
        } else {
            0.0
        });
        let share: S = real(if moves_on { 1.0 / STEP } else { 0.0 });
        let between = |a: Vector3<S>, b: Vector3<S>| a + (b - a) * part;
        let moves = |state: &State<S, N>| robot.momentum(state)[0] / robot.total_mass();
        let lands =
            |state: &State<S, N>| feet.map(|foot| robot.moving_point(state, foot.link, &foot.at));

        let (spring, damper): (S, S) = (real(200.0), real(28.0));
        let (first, last) = (moves(from), moves(to));
        let flies = self.air[0] <= k && k < self.air[1];
        let (now, start, end) = (lands(state), lands(from), lands(to));
        let own = robot.center_of_mass(state);
        let planned = between(robot.center_of_mass(from), robot.center_of_mass(to));
        let shift = if flies {
            own - planned
        } else {
            let sum = (0..F).fold(Vector3::zeros(), |sum, f| {
                sum + now[f].0 - between(start[f].0, end[f].0)
            });
            sum / real::<S>(F as f64)
        };
        let shift = Vector3::new(shift.x, shift.y, S::zero());
        let center = planned + shift;
        let moving = (last - first) * share
            + (center - own) * spring
            + (between(first, last) - moves(state)) * damper;
        let way = to.pose.minus(&from.pose).fixed_rows::<3>(3) * part;
        let turn = from.pose.turn * UnitQuaternion::from_scaled_axis(way);
        let off = Pose { turn, ..state.pose }.minus(&state.pose);
        let (a, b) = (&from.speeds, &to.speeds);
        let turning = (b.turning - a.turning) * share
            + off.fixed_rows::<3>(3) * spring
            + (between(a.turning, b.turning) - state.speeds.turning) * damper;
        let joints = (b.joints - a.joints) * share
            + (from.positions + (to.positions - from.positions) * part - state.positions) * spring
            + (a.joints + (b.joints - a.joints) * part - state.speeds.joints) * damper;
        let feet = core::array::from_fn(|f| {
            if !flies {
                return Step::Stands(Vector3::z());
            }
            let speed = between(start[f].1, end[f].1);
            Step::Swings(
                (end[f].1 - start[f].1) * share
                    + (between(start[f].0, end[f].0) + shift - now[f].0) * spring
                    + (speed - now[f].1) * damper,
            )
        });
        Aim {
            accelerations: Whole {
                moving,
                turning,
                joints,
            },
            feet,
        }
    }
}
