//! Plans a jump for any robot with legs, with its whole body.
//!
//! Nothing here is about one robot. It gets one, with its feet and how it stands, and says which torques bring it through the air. The planner is
//! [`Ilqr`](skeg::optimize::ilqr::Ilqr), and what it plans with is the full model of the robot, with a base that is free to turn.

use skeg::{
    Controller, Elapsed,
    manifold::{Manifold, Noted},
    nalgebra::{SMatrix, SVector, Vector3},
    optimize::{
        AnyTask, Decision, Limit, Number, Status,
        ilqr::Ilqr,
        sets::{Range, Set},
    },
};
use skeg_body::{Aim, Effort, Floating, Foot, Hold, State, Step, Whole};

/// How long a step of the plan is while it stands, in s.
pub const STEP: f64 = 0.02;
/// How soon a foot that lands a bit too high or too low goes to the ground, in 1/s.
const SETTLE: f64 = 5.0;

/// How much the ground gives way, in m/s² per N. The corners of a foot that lands do not fit exactly.
const GIVE: f64 = 1e-3;

/// How long the first hop is, and by how much each one is longer, in s.
const HOP: f64 = 0.1;
const MORE: f64 = 0.02;
/// A hop that breaks a limit by more than this is worse than none.
const BAD: f64 = 0.5;
/// How much it thinks about each hop, and about the last one.
const ROUNDS: u32 = 12;
const LAST_ROUNDS: u32 = 200;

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
            let (spring, damper) = if k < self.air[1] { (400.0, 40.0) } else { (100.0, 20.0) };
            let time: f64 = (0..k).map(|k| self.seconds(k)).sum();
            let joints = (self.goal.positions - state.positions) * spring
                - state.speeds.joints * damper;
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
                        moving: change
                            + (place - center) * spring
                            + (speed - moves) * damper,
                        turning: upright.fixed_rows::<3>(3) * spring
                            - state.speeds.turning * damper,
                        joints,
                    },
                    feet: [Step::Stands(Vector3::z()); F],
                };
                effort(state, &aim).expect("a robot that stands").torques
            };
            let input = torques
                .component_div(&self.strongest)
                .map(|x| x.clamp(-1.0, 1.0));
            now = self.go(k, &now, &input);
            input
        }))
    }

    /// One step of the model.
    fn go<T: Number<f64>>(
        &self,
        step: usize,
        Noted(state, _): &Moving<T, N, R>,
        input: &SVector<T, N>,
    ) -> Moving<T, N, R> {
        let motors = Whole {
            joints: SVector::from_fn(|i, _| input[i] * self.strongest[i]),
            ..Whole::zeros()
        };
        let holds = self.feet.map(|foot| {
            (!self.flies(step)).then(|| {
                // It stops within this step, also if it has just landed.
                let (place, speed) = self.robot.moving_point(state, foot.link, &foot.at);
                let mut speeding = speed.map(|speed| speed * (-1.0 / STEP));
                speeding.z -= place.z * (SETTLE / STEP);
                Hold {
                    link: foot.link,
                    at: foot.at,
                    speeding,
                    give: GIVE,
                }
            })
        });
        let held = self.robot.held::<T, F, R>(state, &motors, &holds);
        let next = state.coast(&held.accelerations, self.seconds(step));
        let notes = SVector::from_fn(|i, _| {
            let (f, axis) = (i / 3, i % 3);
            if !self.flies(step) {
                held.pushes[f][axis] / self.weight()
            } else if axis < 2 {
                T::zero()
            } else {
                let foot = &self.feet[f];
                self.robot.point(&next, foot.link, &foot.at).z
            }
        });
        Noted(next, notes)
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
/// `effort` is as for [`Jump::idea`], and `tell` hears how long the flight is after each try, and what came out. `D` is `2 * N + 12`, and `C` is `2 * N + 4 * F`.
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
    let mut good = None;
    loop {
        let is_last = hop.flight >= jump.flight;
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
        if is_last && good.is_some_and(|(flight, _)| flight >= jump.flight) {
            return None;
        }
        hop.flight = (hop.flight + more).min(jump.flight);
    }
}

/// `D` is `2 * N + 12`, and `C` is `2 * N + 4 * F`.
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
        let after = if step < self.air[1] { 0.02 } else { 1.0 };
        effort * 0.05 + self.off(state, [0.1 * after, 0.002 * after])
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
        const { assert!(C == 2 * N + 4 * F) };
        SVector::from_fn(|i, _| {
            if i < 3 * F {
                // The ground cannot pull, and a foot slides if it pushes too much sideways. In the air, feet stay above the ground.
                let friction = self.feet[i / 3].friction;
                let share = if i % 3 == 2 && !self.flies(step) { friction } else { 1.0 };
                notes[i] * share
            } else if i < 4 * F {
                // When it lands, all feet are on the ground.
                if step + 1 == self.air[1] {
                    notes[3 * (i - 3 * F) + 2]
                } else {
                    T::zero()
                }
            } else {
                let i = i - 4 * F;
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
