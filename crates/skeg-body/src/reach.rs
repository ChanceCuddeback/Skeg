//! Where a hand should be.

use skeg::{
    manifold::Manifold,
    nalgebra::{ComplexField, Vector3},
    real::{Real, real},
};

use crate::{Floating, Pose, Pull, State, Whole};

/// A part of a robot that should be somewhere, such as a hand, a tool, a camera or a foot.
///
/// It says what that asks of all joints and of the base, as six [`Pull`]s: three for its place and three for how it is turned. There are two kinds of them:
///
/// - [`steps`](Self::steps) say how to move to get there, for a [`Posture`](crate::Posture). (Inverse kinematics.)
/// - [`pulls`](Self::pulls) say how to speed up to get there and stay there, for a [`WholeBody`](crate::WholeBody). (Operational space control.)
#[derive(Clone, Copy, Debug)]
#[doc(alias = "end effector")]
#[doc(alias = "inverse kinematics")]
pub struct Reach<S: Real> {
    /// The link that it is on, or `None` for the base.
    pub link: Option<usize>,
    /// Where it is on that link, and how it is turned there.
    pub at: Pose<S>,
    /// How bad it is if it is off by 1 m or 1 m/s², and by 1 rad or 1 rad/s². Twice as much counts four times. With 0, it does not matter, such as how a ball is turned.
    pub weights: [S; 2],
}

/// Where a [`Reach`] should be, and how it should move there.
#[derive(Clone, Copy, Debug)]
pub struct Sought<S: Real> {
    /// Where, in the room.
    pub pose: Pose<S>,
    /// How fast it should move, in the axes of the room, in m/s.
    pub moving: Vector3<S>,
    /// How fast it should turn, about its own axes, in rad/s.
    pub turning: Vector3<S>,
}

impl<S: Real> Reach<S> {
    /// Where it is now.
    ///
    /// # Panics
    ///
    /// If there is no such link. That is so for all methods here.
    pub fn pose<const N: usize>(&self, robot: &Floating<S, N>, state: &State<S, N>) -> Pose<S> {
        Pose {
            place: robot.point(state, self.link, &self.at.place),
            turn: robot.turn(state, self.link) * self.at.turn,
        }
    }

    /// How fast it moves, in the axes of the room, and how fast it turns, about its own axes.
    pub fn speeds<const N: usize>(
        &self,
        robot: &Floating<S, N>,
        state: &State<S, N>,
    ) -> [Vector3<S>; 2] {
        let (_, moving) = robot.moving_point(state, self.link, &self.at.place);
        let [turning, _] = robot.turning(state, &Whole::zeros(), self.link);
        [moving, self.pose(robot, state).turn.inverse() * turning]
    }

    /// How the robot has to move to bring it there, if everything were as straight as it is close to here. Do it again from where that leads.
    pub fn steps<const N: usize>(
        &self,
        robot: &Floating<S, N>,
        state: &State<S, N>,
        goal: &Pose<S>,
    ) -> [Option<Pull<S, N>>; 6] {
        let here = self.pose(robot, state);
        let missing = goal.minus(&here);
        self.rows(robot, state, &here, |i| missing[i])
    }

    /// How the robot has to speed up so that it goes there and stays there, as if a spring and a damper pulled it. With a `stiffness` of 100/s², a small error is mostly gone after 0.4 s.
    pub fn pulls<const N: usize>(
        &self,
        robot: &Floating<S, N>,
        state: &State<S, N>,
        sought: &Sought<S>,
        stiffness: S,
    ) -> [Option<Pull<S, N>>; 6] {
        let here = self.pose(robot, state);
        let missing = sought.pose.minus(&here);
        let [moving, turning] = self.speeds(robot, state);
        let slower = [sought.moving - moving, sought.turning - turning];
        // Something that goes round speeds up, also if no joint does.
        let still = Whole::zeros();
        let anyway = [
            robot.speeding_point(state, &still, self.link, &self.at.place),
            here.turn.inverse() * robot.turning(state, &still, self.link)[1],
        ];
        let damper = ComplexField::sqrt(stiffness) * real(2.0);
        self.rows(robot, state, &here, |i| {
            let (part, axis) = (i / 3, i % 3);
            missing[i] * stiffness + slower[part][axis] * damper - anyway[part][axis]
        })
    }

    /// How it moves along each axis of the room and turns about each of its own, for each way in which the robot can move.
    fn rows<const N: usize>(
        &self,
        robot: &Floating<S, N>,
        state: &State<S, N>,
        here: &Pose<S>,
        by: impl Fn(usize) -> S,
    ) -> [Option<Pull<S, N>>; 6] {
        core::array::from_fn(|i| {
            let weight = self.weights[i / 3];
            let axis = Vector3::ith(i % 3, S::one());
            // What a force or a moment of 1 does to each joint is also how the hand moves with that joint.
            (weight > S::zero()).then(|| Pull {
                along: if i < 3 {
                    robot.push(state, self.link, &self.at.place, &axis)
                } else {
                    robot.twist(state, self.link, &(here.turn * axis))
                },
                by: by(i),
                weight,
            })
        })
    }
}
