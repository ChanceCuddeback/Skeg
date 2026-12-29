use std::error::Error;

use skeg_body::BadTree;

/// Why a file is no robot that `skeg-body` can work with.
#[derive(thiserror::Error, Debug)]
#[non_exhaustive]
pub enum BadRobot {
    /// It is not URDF, or a number in it is not one. Its [`source`](Error::source) says more.
    #[error("this is not a URDF file")]
    Syntax(#[source] Box<dyn Error + Send + Sync>),
    /// Two links or two joints have the same name.
    #[error("there are two of `{0}`")]
    Twice(String),
    /// A joint holds a link that is not in the file, or hangs on one.
    #[error("joint `{joint}` needs a link `{link}`, and there is none")]
    NoLink {
        /// The joint.
        joint: String,
        /// The link that is missing.
        link: String,
    },
    /// Two joints hold the same link, so there is a closed loop.
    #[error("two joints hold link `{0}`")]
    TwoParents(String),
    /// A robot has one link that no joint holds. Here, there are several, or none.
    #[error("exactly one link must hang on no joint, but these do: {0:?}")]
    Roots(Vec<String>),
    /// These joints go round in a circle that nothing holds.
    #[error("nothing holds these joints: {0:?}")]
    Circle(Vec<String>),
    /// It is no hinge, no slider and not fixed. A floating joint is fine if it holds the first link that weighs something, because a base can be free.
    #[error("joint `{joint}` is {kind}, and there is nothing like that in skeg-body")]
    Kind {
        /// The joint.
        joint: String,
        /// What the file calls it.
        kind: &'static str,
    },
    /// The axis of a joint has no direction.
    #[error("the axis of joint `{0}` has no direction")]
    Axis(String),
    /// The lower end of a joint is above the upper one.
    #[error("the lower end of joint `{0}` is above the upper one")]
    Ends(String),
    /// The mass of a link is negative or not finite.
    #[error("link `{0}` has a mass that nothing has")]
    Mass(String),
    /// The joint does not move freely, because it follows another one, as the second finger of many grippers does. See [`Robot::hold`](crate::Robot::hold).
    #[error("joint `{joint}` follows `{other}`, which skeg-body cannot do. Hold it still instead")]
    Follows {
        /// The joint.
        joint: String,
        /// The one that it follows.
        other: String,
    },
    /// There is no joint with this name, or it is fixed.
    #[error("no joint `{0}` moves")]
    NoJoint(String),
    /// A joint cannot be held at a position that is not finite.
    #[error("joint `{0}` cannot be held at a position that is not finite")]
    Position(String),
    /// The robot has another number of joints.
    #[error("the robot has {has} joints, and not {wanted}")]
    Count {
        /// So many as it has.
        has: usize,
        /// So many as somebody asked for.
        wanted: usize,
    },
    /// What a joint carries cannot be, together with all that is fixed to it.
    #[error("what joint `{joint}` carries cannot be")]
    Carried {
        /// The joint.
        joint: String,
        /// Why.
        source: BadTree,
    },
    /// The first link cannot be a free base. Most often, it has no mass, because the robot is meant to be bolted down.
    #[error("the first link cannot be free")]
    Base(#[source] BadTree),
}
