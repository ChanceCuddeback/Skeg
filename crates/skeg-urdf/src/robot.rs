use skeg::nalgebra::{Matrix3, Rotation3, Vector3};
use skeg_body::{BadTree, Base, Floating, Joint, Link, Motor, Tree};

use crate::{BadRobot, read, write};

/// A robot from a URDF file, as `skeg-body` wants it.
///
/// Only what moves is a link here: each has one joint, and everything that is fixed to it is part of it. [`part`](Self::part) finds the links of the file again.
#[derive(Clone, Debug, PartialEq)]
pub struct Robot {
    pub(crate) name: String,
    pub(crate) base: Base<f64>,
    pub(crate) links: Vec<Link<f64>>,
    pub(crate) joints: Vec<JointInfo>,
    pub(crate) parts: Vec<Part>,
    pub(crate) doubtful: Vec<String>,
}

/// What the file says about a joint, apart from the numbers in its [`Link`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct JointInfo {
    /// What the file calls it.
    pub name: String,
    /// The joint that it follows, if it does not move freely. (`mimic`.)
    pub follows: Option<String>,
    /// How far it can go, in rad or m. `None` if it goes round and round, or if the file does not say.
    pub ends: Option<[f64; 2]>,
    /// The most that its motor can do, in N m or N. (`effort`.) `None` if the file does not say, or says 0, as many do that nobody filled in.
    pub strongest: Option<f64>,
    /// How fast it can go, in rad/s or m/s. `None` as for `strongest`.
    pub fastest: Option<f64>,
    /// How much it resists for each rad/s or m/s, in N m or N. `skeg-body` does not use it.
    pub damping: f64,
    /// How much it resists as soon as it moves, in N m or N. `skeg-body` does not use it.
    pub friction: f64,
}

impl JointInfo {
    /// Its motor, as far as the file knows it: equally strong until it is as fast as it can be, and then nothing. A real one gets weaker before that, so ask its maker.
    ///
    /// `None` if the file does not say how strong it is. If it does not say how fast it is, that has no end.
    pub fn motor(&self) -> Option<Motor<f64>> {
        let strongest = self.strongest?;
        let fastest = self.fastest.unwrap_or(f64::INFINITY);
        Some(Motor::new(strongest, strongest, fastest, fastest))
    }
}

/// Where a link of the file is.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Part {
    /// What the file calls it.
    pub name: String,
    /// The link in [`Robot::links`] that it is, or is fixed to. `None` for the base.
    pub link: Option<usize>,
    /// Its origin, in the axes of that link.
    pub place: Vector3<f64>,
    /// How its axes are turned compared to those of that link.
    pub turn: Rotation3<f64>,
}

impl Robot {
    /// Reads the text of a URDF file. For a `.xacro`, run `xacro` first.
    ///
    /// The joints have the order of the file, except that each comes after the one that carries it.
    ///
    /// # Errors
    ///
    /// If it is no URDF file, or no tree of hinges and sliders. See [`BadRobot`].
    pub fn read(text: &str) -> Result<Self, BadRobot> {
        read::read(text)
    }

    /// Its name in the file.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The first link, with everything that is fixed to it.
    pub const fn base(&self) -> &Base<f64> {
        &self.base
    }

    /// What moves. The base is not among them.
    ///
    /// The z axis of each is that of its joint, so its axes can be turned compared to those in the file. The number of a link is also that of its joint.
    pub fn links(&self) -> &[Link<f64>] {
        &self.links
    }

    /// The joints of [`links`](Self::links).
    pub fn joints(&self) -> &[JointInfo] {
        &self.joints
    }

    /// The number of a joint.
    pub fn joint(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|joint| joint.name == name)
    }

    /// All links of the file.
    pub fn parts(&self) -> &[Part] {
        &self.parts
    }

    /// Where a link of the file is, also if it is fixed to another one, such as `tool0` or a foot.
    pub fn part(&self, name: &str) -> Option<&Part> {
        self.parts.iter().find(|part| part.name == name)
    }

    /// Links of the file whose mass and inertia no body has together. Somebody guessed them, or made a mistake.
    ///
    /// Their numbers are used all the same. [`tree`](Self::tree) refuses such a link if a joint carries it alone, but not if it is fixed to something that is heavy enough to hide it.
    /// Other programs replace them without a word or with a warning, so they may answer something else for this robot.
    pub fn doubtful(&self) -> &[String] {
        &self.doubtful
    }

    /// The same robot with a joint that never moves, such as the fingers of a gripper. The joints after it move up by one.
    ///
    /// # Errors
    ///
    /// If no joint that moves has this name, or if the position is not finite.
    pub fn hold(mut self, joint: &str, position: f64) -> Result<Self, BadRobot> {
        let held = self
            .joint(joint)
            .ok_or_else(|| BadRobot::NoJoint(joint.into()))?;
        if !position.is_finite() {
            return Err(BadRobot::Position(joint.into()));
        }
        self.joints.remove(held);
        let link = self.links.remove(held);
        let at = match link.joint {
            Joint::Hinge => Frame {
                place: link.place,
                turn: link.turn * Rotation3::from_axis_angle(&Vector3::z_axis(), position),
            },
            Joint::Slider => Frame {
                place: link.place + link.turn * Vector3::new(0.0, 0.0, position),
                turn: link.turn,
            },
        };
        // What was on it is on its parent now, and the later ones have moved up.
        let moved =
            |on: &mut Option<usize>, place: &mut Vector3<f64>, turn: &mut Rotation3<f64>| {
                if *on == Some(held) {
                    let now = at.then(&Frame {
                        place: *place,
                        turn: *turn,
                    });
                    (*on, *place, *turn) = (link.parent, now.place, now.turn);
                } else if let Some(i) = on
                    && *i > held
                {
                    *i -= 1;
                }
            };
        for other in &mut self.links {
            moved(&mut other.parent, &mut other.place, &mut other.turn);
        }
        for part in &mut self.parts {
            moved(&mut part.link, &mut part.place, &mut part.turn);
        }
        let body = Base {
            mass: link.mass,
            center: link.center,
            inertia: link.inertia,
        };
        self.fix(link.parent, &at.carry(&body));
        Ok(self)
    }

    /// The robot with its base bolted down. `N` has to be the number of its joints.
    ///
    /// The base has the axes of the first link in the file, and its z axis points up.
    ///
    /// # Errors
    ///
    /// If it has another number of joints, if one of them follows another one, or if a link cannot be.
    pub fn tree<const N: usize>(&self) -> Result<Tree<f64, N>, BadRobot> {
        Tree::new(self.moving()?).map_err(|bad| self.name_it(bad))
    }

    /// The robot with a base that is free. `N` has to be the number of its joints.
    ///
    /// # Errors
    ///
    /// As for [`tree`](Self::tree), and if the first link has no mass or no inertia.
    pub fn floating<const N: usize>(&self) -> Result<Floating<f64, N>, BadRobot> {
        Floating::new(self.base, self.moving()?).map_err(|bad| self.name_it(bad))
    }

    /// A module in Rust with the same numbers, for a chip. It needs `skeg` and `skeg-body`, and no `std`.
    ///
    /// It has `base()`, `links()`, what the file says about each joint, and `part()`, which finds the links of the file.
    ///
    /// # Errors
    ///
    /// If a joint follows another one.
    pub fn rust_source(&self) -> Result<String, BadRobot> {
        self.all_move_freely()?;
        Ok(write::rust_source(self))
    }

    /// Makes a body a part of a link. It is in the axes of that link.
    pub(crate) fn fix(&mut self, to: Option<usize>, body: &Base<f64>) {
        let Some(i) = to else {
            self.base = joined(&self.base, body);
            return;
        };
        let link = &mut self.links[i];
        let both = joined(
            &Base {
                mass: link.mass,
                center: link.center,
                inertia: link.inertia,
            },
            body,
        );
        (link.mass, link.center, link.inertia) = (both.mass, both.center, both.inertia);
    }

    fn all_move_freely(&self) -> Result<(), BadRobot> {
        let follower = self
            .joints
            .iter()
            .find_map(|joint| Some((&joint.name, joint.follows.as_ref()?)));
        follower.map_or(Ok(()), |(joint, other)| {
            Err(BadRobot::Follows {
                joint: joint.clone(),
                other: other.clone(),
            })
        })
    }

    fn moving<const N: usize>(&self) -> Result<[Link<f64>; N], BadRobot> {
        self.all_move_freely()?;
        self.links[..].try_into().map_err(|_| BadRobot::Count {
            has: self.links.len(),
            wanted: N,
        })
    }

    /// Says which joint it is about.
    fn name_it(&self, bad: BadTree) -> BadRobot {
        let (BadTree::NoParent(i)
        | BadTree::NotFinite(i)
        | BadTree::Negative(i)
        | BadTree::Inertia(i)) = bad
        else {
            return BadRobot::Base(bad);
        };
        BadRobot::Carried {
            joint: self.joints[i].name.clone(),
            source: bad,
        }
    }
}

/// Where some axes are in others.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Frame {
    pub(crate) place: Vector3<f64>,
    pub(crate) turn: Rotation3<f64>,
}

impl Frame {
    pub(crate) fn origin() -> Self {
        Self {
            place: Vector3::zeros(),
            turn: Rotation3::identity(),
        }
    }

    /// Something that is in these axes, in those that these are in.
    pub(crate) fn then(&self, inner: &Self) -> Self {
        Self {
            place: self.place + self.turn * inner.place,
            turn: self.turn * inner.turn,
        }
    }

    /// The same for a body.
    pub(crate) fn carry(&self, body: &Base<f64>) -> Base<f64> {
        Base {
            mass: body.mass,
            center: self.place + self.turn * body.center,
            inertia: self.turn * body.inertia * self.turn.transpose(),
        }
    }
}

/// Two bodies as one, both in the same axes.
fn joined(one: &Base<f64>, other: &Base<f64>) -> Base<f64> {
    let mass = one.mass + other.mass;
    // What has no mass has no center either. But files give it an inertia sometimes.
    let (center, spread) = if other.mass <= 0.0 {
        (one.center, Matrix3::zeros())
    } else if one.mass <= 0.0 {
        (other.center, Matrix3::zeros())
    } else {
        let apart = other.center - one.center;
        // The parallel axis theorem, for both at once.
        let spread = (Matrix3::from_diagonal_element(apart.norm_squared())
            - apart * apart.transpose())
            * (one.mass * other.mass / mass);
        (one.center + apart * (other.mass / mass), spread)
    };
    Base {
        mass,
        center,
        inertia: one.inertia + other.inertia + spread,
    }
}
