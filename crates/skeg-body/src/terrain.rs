//! What the ground is like, for everything that walks on it.

use skeg::nalgebra::{Vector2, Vector3};

/// What the ground is like at one place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot<S> {
    /// How high it is, in the axes of the room, in m.
    pub height: S,
    /// Which way it pushes, in the axes of the room, with a length of 1. Straight up if it is level.
    pub up: Vector3<S>,
}

/// Something that knows the ground, such as a map from a camera, or what the feet have felt so far.
///
/// [`Walk::step_on`](crate::Walk::step_on) asks it where feet land. Anything can answer, so a robot can begin with what its feet feel, and get eyes later.
pub trait Terrain<S> {
    /// What the ground is like there, in the axes of the room. `None` if it does not know.
    fn spot(&self, place: &Vector2<S>) -> Option<Spot<S>>;

    /// The closest place to this one where a foot can stand, at most so many m `within` it. `None` if there is none, or if it does not know: then, [`spot`](Self::spot) is `None` too.
    ///
    /// Unless somebody knows better, every place that it knows is fine.
    fn safe(&self, place: &Vector2<S>, within: S) -> Option<Vector2<S>>
    where
        S: Copy,
    {
        let _ = within;
        self.spot(place).map(|_| *place)
    }
}

/// Knows nothing. Then, a robot expects level ground at the height of the feet that it stands on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Unknown;

impl<S> Terrain<S> for Unknown {
    fn spot(&self, _: &Vector2<S>) -> Option<Spot<S>> {
        None
    }
}

/// The first one that knows a place says what it is like.
impl<S, A: Terrain<S>, B: Terrain<S>> Terrain<S> for (A, B) {
    fn spot(&self, place: &Vector2<S>) -> Option<Spot<S>> {
        self.0.spot(place).or_else(|| self.1.spot(place))
    }

    fn safe(&self, place: &Vector2<S>, within: S) -> Option<Vector2<S>>
    where
        S: Copy,
    {
        if self.0.spot(place).is_some() {
            self.0.safe(place, within)
        } else {
            self.1.safe(place, within)
        }
    }
}

impl<S, T: Terrain<S> + ?Sized> Terrain<S> for &T {
    fn spot(&self, place: &Vector2<S>) -> Option<Spot<S>> {
        (**self).spot(place)
    }

    fn safe(&self, place: &Vector2<S>, within: S) -> Option<Vector2<S>>
    where
        S: Copy,
    {
        (**self).safe(place, within)
    }
}
