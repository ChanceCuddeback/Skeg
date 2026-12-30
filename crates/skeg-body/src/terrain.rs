//! What the ground is like, for everything that walks on it.

use skeg::nalgebra::{Vector2, Vector3};

use crate::steps::Region;
use skeg::real::{Real, real};

/// What the ground is like at one place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot<S> {
    /// How high it is, in the axes of the room, in m.
    pub height: S,
    /// Which way it pushes, in the axes of the room, with a length of 1. Straight up if it is level.
    pub up: Vector3<S>,
}

/// Ground where no foot can stand, such as the edge of a box, and what comes behind it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Brink<S> {
    /// How far the good ground goes, in m.
    pub ends: S,
    /// Where the next good ground begins, in m, and how much higher that is. `None` if nobody knows.
    pub next: Option<[S; 2]>,
}

impl<S: Real> Brink<S> {
    /// Looks along the ground from a place, in that direction and at most so far, in m. `None` if it is good all along, or if there is nothing to stand on at the place itself.
    ///
    /// It asks [`Terrain::safe`] every 2 cm. For something that knows no edges, every place that it knows is good.
    pub fn ahead(
        ground: &impl Terrain<S>,
        from: &Vector2<S>,
        way: &Vector2<S>,
        far: S,
    ) -> Option<Self> {
        let good = |k: usize| {
            let away = real::<S>(k as f64 * 0.02);
            let place = from + way * away;
            let is_good = ground.safe(&place, S::zero()).is_some();
            (
                away,
                ground
                    .spot(&place)
                    .filter(|_| is_good)
                    .map(|spot| spot.height),
            )
        };
        let mut last = None;
        let mut ends: Option<(S, S)> = None;
        for (away, height) in (0..).map(good).take_while(|(away, _)| *away <= far) {
            match (ends, last, height) {
                (None, _, Some(height)) => last = Some((away, height)),
                (None, Some(end), None) => ends = Some(end),
                (None, None, None) => {}
                (Some((ends, here)), _, Some(height)) => {
                    return Some(Self {
                        ends,
                        next: Some([away, height - here]),
                    });
                }
                (Some(_), ..) => {}
            }
        }
        ends.map(|(ends, _)| Self { ends, next: None })
    }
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

    /// Tells all flat pieces of ground that are at most so many m `within` a place, such as stairs or stones. If it tells none, every place is fine. For [`Walk::step_by`](crate::Walk::step_by).
    fn regions(&self, place: &Vector2<S>, within: S, tell: &mut dyn FnMut(Region<S>))
    where
        S: Copy,
    {
        let _ = (place, within, tell);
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

    fn regions(&self, place: &Vector2<S>, within: S, tell: &mut dyn FnMut(Region<S>))
    where
        S: Copy,
    {
        let mut is_any = false;
        self.0.regions(place, within, &mut |region| {
            is_any = true;
            tell(region);
        });
        if !is_any {
            self.1.regions(place, within, tell);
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

    fn regions(&self, place: &Vector2<S>, within: S, tell: &mut dyn FnMut(Region<S>))
    where
        S: Copy,
    {
        (**self).regions(place, within, tell);
    }
}
