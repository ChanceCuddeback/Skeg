//! How the motion of a robot with a free base changes with its state.

mod common;
mod robots;

use common::{Answers, Largest};
use robots::{POINT, each, off};
use skeg::{
    manifold::{Manifold, Space},
    nalgebra::{SVector, Vector3},
    optimize::{Number, Slope},
};
use skeg_body::{Hold, State, Whole};

fn answers() -> Answers {
    Answers::read(include_str!("reference/floating.txt"))
}

/// All numbers of a motion in a row.
fn row<T: Copy, const N: usize>(whole: &Whole<T, N>) -> Vec<T> {
    let base = whole.moving.iter().chain(whole.turning.iter());
    base.chain(whole.joints.iter()).copied().collect()
}

/// Compares slopes along all `D` ways to change a state with those from small steps.
fn compare<const N: usize, const D: usize>(
    state: &State<f64, N>,
    exact: &[Slope<f64, D>],
    f: impl Fn(&State<f64, N>) -> Vec<f64>,
    tolerance: f64,
) {
    let plain = f(state);
    assert_eq!(plain.len(), exact.len());
    let size = plain.iter().fold(1.0_f64, |most, x| most.max(x.abs()));
    for (exact, plain) in exact.iter().zip(&plain) {
        assert!((exact.value - plain).abs() < 1e-9 * size);
    }
    for j in 0..D {
        let mut small = SVector::<f64, D>::zeros();
        small[j] = 1e-5;
        let [more, less] = [small, -small].map(|step| f(&state.plus(&step)));
        for (i, exact) in exact.iter().enumerate() {
            let change = (more[i] - less[i]) / 2e-5;
            let wrong = (exact.slopes[j] - change).abs();
            assert!(wrong < tolerance * size, "{i} {j}: {exact:?} {change}");
        }
    }
}

fn varied<const N: usize, const D: usize>(state: &State<f64, N>) -> State<Slope<f64, D>, N> {
    state.moved(&SVector::from(Slope::inputs([0.0; D])))
}

fn slopes_are_right<const N: usize, const D: usize>() {
    each::<N>(&answers(), |case, _| {
        let (robot, state) = (&case.robot, &case.state);
        let there = varied::<N, D>(state);
        let still = Whole::<Slope<f64, D>, N>::zeros();
        let push = Vector3::new(3.0, -2.0, 5.0);
        let link = Some(N - 1);

        let a = robot.accelerations(&there, &still);
        let f = |state: &_| row(&robot.accelerations(state, &Whole::zeros()));
        compare(state, &row(&a), f, 1e-5);

        let pushed = robot.push(&there, link, &POINT, &push.map(Into::into));
        let f = |state: &_| row(&robot.push(state, link, &POINT, &push));
        compare(state, &row(&pushed), f, 1e-7);

        let speeding = robot.speeding_point(&there, &still, link, &POINT);
        let f = |state: &_| {
            let speeding = robot.speeding_point(state, &Whole::zeros(), link, &POINT);
            speeding.as_slice().to_vec()
        };
        compare(state, speeding.as_slice(), f, 1e-6);

        let (place, speed) = robot.moving_point(&there, link, &POINT);
        let f = |state: &_| {
            let (place, speed) = robot.moving_point(state, link, &POINT);
            [place, speed].iter().flatten().copied().collect()
        };
        compare(state, &[place, speed].concat_all(), f, 1e-6);

        let center = robot.center_of_mass(&there);
        let f = |state: &_| robot.center_of_mass(state).as_slice().to_vec();
        compare(state, center.as_slice(), f, 1e-6);

        // A step of a simulation. Its result is a state, so its slopes are those of the step to the plain result.
        let later = robot.step(state, &Whole::zeros(), 0.01);
        let moved: SVector<_, D> = later.step_to(&robot.step(&there, &still, 0.01));
        let f = |state: &_| {
            let step: SVector<f64, D> = robot.step(state, &Whole::zeros(), 0.01).minus(&later);
            step.as_slice().to_vec()
        };
        compare(state, moved.as_slice(), f, 1e-5);
    });
}

trait All<T> {
    fn concat_all(&self) -> Vec<T>;
}

impl<T: Copy> All<T> for [Vector3<T>; 2] {
    fn concat_all(&self) -> Vec<T> {
        self.iter().flat_map(|x| x.as_slice().to_vec()).collect()
    }
}

#[test]
fn slopes_along_the_state_are_those_of_small_steps() {
    slopes_are_right::<1, 14>();
    slopes_are_right::<3, 18>();
    slopes_are_right::<12, 36>();
}

/// `held` finds the pushes for which points speed up as they should, and what the robot does then.
#[test]
fn held_points_do_what_they_should() {
    each::<3>(&answers(), |case, _| {
        let (robot, state) = (&case.robot, &case.state);
        let forces = Whole {
            joints: SVector::repeat(0.7),
            ..Whole::zeros()
        };
        let wanted = Vector3::new(0.3, -0.5, 0.2);
        let holds = [
            Some(Hold {
                link: Some(2),
                at: POINT,
                speeding: wanted,
                give: 0.0,
            }),
            None,
            Some(Hold {
                link: None,
                at: -POINT,
                speeding: Vector3::zeros(),
                give: 0.0,
            }),
        ];
        let held = robot.held::<f64, 3, 9>(state, &forces, &holds);
        assert!(held.pushes[1].amax() < 1e-12);
        let mut all = forces;
        for (hold, push) in holds.iter().zip(&held.pushes) {
            let Some(hold) = hold else { continue };
            let speeding = robot.speeding_point(state, &held.accelerations, hold.link, &hold.at);
            assert!((speeding - hold.speeding).largest() < 1e-5);
            all = all + robot.push(state, hold.link, &hold.at, push);
        }
        let a = robot.accelerations(state, &all);
        let size = row(&a).iter().fold(1.0_f64, |most, x| most.max(x.abs()));
        assert!(off(&a, &held.accelerations) < 1e-6 * size);

        let there = varied::<3, 18>(state);
        let vary = |forces: &Whole<f64, 3>| Whole {
            moving: forces.moving.map(Into::into),
            turning: forces.turning.map(Into::into),
            joints: forces.joints.map(Into::into),
        };
        let varied = holds.map(|hold| {
            hold.map(|hold| Hold {
                link: hold.link,
                at: hold.at,
                speeding: hold.speeding.map(Into::into),
                give: 0.0,
            })
        });
        let slopes = robot.held::<Slope<f64, 18>, 3, 9>(&there, &vary(&forces), &varied);
        let mut exact = row(&slopes.accelerations);
        exact.extend(slopes.pushes.iter().flat_map(|push| push.iter().copied()));
        let f = |state: &_| {
            let held = robot.held::<f64, 3, 9>(state, &forces, &holds);
            let mut all = row(&held.accelerations);
            all.extend(held.pushes.iter().flat_map(|push| push.iter().copied()));
            all
        };
        compare(state, &exact, f, 1e-4);
    });
}

/// Four corners of one sole say the same thing twice. The pushes are the smallest ones that do it.
#[test]
fn more_points_than_needed_are_fine() {
    each::<3>(&answers(), |case, _| {
        let (robot, state) = (&case.robot, &case.state);
        let corners = [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]];
        // As fast as the corners of one body can.
        let holds = corners.map(|[x, y]| {
            let at = Vector3::new(0.1 * x, 0.05 * y, 0.02);
            Some(Hold {
                link: Some(2),
                at,
                speeding: robot.speeding_point(state, &case.accelerations, Some(2), &at),
                give: 0.0,
            })
        });
        let held = robot.held::<f64, 4, 12>(state, &Whole::zeros(), &holds);
        let size = held.pushes.iter().map(Largest::largest).fold(1.0, f64::max);
        let holds = holds.map(Option::unwrap);
        for hold in &holds {
            let speeding = robot.speeding_point(state, &held.accelerations, hold.link, &hold.at);
            assert!((speeding - hold.speeding).largest() < 1e-4);
        }
        // Two corners could push against each other, and nothing would move. They do not.
        let turn = state.pose.turn * robot.tree().turn(&state.positions, 2);
        for [a, b] in [[0, 1], [0, 2], [0, 3], [1, 2]] {
            let way = turn * (holds[a].at - holds[b].at).normalize();
            assert!((held.pushes[a] - held.pushes[b]).dot(&way).abs() < 1e-4 * size);
        }
    });
}

/// A number that knows its first and second derivative along one way.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Twice([f64; 3]);

impl Twice {
    fn chain(self, value: f64, slope: f64, bend: f64) -> Self {
        let [_, a, b] = self.0;
        Self([value, slope * a, slope * b + bend * a * a])
    }
}

mod twice {
    use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

    use num_traits::{One, Zero};

    use super::{Number, Twice};

    impl Number<f64> for Twice {
        fn value(self) -> f64 {
            self.0[0]
        }
        fn constant(value: f64) -> Self {
            value.into()
        }
        fn sin_cos(self) -> (Self, Self) {
            let (sin, cos) = self.0[0].sin_cos();
            (self.chain(sin, cos, -sin), self.chain(cos, -sin, -cos))
        }
        fn sqrt(self) -> Self {
            let root = self.0[0].sqrt();
            self.chain(root, 0.5 / root, -0.25 / (root * self.0[0]))
        }
        fn exp(self) -> Self {
            unimplemented!("no robot needs it")
        }
        fn ln(self) -> Self {
            unimplemented!("no robot needs it")
        }
        fn tanh(self) -> Self {
            unimplemented!("no robot needs it")
        }
        fn atan2(self, _: Self) -> Self {
            unimplemented!("no robot needs it")
        }
    }
    impl From<f64> for Twice {
        fn from(value: f64) -> Self {
            Self([value, 0.0, 0.0])
        }
    }
    impl Zero for Twice {
        fn zero() -> Self {
            0.0.into()
        }
        fn is_zero(&self) -> bool {
            *self == Self::zero()
        }
    }
    impl One for Twice {
        fn one() -> Self {
            1.0.into()
        }
    }
    impl Neg for Twice {
        type Output = Self;
        fn neg(self) -> Self {
            Self(self.0.map(|x| -x))
        }
    }
    impl Add for Twice {
        type Output = Self;
        fn add(self, other: Self) -> Self {
            Self(core::array::from_fn(|i| self.0[i] + other.0[i]))
        }
    }
    impl Sub for Twice {
        type Output = Self;
        fn sub(self, other: Self) -> Self {
            Self(core::array::from_fn(|i| self.0[i] - other.0[i]))
        }
    }
    impl Mul for Twice {
        type Output = Self;
        fn mul(self, other: Self) -> Self {
            let ([a, b, c], [d, e, f]) = (self.0, other.0);
            Self([a * d, a * e + b * d, a * f + 2.0 * b * e + c * d])
        }
    }
    impl Div for Twice {
        type Output = Self;
        fn div(self, other: Self) -> Self {
            let x = 1.0 / other.0[0];
            self * other.chain(x, -x * x, 2.0 * x * x * x)
        }
    }
    macro_rules! with_plain {
        ($($name:ident $f:ident $assign:ident $g:ident)*) => {$(
            impl $name<f64> for Twice {
                type Output = Self;
                fn $f(self, other: f64) -> Self {
                    self.$f(Self::from(other))
                }
            }
            impl $assign for Twice {
                fn $g(&mut self, other: Self) {
                    *self = self.$f(other);
                }
            }
        )*};
    }
    with_plain!(Add add AddAssign add_assign Sub sub SubAssign sub_assign Mul mul MulAssign mul_assign Div div DivAssign div_assign);
}

/// The shortcut for slopes would be wrong for how they change, so it has to be done twice then.
#[test]
fn slopes_of_slopes_are_right_as_well() {
    each::<3>(&answers(), |case, _| {
        let (robot, state) = (&case.robot, &case.state);
        let way = SVector::<f64, 18>::from_fn(|i, _| ((i * i) as f64).sin());
        let there = state.moved(&way.map(|way| Twice([0.0, way, 0.0])));
        let hold = |speeding| {
            [Some(Hold {
                link: Some(2),
                at: POINT,
                speeding,
                give: 0.0,
            })]
        };
        let twice = robot.accelerations(&there, &Whole::<Twice, 3>::zeros());
        let held = robot.held::<Twice, 1, 3>(&there, &Whole::zeros(), &hold(Vector3::zeros()));
        let at = |far: f64| {
            let state = state.plus(&(way * far));
            let held = robot.held::<f64, 1, 3>(
                &state,
                &Whole::<f64, 3>::zeros(),
                &[Some(Hold {
                    link: Some(2),
                    at: POINT,
                    speeding: Vector3::zeros(),
                    give: 0.0,
                })],
            );
            let mut all = row(&robot.accelerations(&state, &Whole::zeros()));
            all.extend(row(&held.accelerations));
            all
        };
        let h = 1e-4;
        let (less, here, more) = (at(-h), at(0.0), at(h));
        let mut exact = row(&twice);
        exact.extend(row(&held.accelerations));
        for (i, exact) in exact.iter().enumerate() {
            let size = 1.0 + exact.0.iter().fold(0.0_f64, |most, x| most.max(x.abs()));
            let bend = (more[i] - 2.0 * here[i] + less[i]) / (h * h);
            assert!(
                (exact.0[2] - bend).abs() < 1e-3 * size,
                "{i}: {exact:?} {bend}"
            );
        }
    });
}

/// A point that gives way speeds up a bit less for each N that pushes it.
#[test]
fn a_soft_point_gives_way() {
    each::<3>(&answers(), |case, _| {
        let hold = Hold {
            link: Some(2),
            at: POINT,
            speeding: Vector3::new(0.0, 0.0, 1.0),
            give: 0.01,
        };
        let held = case
            .robot
            .held::<f64, 1, 3>(&case.state, &Whole::zeros(), &[Some(hold)]);
        let speeding =
            case.robot
                .speeding_point(&case.state, &held.accelerations, hold.link, &hold.at);
        let expected = hold.speeding - held.pushes[0] * hold.give;
        assert!((speeding - expected).largest() < 1e-5);
        assert!((speeding - hold.speeding).amax() > 1e-3);
    });
}

/// If a foot should stop, it has stopped after one step, and the turn of the base stays a turn.
#[test]
fn coasting_keeps_the_promise_of_a_speed() {
    each::<3>(&answers(), |case, _| {
        let (robot, dt) = (&case.robot, 1e-3);
        let (_, speed) = robot.moving_point(&case.state, Some(2), &POINT);
        let hold = Hold {
            link: Some(2),
            at: POINT,
            speeding: -speed / dt,
            give: 0.0,
        };
        let held = robot.held::<f64, 1, 3>(&case.state, &Whole::zeros(), &[Some(hold)]);
        let later = case.state.coast(&held.accelerations, dt);
        let place = robot.point(&case.state, Some(2), &POINT);
        let off = (robot.point(&later, Some(2), &POINT) - place).largest();
        assert!(off < 0.05 * dt * (1.0 + speed.norm()), "{off}");
        assert!((later.pose.turn.norm() - 1.0).abs() < 1e-14);
    });
}
