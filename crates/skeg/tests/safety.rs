//! Safety filters: against Clarabel and IPOPT, against the formula of the textbooks, and what they promise.
#![cfg(feature = "nalgebra")]

mod common;
#[path = "common/plans.rs"]
mod plans;

use common::Rng;
use plans::Answers;
use skeg::{
    Controller, Elapsed,
    feedback::StateFeedback,
    nalgebra::{
        Matrix2, RowVector2, RowVector3, SMatrix, SVector, Vector1, Vector2, Vector3, Vector4,
    },
    optimize::{Number, sets::Range},
    real::{Real, real},
    safety::{Barriers, Guarded, SafetyFilter, Verdict, braking},
    sim::rk4,
};

fn answers() -> Answers {
    Answers::read(include_str!("reference/safety.txt"))
}

/// How far the filter is off from Clarabel at most, for problems with an answer, and for those where only a compromise is left.
fn off_from_clarabel<S: Real>() -> [f64; 2] {
    let known = answers();
    let table = |what| known.get::<200, 3>("random", what);
    let (inputs, low, high) = (table("inputs"), table("low"), table("high"));
    let (weights, wanted) = (table("weights"), table("wanted"));
    let slopes: SMatrix<f64, 200, 12> = known.get("random", "slopes");
    let lack: SMatrix<f64, 200, 4> = known.get("random", "lack");
    let prices: SMatrix<f64, 200, 4> = known.get("random", "prices");
    let impossible: SMatrix<f64, 200, 1> = known.get("random", "impossible");
    let cast = |row: SVector<f64, 3>| row.map(real::<S>);
    let mut worst = [0.0_f64; 2];
    for k in 0..200 {
        let of = |table: &SMatrix<f64, 200, 3>| table.row(k).transpose();
        let slopes = slopes.row(k).transpose();
        let straight = Straight {
            slopes: SMatrix::<f64, 4, 3>::from_row_slice(slopes.as_slice()).map(real::<S>),
            lack: lack.row(k).transpose().map(real::<S>),
        };
        let mut filter = SafetyFilter::new(straight, Range::new(cast(of(&low)), cast(of(&high))))
            .with_weights(cast(of(&weights)))
            .with_shares(SVector::repeat(S::one()));
        for i in (0..4).filter(|i| prices[(k, *i)] < 1e20) {
            filter = filter.with_price(i, real(prices[(k, i)]));
        }
        let checked = filter.check(&Vector3::zeros(), &cast(of(&wanted))).unwrap();
        let is_impossible = impossible[k] > 0.5;
        assert_eq!(
            checked.verdict == Verdict::Impossible,
            is_impossible,
            "{k}: {checked:?}"
        );
        let off = (checked.input.map(plain) - of(&inputs)).amax();
        let kind = usize::from(is_impossible);
        worst[kind] = worst[kind].max(off);
    }
    worst
}

fn plain<S: Real>(x: S) -> f64 {
    x.to_subset().unwrap_or(f64::NAN)
}

/// The input is the next state, and the room is `slopes * state - lack`.
struct Straight<S> {
    slopes: SMatrix<S, 4, 3>,
    lack: SVector<S, 4>,
}

impl<S: Real> Barriers<S, 3, 3, 4> for Straight<S> {
    fn next<T: Number<S>>(&self, _: &Vector3<T>, u: &Vector3<T>) -> Vector3<T> {
        *u
    }
    fn room<T: Number<S>>(&self, x: &Vector3<T>) -> SVector<T, 4> {
        SVector::from_fn(|i, _| {
            let row = self.slopes.row(i);
            x[0] * row[0] + x[1] * row[1] + x[2] * row[2] - self.lack[i]
        })
    }
}

#[test]
fn it_finds_the_same_as_clarabel() {
    let (fine, rough) = (off_from_clarabel::<f64>(), off_from_clarabel::<f32>());
    println!("off by {fine:.6?} in f64 and {rough:.6?} in f32");
    assert!(fine.into_iter().chain(rough).all(|off| off < 1e-4));
}

const POSTS: usize = 3;

/// A drone from above with drag, between posts.
struct Drone {
    /// Place and radius of each.
    posts: SMatrix<f64, POSTS, 3>,
}

impl<S: Real> Barriers<S, 4, 2, POSTS> for Drone {
    fn next<T: Number<S>>(&self, x: &Vector4<T>, u: &Vector2<T>) -> Vector4<T> {
        let rates = |x: &Vector4<T>| {
            let speed = (x[2].squared() + x[3].squared() + T::constant(1e-6)).sqrt();
            let drag = speed * T::constant(0.1);
            Vector4::new(x[2], x[3], u[0] - drag * x[2], u[1] - drag * x[3])
        };
        rk4(rates, x, real(0.05))
    }
    fn room<T: Number<S>>(&self, x: &Vector4<T>) -> SVector<T, POSTS> {
        SVector::from_fn(|i, _| {
            let post = self.posts.row(i).map(T::constant);
            let away = [x[0] - post[0], x[1] - post[1]];
            let distance = (away[0].squared() + away[1].squared()).sqrt();
            let rate = (away[0] * x[2] + away[1] * x[3]) / distance;
            braking(distance - post[2], rate, T::constant(3.0))
        })
    }
}

/// How far each command and the state after it are off from those of IPOPT, if it starts from the same state each time. (To fly around a
/// post is unstable, so whole flights would show how digits get lost, and not whether a command is right.)
fn fly<S: Real>() -> (f64, usize) {
    let known = answers();
    let inputs = known.get::<2, 160>("drone", "inputs");
    let states = known.get::<4, 160>("drone", "states");
    let drone = Drone {
        posts: known.get("drone", "posts"),
    };
    let filter = SafetyFilter::new(drone, Range::within(real::<S>(4.0)))
        .with_shares(SVector::repeat(real(0.2)));
    let mut state = Vector4::<f64>::zeros();
    let (mut worst, mut changed) = (0.0_f64, 0);
    for k in 0..160 {
        let goal = if k < 90 {
            Vector2::new(6.0, 0.5)
        } else {
            Vector2::new(0.0, 0.3)
        };
        let (place, speed) = (state.fixed_rows::<2>(0), state.fixed_rows::<2>(2));
        let wanted = (goal - place) * 3.0 - speed * 1.5;
        let checked = filter
            .check(&state.map(real::<S>), &wanted.map(real::<S>))
            .unwrap();
        assert_ne!(checked.verdict, Verdict::Impossible, "{k}");
        let off = (checked.input.map(plain) - inputs.column(k)).amax();
        worst = worst.max(off);
        changed += usize::from(checked.verdict == Verdict::Changed);
        state = states.column(k).into_owned();
    }
    (worst, changed)
}

#[test]
fn it_flies_the_same_way_as_ipopt() {
    let ((fine, changed), (rough, _)) = (fly::<f64>(), fly::<f32>());
    println!("off by {fine:.1e} in f64 and {rough:.1e} in f32, {changed} commands changed");
    assert!(fine < 1e-3 && rough < 1e-3 && changed > 70);
}

/// A point that goes where it is told, and has to stay out of a circle around 0.
struct Point {
    dt: f64,
}

impl<S: Real> Barriers<S, 2, 2, 1> for Point {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector2<T>) -> Vector2<T> {
        x + u.map(|u| u * T::constant(self.dt))
    }
    fn room<T: Number<S>>(&self, x: &Vector2<T>) -> Vector1<T> {
        Vector1::new(x[0].squared() + x[1].squared() - T::one())
    }
}

/// With tiny steps, it is the formula of the textbooks: `u = w + max(0, -(h' w + α h)) h' / |h'|²`.
#[test]
fn small_steps_give_the_formula_of_the_textbooks() {
    let (dt, alpha) = (1e-6, 3.0);
    let filter = SafetyFilter::new(Point { dt }, Range::within(100.0))
        .with_shares(Vector1::new(alpha * dt))
        .with_tolerance(1e-14);
    let mut rng = Rng(4);
    let mut changed = 0;
    for _ in 0..200 {
        let x = Vector2::from_fn(|_, _| rng.normal() * 0.7 + 1.0);
        let wanted = Vector2::from_fn(|_, _| rng.normal() * 3.0);
        let (room, slope) = (x.norm_squared() - 1.0, x * 2.0);
        if room < 0.0 {
            continue;
        }
        let lack = -(slope.dot(&wanted) + alpha * room);
        let right = wanted + slope * (lack.max(0.0) / slope.norm_squared());
        let checked = filter.check(&x, &wanted).unwrap();
        assert!((checked.input - right).amax() < 1e-4, "{checked:?} {right}");
        changed += usize::from(lack > 0.0);
    }
    assert!(changed > 30, "{changed}");
}

/// A cart between two walls at 1 m. Its motor and its brakes can do 2 m/s², and gusts push with up to `gust`.
#[derive(Clone, Copy)]
struct Cart {
    dt: f64,
    gust: f64,
}

impl Cart {
    fn moved(&self, x: &Vector2<f64>, push: f64) -> Vector2<f64> {
        let dt = self.dt;
        Vector2::new(x[0] + x[1] * dt + push * dt * dt / 2.0, x[1] + push * dt)
    }

    /// What the strongest gust can cost at a speed of at most 3 m/s.
    fn cost(&self) -> f64 {
        let (dt, brake) = (self.dt, 2.0 - self.gust);
        self.gust * dt * (3.0 + 4.0 * dt) / brake + self.gust * dt * dt
    }
}

impl<S: Real> Barriers<S, 2, 1, 2> for Cart {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let dt = T::constant(self.dt);
        Vector2::new(
            x[0] + x[1] * dt + u[0] * dt * dt * T::constant(0.5),
            x[1] + u[0] * dt,
        )
    }
    fn room<T: Number<S>>(&self, x: &Vector2<T>) -> Vector2<T> {
        let brake = T::constant(2.0 - self.gust);
        Vector2::new(
            braking(T::one() - x[0], -x[1], brake),
            braking(T::one() + x[0], x[1], brake),
        )
    }
}

/// Whoever drives, however mean: the cart never gets beyond a wall.
#[test]
fn nobody_can_drive_through_a_wall() {
    for (gust, share) in [(0.0, 1.0), (0.0, 0.1), (0.4, 1.0), (0.4, 0.2)] {
        let cart = Cart { dt: 0.02, gust };
        let filter = SafetyFilter::new(cart, Range::within(2.0_f32))
            .with_shares(Vector2::repeat(share))
            .with_margin(Vector2::repeat(cart.cost() as f32));
        let (mut rng, mut furthest) = (Rng(9), 0.0_f64);
        for run in 0..30 {
            let mut state = Vector2::zeros();
            for k in 0..500 {
                let side = if (k / 100 + run) % 2 == 0 { 1.0 } else { -1.0 };
                let wanted = match run % 3 {
                    0 => side * 50.0,
                    1 => rng.normal() * 3.0 + side,
                    _ => (side - state[0]) * 30.0,
                };
                let checked = filter
                    .check(&state.map(|x| x as f32), &Vector1::new(wanted as f32))
                    .unwrap();
                let input = f64::from(checked.input[0]);
                assert!(input.abs() <= 2.0);
                if gust == 0.0 {
                    assert_ne!(checked.verdict, Verdict::Impossible, "{run} {k} {state}");
                }
                let push = if run % 2 == 0 {
                    side
                } else {
                    rng.normal().clamp(-1.0, 1.0)
                };
                state = cart.moved(&state, input + gust * push);
                furthest = furthest.max(state[0].abs());
            }
        }
        println!("gusts of {gust}, share of {share}: {furthest} m at most");
        assert!(furthest < 1.0 + 2e-4 && furthest > 0.9, "{furthest}");
    }
}

/// What is fine goes through without a change in any digit, also right up to the limit.
#[test]
fn a_command_that_is_fine_stays_the_same() {
    let cart = Cart {
        dt: 0.02,
        gust: 0.0,
    };
    let filter = SafetyFilter::new(cart, Range::within(2.0_f32));
    for wanted in [-2.0, -0.123_456_7, 0.0, 1.999_999, 2.0] {
        let checked = filter
            .check(&Vector2::new(0.1, 0.2), &Vector1::new(wanted))
            .unwrap();
        assert_eq!((checked.input[0], checked.verdict), (wanted, Verdict::Fine));
        let next = Barriers::<f32, 2, 1, 2>::next(&cart, &Vector2::new(0.1, 0.2), &checked.input);
        assert_eq!(checked.room, cart.room::<f32>(&next));
    }
    // More than the motor can do is not.
    let checked = filter
        .check(&Vector2::new(0.1, 0.2), &Vector1::new(2.1))
        .unwrap();
    assert_eq!((checked.input[0], checked.verdict), (2.0, Verdict::Changed));
}

/// Too fast to stop. It says so, and brakes as hard as it can. Behind the wall, it comes back.
#[test]
fn it_says_if_nothing_helps() {
    let cart = Cart {
        dt: 0.02,
        gust: 0.0,
    };
    let filter = SafetyFilter::new(cart, Range::within(2.0));
    let mut state = Vector2::new(0.9_f64, 2.0);
    let mut verdicts = Vec::new();
    for _ in 0..300 {
        let checked = filter.check(&state, &Vector1::new(2.0)).unwrap();
        if checked.verdict == Verdict::Impossible {
            assert!((checked.input[0] + 2.0).abs() < 1e-9, "{checked:?}");
        }
        verdicts.push(checked.verdict);
        state = cart.moved(&state, checked.input[0]);
    }
    assert_eq!(verdicts[0], Verdict::Impossible);
    assert_eq!(verdicts[299], Verdict::Changed);
    assert!(state[0] < 1.001 && state[0] > 0.99, "{state}");
}

/// The first limit is hopeless, because the input hardly changes it. The second one can still be kept.
#[test]
fn a_hopeless_limit_does_not_drown_the_others() {
    let mut slopes = SMatrix::<f32, 4, 3>::zeros();
    slopes.set_row(0, &RowVector3::new(1e-9, 1e-11, 0.0));
    slopes.set_row(1, &RowVector3::new(0.0, -1.0, 0.0));
    let lack = Vector4::new(1.0, 0.5, 0.0, 0.0);
    let filter = SafetyFilter::new(Straight { slopes, lack }, Range::within(1.0))
        .with_shares(Vector4::repeat(1.0));
    let checked = filter
        .check(&Vector3::zeros(), &Vector3::new(0.0, 0.0, 0.3))
        .unwrap();
    assert_eq!(checked.verdict, Verdict::Impossible);
    let right = Vector3::new(1.0, -0.5, 0.3);
    assert!((checked.input - right).amax() < 0.1, "{checked:?}");
}

/// A cart with a wall that should also get to a place: the second limit is what is left to do.
struct Goal {
    cart: Cart,
    /// The cost-to-go of an LQR.
    cost: Matrix2<f64>,
    place: f64,
}

impl<S: Real> Barriers<S, 2, 1, 2> for Goal {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        self.cart.next(x, u)
    }
    fn room<T: Number<S>>(&self, x: &Vector2<T>) -> Vector2<T> {
        let (off, p) = (x[0] - T::constant(self.place), self.cost.map(T::constant));
        let left = off * off * p[(0, 0)]
            + off * x[1] * p[(0, 1)] * real::<S>(2.0)
            + x[1] * x[1] * p[(1, 1)];
        Vector2::new(self.cart.room(x)[0], -left)
    }
}

/// The filter alone drives the cart to its goal, and if that is behind the wall, up to the wall.
#[test]
fn a_wish_gets_it_there_but_not_through_a_wall() {
    // From the continuous Riccati equation for a cost of `x² + v² + u²`.
    let root = 3.0_f64.sqrt();
    let cost = Matrix2::new(root, 1.0, 1.0, root);
    let cart = Cart {
        dt: 0.02,
        gust: 0.0,
    };
    for (place, right) in [(0.5, 0.5), (3.0, 1.0)] {
        let goal = Goal { cart, cost, place };
        let filter = SafetyFilter::new(goal, Range::within(2.0))
            .with_price(1, 10.0)
            .with_shares(Vector2::new(0.1, 0.01));
        let mut state = Vector2::new(-0.5_f64, 0.0);
        for _ in 0..2000 {
            let checked = filter.check(&state, &Vector1::zeros()).unwrap();
            assert_ne!(checked.verdict, Verdict::Impossible);
            state = cart.moved(&state, checked.input[0]);
            assert!(state[0] < 1.0 + 1e-4);
        }
        println!("goal at {place}: {state}");
        assert!(
            (state[0] - right).abs() < 0.02 && state[1].abs() < 0.01,
            "{state}"
        );
    }
}

#[test]
fn nonsense_has_no_answer() {
    /// A model that breaks for large inputs.
    struct Broken;
    impl<S: Real> Barriers<S, 1, 1, 1> for Broken {
        fn next<T: Number<S>>(&self, x: &Vector1<T>, u: &Vector1<T>) -> Vector1<T> {
            Vector1::new(x[0] + (T::one() - u[0]).sqrt())
        }
        fn room<T: Number<S>>(&self, x: &Vector1<T>) -> Vector1<T> {
            *x
        }
    }
    let filter = SafetyFilter::new(Broken, Range::within(3.0));
    let one = Vector1::new(1.0);
    assert!(filter.check(&one, &Vector1::new(0.0)).is_some());
    assert_eq!(filter.check(&one, &Vector1::new(2.0)), None);
    assert_eq!(filter.check(&Vector1::new(f64::NAN), &one), None);
    assert_eq!(filter.check(&one, &Vector1::new(f64::INFINITY)), None);
    // Here, the room is fine, but its slope is infinite.
    assert_eq!(filter.check(&-one, &one), None);
}

#[test]
fn a_controller_can_be_guarded() {
    let cart = Cart {
        dt: 0.02,
        gust: 0.0,
    };
    let filter = SafetyFilter::new(cart, Range::within(2.0_f32));
    let pull = StateFeedback::towards(Vector2::new(5.0, 0.0), RowVector2::new(1.0, 1.0));
    let mut control = Guarded::new(pull, filter);
    let mut state = Vector2::<f32>::zeros();
    let mut changed = 0;
    for _ in 0..1000 {
        let checked = control.step(&state, Elapsed::seconds(0.02)).unwrap();
        changed += u32::from(checked.verdict == Verdict::Changed);
        state = Barriers::<f32, 2, 1, 2>::next(control.filter().barriers(), &state, &checked.input);
        assert!(state[0] < 1.0001);
    }
    assert!(state[0] > 0.99 && changed > 500);
    assert_eq!(
        control.step(&Vector2::new(f32::NAN, 0.0), Elapsed::START),
        None
    );
    // Without gusts, nobody needs a margin. With them, it keeps some distance.
    *control.filter_mut() = filter.with_margin(Vector2::repeat(0.01));
    for _ in 0..1000 {
        let checked = control.step(&state, Elapsed::seconds(0.02)).unwrap();
        state = Barriers::<f32, 2, 1, 2>::next(control.filter().barriers(), &state, &checked.input);
    }
    // The room shrinks by a tenth and gets 0.01 back, which is even at 0.1.
    assert!((state[0] - 0.9).abs() < 1e-3, "{state}");
}

#[test]
#[should_panic(expected = "limits of inputs must be finite")]
fn inputs_need_limits() {
    let _ = SafetyFilter::<_, f64, 1, 2>::new(
        Cart {
            dt: 0.02,
            gust: 0.0,
        },
        Range::within(f64::INFINITY),
    );
}

/// `check` promises `None` if a number is not finite, also one from the model.
#[test]
fn a_room_that_is_not_a_number_now_gives_no_command() {
    /// The room to a wall at 1 m. It is not a number where the system stands still, as 0 / 0 would be.
    struct Undefined;

    impl<S: Real> Barriers<S, 2, 1, 1> for Undefined {
        fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
            let dt = T::constant(0.01);
            Vector2::new(x[0] + x[1] * dt, x[1] + u[0] * dt)
        }

        fn room<T: Number<S>>(&self, x: &Vector2<T>) -> Vector1<T> {
            if x[1].value() == S::zero() {
                Vector1::new(T::constant(f64::NAN))
            } else {
                Vector1::new(T::one() - x[0])
            }
        }
    }

    let filter = SafetyFilter::new(Undefined, Range::within(2.0_f32));
    for wanted in [0.5, -0.5, 0.0] {
        let checked = filter.check(&Vector2::zeros(), &Vector1::new(wanted));
        assert_eq!(checked, None, "{wanted}");
    }
    // Where the room is a number, it answers.
    let moving = Vector2::new(0.0, 0.1);
    assert!(filter.check(&moving, &Vector1::new(0.5)).is_some());
}

/// The docs say what it costs if a command lasts longer than the step of the model, and that a margin covers it.
#[test]
fn a_margin_covers_steps_that_come_late() {
    /// A cart with a wall at 1 m, in steps of 0.01 s. Its brakes can do 2 m/s².
    #[derive(Clone, Copy)]
    struct Cart;

    impl<S: Real> Barriers<S, 2, 1, 1> for Cart {
        fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
            let dt = T::constant(0.01);
            let half = T::constant(0.5);
            Vector2::new(x[0] + x[1] * dt + u[0] * dt * dt * half, x[1] + u[0] * dt)
        }

        fn room<T: Number<S>>(&self, x: &Vector2<T>) -> Vector1<T> {
            Vector1::new(braking(T::one() - x[0], -x[1], T::constant(2.0)))
        }
    }

    // How far beyond the wall it gets in 60 s with the pedal down, if each command lasts for so many steps.
    let beyond = |margin: f32, lasts: usize| {
        let filter =
            SafetyFilter::new(Cart, Range::within(2.0_f32)).with_margin(Vector1::new(margin));
        let (mut x, mut furthest) = (Vector2::<f32>::zeros(), f32::MIN);
        for _ in 0..6000 / lasts {
            let safe = filter.check(&x, &Vector1::new(2.0)).unwrap();
            for _ in 0..lasts {
                x = Barriers::<f32, 2, 1, 1>::next(&Cart, &x, &safe.input);
                furthest = furthest.max(x[0] - 1.0);
            }
        }
        furthest
    };
    assert!(beyond(0.0, 1) < 1e-4);
    assert!(
        (0.0005..0.002).contains(&beyond(0.0, 2)),
        "{}",
        beyond(0.0, 2)
    );
    assert!(
        (0.01..0.03).contains(&beyond(0.0, 10)),
        "{}",
        beyond(0.0, 10)
    );
    for lasts in [2, 10] {
        assert!(beyond(0.01, lasts) < 0.0, "{lasts}");
    }
}
