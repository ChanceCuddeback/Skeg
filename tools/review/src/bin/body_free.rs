//! Experiments against the parts of skeg-body with a free base: physics that must hold, and what must not depend on how the room is turned. Prints what happens; asserts nothing.
use skeg::manifold::Manifold;
use skeg::nalgebra::{DMatrix, DVector, Matrix3, Rotation3, SVector, UnitQuaternion, Vector2, Vector3};
use skeg::{Controller, Elapsed};
use skeg_body::{Aim, Base, Felt, Floating, Foot, Gait, Hold, Inertial, Joint, Joints, Link, Pose, Seen, Sense, State, Step, Strained, Touch, Walk, Whole, WholeBody, Wish};

struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((self.0 >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 { lo + (hi - lo) * self.uniform() }
    fn vec<const K: usize>(&mut self, size: f64) -> SVector<f64, K> { SVector::from_fn(|_, _| self.range(-size, size)) }
    fn turn(&mut self) -> UnitQuaternion<f64> { UnitQuaternion::from_scaled_axis(self.vec::<3>(3.0)) }
}

const N: usize = 5;
type Bot = Floating<f64, N>;

fn body(rng: &mut Rng, mass: f64) -> Matrix3<f64> {
    let (a, b, c) = (rng.range(0.05, 0.4), rng.range(0.05, 0.4), rng.range(0.05, 0.4));
    let turn = rng.turn().to_rotation_matrix().into_inner();
    turn * Matrix3::from_diagonal(&Vector3::new(b * b + c * c, a * a + c * c, a * a + b * b)) * turn.transpose() * (mass / 12.0)
}

/// Two chains on a base, of three and two links, some of them sliders.
fn random_robot(rng: &mut Rng) -> Bot {
    let links = core::array::from_fn(|i| {
        let mass = rng.range(0.3, 3.0);
        Link {
            parent: if i == 0 || i == 3 { None } else { Some(i - 1) },
            joint: if rng.uniform() < 0.3 { Joint::Slider } else { Joint::Hinge },
            place: rng.vec(0.3), turn: Rotation3::from_matrix_unchecked(rng.turn().to_rotation_matrix().into_inner()),
            mass, center: rng.vec(0.2), inertia: body(rng, mass), rotor: rng.range(0.0, 0.01),
        }
    });
    let mass = rng.range(1.0, 10.0);
    Floating::new(Base { mass, center: rng.vec(0.1), inertia: body(rng, mass) }, links).unwrap().with_gravity(rng.vec(10.0))
}
fn random_state(rng: &mut Rng) -> State<f64, N> {
    State { pose: Pose { place: rng.vec(2.0), turn: rng.turn() }, positions: rng.vec(2.0), speeds: random_whole(rng, 2.0) }
}
fn random_whole(rng: &mut Rng, size: f64) -> Whole<f64, N> { Whole { moving: rng.vec(size), turning: rng.vec(size), joints: rng.vec(size) } }
fn flat<const M: usize>(w: &Whole<f64, M>) -> DVector<f64> { DVector::from_iterator(M + 6, w.moving.iter().chain(&w.turning).chain(&w.joints).copied()) }
fn whole(x: &DVector<f64>) -> Whole<f64, N> { Whole { moving: x.fixed_rows::<3>(0).into(), turning: x.fixed_rows::<3>(3).into(), joints: x.fixed_rows::<N>(6).into() } }
fn random_link(rng: &mut Rng) -> Option<usize> { let i = (rng.uniform() * 6.0) as usize; if i == 5 { None } else { Some(i) } }

fn laws() {
    println!("== F1 300 random robots with a free base and 5 joints, pushed and twisted at random places, with gravity in any direction. Worst errors, relative:");
    let mut rng = Rng(3);
    let mut worst = [0.0f64; 8];
    let mut note = |i: usize, off: f64, size: f64| worst[i] = worst[i].max(off / (1.0 + size));
    for _ in 0..300 {
        let (robot, state) = (random_robot(&mut rng), random_state(&mut rng));
        let motors = Whole::<f64, N> { joints: rng.vec(5.0), ..Whole::zeros() };
        let mut forces = motors;
        let (mut push, mut moment, mut power) = (Vector3::zeros(), Vector3::zeros(), motors.joints.dot(&state.speeds.joints));
        let center = robot.center_of_mass(&state);
        for _ in 0..3 {
            let (link, at, force, twist) = (random_link(&mut rng), rng.vec(0.3), rng.vec(20.0), rng.vec(5.0));
            forces = forces + robot.push(&state, link, &at, &force) + robot.twist(&state, link, &twist);
            let (place, speed) = robot.moving_point(&state, link, &at);
            push += force;
            moment += (place - center).cross(&force) + twist;
            power += force.dot(&speed) + twist.dot(&robot.turning(&state, &Whole::zeros(), link)[0]);
        }
        let a = robot.accelerations(&state, &forces);
        let back = robot.forces(&state, &a);
        note(0, (flat(&back) - flat(&forces)).amax(), flat(&forces).amax());
        // Momentum changes by what pushes from outside, and by nothing else.
        let gravity = robot.tree().gravity() * robot.total_mass();
        // All three slopes along the real motion.
        let h = 1e-5;
        let (next, last) = (robot.step(&state, &forces, h), robot.step(&state, &forces, -h));
        let slope = |i: usize| (robot.momentum(&next)[i] - robot.momentum(&last)[i]) / (2.0 * h);
        note(1, (slope(0) - push - gravity).amax(), push.amax() + gravity.amax());
        note(2, (slope(1) - moment).amax(), moment.amax());
        let energy = |s: &State<f64, N>| robot.energy(s).iter().sum::<f64>();
        note(3, ((energy(&next) - energy(&last)) / (2.0 * h) - power).abs(), power.abs());
        // The momentum is the mass times how fast its center moves.
        let moves = (robot.center_of_mass(&next) - robot.center_of_mass(&last)) / (2.0 * h);
        note(4, (robot.momentum(&state)[0] / robot.total_mass() - moves).amax(), moves.amax());
        // Hybrid dynamics against forward dynamics.
        let own = robot.push(&state, None, &Vector3::zeros(), &push);
        let (torques, [moving, turning]) = robot.torques(&state, &a.joints, &[own.moving, Vector3::new(0.3, -0.2, 0.1)]);
        let there = robot.accelerations(&state, &Whole { moving: own.moving, turning: Vector3::new(0.3, -0.2, 0.1), joints: torques });
        note(5, (flat(&there) - flat(&Whole { moving, turning, joints: a.joints })).amax(), flat(&there).amax());
        // Single precision.
        let small = robot.cast::<f32>().accelerations(&state.cast::<f32>(), &forces.cast()).cast::<f64>();
        note(6, (flat(&small) - flat(&a)).amax(), flat(&a).amax());
        // A drift that no law allows: free motion for 1 s with the motors off.
        let mut s = state;
        for _ in 0..1000 { s = robot.step(&s, &Whole::zeros(), 1e-3); }
        note(7, (energy(&s) - energy(&state)).abs(), robot.energy(&state)[0]);
    }
    for (name, off) in ["forward against inverse dynamics", "momentum", "angular momentum", "power", "momentum against the center of mass", "hybrid against forward dynamics", "f32 against f64", "energy after 1 s of free motion"].iter().zip(worst) { println!("  {name:<38} {off:.1e}"); }
}

fn held() {
    println!("== F2 held points: against the solution of the whole linear system (KKT), and whether they stay and keep the energy. 200 random robots, two points on two links");
    let mut rng = Rng(5);
    let (mut motion, mut pushes, mut keeps, mut drift, mut count) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0);
    for _ in 0..200 {
        let (robot, mut state) = (random_robot(&mut rng), random_state(&mut rng));
        let holds: [Option<Hold<f64, f64>>; 2] = [Some(2), None].map(|link| Some(Hold { link, at: rng.vec(0.2), speeding: rng.vec(3.0), give: 0.0 }));
        let forces = random_whole(&mut rng, 10.0);
        let ours = robot.held::<f64, 2, 6>(&state, &forces, &holds);
        let rows = |state: &State<f64, N>| {
            let mut rows = DMatrix::<f64>::zeros(6, 6 + N);
            for (f, hold) in holds.iter().flatten().enumerate() {
                let (base, joints) = robot.jacobian(state, hold.link, &hold.at);
                rows.view_mut((3 * f, 0), (3, 6)).copy_from(&base.fixed_view::<3, 6>(0, 0));
                rows.view_mut((3 * f, 6), (3, N)).copy_from(&joints.fixed_view::<3, N>(0, 0));
            }
            rows
        };
        let heavy = |state: &State<f64, N>| {
            let mass = robot.mass(state);
            let mut all = DMatrix::<f64>::zeros(6 + N, 6 + N);
            all.view_mut((0, 0), (6, 6)).copy_from(&mass.base);
            all.view_mut((0, 6), (6, N)).copy_from(&mass.coupling);
            all.view_mut((6, 0), (N, 6)).copy_from(&mass.coupling.transpose());
            all.view_mut((6, 6), (N, N)).copy_from(&mass.joints);
            all
        };
        let (j, m) = (rows(&state), heavy(&state));
        if j.clone().svd(false, false).singular_values.min() < 0.05 { continue; }
        count += 1;
        let size = 12 + N;
        let mut kkt = DMatrix::<f64>::zeros(size, size);
        kkt.view_mut((0, 0), (6 + N, 6 + N)).copy_from(&m);
        kkt.view_mut((0, 6 + N), (6 + N, 6)).copy_from(&-j.transpose());
        kkt.view_mut((6 + N, 0), (6, 6 + N)).copy_from(&j);
        let mut right = DVector::<f64>::zeros(size);
        right.rows_mut(0, 6 + N).copy_from(&(flat(&forces) - flat(&robot.forces(&state, &Whole::zeros()))));
        for (f, hold) in holds.iter().flatten().enumerate() {
            right.rows_mut(6 + N + 3 * f, 3).copy_from(&(hold.speeding - robot.speeding_point(&state, &Whole::zeros(), hold.link, &hold.at)));
        }
        let x = kkt.lu().solve(&right).unwrap();
        let a = x.rows(0, 6 + N).into_owned();
        motion = motion.max((flat(&ours.accelerations) - &a).amax() / (1.0 + a.amax()));
        for f in 0..2 { pushes = pushes.max((ours.pushes[f] - x.fixed_rows::<3>(6 + N + 3 * f)).amax() / (1.0 + x.amax())); }
        // Now they rest, and the motors are off: they stay, and the energy as well, because a point that rests does no work.
        let v = flat(&state.speeds);
        let v = &v - m.clone().lu().solve(&(j.transpose() * (&j * m.clone().lu().solve(&j.transpose()).unwrap()).lu().solve(&(&j * &v)).unwrap())).unwrap();
        state.speeds = whole(&v);
        let still = holds.map(|hold| hold.map(|hold| Hold { speeding: Vector3::zeros(), ..hold }));
        let places = |s: &State<f64, N>| holds.map(|hold| { let hold = hold.unwrap(); robot.point(s, hold.link, &hold.at) });
        let energy = |s: &State<f64, N>| robot.energy(s).iter().sum::<f64>();
        let (start, before) = (energy(&state), places(&state));
        let scale = 1.0 + robot.energy(&state)[0];
        let mut s = state;
        for _ in 0..200 {
            // With the pushes at the middle of the step.
            let with = |s: &State<f64, N>| { let held = robot.held::<f64, 2, 6>(s, &Whole::zeros(), &still); held.accelerations };
            let half = half_step(&s, &with(&s), 5e-4);
            let a = with(&half);
            s = full_step(&s, &half, &a, 1e-3);
        }
        keeps = keeps.max((energy(&s) - start).abs() / scale);
        drift = drift.max((places(&s)[0] - before[0]).norm().max((places(&s)[1] - before[1]).norm()));
    }
    println!("  {count} robots: accelerations {motion:.1e}, pushes {pushes:.1e}; after 0.2 s with steps of 1 ms, energy off by {keeps:.1e}, points by {drift:.1e} m");
}
/// Everything moves on with the speeds that it has, and the speeds change.
fn half_step(s: &State<f64, N>, a: &Whole<f64, N>, h: f64) -> State<f64, N> { full_step(s, s, a, h) }
fn full_step(s: &State<f64, N>, at: &State<f64, N>, a: &Whole<f64, N>, h: f64) -> State<f64, N> {
    let step = |v: &Whole<f64, N>| SVector::<f64, 6>::from_iterator(v.moving.iter().chain(&v.turning).map(|x| x * h));
    State {
        pose: s.pose.plus(&step(&at.speeds)),
        positions: s.positions + at.speeds.joints * h,
        speeds: whole(&(flat(&s.speeds) + flat(a) * h)),
    }
}

/// The areas of some feet: how far outside of it a center of mass can be without breaking a bound, and how far inside with a broken one.
fn balance() {
    println!("== F3 Floating::balance: where can the center of mass be without a broken bound? Two flat feet with 4 corners each, side by side, turned at random. 20 000 cases each");
    fn case<S: skeg::real::Real>(name: &str, ahead: f64, noise: f64) {
        let mut rng = Rng(9);
        let real = |x: f64| skeg::real::real::<S>(x);
        let base = Base { mass: real(1.0), center: Vector3::zeros(), inertia: Matrix3::identity() };
        let robot = Floating::<S, 0>::new(base, []).unwrap();
        let (mut open, mut wrong, mut edges, mut far) = (0, 0, 0, 0.0f64);
        for _ in 0..20_000 {
            let turn = UnitQuaternion::from_scaled_axis(Vector3::z() * rng.range(-3.2, 3.2));
            let place = Vector3::new(rng.range(-3.0, 3.0), rng.range(-3.0, 3.0), 0.0);
            let corner = |f: usize| Vector3::new([0.1, -0.05][f % 2] + if f >= 4 { ahead } else { 0.0 }, [0.13, 0.07][f / 2 % 2] * if f < 4 { 1.0 } else { -1.0 }, 0.0);
            let places: [Vector3<f64>; 8] = core::array::from_fn(|f| place + turn * corner(f) + Vector3::new(rng.range(-noise, noise), rng.range(-noise, noise), 0.0));
            let seen = places.map(|x| x.map(real));
            // A center of mass 1 cm to 1 m outside in a random direction, and one that is inside for sure: a mean of all corners.
            let angle = rng.range(-3.2, 3.2);
            let way = Vector3::new(angle.cos(), angle.sin(), 0.0);
            let border = places.iter().map(|x| x.dot(&way)).fold(f64::MIN, f64::max);
            let middle = places.iter().sum::<Vector3<f64>>() / 8.0;
            let outside = middle + way * (border - middle.dot(&way) + 10f64.powf(rng.range(-2.0, 0.0)));
            let at = |x: Vector3<f64>| State { pose: Pose { place: x.map(real), turn: UnitQuaternion::identity() }, positions: SVector::zeros(), speeds: Whole::zeros() };
            let broken = |x: Vector3<f64>| robot.balance(&at(x), &seen, S::zero()).iter().flatten().filter(|bound| bound.least > S::zero()).count();
            if broken(outside) == 0 { open += 1; far = far.max((outside - middle).norm()); }
            if broken(middle) > 0 { wrong += 1; }
            edges += robot.balance(&at(middle), &seen, S::zero()).iter().flatten().count();
        }
        println!("  {name:<44}: no bound broken although it is outside {open:>5} times (up to {far:.2} m from the middle), broken although inside {wrong}, {:.2} edges on average", edges as f64 / 20_000.0);
    }
    case::<f64>("f64, exactly side by side", 0.0, 0.0);
    case::<f32>("f32, exactly side by side", 0.0, 0.0);
    case::<f32>("f32, side by side but for 1e-6 m", 0.0, 1e-6);
    case::<f32>("f32, side by side but for 1e-4 m", 0.0, 1e-4);
    case::<f32>("f32, one foot 5 cm ahead", 0.05, 0.0);
    case::<f64>("f64, one foot 5 cm ahead", 0.05, 0.0);
}

/// A trunk on four legs with three hinges each.
fn dog() -> (Floating<f64, 12>, [Foot<f64>; 4], State<f64, 12>) {
    let to = |axis: Vector3<f64>| Rotation3::rotation_between(&Vector3::z(), &axis).unwrap();
    let (x, y) = (to(Vector3::x()), to(Vector3::y()));
    let links = core::array::from_fn(|i| {
        let (ahead, left) = ([1.0, 1.0, -1.0, -1.0][i / 3], [1.0, -1.0, 1.0, -1.0][i / 3]);
        // Every link has its own axes like the trunk, turned so that z is the axis of its hinge.
        let (place, turn, center) = match i % 3 {
            0 => (Vector3::new(0.2 * ahead, 0.05 * left, 0.0), x, x.inverse() * Vector3::new(0.0, 0.04 * left, 0.0)),
            1 => (x.inverse() * Vector3::new(0.0, 0.08 * left, 0.0), x.inverse() * y, y.inverse() * Vector3::new(0.0, 0.0, -0.05)),
            _ => (y.inverse() * Vector3::new(0.0, 0.0, -0.2), Rotation3::identity(), y.inverse() * Vector3::new(0.0, 0.0, -0.08)),
        };
        Link { parent: (i % 3 > 0).then(|| i - 1), joint: Joint::Hinge, place, turn, mass: [0.6, 0.9, 0.2][i % 3], center, inertia: Matrix3::from_diagonal_element([0.001, 0.004, 0.001][i % 3]), rotor: 0.005 }
    });
    let base = Base { mass: 6.0, center: Vector3::zeros(), inertia: Matrix3::from_diagonal(&Vector3::new(0.03, 0.08, 0.1)) };
    let robot = Floating::new(base, links).unwrap();
    let feet = core::array::from_fn(|f| Foot { link: Some(3 * f + 2), at: y.inverse() * Vector3::new(0.0, 0.0, -0.2), friction: 0.6, strongest: 200.0 });
    let positions = SVector::from_fn(|i, _| [0.0, 0.8, -1.6][i % 3]);
    let state = State { pose: Pose { place: Vector3::new(0.0, 0.0, 0.4 * 0.8f64.cos()), turn: UnitQuaternion::identity() }, positions, speeds: Whole::zeros() };
    (robot, feet, state)
}
type Control = WholeBody<f64, 12, 4, 24, 18, 44>;
fn gait() -> Gait<f64, 4> { Gait { groups: [0, 1, 1, 0], seconds: 0.25, hurry: 0.15, lift: 0.06, reach: [0.2, 0.15], apart: 0.05, calm: 0.03, stiffness: 100.0 } }

/// Runs a dog for some seconds. Feet that stand are held, and those that swing land when they get to the floor.
fn walk(turn: f64, place: Vector3<f64>, wish: Wish<f64>, seconds: f64, period: f64, shove: Vector3<f64>) -> Option<Vec<State<f64, 12>>> {
    walk_seen(turn, place, wish, seconds, period, shove, |_, _, _, _, _| {})
}
/// `see` gets the state before and after each step of 1 ms, the torques, the pushes of the floor and which feet it held.
fn walk_seen(turn: f64, place: Vector3<f64>, wish: Wish<f64>, seconds: f64, period: f64, shove: Vector3<f64>, mut see: impl FnMut(&State<f64, 12>, &State<f64, 12>, &SVector<f64, 12>, &[Vector3<f64>; 4], &[bool; 4])) -> Option<Vec<State<f64, 12>>> {
    let (robot, feet, standing) = dog();
    let yaw = UnitQuaternion::from_scaled_axis(Vector3::z() * turn);
    let control = Control::new(robot, feet, SVector::repeat(30.0)).with_ends(SVector::from_fn(|i, _| [-0.9, -1.0, -2.7][i % 3]), SVector::from_fn(|i, _| [0.9, 2.8, -0.3][i % 3]));
    let mut walk = Walk::new(robot, feet, gait(), &standing);
    let mut s = standing;
    s.pose = Pose { place: place + yaw * s.pose.place, turn: yaw * s.pose.turn };
    let (mut all, dt) = (vec![s], 1e-3);
    let mut stands = [true; 4];
    let parts = (period / dt).round() as usize;
    let mut torques = SVector::<f64, 12>::zeros();
    for k in 0..(seconds / dt) as usize {
        if k % parts == 0 {
            let aim: Aim<f64, 12, 4> = walk.step(&Seen { state: s, touching: stands, wish }, Elapsed::seconds(if k == 0 { 0.0 } else { period }))?;
            torques = control.step(&s, &aim)?.torques;
            for f in 0..4 { if let Step::Swings(up) = aim.feet[f] && up.z > 0.0 { stands[f] = false; } }
        }
        let mut forces = Whole { joints: torques, ..Whole::zeros() };
        if (0.5..0.6).contains(&(k as f64 * dt)) { forces = forces + robot.push(&s, None, &Vector3::zeros(), &(yaw * shove)); }
        for f in 0..4 { let (p, v) = robot.moving_point(&s, feet[f].link, &feet[f].at); if p.z <= place.z && v.z < 0.0 { stands[f] = true; } }
        let holds = core::array::from_fn(|f| stands[f].then(|| { let (p, v) = robot.moving_point(&s, feet[f].link, &feet[f].at); Hold { link: feet[f].link, at: feet[f].at, speeding: v * -100.0 - Vector3::z() * ((p.z - place.z) * 1000.0), give: 1e-4 } }));
        let held = robot.held::<f64, 4, 12>(&s, &forces, &holds);
        // The floor cannot pull.
        for f in 0..4 { if held.pushes[f].z < 0.0 { stands[f] = false; } }
        let before = s;
        s = s.coast(&held.accelerations, dt);
        see(&before, &s, &torques, &held.pushes, &holds.map(|hold| hold.is_some()));
        if !(s.pose.place.z - place.z > 0.12) || (s.pose.turn * Vector3::z()).z < 0.7 { return None; }
        all.push(s);
    }
    Some(all)
}

fn symmetry() {
    println!("== F4 Walk and WholeBody on a dog with a simple floor: the same walk in a room that is turned and moved. How far apart after some time, in m and rad");
    for (name, wish, shove) in [
        ("stands", Wish { moving: Vector2::zeros(), turning: 0.0 }, Vector3::zeros()),
        ("goes ahead at 0.3 m/s", Wish { moving: Vector2::new(0.3, 0.0), turning: 0.0 }, Vector3::zeros()),
        ("goes ahead and turns", Wish { moving: Vector2::new(0.3, 0.0), turning: 0.5 }, Vector3::zeros()),
        ("stands and gets a shove of 60 N for 0.1 s", Wish { moving: Vector2::zeros(), turning: 0.0 }, Vector3::new(20.0, 56.0, 0.0)),
    ] {
        let Some(first) = walk(0.0, Vector3::zeros(), wish, 4.0, 2e-3, shove) else { println!("  {name:<42}: fell"); continue };
        let mut line = format!("  {name:<42}: went {:.2?} m, heading {:.2}, lowest {:.3} m;", first.last().unwrap().pose.place.xy().as_slice(), first.last().unwrap().pose.turn.euler_angles().2, first.iter().map(|s| s.pose.place.z).fold(f64::MAX, f64::min));
        for (turn, place) in [(0.7, Vector3::new(1.0, -2.0, 0.5)), (3.0, Vector3::new(100.0, 50.0, -3.0)), (-1.6, Vector3::zeros())] {
            let yaw = UnitQuaternion::from_scaled_axis(Vector3::z() * turn);
            let Some(other) = walk(turn, place, wish, 4.0, 2e-3, shove) else { line += " fell"; continue };
            let apart = |i: usize| { let (a, b) = (first[i], other[i]); ((yaw * a.pose.place + place) - b.pose.place).norm().max((yaw * a.pose.turn).angle_to(&b.pose.turn)) };
            line += &format!(" turned by {turn}: {:.1e} after 0.4 s, {:.1e} after 2 s, {:.1e} after 4 s;", apart(400), apart(2000), apart(4000));
        }
        println!("{line}");
    }
}

fn senses() {
    println!("== F6 Sense and Touch on that walk, with sensors that are exact and with an offset of the gyroscope. The readings are means over each step of 1 ms");
    let sensor = Pose { place: Vector3::new(0.05, 0.02, 0.03), turn: UnitQuaternion::from_euler_angles(0.4, -0.3, 2.0) };
    for (name, wish, shove) in [("stands", Wish { moving: Vector2::zeros(), turning: 0.0 }, Vector3::zeros()), ("ahead and turns", Wish { moving: Vector2::new(0.3, 0.0), turning: 0.5 }, Vector3::zeros()), ("shove of 60 N", Wish { moving: Vector2::zeros(), turning: 0.0 }, Vector3::new(20.0, 56.0, 0.0))] {
        for offset in [0.0, 0.01] {
            let (robot, feet, _) = dog();
            let inertial = Inertial { pose: sensor, turning_noise: 1e-3, acceleration_noise: 1e-2, offset: 0.02, drift: 1e-4 };
            let mut sense = Sense::new(robot, feet, inertial, 0.05);
            let mut touch = Touch::<f64, 12, 4, 12>::new(robot, feet, sensor, 10.0, 0.005);
            let (mut n, mut first) = (0, true);
            let (mut place, mut speed, mut up) = (0.0f64, 0.0f64, 0.0f64);
            let (mut off, mut weight, mut wrong, mut many) = (0.0f64, 0.0f64, 0, 0);
            let done = walk_seen(0.0, Vector3::zeros(), wish, 6.0, 2e-3, shove, |a, b, torques, pushes, holds| {
                let at = |s: &State<f64, 12>| robot.moving_point(s, None, &sensor.place).1;
                let faster = (at(b) - at(a)) / 1e-3 + Vector3::z() * 9.81;
                let own = sensor.turn.inverse();
                let felt = Felt { turning: own * b.speeds.turning + Vector3::repeat(offset), acceleration: own * (b.pose.turn.inverse() * faster), joints: Joints { positions: b.positions, speeds: b.speeds.joints }, standing: *holds };
                let time = Elapsed::seconds(1e-3);
                if first {
                    // It starts while the robot stands still, as the docs ask for.
                    first = false;
                    let still = Felt { turning: Vector3::repeat(offset), acceleration: own * (a.pose.turn.inverse() * Vector3::z() * 9.81), joints: Joints { positions: a.positions, speeds: a.speeds.joints }, standing: [true; 4] };
                    sense.step(&still, Elapsed::seconds(0.0)).unwrap();
                }
                let thinks = sense.step(&felt, time).unwrap();
                let feels = touch.step(&Strained { felt, torques: *torques, planned: *holds }, time).unwrap();
                n += 1;
                if n > 1000 {
                    place = place.max((thinks.pose.place - b.pose.place).norm());
                    speed = speed.max((thinks.speeds.moving - b.speeds.moving).norm());
                    up = up.max((thinks.pose.turn.inverse() * Vector3::z()).angle(&(b.pose.turn.inverse() * Vector3::z())));
                    let all: Vector3<f64> = feels.pushes.iter().sum();
                    let really: Vector3<f64> = b.pose.turn.inverse() * pushes.iter().sum::<Vector3<f64>>();
                    off += (all - really).norm(); weight += really.norm();
                    wrong += (0..4).filter(|f| feels.standing[*f] != (pushes[*f].z > 10.0)).count(); many += 4;
                }
            });
            println!("  {name:<16} gyroscope off by {offset} rad/s: {} | Sense, worst after the first second: place {place:.3} m, speed {speed:.3} m/s, up {up:.4} rad | Touch: all pushes together off by {:.1} % on average, a foot judged wrong {:.1} % of the time", if done.is_some() { "ok  " } else { "fell" }, 100.0 * off / weight, 100.0 * wrong as f64 / many as f64);
        }
    }
}

fn rate() {
    println!("== F5 how often do Walk and WholeBody have to run? The same dog, torques held in between");
    for (name, wish, shove) in [("stands", Wish { moving: Vector2::zeros(), turning: 0.0 }, Vector3::zeros()), ("goes ahead at 0.3 m/s", Wish { moving: Vector2::new(0.3, 0.0), turning: 0.0 }, Vector3::zeros()), ("shove of 60 N", Wish { moving: Vector2::zeros(), turning: 0.0 }, Vector3::new(20.0, 56.0, 0.0))] {
        let mut line = format!("  {name:<22}:");
        for period in [1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 3e-2, 4e-2] {
            line += &match walk(0.0, Vector3::zeros(), wish, 6.0, period, shove) {
                Some(all) => { let quick = all.iter().skip(4000).map(|s| s.speeds.joints.amax()).fold(0.0, f64::max); format!(" {:.0} Hz stays up (joints up to {quick:.1} rad/s) |", 1.0 / period) }
                None => format!(" {:.0} Hz falls |", 1.0 / period),
            };
        }
        println!("{line}");
    }
}

fn main() {
    let which: Vec<String> = std::env::args().skip(1).collect();
    let on = |name: &str| which.is_empty() || which.iter().any(|w| w == name);
    if on("laws") { laws(); }
    if on("held") { held(); }
    if on("balance") { balance(); }
    if on("symmetry") { symmetry(); }
    if on("rate") { rate(); }
    if on("senses") { senses(); }
}
