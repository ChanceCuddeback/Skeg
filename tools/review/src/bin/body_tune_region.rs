//! Experiments against skeg-body's Tree (physics that must hold) and skeg's Tuner. Prints what happens; asserts nothing.
use skeg::nalgebra::{Matrix3, Rotation3, SMatrix, SVector, Vector2, Vector3};
use skeg::tune::Tuner;
use skeg_body::{Joint, Link, Tree};

struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((self.0 >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 { lo + (hi - lo) * self.uniform() }
}

const N: usize = 5;

fn random_tree(rng: &mut Rng, sliders: bool) -> Tree<f64, N> {
    let links: [Link<f64>; N] = core::array::from_fn(|i| {
        let (a, b, c) = (rng.range(0.05, 0.4), rng.range(0.05, 0.4), rng.range(0.05, 0.4));
        let mass = rng.range(0.3, 3.0);
        Link {
            // A chain, with one branch.
            parent: if i == 0 { None } else if i == 4 { Some(1) } else { Some(i - 1) },
            joint: if sliders && i % 2 == 1 { Joint::Slider } else { Joint::Hinge },
            place: Vector3::new(rng.range(-0.3, 0.3), rng.range(-0.3, 0.3), rng.range(-0.3, 0.3)),
            turn: Rotation3::from_euler_angles(rng.range(-3.0, 3.0), rng.range(-1.5, 1.5), rng.range(-3.0, 3.0)),
            mass,
            center: Vector3::new(rng.range(-0.2, 0.2), rng.range(-0.2, 0.2), rng.range(-0.2, 0.2)),
            inertia: Matrix3::from_diagonal(&Vector3::new(b * b + c * c, a * a + c * c, a * a + b * b)) * (mass / 12.0),
            rotor: rng.range(0.0, 0.01),
        }
    });
    Tree::new(links).expect("a valid tree")
}

fn vec(rng: &mut Rng, size: f64) -> SVector<f64, N> { SVector::from_fn(|_, _| rng.range(-size, size)) }

fn rk4(tree: &Tree<f64, N>, q: &SVector<f64, N>, v: &SVector<f64, N>, dt: f64) -> (SVector<f64, N>, SVector<f64, N>) {
    let zero = SVector::<f64, N>::zeros();
    let f = |q: &SVector<f64, N>, v: &SVector<f64, N>| (*v, tree.accelerations(q, v, &zero));
    let (k1q, k1v) = f(q, v);
    let (k2q, k2v) = f(&(q + k1q * (dt / 2.0)), &(v + k1v * (dt / 2.0)));
    let (k3q, k3v) = f(&(q + k2q * (dt / 2.0)), &(v + k2v * (dt / 2.0)));
    let (k4q, k4v) = f(&(q + k3q * dt), &(v + k3v * dt));
    (q + (k1q + k2q * 2.0 + k3q * 2.0 + k4q) * (dt / 6.0), v + (k1v + k2v * 2.0 + k3v * 2.0 + k4v) * (dt / 6.0))
}

fn body() {
    println!("== B skeg-body: 200 random trees of 5 joints (one branch), with and without sliders");
    let mut rng = Rng(21);
    let (mut round, mut sym, mut least_eig, mut ma, mut power, mut f32_gap, mut hold) = (0.0f64, 0.0f64, f64::MAX, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for t in 0..200 {
        let tree = random_tree(&mut rng, t % 2 == 1);
        let (q, v, a) = (vec(&mut rng, 3.0), vec(&mut rng, 2.0), vec(&mut rng, 5.0));
        let tau = tree.torques(&q, &v, &a);
        let back = tree.accelerations(&q, &v, &tau);
        round = round.max((back - a).amax() / (1.0 + a.amax()));
        let m: SMatrix<f64, N, N> = tree.mass(&q);
        sym = sym.max((m - m.transpose()).amax() / m.amax());
        least_eig = least_eig.min(m.symmetric_eigenvalues().min() / m.amax());
        let zero = SVector::<f64, N>::zeros();
        let direct = tree.torques(&q, &zero, &a) - tree.holding(&q);
        ma = ma.max((direct - m * a).amax() / (1.0 + direct.amax()));
        hold = hold.max(tree.accelerations(&q, &zero, &tree.holding(&q)).amax());
        // Power: the energy changes as fast as the torques work, d/dt (kinetic + potential) = v . tau.
        let h = 1e-6;
        let acc = tree.accelerations(&q, &v, &tau);
        let e = |q: &SVector<f64, N>, v: &SVector<f64, N>| { let [k, p] = tree.energy(q, v); k + p };
        let rate = (e(&(q + v * h), &(v + acc * h)) - e(&(q - v * h), &(v - acc * h))) / (2.0 * h);
        power = power.max((rate - v.dot(&tau)).abs() / (1.0 + v.dot(&tau).abs()));
        let small = tree.cast::<f32>();
        let tau32 = small.torques(&q.cast::<f32>(), &v.cast::<f32>(), &a.cast::<f32>()).cast::<f64>();
        f32_gap = f32_gap.max((tau32 - tau).amax() / (1.0 + tau.amax()));
    }
    println!("  torques -> accelerations gives the accelerations back: worst {round:.1e}");
    println!("  mass matrix: asymmetry {sym:.1e}, smallest eigenvalue {least_eig:.1e} of its largest number (must be above 0)");
    println!("  torques(q, 0, a) - holding(q) is mass * a: worst {ma:.1e}; holding torques hold: worst acceleration {hold:.1e}");
    println!("  energy changes as fast as the torques work: worst {power:.1e}");
    println!("  f32 torques against f64: worst {f32_gap:.1e}");

    let mut rng = Rng(22);
    let mut drift = 0.0f64;
    for t in 0..10 {
        let tree = random_tree(&mut rng, t % 2 == 1);
        let (mut q, mut v) = (vec(&mut rng, 2.0), vec(&mut rng, 1.0));
        let [k, p] = tree.energy(&q, &v);
        let (start, size) = (k + p, k.abs() + p.abs() + 1.0);
        for _ in 0..5000 { (q, v) = rk4(&tree, &q, &v, 1e-3); }
        let [k, p] = tree.energy(&q, &v);
        drift = drift.max((k + p - start).abs() / size);
    }
    println!("  5 s without torques (RK4, 1 ms): energy changes by at most {drift:.1e} of its size, in 10 trees");

    println!("== B5 a link without mass at the end (a tool flange, a sensor)");
    let mut rng = Rng(23);
    let mut tree = random_tree(&mut rng, false);
    let mut links = *tree.links();
    links[3].mass = 0.0; links[3].inertia = Matrix3::zeros(); links[3].rotor = 0.0;
    match Tree::new(links) {
        Err(e) => println!("  refused: {e}"),
        Ok(t) => {
            tree = t;
            let (q, v) = (vec(&mut rng, 1.0), vec(&mut rng, 1.0));
            let acc = tree.accelerations(&q, &v, &SVector::zeros());
            let m: SMatrix<f64, N, N> = tree.mass(&q);
            println!("  accepted. smallest eigenvalue of the mass matrix {:.1e}; accelerations without torques {:?}", m.symmetric_eigenvalues().min(), acc.as_slice());
        }
    }
}

fn tuner() {
    println!("== U tune: the example of the docs (best at 3 and 0.5, limits 0..10 and 0..2, sizes 0.1 and 0.02)");
    let experiment = |g: &Vector2<f32>| { let off = g - Vector2::new(3.0, 0.5); 1.0 + off[0] * off[0] + 20.0 * off[1] * off[1] };
    let make = || Tuner::new(Vector2::new(1.0_f32, 1.0), Vector2::new(0.1, 0.02), 1.0).within(Vector2::new(0.0, 0.0), Vector2::new(10.0, 2.0));
    let inside = |g: &Vector2<f32>| g[0] >= 0.0 && g[0] <= 10.0 && g[1] >= 0.0 && g[1] <= 2.0;
    for (name, spike) in [("no fault", None), ("one cost of 1e6 at trial 600", Some(1e6f32)), ("one cost of 1e30 at trial 600", Some(1e30)), ("one cost of f32::MAX", Some(f32::MAX)), ("one cost of -1e6", Some(-1e6))] {
        let mut t = make();
        let (mut outside, mut biggest, mut none, mut at_spike, mut worst_after) = (0, 0.0f32, 0, 0.0f32, 0.0f32);
        for i in 0..3000 {
            let trial = t.trial();
            if !inside(&trial) { outside += 1; }
            let before = t.best();
            let cost = if i == 600 { spike.unwrap_or(experiment(&trial)) } else { experiment(&trial) };
            if t.learn(cost).is_none() { none += 1; }
            let moved = ((t.best() - before).component_div(&Vector2::new(0.1, 0.02))).amax();
            biggest = biggest.max(moved);
            if i == 600 { at_spike = moved; }
            if i > 600 { worst_after = worst_after.max((t.best() - Vector2::new(3.0, 0.5)).norm()); }
            if !inside(&t.best()) { outside += 1; }
        }
        println!("  {name:<30} ends at {:?} (off by {:.3}); furthest from the best after trial 600: {worst_after:.3}; largest move in one trial {biggest:.2} sizes (at trial 600: {at_spike:.2}); outside the limits {outside}; None {none}",
            t.best().as_slice(), (t.best() - Vector2::new(3.0, 0.5)).norm());
    }
    let mut t = make();
    for _ in 0..100 { let c = experiment(&t.trial()); t.learn(c); }
    let before = format!("{:?}", t);
    let bad: Vec<bool> = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY].iter().map(|c| t.learn(*c).is_none() && before == format!("{:?}", t)).collect();
    println!("  costs NaN, inf, -inf are refused and change nothing: {bad:?}");
}

fn region() {
    use skeg::nalgebra::Matrix2;
    use skeg::region::Region;
    println!("== R region: shapes that are no shapes");
    let saddle = Region::new(Vector2::zeros(), Matrix2::new(1.0_f32, 0.0, 0.0, -1.0), 1.0);
    let lopsided = Region::new(Vector2::zeros(), Matrix2::new(1.0_f32, 5.0, -5.0, 1.0), 1.0);
    let nan = Region::new(Vector2::zeros(), Matrix2::new(f32::NAN, 0.0, 0.0, 1.0), 1.0);
    println!("  negative in one direction: contains (0, 1e6) {}, contains (0.5, 0) {}, contains (2, 0) {}", saddle.contains(&Vector2::new(0.0, 1e6)), saddle.contains(&Vector2::new(0.5, 0.0)), saddle.contains(&Vector2::new(2.0, 0.0)));
    println!("  not symmetric: contains (0.5, 0.5) {}; NaN in the shape: contains (0, 0) {}; state NaN: {}", lopsided.contains(&Vector2::new(0.5, 0.5)), nan.contains(&Vector2::zeros()), saddle.contains(&Vector2::new(f32::NAN, 0.0)));
}

fn main() {
    let which: Vec<String> = std::env::args().skip(1).collect();
    let on = |name: &str| which.is_empty() || which.iter().any(|w| w == name);
    if on("body") { body(); }
    if on("tuner") { tuner(); }
    if on("region") { region(); }
}
