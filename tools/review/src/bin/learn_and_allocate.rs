//! Adversarial experiments against skeg's NoiseLearner and Allocator. Prints what happens; asserts nothing.
use nalgebra::{DMatrix, DVector};
use skeg::allocate::Allocator;
use skeg::kalman::{Estimate, LinearMotion, Motion, RootEstimate};
use skeg::learn::NoiseLearner;
use skeg::nalgebra::{Matrix1, Matrix2, SMatrix, SVector, Vector1, Vector2};

struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((self.0 >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 { lo + (hi - lo) * self.uniform() }
    fn normal(&mut self) -> f64 {
        (-2.0 * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

static RARE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn name_rate() -> bool { RARE.load(std::sync::atomic::Ordering::Relaxed) }

#[derive(Clone, Copy, PartialEq)]
enum Fault { None, Freeze, Glitch, Bias }

/// A temperature that wanders (random walk, density q per second) and two thermometers with noise 0.2 and 5.
/// From `at` on, the good sensor has a fault. Returns learned scales (wander, good, bad), the error at the end, the claimed
/// sigma at the end, and the mean squared error in units of the claimed variance over the last 1000 steps (should be 1).
fn thermometers(seed: u64, guess: [f32; 3], fault: Fault, at: usize, steps: usize, gate: Option<f32>, victim: usize) -> ([f32; 3], f32, f32, f64) {
    let mut rng = Rng(seed);
    let mut learner = NoiseLearner::<f32, 1, 3>::new([10.0; 3]);
    let mut known = RootEstimate::new(Estimate::new(Vector1::new(20.0_f32), Matrix1::new(100.0)));
    let (q, dt) = (0.01_f64, 0.1_f64);
    let mut truth = 20.0_f64;
    let mut frozen = None;
    let (mut nees, mut counted) = (0.0_f64, 0usize);
    for i in 0..steps {
        truth += (q * dt).sqrt() * rng.normal();
        let density = guess[0] * guess[0] * 0.01 * learner.scale(0).powi(2);
        let step = LinearMotion::random_walk(density).step(&known.estimate().mean, 0.1);
        known = known.moved(&step);
        learner.moved(&step.transition, &[(0, step.noise)]);

        let which = i % 2;
        let mut reading = truth + [0.2, 5.0][which] * rng.normal();
        if which == victim && i >= at {
            match fault {
                Fault::Freeze => { reading = *frozen.get_or_insert(reading); }
                Fault::Glitch => { let rate = if name_rate() { 0.005 } else { 0.02 }; if rng.uniform() < rate { reading += 50.0; } }
                Fault::Bias => { reading += 3.0; }
                Fault::None => {}
            }
        }
        let source = 1 + which;
        let first = guess[source];
        let noise = Matrix1::new(first * first) * learner.scale(source).powi(2);
        let off = Vector1::new(reading as f32) - known.estimate().mean;
        known = learner.correct(&known, gate, off, Matrix1::new(1.0), &[(source, noise)]).known;
        if i + 1000 >= steps {
            let e = known.estimate().mean[0] as f64 - truth;
            nees += e * e / known.estimate().covariance[(0, 0)] as f64;
            counted += 1;
        }
    }
    let scales = [guess[0] * learner.scale(0), guess[1] * learner.scale(1), guess[2] * learner.scale(2)];
    (scales, known.estimate().mean[0] - truth as f32, known.estimate().sigma(0), nees / counted as f64)
}

fn learn() {
    println!("== L learn: truth wanders (true scale 1 for the model's 0.01), sensors scatter 0.2 and 5. 20 seeds each.");
    println!("   Columns: learned wander / good sensor / bad sensor (median), worst |error| at the end, median claimed sigma, mean squared error in claimed variances (should be 1; median and worst seed)");
    let cases: [(&str, [f32; 3], Fault, usize, usize, Option<f32>, usize); 7] = [
        ("no fault, gate 4", [1.0, 1.0, 1.0], Fault::None, 0, 6000, Some(4.0), 0),
        ("good freezes at 3000, gate 4", [1.0, 1.0, 1.0], Fault::Freeze, 3000, 9000, Some(4.0), 0),
        ("bad sensor freezes at 3000", [1.0, 1.0, 1.0], Fault::Freeze, 3000, 9000, None, 1),
        ("good: 2 % glitches +50, gate 4", [1.0, 1.0, 1.0], Fault::Glitch, 0, 6000, Some(4.0), 0),
        ("good: 2 % glitches +50, gate 3", [1.0, 1.0, 1.0], Fault::Glitch, 0, 6000, Some(3.0), 0),
        ("good: 0.5 % glitches +50, no gate", [1.0, 1.0, 1.0], Fault::Glitch, 0, 6000, None, 0),
        ("good: 0.5 % glitches +50, gate 4", [1.0, 1.0, 1.0], Fault::Glitch, 0, 6000, Some(4.0), 0),
    ];
    let _unused: [(&str, [f32; 3], Fault, usize, usize); 8] = [
        ("first guess right", [1.0, 0.2, 5.0], Fault::None, 0, 6000),
        ("all guessed as 1", [1.0, 1.0, 1.0], Fault::None, 0, 6000),
        ("guesses 10x too low", [0.1, 0.02, 0.5], Fault::None, 0, 6000),
        ("guesses 10x too high", [10.0, 2.0, 50.0], Fault::None, 0, 6000),
        ("good sensor freezes at 3000", [1.0, 1.0, 1.0], Fault::Freeze, 3000, 9000),
        ("good sensor freezes at 3000, long", [1.0, 1.0, 1.0], Fault::Freeze, 3000, 30000),
        ("good sensor: 2 % glitches of +50", [1.0, 1.0, 1.0], Fault::Glitch, 0, 6000),
        ("good sensor: +3 offset from 3000", [1.0, 1.0, 1.0], Fault::Bias, 3000, 9000),
    ];
    for (name, guess, fault, at, steps, gate, victim) in cases {
        RARE.store(name.contains("0.5 %"), std::sync::atomic::Ordering::Relaxed);
        let mut runs: Vec<_> = (0..20).map(|seed| thermometers(1000 + seed, guess, fault, at, steps, gate, victim)).collect();
        let med = |f: &dyn Fn(&([f32; 3], f32, f32, f64)) -> f64, runs: &mut Vec<([f32; 3], f32, f32, f64)>| {
            let mut v: Vec<f64> = runs.iter().map(|r| f(r)).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (v[v.len() / 2], v[v.len() - 1])
        };
        let w = med(&|r| r.0[0] as f64, &mut runs).0;
        let g = med(&|r| r.0[1] as f64, &mut runs).0;
        let b = med(&|r| r.0[2] as f64, &mut runs).0;
        let e = med(&|r| r.1.abs() as f64, &mut runs).1;
        let s = med(&|r| r.2 as f64, &mut runs).0;
        let (n_med, n_worst) = med(&|r| r.3, &mut runs);
        println!("  {name:<36} scales {w:>7.3} {g:>7.3} {b:>7.3}  worst |err| {e:>6.2}  sigma {s:>6.3}  nees {n_med:>8.2} (worst {n_worst:>9.2})");
    }
}

/// The best commands by trying every choice of which ones are at which limit, in f64.
fn brute<const K: usize, const M: usize>(effect: &SMatrix<f64, K, M>, w: &SVector<f64, K>, low: &SVector<f64, M>, high: &SVector<f64, M>,
    pref: &SVector<f64, M>, demand: &SVector<f64, K>, tiny: f64) -> f64 {
    let cost = |u: &SVector<f64, M>| ((effect * u - demand).component_mul(w)).norm_squared() + tiny * tiny * (u - pref).norm_squared();
    let mut best = f64::INFINITY;
    for pattern in 0..3usize.pow(M as u32) {
        let mut u = SVector::<f64, M>::zeros();
        let mut free = Vec::new();
        let mut p = pattern;
        for j in 0..M {
            match p % 3 { 0 => free.push(j), 1 => u[j] = low[j], _ => u[j] = high[j] }
            p /= 3;
        }
        if !free.is_empty() {
            let rows = K + free.len();
            let mut a = DMatrix::<f64>::zeros(rows, free.len());
            let mut b = DVector::<f64>::zeros(rows);
            let fixed = effect * u;
            for i in 0..K { b[i] = w[i] * (demand[i] - fixed[i]); for (c, &j) in free.iter().enumerate() { a[(i, c)] = w[i] * effect[(i, j)]; } }
            for (c, &j) in free.iter().enumerate() { a[(K + c, c)] = tiny; b[K + c] = tiny * pref[j]; }
            let Ok(x) = a.clone().svd(true, true).solve(&b, 1e-14) else { continue };
            let mut ok = true;
            for (c, &j) in free.iter().enumerate() { u[j] = x[c]; if x[c] < low[j] - 1e-12 || x[c] > high[j] + 1e-12 { ok = false; } }
            if !ok { continue; }
        }
        best = best.min(cost(&u));
    }
    best
}

fn tiny_of<const K: usize, const M: usize>(effect: &SMatrix<f64, K, M>, w: &SVector<f64, K>) -> f64 {
    let mut least = f64::MAX;
    for i in 0..K { let n = (effect.row(i) * w[i]).norm(); if n > 0.0 { least = least.min(n); } }
    (if least < f64::MAX { least } else { 1.0 }) * 1e-3
}

fn allocate_random<const K: usize, const M: usize>(seed: u64, trials: usize) {
    let mut rng = Rng(seed);
    let (mut worse64, mut worse32, mut not_best64, mut not_best32, mut out, mut none, mut worst64, mut worst32) = (0, 0, 0, 0, 0, 0, 0.0f64, 0.0f64);
    for _ in 0..trials {
        let effect = SMatrix::<f64, K, M>::from_fn(|_, _| rng.range(-1.0, 1.0));
        let w = SVector::<f64, K>::from_fn(|_, _| 10f64.powf(rng.range(-1.0, 1.0)));
        let low = SVector::<f64, M>::from_fn(|_, _| rng.range(-2.0, 0.0));
        let high = SVector::<f64, M>::from_fn(|j, _| low[j] + rng.range(0.0, 3.0));
        let pref = (low + high) * 0.5;
        let demand = SVector::<f64, K>::from_fn(|_, _| rng.range(-4.0, 4.0));
        let tiny = tiny_of(&effect, &w);
        let cost = |u: &SVector<f64, M>| ((effect * u - demand).component_mul(&w)).norm_squared() + tiny * tiny * (u - pref).norm_squared();
        let reference = brute(&effect, &w, &low, &high, &pref, &demand, tiny);
        let a64 = Allocator::new(effect, low, high).with_weights(w);
        match a64.share(&demand) {
            None => none += 1,
            Some(s) => {
                if !s.is_best { not_best64 += 1; }
                if (0..M).any(|j| s.commands[j] < low[j] || s.commands[j] > high[j]) { out += 1; }
                let gap = (cost(&s.commands) - reference) / (reference.abs() + 1e-9);
                worst64 = worst64.max(gap);
                if gap > 1e-6 { worse64 += 1; }
            }
        }
        let a32 = Allocator::new(effect.cast::<f32>(), low.cast::<f32>(), high.cast::<f32>()).with_weights(w.cast::<f32>());
        match a32.share(&demand.cast::<f32>()) {
            None => none += 1,
            Some(s) => {
                if !s.is_best { not_best32 += 1; }
                let u = s.commands.cast::<f64>();
                let gap = (cost(&u) - reference) / (reference.abs() + 1e-9);
                worst32 = worst32.max(gap);
                if gap > 1e-3 {
                    worse32 += 1;
                    let size = demand.component_mul(&w).norm_squared();
                    let best64 = a64.share(&demand).unwrap().commands;
                    println!("    f32 case: best cost {reference:.3e}, f32 cost {:.3e}, size of the demand {size:.3e}; commands f32 {:?} vs f64 {:?}; limits {:?}..{:?}", cost(&u), u.as_slice(), best64.as_slice(), low.as_slice(), high.as_slice());
                }
            }
        }
    }
    println!("  {K} demands, {M} actuators, {trials} random problems: f64 worse than the best by >1e-6: {worse64} (worst {worst64:.1e}), not is_best {not_best64}; f32 worse by >1e-3: {worse32} (worst {worst32:.1e}), not is_best {not_best32}; out of limits {out}; None {none}");
}

fn allocate() {
    println!("== A allocate: against trying every combination of limits (f64 reference)");
    allocate_random::<2, 3>(1, 20000);
    allocate_random::<3, 4>(2, 20000);
    allocate_random::<3, 3>(3, 20000);
    allocate_random::<4, 6>(4, 3000);
    allocate_random::<2, 1>(5, 5000);

    println!("== A2 allocate: demands that can be met, but only by actuators that nearly do the same");
    for close in [1e-1, 1e-2, 1e-3, 1e-4] {
        let effect = Matrix2::new(1.0, 1.0, 1.0, 1.0 + close);
        let wide = Vector2::repeat(1e6);
        let a = Allocator::new(effect, -wide, wide);
        // Exactly reachable: u = (-1, 1) gives (0, close).
        let demand = Vector2::new(0.0, close);
        let s = a.share(&demand).unwrap();
        println!("  second actuator differs by {close:>6}: wanted {:?}, reached {:?} ({:.1} % of the second demand), commands {:?}, is_best {}",
            demand.as_slice(), s.reached.as_slice(), 100.0 * s.reached[1] / close, s.commands.as_slice(), s.is_best);
    }
    println!("== A3 allocate: odd inputs");
    let a = Allocator::new(Matrix2::new(1.0_f32, 1.0, -0.5, 0.5), Vector2::zeros(), Vector2::repeat(10.0));
    for d in [Vector2::new(f32::NAN, 0.0), Vector2::new(f32::INFINITY, 0.0), Vector2::new(1e30, 0.0), Vector2::new(-1e30, 1e30), Vector2::new(3.4e38, 3.4e38), Vector2::new(1e-40, 0.0)] {
        println!("  demand {:?}: {:?}", d.as_slice(), a.share(&d).map(|s| (s.commands[0], s.commands[1], s.is_best)));
    }
    let broken = Allocator::new(Matrix2::new(1.0_f32, 1.0, -0.5, 0.5), Vector2::new(3.0, 0.0), Vector2::new(3.0, 10.0));
    println!("  one actuator stuck at 3: demand (8, 1) -> {:?}", broken.share(&Vector2::new(8.0, 1.0)).map(|s| (s.commands[0], s.commands[1], s.reached[0], s.reached[1], s.is_best)));
}

fn main() {
    let which: Vec<String> = std::env::args().skip(1).collect();
    let on = |name: &str| which.is_empty() || which.iter().any(|w| w == name);
    if on("learn") { learn(); }
    if on("allocate") { allocate(); }
}
