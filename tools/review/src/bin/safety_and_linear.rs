//! Adversarial experiments against skeg's SafetyFilter and MPC variants. Prints what happens; asserts nothing.
use skeg::nalgebra::{Matrix1, Matrix2, RowVector2, Vector1, Vector2};
use skeg::optimize::{Number, exact::ExactMpc, linear::{LinearMpc, LinearTask}, sets::Range, tube::{Rest, Tube, TubeMpc}};
use skeg::real::Real;
use skeg::safety::{Barriers, SafetyFilter, Verdict, braking};
use skeg::{Controller, Elapsed, design::{lqr, sample}};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 { lo + (hi - lo) * self.next() }
}

#[derive(Clone, Copy)]
struct Cart { dt: f64 }
impl<S: Real> Barriers<S, 2, 1, 1> for Cart {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let dt = T::constant(self.dt);
        Vector2::new(x[0] + x[1] * dt + u[0] * dt * dt * T::constant(0.5), x[1] + u[0] * dt)
    }
    fn room<T: Number<S>>(&self, x: &Vector2<T>) -> Vector1<T> {
        Vector1::new(braking(T::one() - x[0], -x[1], T::constant(2.0)))
    }
}

fn erosion() {
    println!("== T1 safety: how far past the wall, pedal held or random pilot (f32)");
    println!("{:>7} {:>7} {:>8} {:>12} {:>12} {:>7} {:>7}", "dt", "share", "pilot", "max x-1", "min room", "imposs", "none");
    for &dt in &[0.01, 0.001] {
        for &share in &[1.0f32, 0.1, 0.01, 0.001] {
            for pilot in ["pedal", "random"] {
                let cart = Cart { dt };
                let filter = SafetyFilter::new(cart, Range::within(2.0_f32)).with_shares(Vector1::new(share));
                let mut rng = Lcg(7);
                let mut state = Vector2::<f32>::zeros();
                let (mut worst, mut least, mut imposs, mut none) = (f32::MIN, f32::MAX, 0, 0);
                let steps = (60.0 / dt) as usize;
                for _ in 0..steps {
                    let want = if pilot == "pedal" { 2.0 } else { rng.range(-0.5, 2.0) as f32 };
                    let Some(safe) = filter.check(&state, &Vector1::new(want)) else { none += 1; break };
                    if safe.verdict == Verdict::Impossible { imposs += 1; }
                    state = Barriers::<f32, 2, 1, 1>::next(&cart, &state, &safe.input);
                    worst = worst.max(state[0] - 1.0);
                    least = least.min(Barriers::<f32, 2, 1, 1>::room::<f32>(&cart, &state)[0]);
                }
                println!("{dt:>7} {share:>7} {pilot:>8} {worst:>12.3e} {least:>12.3e} {imposs:>7} {none:>7}");
            }
        }
    }
}

struct NanNow;
impl<S: Real> Barriers<S, 2, 1, 1> for NanNow {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let dt = T::constant(0.01);
        Vector2::new(x[0] + x[1] * dt, x[1] + u[0] * dt)
    }
    fn room<T: Number<S>>(&self, x: &Vector2<T>) -> Vector1<T> {
        // Not a number exactly where the system stands still, as 0/0 would be.
        if x[1].value() == S::zero() { Vector1::new(T::constant(f64::NAN)) } else { Vector1::new(T::one() - x[0]) }
    }
}

fn nan_now() {
    println!("== T2 safety: room is NaN in the present state only (docs: None if a number is not finite, also one from your model)");
    let filter = SafetyFilter::new(NanNow, Range::within(2.0_f32));
    for want in [0.5f32, -0.5, 0.0] {
        let out = filter.check(&Vector2::new(0.0, 0.0), &Vector1::new(want));
        println!("  wanted {want:>5}: {:?}", out.map(|c| (c.input[0], c.room[0], c.verdict)));
    }
}

fn sweep() {
    println!("== T3 safety: random states with room >= 0, random wishes (also beyond the actuators)");
    for &share in &[1.0f32, 0.1] {
        let cart = Cart { dt: 0.01 };
        let filter = SafetyFilter::new(cart, Range::within(2.0_f32)).with_shares(Vector1::new(share));
        let mut rng = Lcg(11);
        let (mut tried, mut imposs, mut broke, mut out_of_range, mut worst) = (0, 0, 0, 0, 0.0f32);
        let mut example = None;
        while tried < 200_000 {
            let state = Vector2::new(rng.range(-1.0, 1.0) as f32, rng.range(-3.0, 3.0) as f32);
            let room = Barriers::<f32, 2, 1, 1>::room::<f32>(&cart, &state)[0];
            if room < 0.0 { continue; }
            tried += 1;
            let want = rng.range(-3.0, 3.0) as f32;
            let Some(safe) = filter.check(&state, &Vector1::new(want)) else { continue };
            if safe.input[0].abs() > 2.0 { out_of_range += 1; }
            let after = Barriers::<f32, 2, 1, 1>::room::<f32>(&cart, &Barriers::<f32, 2, 1, 1>::next(&cart, &state, &safe.input))[0];
            let short = (1.0 - share) * room - after;
            if safe.verdict == Verdict::Impossible { imposs += 1; if example.is_none() { example = Some((state, want, safe.input[0], room, after)); } }
            else if short > 1e-4 { broke += 1; }
            if safe.verdict != Verdict::Impossible { worst = worst.max(short); }
        }
        println!("  share {share}: tried {tried}, Impossible {imposs}, kept less than promised {broke}, input out of range {out_of_range}, worst shortfall when not Impossible {worst:.2e}");
        if let Some(e) = example { println!("    first Impossible: state {:?} wanted {} got {} room {} -> {}", e.0.as_slice(), e.1, e.2, e.3, e.4); }
    }
}

type Exact = ExactMpc<f32, 2, 1, 20, 40, 1>;

fn tube_setup(gust: f64) -> (Exact, Tube<f64, 2, 1, 1>, Rest<f64, 2, 1>, Matrix2<f64>, Vector2<f64>, LinearTask<f64, 2, 1, 1, Range<f64, 1>, Range<f64, 1>>) {
    let model = sample(&Matrix2::new(0.0, 1.0, 0.0, 0.0), &Vector2::new(0.0, 1.0), 0.1);
    let (error, effort) = (Matrix2::identity(), Matrix1::new(0.1));
    let task = LinearTask::new(model, error, effort, Range::within(2.0)).unwrap()
        .with_outputs(RowVector2::new(1.0, 0.0), Range::within(1.0));
    let tube = Tube::new(model, lqr(&model, &error, &effort).unwrap(), model.input * gust).unwrap();
    let careful = tube.tighten(&task).expect("weaker gusts than that");
    let mut planner = ExactMpc::<f64, 2, 1, 20, 40, 1>::new(careful, 0.1).unwrap().cast::<f32>();
    planner.set_target(Vector2::new(1.0, 0.0), Matrix1::zeros());
    let rest = Rest::new(&task, *tube.gain()).unwrap();
    (planner, tube, rest, model.transition, model.input, task)
}

fn tube_run(label: &str, rounds: Option<u32>, backup: bool, scale: f64, adversary: &str) {
    let gust = 0.2;
    let (planner, tube, rest, a64, b64, _) = tube_setup(gust);
    let planner = match rounds { Some(r) => planner.with_rounds(r), None => planner };
    let control = TubeMpc::new(planner, tube.cast::<f32>(), Range::within(2.0_f32));
    let mut control = if backup { control.with_backup(rest.cast(), 1e-3) } else { control };
    // How a push k steps ago still shows in the position: c' (A - B K)^k B.
    let closed = a64 - b64 * tube.gain();
    let mut w = Vec::new();
    let mut p = Matrix2::<f64>::identity();
    for _ in 0..400 { w.push((p * b64)[0]); p = closed * p; }
    let (a, b) = (a64.cast::<f32>(), b64.cast::<f32>());
    let mut state = Vector2::<f32>::zeros();
    let mut time = Elapsed::seconds(0.0f32);
    let mut rng = Lcg(3);
    let (mut worst_x, mut worst_e, mut none, mut unsolved, mut worst_u) = (f32::MIN, 0.0f32, 0, 0, 0.0f32);
    let period = 80usize;
    for n in 0..2000usize {
        let Some(decision) = control.step(&state, time) else { none += 1; break };
        if format!("{:?}", decision.status) != "Solved" { unsolved += 1; }
        worst_u = worst_u.max(decision.input[0].abs());
        if let Some(planned) = control.planned() { worst_e = worst_e.max((state[0] - planned[0]).abs()); }
        let target = (n / period + 1) * period; // the moment at which the push should be largest
        let d = match adversary {
            "worst" => if w[target - 1 - n] >= 0.0 { gust } else { -gust },
            "constant" => gust,
            "random" => if rng.next() < 0.5 { gust } else { -gust },
            _ => 0.0,
        } * scale;
        state = a * state + b * (decision.input[0] + d as f32);
        worst_x = worst_x.max(state[0]);
        time = Elapsed::seconds(0.1);
    }
    println!("  {label:<34} gusts {adversary:<8} x{scale:<4}: max x {worst_x:.5}, max |e_pos| {worst_e:.5} (tube {:.5}), max |u| {worst_u:.4}, surprises {}, rescues {}, not Solved {unsolved}, None {none}, backup {}",
        tube.bounds()[0], control.surprises(), control.rescues(), control.has_backup());
}

fn tubes() {
    println!("== T4/T5 tube MPC: wall at 1 m, gusts up to 0.2 m/s^2, 2000 steps (f32 planner)");
    for adversary in ["none", "constant", "random", "worst"] {
        tube_run("ExactMpc, backup", None, true, 1.0, adversary);
    }
    tube_run("ExactMpc, no backup", None, false, 1.0, "worst");
    for rounds in [1u32, 3] {
        tube_run(&format!("ExactMpc {rounds} round(s), backup"), Some(rounds), true, 1.0, "worst");
        tube_run(&format!("ExactMpc {rounds} round(s), no backup"), Some(rounds), false, 1.0, "worst");
    }
    tube_run("ExactMpc, backup", None, true, 1.01, "worst");
    tube_run("ExactMpc, backup", None, true, 1.5, "worst");
}

fn odd_states() {
    println!("== T6 planners in states that make no sense or cannot be saved (wall at 1 m, |u| <= 2)");
    let model = sample(&Matrix2::new(0.0, 1.0, 0.0, 0.0), &Vector2::new(0.0, 1.0), 0.1);
    let task = || LinearTask::new(model, Matrix2::identity(), Matrix1::new(0.1), Range::within(2.0)).unwrap()
        .with_outputs(RowVector2::new(1.0, 0.0), Range::within(1.0));
    let exact = ExactMpc::<f64, 2, 1, 20, 40, 1>::new(task(), 0.1).unwrap();
    let linear = LinearMpc::<f64, 2, 1, 20, 1>::new(task(), 0.1).unwrap();
    let cases: [(&str, Vector2<f64>); 9] = [
        ("fine", Vector2::new(0.0, 0.0)),
        ("at the wall, still", Vector2::new(1.0, 0.0)),
        ("beyond the wall", Vector2::new(1.2, 0.0)),
        ("too fast to stop", Vector2::new(0.9, 3.0)),
        ("far beyond", Vector2::new(1e6, 0.0)),
        ("huge", Vector2::new(1e30, 0.0)),
        ("NaN", Vector2::new(f64::NAN, 0.0)),
        ("infinite speed", Vector2::new(0.0, f64::INFINITY)),
        ("denormal", Vector2::new(1e-310, -1e-310)),
    ];
    for (name, state) in cases {
        let mut e = exact; let mut l = linear;
        let (before_e, before_l) = (format!("{:?}", e.state()), format!("{:?}", l.state()));
        let de = e.step(&state, Elapsed::seconds(0.0));
        let dl = l.step(&state, Elapsed::seconds(0.0));
        let show = |d: Option<skeg::optimize::Decision<f64, 1>>| d.map_or("None".to_string(), |d| format!("u {:+.4} {:?} excess {:.3e} passes {}", d.input[0], d.status, d.excess, d.passes));
        let same_e = de.is_some() || before_e == format!("{:?}", e.state());
        let same_l = dl.is_some() || before_l == format!("{:?}", l.state());
        println!("  {name:<20} exact: {:<48} linear: {:<48} state kept after None: {same_e}/{same_l}", show(de), show(dl));
        // Does it get over it? The same controller, back in a good state a step later.
        let re = e.step(&Vector2::new(0.2, 0.0), Elapsed::seconds(0.1));
        let rl = l.step(&Vector2::new(0.2, 0.0), Elapsed::seconds(0.1));
        println!("  {:<20} exact: {:<48} linear: {:<48}", "  then at 0.2 m", show(re), show(rl));
    }
}

fn agree() {
    println!("== T7 do ExactMpc and LinearMpc give the same first input? random states that can stop before the wall");
    let model = sample(&Matrix2::new(0.0, 1.0, 0.0, 0.0), &Vector2::new(0.0, 1.0), 0.1);
    let task = || LinearTask::new(model, Matrix2::identity(), Matrix1::new(0.1), Range::within(2.0)).unwrap()
        .with_outputs(RowVector2::new(1.0, 0.0), Range::within(1.0));
    let exact = ExactMpc::<f64, 2, 1, 20, 40, 1>::new(task(), 0.1).unwrap().with_rounds(10_000);
    let linear = LinearMpc::<f64, 2, 1, 20, 1>::new(task(), 0.1).unwrap().with_rounds(100_000).with_tolerance(1e-9);
    let mut rng = Lcg(5);
    let (mut both, mut worst, mut differ, mut e_only, mut l_only, mut neither) = (0, 0.0f64, 0, 0, 0, 0);
    let mut example = None;
    for _ in 0..3000 {
        let state = Vector2::new(rng.range(-1.0, 0.98), rng.range(-1.5, 1.5));
        // Leave out what cannot stop: v^2 / (2 * 2) of distance, with some room for the steps.
        if state[1] > 0.0 && 1.0 - state[0] < state[1] * state[1] / 4.0 + 0.2 * state[1] + 0.02 { continue; }
        let (mut e, mut l) = (exact, linear);
        let (Some(de), Some(dl)) = (e.step(&state, Elapsed::seconds(0.0)), l.step(&state, Elapsed::seconds(0.0))) else { continue };
        let (se, sl) = (format!("{:?}", de.status) == "Solved", format!("{:?}", dl.status) == "Solved");
        match (se, sl) {
            (true, true) => { both += 1; let d = (de.input[0] - dl.input[0]).abs(); if d > worst { worst = d; example = Some((state, de.input[0], dl.input[0])); } if d > 1e-3 { differ += 1; } }
            (true, false) => e_only += 1,
            (false, true) => l_only += 1,
            (false, false) => neither += 1,
        }
    }
    println!("  both Solved {both}, differ by more than 1e-3: {differ}, worst difference {worst:.3e}, only exact Solved {e_only}, only linear Solved {l_only}, neither {neither}");
    if let Some(e) = example { println!("    worst at state {:?}: exact {} linear {}", e.0.as_slice(), e.1, e.2); }
}


fn recover() {
    println!("== T8 one absurd but finite reading, then good ones: how long is LinearMpc off? (cart, wall at 1 m, |u| <= 2, default settings)");
    let model = sample(&Matrix2::new(0.0, 1.0, 0.0, 0.0), &Vector2::new(0.0, 1.0), 0.1);
    let task = || LinearTask::new(model, Matrix2::identity(), Matrix1::new(0.1), Range::within(2.0)).unwrap()
        .with_outputs(RowVector2::new(1.0, 0.0), Range::within(1.0));
    let (a, b) = (model.transition, model.input);
    for (name, glitch) in [("none", None), ("beyond the wall 1.2", Some(Vector2::new(1.2, 0.0))), ("too fast (0.9, 3)", Some(Vector2::new(0.9, 3.0))),
                           ("1e3", Some(Vector2::new(1e3, 0.0))), ("1e6", Some(Vector2::new(1e6, 0.0))), ("-1e6", Some(Vector2::new(-1e6, 0.0)))] {
        for start in [Vector2::new(0.2, 0.0), Vector2::new(0.7, 0.6)] {
            let mut linear = LinearMpc::<f64, 2, 1, 20, 1>::new(task(), 0.1).unwrap();
            let mut clean = LinearMpc::<f64, 2, 1, 20, 1>::new(task(), 0.1).unwrap();
            let mut exact = ExactMpc::<f64, 2, 1, 20, 40, 1>::new(task(), 0.1).unwrap();
            // Both linear ones see the start once, so that they have a plan. Then one of them gets the glitch.
            let _ = linear.step(&start, Elapsed::seconds(0.0));
            let _ = clean.step(&start, Elapsed::seconds(0.0));
            let _ = exact.step(&start, Elapsed::seconds(0.0));
            if let Some(g) = glitch { let _ = linear.step(&g, Elapsed::seconds(0.1)); let _ = exact.step(&g, Elapsed::seconds(0.1)); }
            let (mut x, mut xc, mut xe) = (start, start, start);
            let (mut unsolved, mut last_unsolved, mut worst_du, mut max_x, mut max_xc, mut max_xe, mut first) = (0, 0, 0.0f64, f64::MIN, f64::MIN, f64::MIN, None);
            for n in 0..100 {
                let d = linear.step(&x, Elapsed::seconds(0.1)).unwrap();
                let dc = clean.step(&xc, Elapsed::seconds(0.1)).unwrap();
                let de = exact.step(&xe, Elapsed::seconds(0.1)).unwrap();
                if n == 0 { first = Some((d.input[0], dc.input[0], de.input[0])); }
                if format!("{:?}", d.status) != "Solved" { unsolved += 1; last_unsolved = n + 1; }
                worst_du = worst_du.max((d.input[0] - dc.input[0]).abs());
                x = a * x + b * d.input[0]; xc = a * xc + b * dc.input[0]; xe = a * xe + b * de.input[0];
                max_x = max_x.max(x[0]); max_xc = max_xc.max(xc[0]); max_xe = max_xe.max(xe[0]);
            }
            let f = first.unwrap();
            println!("  glitch {name:<20} start {:?}: first u {:+.3} (no glitch {:+.3}, exact after same glitch {:+.3}); not Solved for {unsolved} steps, last at step {last_unsolved}; max |u - u_noglitch| {worst_du:.3}; max x {max_x:.4} (no glitch {max_xc:.4}, exact {max_xe:.4})",
                start.as_slice(), f.0, f.1, f.2);
        }
    }
}

fn remedies() {
    println!("== T9 one reading of 1000 m (or 1e6), then good ones: what helps a LinearMpc? cart, |x| <= 1 m, |u| <= 2, 100 steps of 0.1 s");
    println!("   Columns: largest |x| afterwards, steps whose plan was not Solved, the last such step");
    let model = sample(&Matrix2::new(0.0, 1.0, 0.0, 0.0), &Vector2::new(0.0, 1.0), 0.1);
    let task = || LinearTask::new(model, Matrix2::identity(), Matrix1::new(0.1), Range::within(2.0)).unwrap()
        .with_outputs(RowVector2::new(1.0, 0.0), Range::within(1.0));
    let (a, b) = (model.transition, model.input);
    let solved = |d: &skeg::optimize::Decision<f64, 1>| format!("{:?}", d.status) == "Solved";
    for glitch in [1e3, 1e6] {
        for start in [Vector2::new(0.2, 0.0), Vector2::new(0.7, 0.6)] {
            for way in ["nothing", "price 1", "price 10", "price 100", "price 1000", "price 1e4"] {
                let linear = LinearMpc::<f64, 2, 1, 20, 1>::new(task(), 0.1).unwrap();
                let mut linear = match way.strip_prefix("price ") { Some(p) => linear.with_price(p.parse().unwrap()), None => linear };
                let blank = linear.state();
                let mut good = blank;
                let mut x = start;
                let first = linear.step(&x, Elapsed::seconds(0.0)).unwrap();
                if solved(&first) { good = linear.state(); }
                let mut u = first.input[0];
                let (mut most, mut unsolved, mut last) = (0.0f64, 0, 0);
                for n in 0..100 {
                    let expected = a * x + b * u; // what the model says, for the caller's own gate
                    x = expected;
                    most = most.max(x[0].abs());
                    let reading = if n == 0 { Vector2::new(glitch, 0.0) } else { x };
                    if way == "refuse a reading far from the plan" && (reading - expected).amax() > 0.5 {
                        // The caller keeps the last command for this step and does not show the reading to the planner.
                        continue;
                    }
                    let mut d = linear.step(&reading, Elapsed::seconds(0.1)).unwrap();
                    if !solved(&d) {
                        match way {
                            "start again if not solved" => { linear.restore(blank); d = linear.step(&reading, Elapsed::seconds(0.0)).unwrap(); }
                            "go back to the last solved plan" => { linear.restore(good); d = linear.step(&reading, Elapsed::seconds(0.0)).unwrap(); }
                            _ => {}
                        }
                    }
                    if solved(&d) { good = linear.state(); } else { unsolved += 1; last = n + 1; }
                    u = d.input[0];
                }
                println!("  reading {glitch:>7.0e} start {:?} {way:<36}: largest |x| {most:>6.3}, not Solved {unsolved:>3}, last at step {last:>3}", start.as_slice());
            }
        }
    }

    println!("   The same in a TubeMpc with a backup (limits tighter by a tube for gusts of 0.2 m/s^2, no gusts here, f32):");
    for glitch in [1e3f32, 1e6] {
        for start in [Vector2::new(0.2f32, 0.0), Vector2::new(0.7, 0.3)] {
            for backup in [true, false] {
                let error = Matrix2::identity();
                let effort = Matrix1::new(0.1);
                let tube = Tube::new(model, lqr(&model, &error, &effort).unwrap(), model.input * 0.2).unwrap();
                let careful = tube.tighten(&task()).expect("weaker gusts than that");
                let planner = LinearMpc::<f64, 2, 1, 20, 1>::new(careful, 0.1).unwrap().cast::<f32>();
                let rest = Rest::new(&task(), *tube.gain()).unwrap();
                let control = TubeMpc::new(planner, tube.cast::<f32>(), Range::within(2.0_f32));
                let mut control = if backup { control.with_backup(rest.cast(), 5e-3) } else { control };
                let (af, bf) = (a.cast::<f32>(), b.cast::<f32>());
                let mut x = start;
                let mut u = control.step(&x, Elapsed::seconds(0.0f32)).map_or(0.0, |d| d.input[0]);
                let had = control.has_backup();
                let (mut most, mut unsolved, mut none) = (0.0f32, 0, 0);
                for n in 0..100 {
                    x = af * x + bf * u;
                    most = most.max(x[0].abs());
                    let reading = if n == 0 { Vector2::new(glitch, 0.0) } else { x };
                    match control.step(&reading, Elapsed::seconds(0.1)) {
                        Some(d) => { if format!("{:?}", d.status) != "Solved" { unsolved += 1; } u = d.input[0]; }
                        None => { none += 1; }
                    }
                }
                println!("  reading {glitch:>7.0e} start {:?} backup {backup:<5} (had one before: {had}): largest |x| {most:>6.3}, not Solved {unsolved:>3}, None {none}, surprises {}, rescues {}", start.as_slice(), control.surprises(), control.rescues());
            }
        }
    }
}

fn main() {
    let which: Vec<String> = std::env::args().skip(1).collect();
    let on = |name: &str| which.is_empty() || which.iter().any(|w| w == name);
    if on("erosion") { erosion(); }
    if on("nan") { nan_now(); }
    if on("sweep") { sweep(); }
    if on("tube") { tubes(); }
    if on("odd") { odd_states(); }
    if on("agree") { agree(); }
    if on("recover") { recover(); }
    if on("remedy") { remedies(); }
}
