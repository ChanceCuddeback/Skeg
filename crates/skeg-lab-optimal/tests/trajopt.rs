//! Trajectory optimization against Drake (`py/underactuated/trajopt_reference.py`) and against theory.

mod common;

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, FRAC_PI_6, PI};

use common::Reference;
use skeg_lab_optimal::{
    System,
    flatness::{Airframe, PiecewisePolynomial, Pin, SmoothPath, planar},
    glider::Glider,
    nalgebra::{DVector, SMatrix, SVector, Vector1, Vector2, Vector4, matrix},
    nlp::{AugmentedLagrangian, InteriorPoint, Program, Solver, residuals},
    skeg::sim::rk4,
    systems::{Acrobot, CartPole, DoubleIntegrator, Pendulum, PlanarQuadrotor},
    transcription::{Guess, Limits, LinearPlan, Norm, Plan, Problem, Rule, segment_errors},
};

const INF: f64 = f64::INFINITY;

fn drake() -> Reference {
    Reference::new(include_str!("reference/trajopt.txt"))
}

/// Drake's answer, with every `skip`-th knot.
fn answer<const N: usize>(name: &str, skip: usize) -> Guess<N, 1> {
    let drake = drake();
    let pick = |name: &str| drake.values(name).to_vec();
    let states = pick(&format!("{name}.states"));
    let inputs = pick(&format!("{name}.inputs"));
    Guess {
        times: pick(&format!("{name}.times"))
            .into_iter()
            .step_by(skip)
            .collect(),
        states: states
            .chunks(N)
            .step_by(skip)
            .map(SVector::from_column_slice)
            .collect(),
        inputs: inputs.into_iter().step_by(skip).map(Vector1::new).collect(),
    }
}

/// Compares a plan with Drake's, and Drake's plan with our conditions for an optimum.
///
/// All solvers stop at violations and slopes around 1e-8. The cost is then exact to second order. States and inputs are
/// uncertain by the slope over the smallest curvature, which is small along some directions, so they get more room.
fn compare<S: System<N, 1>, const N: usize>(
    name: &str,
    problem: &Problem<S, N, 1>,
    plan: &Plan<N, 1>,
) {
    let known = answer::<N>(name, 1);
    let cost = drake().value(&format!("{name}.cost"));
    let gap = (plan.cost - cost).abs() / cost;
    let time = (plan.trajectory.end() - known.times[known.times.len() - 1]).abs();
    let largest = |a: f64, b: f64| a.max(b);
    let (states, inputs) = (&plan.trajectory.states, &plan.trajectory.inputs);
    let state = states
        .iter()
        .zip(&known.states)
        .map(|(a, b)| (a - b).amax())
        .fold(0.0, largest);
    let input = inputs
        .iter()
        .zip(&known.inputs)
        .map(|(a, b)| (a - b).amax())
        .fold(0.0, largest);
    let direct = problem.direct(Rule::Collocation);
    let theirs = residuals(&direct, &direct.pack(&known), &plan.optimum.multipliers);
    println!(
        "{name}: {} iterations, cost {gap:.1e}, duration {time:.1e}, states {state:.1e}, inputs {input:.1e}, {theirs:?}",
        plan.optimum.iterations
    );
    assert!(gap < 1e-7, "{name}: cost {gap}");
    assert!(time < 1e-5, "{name}: duration {time}");
    assert!(state < 1e-4, "{name}: states {state}");
    assert!(input < 1e-3, "{name}: inputs {input}");
    // Drake's answer solves our problem with our multipliers.
    let scale = 1.0 + plan.optimum.multipliers.amax();
    assert!(theirs.feasibility < 1e-7, "{name}: {theirs:?}");
    assert!(theirs.stationarity < 1e-5 * scale, "{name}: {theirs:?}");
}

/// A swing up with the cost `10 u²`, as in the notebook `dircol`.
fn swing<S: System<N, 1>, const N: usize>(
    system: S,
    goal: SVector<f64, N>,
    duration: (f64, f64),
    limit: f64,
    time: f64,
) -> Problem<S, N, 1> {
    let mut problem = Problem::new(system, 21, duration);
    problem.start = Limits::at(SVector::zeros());
    problem.end = Limits::at(goal);
    problem.input = Limits::within(Vector1::new(limit));
    problem.cost.input = matrix![10.0];
    problem.cost.time = time;
    problem
}

fn pendulum() -> Problem<Pendulum, 2, 1> {
    let goal = Vector2::new(PI, 0.0);
    swing(Pendulum::default(), goal, (1.0, 10.0), 3.0, 0.0)
}

fn perching(knots: usize) -> Problem<Glider, 7, 1> {
    let glider = Glider::default();
    let k = knots as f64;
    let parts = (k - 1.0) / k;
    let mut problem = Problem::new(glider, knots, (0.5 * parts, 2.0 * parts));
    problem.start = Limits::at(SVector::from([-3.5, 0.1, 0.0, 0.0, 7.0, 0.0, 0.0]));
    problem.end = Limits {
        low: SVector::from([0.0, 0.0, -1.0, -INF, -2.0, -2.0, -INF]),
        high: SVector::from([0.0, 0.0, -FRAC_PI_6, INF, 2.0, 2.0, INF]),
    };
    let (down, up) = glider.elevator_limits;
    problem.state = Limits {
        low: SVector::from([-3.5, -1.0, -FRAC_PI_2, down, -INF, -INF, -INF]),
        high: SVector::from([1.0, 1.0, FRAC_PI_2, up, INF, INF, INF]),
    };
    problem.input = Limits::within(Vector1::new(13.0));
    problem.cost.input = matrix![100.0];
    problem.cost.goal[2] = -FRAC_PI_4;
    problem.cost.end =
        SMatrix::from_diagonal(&SVector::from([10.0, 10.0, 1.0, 10.0, 1.0, 1.0, 1.0]));
    problem
}

#[test]
fn pendulum_and_cart_pole_swing_up_like_drakes() {
    // Both have many optima. From the guess of the notes, we end in others than SNOPT, so start near its answer, at every
    // fourth knot of it.
    let problem = pendulum();
    let plan = problem.collocate(&answer("pendulum", 4)).unwrap();
    compare("pendulum", &problem, &plan);

    let goal = Vector4::new(0.0, PI, 0.0, 0.0);
    let problem = swing(CartPole::default(), goal, (2.0, 8.0), INF, 1.0);
    let plan = problem.collocate(&answer("cart_pole", 2)).unwrap();
    compare("cart_pole", &problem, &plan);
    // From the guess of the notes, there is a better one.
    let better = problem
        .collocate(&Guess::line(SVector::zeros(), goal, 4.0))
        .unwrap();
    assert!(better.cost < 0.96 * plan.cost, "{}", better.cost);
}

/// A thin barrier from the start, which stays close to a good guess.
fn thin() -> Solver {
    Solver::InteriorPoint(InteriorPoint {
        barrier: 1e-6,
        ..InteriorPoint::default()
    })
}

#[test]
fn the_interior_point_method_agrees_with_drake_as_well() {
    let mut problem = pendulum();
    problem.solver = thin();
    let plan = problem.collocate(&answer("pendulum", 4)).unwrap();
    compare("pendulum", &problem, &plan);

    let goal = Vector4::new(0.0, PI, 0.0, 0.0);
    let mut problem = swing(CartPole::default(), goal, (2.0, 8.0), INF, 1.0);
    problem.solver = thin();
    let plan = problem.collocate(&answer("cart_pole", 2)).unwrap();
    compare("cart_pole", &problem, &plan);

    let goal = Vector4::new(PI, 0.0, 0.0, 0.0);
    let mut problem = swing(Acrobot::default(), goal, (1.0, 4.0), 8.0, 1.0);
    problem.solver = thin();
    let plan = problem.collocate(&answer("acrobot", 1)).unwrap();
    compare("acrobot", &problem, &plan);
}

#[test]
fn the_interior_point_method_succeeds_from_most_starts() {
    let goal = Vector4::new(0.0, PI, 0.0, 0.0);
    let mut problem = swing(CartPole::default(), goal, (2.0, 8.0), INF, 1.0);
    problem.solver = Solver::InteriorPoint(InteriorPoint::default());
    let mut solved = 0;
    for knots in [31, 41, 51, 71] {
        problem.mesh = Problem::new(CartPole::default(), knots, (1.0, 1.0)).mesh;
        for duration in [3.2, 4.0, 5.0] {
            let guess = Guess::line(SVector::zeros(), goal, duration);
            solved += usize::from(problem.collocate(&guess).is_ok());
        }
    }
    println!("{solved} of 12 starts");
    // Without its caution after long steps, it gets lost from a third of them.
    assert!(solved >= 11, "{solved}");
}

#[test]
fn fine_meshes_do_not_stop_the_interior_point_method() {
    // 506 unknowns. Drake's IPOPT comes to the cost 30166.37 as well, in minutes, and does not notice that it is done.
    let goal = Vector4::new(0.0, PI, 0.0, 0.0);
    let mut problem = swing(CartPole::default(), goal, (2.0, 8.0), INF, 1.0);
    problem.mesh = Problem::new(CartPole::default(), 101, (1.0, 1.0)).mesh;
    problem.solver = Solver::InteriorPoint(InteriorPoint::default());
    let guess = Guess::line(SVector::zeros(), goal, 4.0);
    let plan = problem.collocate(&guess).unwrap();
    println!(
        "101 knots: {} iterations, cost {}",
        plan.optimum.iterations, plan.cost
    );
    let direct = problem.direct(Rule::Collocation);
    let optimum = &plan.optimum;
    let check = residuals(&direct, &optimum.x, &optimum.multipliers);
    assert!(check.feasibility < 1e-8);
    assert!(check.stationarity < 1e-7 * (1.0 + optimum.multipliers.amax()));
    // There are several minima, and rounding can decide which one it finds.
    assert!(plan.cost < 1.05 * 30_166.37, "{}", plan.cost);
}

#[test]
fn the_acrobot_swings_up_like_drakes_from_the_same_guess() {
    let goal = Vector4::new(PI, 0.0, 0.0, 0.0);
    let problem = swing(Acrobot::default(), goal, (1.0, 4.0), 8.0, 1.0);
    let guess = Guess {
        times: vec![0.0, 0.2, 1.4, 2.0, 4.0],
        states: vec![
            Vector4::zeros(),
            Vector4::new(0.35, -0.71, 2.63, -5.34),
            Vector4::new(-1.19, 0.77, -6.87, 15.17),
            Vector4::new(1.12, 2.48, 5.99, -3.22),
            goal,
        ],
        inputs: vec![Vector1::zeros(); 5],
    };
    let plan = problem.collocate(&guess).unwrap();
    compare("acrobot", &problem, &plan);
}

#[test]
fn the_glider_perches_like_drakes_from_the_same_guess() {
    let mut problem = perching(25);
    let goal = problem.cost.goal;
    let guess = Guess::line(problem.start.low, goal, 0.8);
    let coarse = problem.collocate(&guess).unwrap();
    compare("glider25", &problem, &coarse);
    let fine = perching(41);
    let plan = fine.collocate(&(&coarse.trajectory).into()).unwrap();
    compare("glider", &fine, &plan);

    // With the limits of the elevator as they are in the notes, there is no way, as SNOPT and IPOPT also say.
    (problem.state.low[3], problem.state.high[3]) = (-0.9473, 0.4463);
    assert!(problem.collocate(&guess).is_err());
}

#[test]
fn the_glider_moves_like_that_of_the_notes() {
    let drake = drake();
    for i in 0..8 {
        let rates = Glider::default().f(
            &drake.vector(&format!("rates{i}.x")),
            &drake.vector(&format!("rates{i}.u")),
        );
        let gap = (rates - drake.vector(&format!("rates{i}"))).amax();
        assert!(gap < 1e-11 * (1.0 + rates.amax()), "{i}: {gap}");
    }
}

/// Our constraint is Drake's times `2h/3`, so that it is an error of the state and not of its slope.
fn check_defects<S: System<N, 1>, const N: usize>(name: &str, system: S) {
    let drake = drake();
    let problem = Problem::new(system, 2, (1e-3, 9.0));
    for i in 0..4 {
        let z = DVector::from_column_slice(drake.values(&format!("defect.{name}{i}.z")));
        let ours = problem.direct(Rule::Collocation).constraints(&z);
        let theirs: SVector<f64, N> = drake.vector(&format!("defect.{name}{i}"));
        let gap = (ours - theirs * (2.0 * z[z.len() - 1] / 3.0)).amax();
        assert!(gap < 1e-12 * (1.0 + theirs.amax()), "{name}{i}: {gap}");
    }
}

#[test]
fn defects_are_those_of_drake() {
    check_defects("pendulum", Pendulum::default());
    check_defects("cart_pole", CartPole::default());
    check_defects("acrobot", Acrobot::default());
    check_defects("glider", Glider::default());
}

/// How far the model gets from a plan at its knots when it plays the inputs in tiny steps.
fn play<S: System<N, 1>, const N: usize>(system: &S, plan: &Plan<N, 1>) -> f64 {
    let path = &plan.trajectory;
    let mut x = path.states[0];
    let mut worst = 0.0_f64;
    for (ends, planned) in path.times.windows(2).zip(&path.states[1..]) {
        let dt = (ends[1] - ends[0]) / 100.0;
        for i in 0..100 {
            let u = path.input(ends[0] + (f64::from(i) + 0.5) * dt);
            x = rk4(|x| system.f(x, &u), &x, dt);
        }
        worst = worst.max((x - planned).amax());
    }
    worst
}

#[test]
fn a_finer_mesh_makes_the_model_follow() {
    // Between the knots, the plan is only nearly a motion of the model. The error of a segment falls with the
    // fifth power of its length, so that of the whole with the fourth. There are no limits here, because the
    // input would have a corner where it reaches one, and then the order is lower.
    let goal = Vector2::new(PI, 0.0);
    let guess = Guess::line(Vector2::zeros(), goal, 2.0);
    let (mut errors, mut estimates) = (Vec::new(), Vec::new());
    for knots in [11, 21, 41, 81] {
        let mut problem = swing(Pendulum::default(), goal, (2.0, 2.0), INF, 0.0);
        problem.mesh = Problem::new(Pendulum::default(), knots, (2.0, 2.0)).mesh;
        let plan = problem.collocate(&guess).unwrap();
        errors.push(play(&problem.system, &plan));
        let all = segment_errors(&problem.system, &plan.trajectory);
        estimates.push(all.iter().sum::<f64>());
    }
    println!("finer meshes: misses {errors:?}, estimates {estimates:?}");
    for k in 1..4 {
        // The estimate falls with the third power, because it does not see that errors cancel.
        assert!(estimates[k] < estimates[k - 1] / 6.0, "{estimates:?}");
        assert!(errors[k] < estimates[k]);
    }
    // On the way from one mesh to the next, the errors of some segments cancel by chance, so look at all three.
    assert!(errors[3] < errors[0] / 10.0_f64.powi(3), "{errors:?}");
}

#[test]
fn an_augmented_lagrangian_finds_the_same_plan() {
    let goal = Vector2::new(1.5, 0.0);
    let mut problem = swing(Pendulum::default(), goal, (1.5, 1.5), 6.0, 0.0);
    problem.mesh = Problem::new(Pendulum::default(), 11, (1.0, 1.0)).mesh;
    let guess = Guess::line(Vector2::zeros(), goal, 1.5);
    let plan = problem.collocate(&guess).unwrap();
    let direct = problem.direct(Rule::Collocation);
    let method = AugmentedLagrangian::default();
    let (best, _) = method.solve(&direct, &direct.pack(&guess)).unwrap();
    assert!((best.cost - plan.cost).abs() < 1e-5 * plan.cost);
    assert!((best.x - plan.optimum.x).amax() < 1e-4);
}

/// From (-2, 0) to rest at 0 in 283 steps, a little more than the shortest time: `u` is the least effort, cut off at 1.
#[test]
fn the_least_effort_of_a_brick_is_drakes_and_that_of_theory() {
    let drake = drake();
    let dt = 0.01;
    let mut plan = LinearPlan::new(matrix![1.0, dt; 0.0, 1.0], matrix![0.0; dt], 283);
    plan.start = Vector2::new(-2.0, 0.0);
    plan.end = Limits::at(Vector2::zeros());
    plan.input = Limits::within(Vector1::new(1.0));
    plan.input_weight = Vector1::new(1.0);
    let best = plan.transcribe().unwrap();
    // Drake multiplies the running cost by the time step.
    let gap = (best.cost * dt - drake.value("effort.cost")).abs() / (best.cost * dt);
    let input = best
        .inputs
        .iter()
        .zip(drake.values("effort.inputs"))
        .map(|(u, known)| (u[0] - known).abs())
        .fold(0.0, f64::max);
    println!("least effort: cost {gap:.1e}, inputs {input:.1e}");
    // Where the force just reaches its limit, an error of the cost of 1e-10 is one of the force of its root.
    assert!(gap < 1e-8 && input < 1e-5, "{gap} {input}");
    // Pontryagin: u minimizes u² + λᵀ B u within its limits, and λ[n] = Aᵀ λ[n+1] without a cost on the state.
    for (k, u) in best.inputs.iter().enumerate() {
        let free = -0.5 * dt * best.costates[k][1];
        assert!((u[0] - free.clamp(-1.0, 1.0)).abs() < 1e-5, "{k}");
        if k > 0 {
            let before = plan.a.tr_mul(&best.costates[k]);
            assert!((before - best.costates[k - 1]).amax() < 1e-5, "{k}");
        }
    }
}

#[test]
fn every_norm_agrees_with_drake_and_with_shooting() {
    let drake = drake();
    let brick = (matrix![0.0, 1.0; 0.0, 0.0], matrix![0.0; 1.0]);
    let mut plan = LinearPlan::held(&brick.0, &brick.1, 0.1, 40);
    plan.start = Vector2::new(-2.0, 0.0);
    plan.input = Limits::within(Vector1::new(1.0));
    plan.state.low[1] = -0.9;
    plan.state.high[1] = 0.9;
    plan.state_weight = Vector2::new(1.0, 0.5);
    plan.input_weight = Vector1::new(0.3);
    plan.end_weight = plan.state_weight * 5.0;
    for (norm, name) in [
        (Norm::One, "one"),
        (Norm::Two, "two"),
        (Norm::Infinity, "infinity"),
    ] {
        plan.norm = norm;
        let direct = plan.transcribe().unwrap();
        let shot = plan.shoot().unwrap();
        let cost = drake.value(&format!("norm.{name}.cost"));
        let states = drake.values(&format!("norm.{name}.states"));
        let gap = direct
            .states
            .iter()
            .zip(states.chunks(2))
            .map(|(x, known)| (x - Vector2::new(known[0], known[1])).amax())
            .fold(0.0, f64::max);
        println!(
            "{name}: transcription {:.1e}, shooting {:.1e}, states {gap:.1e}",
            (direct.cost - cost).abs(),
            (shot.cost - cost).abs()
        );
        assert!((direct.cost - cost).abs() < 1e-7 * cost, "{name}");
        // The dense solver stops at a mean gap of 1e-9 for each of some 400 limits.
        assert!((shot.cost - cost).abs() < 1e-6 * cost, "{name}");
        // With the largest size alone, some states can change without a change of the cost that shows.
        assert!(norm == Norm::Infinity || gap < 1e-6, "{name}: {gap}");
    }
}

/// The shortest time to move a brick by 2 m to rest with a force of at most 1 is `2 √2` s: full force, then full brake.
#[test]
fn the_shortest_time_is_full_force_and_full_brake() {
    let shortest = 8.0_f64.sqrt();
    for knots in [40, 41] {
        let longest = 10.0 / knots as f64 * (knots - 1) as f64;
        let mut problem = Problem::new(DoubleIntegrator, knots, (0.1, longest));
        problem.start = Limits::at(Vector2::new(-2.0, 0.0));
        problem.end = Limits::at(Vector2::zeros());
        problem.input = Limits::within(Vector1::new(1.0));
        problem.cost.time = 1.0;
        let guess = Guess::line(problem.start.low, Vector2::zeros(), 4.0);
        let plan = problem.collocate(&guess).unwrap();
        let known = drake().value(&format!("fastest{knots}"));
        println!(
            "{knots} knots: {:.9} s, off by {:.1e}",
            plan.cost,
            plan.cost - known
        );
        assert!((plan.cost - known).abs() < 1e-7);
        // The input needs one segment, or two, to change sides.
        assert!(plan.cost >= shortest && plan.cost < shortest * 1.001);
        for (k, u) in plan.trajectory.inputs.iter().enumerate() {
            // The force follows the sign of the costate, a straight line that is 0 at the switch.
            let middle = (knots - 1) as f64 / 2.0;
            let side = (middle - k as f64).signum();
            if (k as f64 - middle).abs() > 0.1 {
                assert!((u[0] - side).abs() < 1e-6, "{knots} {k}: {u}");
            }
        }
        let first = plan.costates[0];
        assert!(plan.costates.iter().all(|c| (c[0] - first[0]).abs() < 1e-6));
        // Along an optimal motion that may end at any time, 1 + λᵀ f = 0.
        let rest = 1.0 + first[1];
        assert!(rest.abs() < 0.06, "{rest}");
    }
}

/// The largest gap between a path and rows of samples.
fn path_gap<const D: usize>(
    path: &PiecewisePolynomial<D>,
    name: &str,
    order: usize,
    end: f64,
) -> f64 {
    let drake = drake();
    let rows: Vec<_> = drake.values(name).chunks(D).collect();
    rows.iter()
        .enumerate()
        .map(|(i, row)| {
            let t = end * i as f64 / (rows.len() - 1) as f64;
            let known = SVector::<f64, D>::from_column_slice(row);
            (path.derivative(t, order) - known).amax() / (1.0 + known.amax())
        })
        .fold(0.0, f64::max)
}

/// The path between the obstacles in the notebook `flatness`.
fn path_of_the_notes() -> PiecewisePolynomial<2> {
    let mut pins: Vec<_> = [(0.0, 0.0), (2.0, 1.5), (4.0, 1.0), (6.0, 0.0)]
        .into_iter()
        .enumerate()
        .map(|(t, (x, z))| Pin::at(t as f64, 0, Vector2::new(x, z)))
        .collect();
    for (t, order) in [(0.0, 1), (0.0, 2), (3.0, 1), (3.0, 2)] {
        pins.push(Pin::at(t, order, Vector2::zeros()));
    }
    let plan = SmoothPath {
        breaks: (0..6).map(|k| 0.6 * f64::from(k)).collect(),
        degree: 5,
        continuity: 4,
        order: 5,
        pins,
    };
    plan.solve().unwrap()
}

fn path_in_space() -> PiecewisePolynomial<4> {
    let drake = drake();
    let points: Vec<_> = drake
        .values("snap.points")
        .chunks(4)
        .map(Vector4::from_column_slice)
        .collect();
    let plan = SmoothPath::minimum_snap(drake.values("snap.breaks"), &points);
    plan.solve().unwrap()
}

#[test]
fn smooth_paths_are_those_of_drake() {
    // Each derivative costs digits, for us and for Drake.
    let (notes, snap) = (path_of_the_notes(), path_in_space());
    for order in 0..5 {
        let a = path_gap(&notes, &format!("notes.path{order}"), order, 3.0);
        let b = path_gap(&snap, &format!("snap.path{order}"), order, 4.0);
        println!("order {order}: notes {a:.1e}, snap {b:.1e}");
        assert!(a < 1e-6 && b < 1e-6, "{order}: {a} {b}");
    }
    // The least acceleration gives the cubic spline that has been drawn through points since ships were wood.
    let mut plan = SmoothPath {
        breaks: snap.breaks.clone(),
        degree: 3,
        continuity: 1,
        order: 2,
        pins: Vec::new(),
    };
    for &t in &snap.breaks {
        plan.pins.push(Pin::at(t, 0, snap.derivative(t, 0)));
    }
    for t in [0.0, 4.0] {
        plan.pins.push(Pin::at(t, 1, SVector::zeros()));
    }
    let cubic = plan.solve().unwrap();
    assert!(path_gap(&cubic, "cubic.path0", 0, 4.0) < 1e-8);
    assert!(path_gap(&cubic, "cubic.path2", 2, 4.0) < 1e-7);
}

#[test]
fn flat_quadrotors_have_the_states_and_thrusts_of_drakes_models() {
    let drake = drake();
    // The script differentiates the attitude numerically, to about nine digits.
    let path = path_of_the_notes();
    for (i, t) in [0.3, 0.9, 1.5, 2.1, 2.7].into_iter().enumerate() {
        let (x, u) = planar(&PlanarQuadrotor::default(), &path, t);
        let state = (x - drake.vector(&format!("planar{i}.x"))).amax();
        let thrust = (u - drake.vector(&format!("planar{i}.u"))).amax();
        assert!(
            state < 1e-6 * (1.0 + x.amax()) && thrust < 1e-6,
            "{t}: {state} {thrust}"
        );
    }
    let path = path_in_space();
    for (i, t) in [0.4, 1.1, 2.0, 2.9, 3.6].into_iter().enumerate() {
        let flight = Airframe::default().follow(&path, t);
        let known: SVector<f64, 12> = drake.vector(&format!("space{i}.x"));
        let ours = [
            flight.position,
            flight.angles,
            flight.velocity,
            flight.angle_rates,
        ];
        for (k, ours) in ours.iter().enumerate() {
            let gap = (ours - known.fixed_rows::<3>(3 * k)).amax();
            assert!(gap < 1e-6, "{t} {k}: {gap}");
        }
        let thrust = (flight.thrusts - drake.vector(&format!("space{i}.u"))).amax();
        println!("space {t}: thrusts off by {thrust:.1e}");
        assert!(thrust < 1e-6, "{t}: {thrust}");
    }
}

#[test]
fn a_quadrotor_that_plays_its_thrusts_stays_on_the_path() {
    let quadrotor = PlanarQuadrotor::default();
    let path = path_of_the_notes();
    let steps = 6000;
    let dt = path.end() / f64::from(steps);
    let mut x = planar(&quadrotor, &path, 0.0).0;
    let mut worst = 0.0_f64;
    for i in 0..steps {
        let t = f64::from(i) * dt;
        let u = planar(&quadrotor, &path, t + 0.5 * dt).1;
        x = quadrotor.step(&x, &u, dt);
        worst = worst.max((x - planar(&quadrotor, &path, t + dt).0).amax());
    }
    println!("open loop, the quadrotor leaves the path by {worst:.1e}");
    // The thrust in the middle of each step makes an error of dt² that the open loop integrates four times.
    assert!(worst < 1e-3, "{worst}");
}
