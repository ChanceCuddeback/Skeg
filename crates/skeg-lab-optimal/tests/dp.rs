//! Value iteration against Drake's, against the Riccati equation, and against the known minimum time.

mod common;

use core::f64::consts::{PI, TAU};

use common::Reference;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg::{
    Policy,
    mesh::{Axis, Grid, Mesh},
    nalgebra::{Matrix2, SVector, Vector1, Vector2, Vector3, Vector4},
    optimize::Number,
    real::Real,
};
use skeg_lab_optimal::{
    System,
    dp::{
        Effort, MeshProcess, Solution, ValueIteration, linear_program_with_features, on_chip,
        rust_source, tabulate,
    },
    neural::{Input, Training, ValueNetwork},
    systems::{DoubleIntegrator, Pendulum},
};

fn drake() -> Reference {
    Reference::new(include_str!("reference/dp.txt"))
}

/// `points` numbers from `low` to `high`.
fn spread(low: f64, high: f64, points: usize) -> Vec<Vector1<f64>> {
    let axis = Axis::range(low, high, points);
    (0..points).map(|k| Vector1::new(axis.point(k))).collect()
}

fn no_target<const N: usize>(_: &SVector<f64, N>) -> bool {
    false
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "all costs look like this"
)]
fn squares(x: &Vector2<f64>, u: &Vector1<f64>) -> f64 {
    x.norm_squared() + u.norm_squared()
}

#[test]
fn a_mesh_is_read_like_drake_reads_it() {
    let drake = drake();
    // Drake has a point at both ends of every axis, and nothing starts over.
    let grid = Grid::new([
        Axis::range(-1.0, 2.0, 4),
        Axis::range(0.0, 3.0, 6),
        Axis::range(-2.0, 2.0, 5),
    ]);
    let (table, rest) = drake.values("lookup.table").as_chunks::<2>();
    assert!(rest.is_empty());
    let mesh = Mesh::new(grid, table);
    let states = drake.values("lookup.states").as_chunks::<3>().0;
    let values = drake.values("lookup.values").as_chunks::<2>().0;
    assert_eq!((states.len(), values.len()), (60, 60));
    for (x, right) in states.iter().zip(values) {
        let value = mesh.value(&Vector3::from(*x)).unwrap();
        assert!((value - Vector2::from(*right)).amax() < 1e-13, "{x:?}");
    }
}

/// Drake's cost-to-go has to be the same up to where both stop. Its policy may be another one that is just as good.
fn check<const N: usize>(
    name: &str,
    ours: &Solution<N, 1>,
    process: &MeshProcess<N, 1>,
    inputs: &[Vector1<f64>],
    discount: f64,
    // The node of ours for a node of Drake's.
    node: impl Fn(usize) -> usize,
) {
    let drake = drake();
    let costs = drake.values(&format!("{name}.cost"));
    let policy = drake.values(&format!("{name}.policy"));
    let ours_at = |k: usize| ours.cost_to_go.table()[k][0];
    let mut worst: f64 = 0.0;
    let mut same = 0;
    for (k, (cost, theirs)) in costs.iter().zip(policy).enumerate() {
        let k = node(k);
        worst = worst.max((cost - ours_at(k)).abs());
        let input = inputs
            .iter()
            .position(|u| (u[0] - theirs).abs() < 1e-8)
            .expect("one of the inputs");
        // What Drake's input would cost here.
        let later: f64 = process
            .transitions(k, input)
            .map(|(corner, weight)| weight * ours_at(corner))
            .sum();
        let regret = process.cost(k, input) + discount * later - ours_at(k);
        assert!(regret.abs() < 1e-7, "{name}, node {k}: {regret}");
        same += usize::from((ours.policy.table()[k][0] - theirs).abs() < 1e-8);
    }
    println!(
        "{name}: {worst:.1e}, same input at {same} of {}",
        costs.len()
    );
    assert!(worst < 1e-7, "{name}: {worst}");
    assert!(same * 100 > costs.len() * 90, "{name}: {same}");
}

fn drakes_double_integrator() -> (ValueIteration<2>, Vec<Vector1<f64>>) {
    let grid = Grid::new([Axis::range(-3.0, 3.0, 31), Axis::range(-4.0, 4.0, 51)]);
    (ValueIteration::new(grid, 0.01), spread(-1.0, 1.0, 9))
}

#[test]
fn minimum_time_is_that_of_drake() {
    let (settings, inputs) = drakes_double_integrator();
    let cost = |x: &Vector2<f64>, _: &Vector1<f64>| f64::from(u8::from(x.norm_squared() >= 0.05));
    let process = MeshProcess::new(&settings, &DoubleIntegrator, &inputs, cost, no_target);
    let ours = process.solve(1e-11, 100_000).unwrap();
    check("minimum_time", &ours, &process, &inputs, 1.0, |k| k);
}

#[test]
fn quadratic_cost_is_that_of_drake() {
    let (settings, inputs) = drakes_double_integrator();
    let process = MeshProcess::new(&settings, &DoubleIntegrator, &inputs, squares, no_target);
    let ours = process.solve(1e-11, 100_000).unwrap();
    check("quadratic", &ours, &process, &inputs, 1.0, |k| k);
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "all costs look like this"
)]
fn swing_up_cost(x: &Vector2<f64>, u: &Vector1<f64>) -> f64 {
    2.0 * (x - Vector2::new(PI, 0.0)).norm_squared() + u.norm_squared()
}

/// Drake's, with a point less: 0 and 2π are the same.
fn drakes_pendulum() -> (ValueIteration<2>, Vec<Vector1<f64>>) {
    let grid = Grid::new([Axis::around(0.0, TAU, 50), Axis::range(-10.0, 10.0, 51)]);
    let settings = ValueIteration::new(grid, 0.01)
        .with_discount(0.999)
        .with_tolerance(1e-11);
    (settings, spread(-3.0, 3.0, 9))
}

/// The pendulum with ten times as many steps of Runge–Kutta. With only one per 10 ms, the speed is off by 1e-8 after each.
/// That adds up to 1e-5 in the cost-to-go, which is a hundred times what remains otherwise.
struct Fine(Pendulum);

impl System<2, 1> for Fine {
    fn rates<S: Real, T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        self.0.rates(x, u)
    }
    fn step(&self, x: &Vector2<f64>, u: &Vector1<f64>, dt: f64) -> Vector2<f64> {
        (0..10).fold(*x, |x, _| self.0.step(&x, u, dt / 10.0))
    }
}

#[test]
fn the_pendulum_is_that_of_drake() {
    let (settings, inputs) = drakes_pendulum();
    let system = Fine(Pendulum::default());
    let process = MeshProcess::new(&settings, &system, &inputs, swing_up_cost, no_target);
    let ours = process.solve(1e-11, 100_000).unwrap();
    check("pendulum", &ours, &process, &inputs, 0.999, |k| {
        k % (50 * 51)
    });
}

/// A row of the reference that has two numbers per state.
fn states(values: &[f64]) -> Vec<Vector2<f64>> {
    let (pairs, rest) = values.as_chunks::<2>();
    assert!(rest.is_empty());
    pairs.iter().map(|&pair| pair.into()).collect()
}

/// Drake's policy in our mesh, on our pendulum: the same motion as Drake's simulation of it.
#[test]
fn a_swing_up_is_that_of_drake() {
    let drake = drake();
    let (settings, _) = drakes_pendulum();
    let table = &drake.values("pendulum.policy").as_chunks::<1>().0[..settings.grid.nodes()];
    let policy = Mesh::new(settings.grid, table);
    for (k, start) in states(drake.values("swing_up.starts")).iter().enumerate() {
        let path = Fine(Pendulum::default()).simulate(start, 0.01, 800, |t, x| {
            policy.command(x, t).expect("a state")
        });
        let theirs = states(drake.values(&format!("swing_up.states{k}")));
        assert_eq!(theirs.len(), 17);
        for (ours, theirs) in path.iter().step_by(50).zip(&theirs) {
            // Drake's integrator is accurate to 1e-10 per step, and the swing makes that larger.
            assert!((ours - theirs).amax() < 1e-6, "{k}: {ours} {theirs}");
        }
        let end = path[800];
        assert!(
            (end[0].cos() + 1.0).abs() < 1e-3 && end[1].abs() < 0.05,
            "{end}"
        );
    }
}

#[test]
fn the_policy_on_the_chip_swings_up_from_everywhere() {
    let (settings, inputs) = drakes_pendulum();
    let system = Pendulum::default();
    let solution = settings
        .with_tolerance(1e-6)
        .solve(&system, &inputs, swing_up_cost, no_target)
        .unwrap();
    let chip = on_chip(&solution.policy);
    for i in 0..12 {
        for j in 0..9 {
            let start = Vector2::new(TAU * f64::from(i) / 12.0, -8.0 + 2.0 * f64::from(j));
            let end = system.simulate(&start, 0.01, 1000, |_, x| {
                let command = chip.command(&x.map(|x| x as f32), 0.0).expect("a state");
                // Single precision does not change what it does.
                let double = solution.policy.value(x).expect("a state");
                assert!((command.map(f64::from) - double).amax() < 1e-3);
                assert!(command[0].abs() <= 3.0);
                command.map(f64::from)
            })[1000];
            let off = Vector2::new(end[0].cos() + 1.0, end[1]).amax();
            assert!(off < 0.02, "from {start} to {end}");
        }
    }
    let text = rust_source(&chip, "SWING_UP");
    assert_eq!(text.lines().filter(|l| l.ends_with("],")).count(), 50 * 51);
    assert!(text.contains("Axis::around(0.0, 6.2831855, 50),\n    Axis::range(-10.0, 10.0, 51),"));
    assert!(text.contains("pub static SWING_UP: Mesh<f32, &[[f32; 1]], 2, 1> ="));
}

/// The least time to come to rest at 0 with a force of at most 1, and the force to begin with.
fn fastest(x: &Vector2<f64>) -> (f64, f64) {
    let (q, v) = (x[0], x[1]);
    // On the switching curve q = −v |v| / 2, it only brakes.
    let ahead = q + 0.5 * v * v.abs();
    let force = if ahead == 0.0 { -v } else { -ahead }.signum();
    let force = if x.amax() == 0.0 { 0.0 } else { force };
    let peak = (0.5 * v * v - force * q).max(0.0).sqrt();
    (2.0 * peak - force * v, force)
}

/// Full force for one step leads from node to node of this mesh: the speed changes by a point, and the
/// position by a whole number of points. So nothing is blended, and what is left is that it can switch only between steps.
#[test]
fn on_a_mesh_that_fits_the_minimum_time_is_right() {
    let h = 0.2;
    let grid = Grid::new([Axis::range(-4.0, 4.0, 401), Axis::range(-2.0, 2.0, 21)]);
    let inputs = [-1.0, 0.0, 1.0].map(Vector1::new);
    let ours = ValueIteration::new(grid, h)
        .solve(&DoubleIntegrator, &inputs, |_, _| 1.0, |x| x.amax() < 1e-9)
        .unwrap();
    let (mut nodes, mut worst) = (0, 0.0_f64);
    for node in 0..grid.nodes() {
        let x = grid.point(node);
        let (time, force) = fastest(&x);
        // Each full step changes the number of the point by an odd number on one axis and on the other, so only every second node
        // has a way to 0. And only these stay in the box.
        let odd = (node / 21 + node % 21) % 2 == 1;
        if odd || x[0].abs() > 1.0 || x[1].abs() > 1.0 {
            continue;
        }
        let gap = ours.cost_to_go.table()[node][0] - time;
        // Never faster than possible, and less than one step later, because it can switch only between steps. (The square root in the exact time is
        // accurate to 1e-8 near the switching curve.)
        assert!(gap > -1e-7 && gap < h, "{x}: {gap}");
        worst = worst.max(gap);
        nodes += 1;
        // More than a step away from the switching curve, the force is never the opposite. It may be 0, because with whole steps,
        // coasting for one is often just as fast.
        if (x[0] + 0.5 * x[1] * x[1].abs()).abs() > h * (x[1].abs() + h) {
            assert!(ours.policy.table()[node][0] * force >= 0.0, "{x}");
        }
    }
    println!("{nodes} nodes, at most {worst} s late");
    // From rest at 1, 5 steps of pushing and 5 of braking are exactly the best.
    let from_rest = ours.cost_to_go.value(&Vector2::new(1.0, 0.0)).unwrap()[0];
    assert!((from_rest - 2.0).abs() < 1e-9, "{from_rest}");
}

/// The gap to the exact cost-to-go `xᵀ S x` of a linear system with a held input shrinks with the square of the cells, if the step stays.
#[test]
fn quadratic_cost_approaches_the_riccati_equation() {
    let drake = drake();
    let [h, discount] = *drake.values("riccati_c.setup") else {
        panic!("two numbers");
    };
    let s: Matrix2<f64> = drake.matrix("riccati_c.s");
    let worst = [21, 41, 81].map(|points| {
        let axis = Axis::range(-3.0, 3.0, points);
        let ours = ValueIteration::new(Grid::new([axis, axis]), h)
            .with_discount(discount)
            .with_tolerance(1e-7)
            .solve_smooth(
                &DoubleIntegrator,
                &Effort::new(Vector1::new(1.0)),
                Vector2::norm_squared,
                no_target,
            )
            .unwrap();
        let mut worst: f64 = 0.0;
        for i in -5..=5 {
            for j in -5..=5 {
                let x = Vector2::new(f64::from(i), f64::from(j)) * 0.2;
                let gap = ours.cost_to_go.value(&x).unwrap()[0] - x.dot(&(s * x));
                // A straight line between two points of something convex is never too low.
                assert!(gap > -1e-6, "{x}: {gap}");
                worst = worst.max(gap);
            }
        }
        worst
    });
    println!("{worst:?}");
    // Four times the points in both directions, so 16 times in theory.
    let ratio = worst[0] / worst[2];
    assert!(worst[2] < 0.03 && (9.0..20.0).contains(&ratio), "{worst:?}");
}

/// Working out the best input is about as good as trying 121 of them, and better than only the limits and 0. It looks for the lowest cost only near the slopes, so on
/// this coarse mesh it is a bit above.
#[test]
fn slopes_lead_to_the_best_input() {
    let grid = Grid::new([Axis::around(0.0, TAU, 24), Axis::range(-10.0, 10.0, 25)]);
    let settings = ValueIteration::new(grid, 0.05)
        .with_discount(0.98)
        .with_tolerance(1e-7);
    let system = Pendulum::default();
    let smooth = settings
        .solve_smooth(
            &system,
            &Effort::new(Vector1::new(1.0)).within(Vector1::new(3.0)),
            |x| swing_up_cost(x, &Vector1::zeros()),
            no_target,
        )
        .unwrap();
    let listed = |count| {
        settings
            .solve(&system, &spread(-3.0, 3.0, count), swing_up_cost, no_target)
            .unwrap()
    };
    let (few, many) = (listed(3), listed(121));
    let mut gaps = [0.0_f64; 2];
    for (node, smooth) in smooth.cost_to_go.table().iter().enumerate() {
        let costs = [&few, &many].map(|other| other.cost_to_go.table()[node][0]);
        gaps[0] = gaps[0].max((smooth[0] - costs[1]) / costs[1]);
        gaps[1] = gaps[1].max((costs[1] - smooth[0]) / costs[1]);
        // More to choose from is never worse.
        assert!(costs[1] <= costs[0] + 1e-5);
        assert!(smooth[0] <= costs[0] + 1e-5);
    }
    println!("above by {:.1e}, below by {:.1e}", gaps[0], gaps[1]);
    assert!(gaps[0] < 0.03 && gaps[1] < 0.005, "{gaps:?}");
    assert!(smooth.policy.table().iter().all(|u| u[0].abs() <= 3.0));
}

fn small() -> (ValueIteration<2>, Vec<Vector1<f64>>) {
    let grid = Grid::new([Axis::range(-2.0, 2.0, 9), Axis::range(-1.5, 1.5, 7)]);
    (ValueIteration::new(grid, 0.2), spread(-1.0, 1.0, 5))
}

#[test]
fn a_linear_program_finds_the_same() {
    let (settings, inputs) = small();
    // The origin can stay without cost. For the linear program, that has to be the end.
    let process = MeshProcess::new(&settings, &DoubleIntegrator, &inputs, squares, |x| {
        x.amax() < 1e-9
    });
    let program = process.linear_program().unwrap();
    let iterated = process.solve(1e-12, 100_000).unwrap();
    check("small", &iterated, &process, &inputs, 1.0, |k| k);
    let gap = program
        .cost_to_go
        .table()
        .iter()
        .zip(iterated.cost_to_go.table())
        .map(|(a, b)| (a[0] - b[0]).abs())
        .fold(0.0, f64::max);
    // The solver stops at 1e-9 per step, and there are up to a hundred steps.
    assert!(gap < 1e-6, "{gap}");
    println!("linear program: {gap:.1e}");
    assert_eq!(program.policy.table(), iterated.policy.table());

    // Without a target, any constant could be added.
    let endless = MeshProcess::new(&settings, &DoubleIntegrator, &inputs, squares, no_target);
    assert!(endless.linear_program().is_err());
}

#[test]
fn a_linear_program_with_features_is_that_of_drake() {
    let states: Vec<_> = spread(-2.0, 2.0, 7)
        .iter()
        .flat_map(|q| {
            spread(-2.0, 2.0, 7)
                .into_iter()
                .map(|v| Vector2::new(q[0], v[0]))
        })
        .collect();
    let weights = linear_program_with_features(
        &DoubleIntegrator,
        (&states, &spread(-1.0, 1.0, 5)),
        squares,
        |x| Vector4::new(x[0] * x[0], x[0] * x[1], x[1] * x[1], 1.0),
        (0.1, 0.95),
    )
    .unwrap();
    let drake: Vector4<f64> = drake().vector("features.parameters");
    assert!((weights - drake).amax() < 1e-6, "{weights} {drake}");
}

/// The cost-to-go on a mesh is what a game of chance costs on average.
#[test]
fn a_mesh_is_a_game_of_chance() {
    let (settings, inputs) = small();
    let is_origin = |x: &Vector2<f64>| x.amax() < 1e-9;
    let process = MeshProcess::new(&settings, &DoubleIntegrator, &inputs, squares, is_origin);
    let grid = settings.grid;
    for node in 0..grid.nodes() {
        assert_eq!(process.is_target(node), is_origin(&grid.point(node)));
        for (input, u) in inputs.iter().enumerate() {
            let next = DoubleIntegrator.step(&grid.point(node), u, 0.2);
            let (mut total, mut mean) = (0.0, Vector2::zeros());
            for (corner, chance) in process.transitions(node, input) {
                total += chance;
                mean += grid.point(corner) * chance;
            }
            assert!((total - 1.0).abs() < 1e-12);
            assert!(!grid.contains(&next) || (mean - next).amax() < 1e-12);
        }
    }

    let best = process.solve(1e-12, 100_000).unwrap();
    let choice: Vec<usize> = best
        .policy
        .table()
        .iter()
        .map(|u| {
            inputs
                .iter()
                .position(|v| (v[0] - u[0]).abs() < 1e-9)
                .unwrap()
        })
        .collect();
    let start = 9 * 7 - 3;
    let mut rng = StdRng::seed_from_u64(1);
    let costs: Vec<f64> = (0..4000)
        .map(|_| {
            let (mut node, mut cost) = (start, 0.0);
            while !process.is_target(node) {
                cost += process.cost(node, choice[node]);
                let mut luck: f64 = rng.random_range(0.0..1.0);
                for (corner, chance) in process.transitions(node, choice[node]) {
                    node = corner;
                    luck -= chance;
                    if luck < 0.0 {
                        break;
                    }
                }
            }
            cost
        })
        .collect();
    let mean = costs.iter().sum::<f64>() / 4000.0;
    let variance = costs.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / 4000.0;
    let expected = best.cost_to_go.table()[start][0];
    let sigma = (variance / 4000.0).sqrt();
    println!("{mean} ± {sigma}, expected {expected}");
    assert!((mean - expected).abs() < 4.0 * sigma && sigma < 0.02 * expected);
}

/// `min over u of [cost(x, u) + ∇J · f(x, u)]`, which is 0 for the right `J`.
fn bellman<const N: usize>(
    f: impl Fn(&SVector<f64, N>, &Vector1<f64>) -> SVector<f64, N>,
    x: &SVector<f64, N>,
    slope: &SVector<f64, N>,
) -> (f64, f64) {
    let effort = Effort::new(Vector1::new(1.0));
    let push = f(x, &Vector1::new(1.0)) - f(x, &Vector1::zeros());
    let u = effort.best(&Vector1::new(push.dot(slope)));
    (
        x.norm_squared() + effort.cost(&u) + slope.dot(&f(x, &u)),
        u[0],
    )
}

/// The examples of the notes in which the cost-to-go is known: the double integrator with a quadratic cost, and a cubic system that was
/// made to have the cost-to-go x² (converse optimal control).
#[test]
fn known_costs_solve_the_equation_of_hamilton_jacobi_and_bellman() {
    let root = 3.0_f64.sqrt();
    let s = Matrix2::new(root, 1.0, 1.0, root);
    for k in 0..20 {
        let k = f64::from(k);
        let x = Vector2::new((3.0 * k).sin() * 2.0, (5.0 * k).cos() * 3.0);
        let (rest, u) = bellman(|x, u| DoubleIntegrator.f(x, u), &x, &(s * x * 2.0));
        assert!(rest.abs() < 1e-12 && (u + x[0] + root * x[1]).abs() < 1e-12);

        let y = Vector1::new(x[0]);
        let cubic = |y: &Vector1<f64>, u: &Vector1<f64>| {
            Vector1::new(-0.5 * y[0] + 0.5 * y[0].powi(3) + y[0] * u[0])
        };
        let (rest, u) = bellman(cubic, &y, &(y * 2.0));
        assert!(rest.abs() < 1e-12 && (u + y[0] * y[0]).abs() < 1e-12);
    }
    let limited = Effort::new(Vector2::new(1.0, 4.0)).within(Vector2::new(1.0, 1.0));
    assert_eq!(
        limited.best(&Vector2::new(-6.0, 2.0)),
        Vector2::new(1.0, -0.25)
    );
}

#[test]
fn what_never_ends_is_an_error() {
    let (settings, inputs) = small();
    // Every second costs, and there is no target.
    let endless = ValueIteration {
        max_sweeps: 500,
        ..settings
    };
    let error = endless
        .solve(&DoubleIntegrator, &inputs, |_, _| 1.0, no_target)
        .unwrap_err();
    assert_eq!(error.sweeps, 500);
    assert!(error.change > 0.2 - 1e-9, "{error}");
    // With a discount, it is h / (1 − γ).
    let discounted = settings.with_time_constant(2.0);
    assert!((discounted.discount - (-0.1_f64).exp()).abs() < 1e-15);
    let finite = discounted
        .solve(&DoubleIntegrator, &inputs, |_, _| 1.0, no_target)
        .unwrap();
    let right = 0.2 / (1.0 - discounted.discount);
    assert!((finite.cost_to_go.table()[5][0] - right).abs() < 1e-7);
}

#[test]
#[should_panic(expected = "not linear in its input")]
fn a_system_that_is_not_linear_in_its_input_is_a_mistake() {
    struct Squared;
    impl System<1, 1> for Squared {
        fn rates<S: Real, T: Number<S>>(&self, _: &Vector1<T>, u: &Vector1<T>) -> Vector1<T> {
            Vector1::new(u[0] * u[0])
        }
    }
    let grid = Grid::new([Axis::range(-1.0, 1.0, 3)]);
    let _ = ValueIteration::new(grid, 0.1).solve_smooth(
        &Squared,
        &Effort::new(Vector1::new(1.0)),
        |x| x[0] * x[0],
        no_target,
    );
}

/// The cost-to-go of a network, with inputs from a list and from its slope, against the Riccati equation.
#[test]
fn a_network_learns_the_quadratic_cost() {
    let drake = drake();
    let [time_step, discount] = *drake.values("riccati_c.setup") else {
        panic!("two numbers");
    };
    let s: Matrix2<f64> = drake.matrix("riccati_c.s");
    let axis = Axis::range(-2.0, 2.0, 9);
    let grid = Grid::new([axis, axis]);
    let states: Vec<_> = (0..grid.nodes()).map(|k| grid.point(k)).collect();
    let training = Training {
        time_step,
        discount,
        rounds: 60,
        learning_rate: 1e-2,
        ..Training::default()
    };
    let effort = Effort::new(Vector1::new(1.0));
    let inputs = spread(-3.0, 3.0, 13);
    let blank = ValueNetwork::new([Input::Number { size: 2.0 }; 2], &[12, 12], 1).with_cost_of(3.0);
    let (mut listed, mut smooth) = (blank.clone(), blank);
    training.fit(&mut listed, &DoubleIntegrator, &states, &inputs, squares);
    training.fit_smooth(
        &mut smooth,
        &DoubleIntegrator,
        &states,
        &effort,
        Vector2::norm_squared,
    );
    let mean = states.iter().map(|x| x.dot(&(s * x))).sum::<f64>() / 81.0;
    for network in [&listed, &smooth] {
        let values = network.values(&states);
        let gaps = states
            .iter()
            .zip(values)
            .map(|(x, j)| (j - x.dot(&(s * x))).abs());
        let gap = gaps.sum::<f64>() / 81.0;
        println!("off by {gap:.3} on average, of {mean:.3}");
        // What is left is how well a small network fits. With a wrong recursion, it is off by more than half.
        assert!(gap < 0.07 * mean, "{gap} of {mean}");
    }

    // The policy goes to the chip as a table.
    let policy = tabulate(grid, |x| {
        training.best_smooth(&smooth, &DoubleIntegrator, &effort, x)
    });
    let b = Vector2::new(0.5 * time_step * time_step, time_step);
    let gain = discount * b.transpose() * s * Matrix2::new(1.0, time_step, 0.0, 1.0)
        / (time_step + discount * b.dot(&(s * b)));
    let (mut worst, mut worst_tried) = (0.0_f64, 0.0_f64);
    for (x, u) in states.iter().zip(policy.table()) {
        // At the edge of the samples, the slope is not known in all directions.
        if x.amax() > 1.5 {
            continue;
        }
        let right = -(gain * x)[0];
        worst = worst.max((u[0] - right).abs());
        let tried = training.best(&listed, &DoubleIntegrator, &inputs, squares, x)[0];
        worst_tried = worst_tried.max((tried - right).abs());
    }
    println!("inputs off by {worst:.3} and {worst_tried:.3} at most");
    // The gain gives up to 1.5. Half of the distance between two listed inputs comes on top.
    assert!(worst < 0.25 && worst_tried < 0.5);
}
