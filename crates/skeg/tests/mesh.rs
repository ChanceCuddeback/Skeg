//! Tables on a grid: against functions for which the values in between are known.
#![cfg(feature = "nalgebra")]

mod common;

use common::Rng;
use skeg::{
    Policy,
    mesh::{Axis, Grid, Mesh},
    nalgebra::{Matrix1x2, Matrix2x3, RowVector3, SVector, Vector1, Vector2, Vector3},
    real::{Real, real},
};

type Table<T, const N: usize, const M: usize> = Mesh<T, Vec<[T; M]>, N, M>;

/// A table with the values of `f` at the nodes.
fn sample<T: Real, const N: usize, const M: usize>(
    grid: Grid<T, N>,
    f: impl Fn(&SVector<T, N>) -> [T; M],
) -> Table<T, N, M> {
    Mesh::new(grid, (0..grid.nodes()).map(|k| f(&grid.point(k))).collect())
}

/// Axes of different sizes, so that a mix-up of two axes does not go unnoticed.
fn uneven<T: Real, const N: usize>() -> Grid<T, N> {
    Grid::new(core::array::from_fn(|k| {
        let k = k as f64;
        Axis::range(real(-1.0 - k), real(0.5 + 2.0 * k), 3 + 2 * k as usize)
    }))
}

/// A random state, up to 20 % outside of the box.
fn somewhere<T: Real, const N: usize>(grid: &Grid<T, N>, rng: &mut Rng) -> SVector<T, N> {
    SVector::from_fn(|k, _| {
        let share: T = real(0.5 + 0.23 * rng.normal().clamp(-3.0, 3.0));
        let axis = &grid.axes()[k];
        axis.low() + (axis.high() - axis.low()) * share
    })
}

fn a_linear_function_is_exact<T: Real, const N: usize>(tolerance: f64) {
    let grid = uneven::<T, N>();
    let slope = SVector::<T, N>::from_fn(|k, _| real(1.5 - k as f64));
    let mesh = sample(grid, |x| [slope.dot(x) + T::one(), -slope.dot(x)]);
    let mut rng = Rng(7);
    let mut inside = 0;
    for _ in 0..2000 {
        let x = somewhere(&grid, &mut rng);
        // Outside, it is the value at the edge.
        let nearest = SVector::<T, N>::from_fn(|k, _| {
            let axis = &grid.axes()[k];
            limited(x[k], axis.low(), axis.high())
        });
        assert_eq!(grid.contains(&x), x == nearest);
        inside += usize::from(x == nearest);
        let right = slope.dot(&nearest);
        for value in [mesh.value(&x).unwrap(), mesh.multilinear(&x).unwrap()] {
            let gap = Vector2::new(value[0] - right - T::one(), value[1] + right);
            assert!(gap.amax() < real(tolerance));
        }
        let slopes = mesh.slopes(&x).unwrap();
        assert!((slopes.row(0).transpose() - slope).amax() < real(20.0 * tolerance));
        assert!((slopes.row(1).transpose() + slope).amax() < real(20.0 * tolerance));
    }
    assert!((200..1999).contains(&inside), "{inside}");
}

fn limited<T: Real>(x: T, low: T, high: T) -> T {
    if x < low {
        low
    } else if x > high {
        high
    } else {
        x
    }
}

#[test]
fn linear_functions_are_exact() {
    a_linear_function_is_exact::<f64, 1>(1e-13);
    a_linear_function_is_exact::<f64, 2>(1e-13);
    a_linear_function_is_exact::<f64, 3>(1e-13);
    a_linear_function_is_exact::<f64, 4>(1e-12);
    // 24 bits, and values of up to about 20.
    a_linear_function_is_exact::<f32, 2>(1e-5);
    a_linear_function_is_exact::<f32, 4>(1e-4);
}

fn weights_are_those_of_a_simplex<T: Real, const N: usize>(tolerance: f64) {
    let grid = uneven::<T, N>();
    let mut rng = Rng(11);
    for _ in 0..1000 {
        let x = somewhere(&grid, &mut rng);
        let (mut calls, mut total, mut mean) = (0, T::zero(), SVector::<T, N>::zeros());
        grid.corners(&x, |node, weight| {
            assert!(node < grid.nodes() && weight >= T::zero() && weight <= T::one());
            calls += 1;
            total += weight;
            mean += grid.point(node) * weight;
        })
        .unwrap();
        // As much work in every state.
        assert_eq!(calls, N + 1);
        assert!(Vector1::new(total - T::one()).amax() < real(tolerance));
        if grid.contains(&x) {
            assert!((mean - x).amax() < real(10.0 * tolerance));
        }
    }
}

#[test]
fn a_state_is_the_average_of_the_nodes_around_it() {
    weights_are_those_of_a_simplex::<f64, 1>(1e-14);
    weights_are_those_of_a_simplex::<f64, 3>(1e-14);
    weights_are_those_of_a_simplex::<f32, 2>(1e-6);
    weights_are_those_of_a_simplex::<f32, 5>(1e-6);
}

#[test]
fn at_a_node_it_is_the_entry_of_the_table() {
    let grid = uneven::<f32, 3>();
    let mut rng = Rng(3);
    let mesh = Mesh::new(
        grid,
        (0..grid.nodes())
            .map(|_| [rng.normal() as f32, rng.normal() as f32])
            .collect::<Vec<_>>(),
    );
    for (node, entry) in mesh.table().iter().enumerate() {
        let value = mesh.value(&grid.point(node)).unwrap();
        assert!((value - Vector2::from(*entry)).amax() < 1e-5, "{node}");
    }
}

#[test]
fn half_of_a_square_is_a_triangle() {
    // Worked out by hand: (0.5, 0.25) lies between (0, 0), (1, 0) and (1, 1).
    let grid = Grid::new([Axis::range(0.0, 1.0, 2), Axis::range(0.0, 1.0, 2)]);
    let mesh = Mesh::new(grid, [[1.0], [20.0], [3.0], [7.0]]);
    // All of these are exact in binary.
    let is = |found: Option<Vector1<f64>>, right: f64| assert_eq!(found, Some(Vector1::new(right)));
    is(
        mesh.value(&Vector2::new(0.5, 0.25)),
        0.5 * 1.0 + 0.25 * 3.0 + 0.25 * 7.0,
    );
    // And (0.25, 0.5) between (0, 0), (0, 1) and (1, 1).
    is(
        mesh.value(&Vector2::new(0.25, 0.5)),
        0.5 * 1.0 + 0.25 * 20.0 + 0.25 * 7.0,
    );
    is(
        mesh.multilinear(&Vector2::new(0.5, 0.25)),
        0.375 * 1.0 + 0.125 * 20.0 + 0.375 * 3.0 + 0.125 * 7.0,
    );
    assert_eq!(
        mesh.slopes(&Vector2::new(0.5, 0.25)),
        Some(Matrix1x2::new(2.0, 4.0))
    );
}

#[test]
fn an_angle_starts_over() {
    use core::f64::consts::TAU;
    let grid = Grid::new([Axis::around(0.0, TAU, 40), Axis::range(-2.0, 2.0, 5)]);
    let mesh = sample(grid, |x| [x[0].sin() + x[1]]);
    let mut rng = Rng(5);
    for _ in 0..500 {
        let x = Vector2::new(3.0 * rng.normal(), 0.5 * rng.normal());
        let value = mesh.value(&x).unwrap();
        for turns in [-3.0, -1.0, 1.0, 7.0] {
            let turned = mesh.value(&(x + Vector2::new(turns * TAU, 0.0))).unwrap();
            assert!((value - turned).amax() < 1e-12);
        }
        // A straight line instead of the sine is off by at most step² / 8.
        assert!((value[0] - x[0].sin() - x[1]).abs() < (TAU / 40.0).powi(2) / 8.0 + 1e-12);
    }
    // Just before the end, it is nearly at the start.
    let seam = mesh.value(&Vector2::new(-1e-20, 0.0)).unwrap();
    assert!(seam[0].abs() < 1e-15);
    // A single point is the same everywhere.
    let one = Mesh::new(Grid::new([Axis::around(0.0_f32, 1.0, 1)]), [[4.0]]);
    assert_eq!(one.value(&Vector1::new(0.3)), Some(Vector1::new(4.0)));
}

/// Neither at the edge of a cell nor where two simplices meet does it jump.
#[test]
fn it_is_continuous() {
    let grid = Grid::new([
        Axis::around(0.0, 1.0, 4),
        Axis::range(0.0, 1.0, 4),
        Axis::range(0.0, 1.0, 3),
    ]);
    let mut rng = Rng(9);
    let mesh = Mesh::new(
        grid,
        (0..grid.nodes())
            .map(|_| [rng.normal()])
            .collect::<Vec<_>>(),
    );
    let steepest = mesh.table().iter().map(|v| v[0].abs()).fold(0.0, f64::max) * 2.0 * 4.0;
    for _ in 0..50 {
        let direction = Vector3::from_fn(|_, _| rng.normal()).normalize();
        let start = somewhere(&grid, &mut rng);
        let at = |t: f64| mesh.value(&(start + direction * t)).unwrap()[0];
        for k in 0..2000 {
            let t = f64::from(k) * 1e-3;
            assert!((at(t + 1e-3) - at(t)).abs() < 3.0 * steepest * 1e-3);
        }
    }
}

#[test]
fn slopes_are_those_of_the_values() {
    let grid = uneven::<f64, 3>();
    let mesh = sample(grid, |x| [x[0] * x[1] + x[2].sin(), x.norm_squared()]);
    let mut rng = Rng(13);
    for _ in 0..300 {
        // Not at a crease, almost surely.
        let x = somewhere(&grid, &mut rng);
        if !grid.contains(&x) {
            continue;
        }
        let small = 1e-8;
        let differences = Matrix2x3::from_columns(&core::array::from_fn::<_, 3, _>(|k| {
            let step = Vector3::ith(k, small);
            (mesh.value(&(x + step)).unwrap() - mesh.value(&(x - step)).unwrap()) / (2.0 * small)
        }));
        assert!((mesh.slopes(&x).unwrap() - differences).amax() < 1e-5);
    }
}

#[test]
fn twice_the_points_make_a_quarter_of_the_error() {
    let worst = |points| {
        let axis = Axis::range(-1.0, 1.0, points);
        let mesh = sample(
            Grid::new([axis, axis]),
            |x| [x.norm_squared() + x[0] * x[1]],
        );
        let mut rng = Rng(17);
        (0..2000)
            .map(|_| Vector2::from_fn(|_, _| (0.4 * rng.normal()).clamp(-1.0, 1.0)))
            .map(|x| (mesh.value(&x).unwrap()[0] - x.norm_squared() - x[0] * x[1]).abs())
            .fold(0.0, f64::max)
    };
    let ratio = worst(11) / worst(21);
    assert!((3.8..4.2).contains(&ratio), "{ratio}");
}

#[test]
fn nonsense_is_none() {
    fn check<T: Real>() {
        let two = real::<T>(2.0);
        let grid = Grid::new([
            Axis::range(T::zero(), T::one(), 3),
            Axis::around(T::zero(), two, 2),
        ]);
        let mut table = [[T::one()]; 6];
        let good = Vector2::new(real(0.2), real(0.3));
        for bad in [T::nan(), T::infinity(), T::neg_infinity()] {
            let mesh = Mesh::new(grid, table);
            for state in [Vector2::new(bad, good[1]), Vector2::new(good[0], bad)] {
                assert!(mesh.value(&state).is_none() && mesh.multilinear(&state).is_none());
                assert!(mesh.slopes(&state).is_none() && !grid.contains(&state));
                assert!(mesh.command(&state, T::zero()).is_none());
                assert_eq!(grid.corners(&state, |_, _| panic!("no corners")), None);
            }
            // A broken entry matters only where it is used.
            table[0] = [bad];
            let mesh = Mesh::new(grid, table);
            assert!(mesh.value(&good).is_none() && mesh.slopes(&good).is_none());
            assert!(mesh.value(&Vector2::new(real(0.9), T::zero())).is_some());
            table[0] = [T::one()];
        }
        // An axis without a length.
        let flat = Mesh::new(Grid::new([Axis::range(two, two, 2)]), [[two]; 2]);
        assert_eq!(flat.value(&Vector1::new(two)), None);
        assert_eq!(flat.value(&Vector1::new(T::zero())), None);
    }
    check::<f32>();
    check::<f64>();
}

const GRID: Grid<f32, 2> = Grid::new([Axis::range(-1.0, 1.0, 3), Axis::range(-1.0, 1.0, 3)]);
static TABLE: [[f32; 1]; GRID.nodes()] = [
    [2.0],
    [1.0],
    [0.0], //
    [1.0],
    [0.0],
    [-1.0], //
    [0.0],
    [-1.0],
    [-2.0],
];
static FLASH: Mesh<f32, &[[f32; 1]], 2, 1> = Mesh::borrowed(GRID, &TABLE);

/// The same table in flash, in an array, and on a heap.
#[test]
fn it_does_not_matter_where_the_table_is() {
    let array = Mesh::new(GRID, TABLE);
    let heap = Mesh::new(GRID, TABLE.to_vec());
    let mut rng = Rng(19);
    for _ in 0..100 {
        let x = somewhere(&GRID, &mut rng);
        let command = FLASH.command(&x, 1e9);
        assert!(command.is_some());
        assert_eq!(command, array.command(&x, 0.0));
        assert_eq!(command, heap.command(&x, 0.0));
    }
}

#[test]
#[should_panic(expected = "one entry for each node")]
fn a_table_of_the_wrong_size_is_a_mistake() {
    let _ = Mesh::new(GRID, [[0.0_f32]; 8]);
}

#[test]
fn nodes_count_along_the_last_axis_first() {
    let grid = Grid::new([
        Axis::range(0.0, 1.0, 2),
        Axis::around(0.0, 3.0, 3),
        Axis::range(10.0, 13.0, 4),
    ]);
    assert_eq!(grid.nodes(), 24);
    assert_eq!(grid.point(1), Vector3::new(0.0, 0.0, 11.0));
    assert_eq!(grid.point(4), Vector3::new(0.0, 1.0, 10.0));
    assert_eq!(grid.point(23), Vector3::new(1.0, 2.0, 13.0));
    let steps = grid.axes().map(|axis| axis.step());
    assert_eq!(RowVector3::from(steps), RowVector3::new(1.0, 1.0, 1.0));
}
