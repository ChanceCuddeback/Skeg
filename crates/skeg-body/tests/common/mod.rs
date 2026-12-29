//! Reads the answers of Drake that `py/body_reference.py` wrote down.

use std::collections::HashMap;

use skeg::nalgebra::{Dim, Matrix, Matrix3, RawStorage, Rotation3, SMatrix, SVector, Vector3};
use skeg_body::{Joint, Link};

/// The answers by name, one row of numbers for each.
#[allow(dead_code, reason = "not all tests need them")]
pub struct Answers(HashMap<&'static str, Vec<f64>>);

#[allow(dead_code, reason = "not all tests need them")]
impl Answers {
    pub fn read(text: &'static str) -> Self {
        let lines = text.lines().filter(|line| !line.starts_with('#'));
        let values = lines.map(|line| {
            let (name, values) = line.split_once(" = ").unwrap();
            let values = values.split(' ').map(|value| value.parse().unwrap());
            (name, values.collect())
        });
        Self(values.collect())
    }

    /// The numbers of one of `cases` cases.
    pub fn case(&self, name: &str, case: usize, cases: usize) -> &[f64] {
        let values = &self.0[name];
        let size = values.len() / cases;
        &values[case * size..(case + 1) * size]
    }
}

/// The largest number, no matter which sign, and infinity if one of them is not a number. `amax` and `f64::max` would pass over that.
#[allow(dead_code, reason = "not all tests need it")]
pub trait Largest {
    fn largest(&self) -> f64;
}

impl<R: Dim, C: Dim, M: RawStorage<f64, R, C>> Largest for Matrix<f64, R, C, M> {
    fn largest(&self) -> f64 {
        if self.iter().all(|x| x.is_finite()) {
            self.amax()
        } else {
            f64::INFINITY
        }
    }
}

#[allow(dead_code, reason = "not all tests need it")]
pub fn vector<const N: usize>(numbers: &[f64]) -> SVector<f64, N> {
    SVector::from_column_slice(numbers)
}

/// They are written row by row.
#[allow(dead_code, reason = "not all tests need one")]
pub fn matrix<const R: usize, const C: usize>(numbers: &[f64]) -> SMatrix<f64, R, C> {
    SMatrix::from_row_slice(numbers)
}

/// One link from its 25 numbers.
#[allow(dead_code, reason = "the tests of a robot bring its links along")]
pub fn link(x: &[f64]) -> Link<f64> {
    Link {
        parent: (x[0] >= 0.0).then_some(x[0] as usize),
        joint: if x[1] > 0.5 {
            Joint::Slider
        } else {
            Joint::Hinge
        },
        place: Vector3::from_column_slice(&x[2..5]),
        turn: Rotation3::from_matrix_unchecked(Matrix3::from_row_slice(&x[5..14])),
        mass: x[14],
        center: Vector3::from_column_slice(&x[15..18]),
        inertia: Matrix3::new(
            x[18], x[19], x[20], x[19], x[21], x[22], x[20], x[22], x[23],
        ),
        rotor: x[24],
    }
}
