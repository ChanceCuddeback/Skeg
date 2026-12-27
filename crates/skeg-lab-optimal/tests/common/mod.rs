//! Reads what the scripts in `py/underactuated` wrote down.
#![allow(dead_code, reason = "no test file uses all of it")]

use std::collections::HashMap;

use skeg::nalgebra::{SMatrix, SVector};

/// Reference answers by name.
pub struct Reference(HashMap<&'static str, Vec<f64>>);

impl Reference {
    /// Parses lines like `name = 1 2 3`. Lines that start with `#` are comments.
    pub fn new(text: &'static str) -> Self {
        let lines = text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty());
        Self(
            lines
                .map(|line| {
                    let (name, values) = line.split_once(" = ").expect("name = values");
                    let values = values.split(' ').map(|v| v.parse().expect("a number"));
                    (name, values.collect())
                })
                .collect(),
        )
    }

    /// All values with this name.
    pub fn values(&self, name: &str) -> &[f64] {
        self.0
            .get(name)
            .unwrap_or_else(|| panic!("no reference for {name}"))
    }

    /// The only value with this name.
    pub fn value(&self, name: &str) -> f64 {
        let [value] = *self.values(name) else {
            panic!("{name} is not one number")
        };
        value
    }

    /// The values as a vector.
    pub fn vector<const N: usize>(&self, name: &str) -> SVector<f64, N> {
        SVector::from_column_slice(self.values(name))
    }

    /// The values as a matrix. They are written row by row.
    pub fn matrix<const R: usize, const C: usize>(&self, name: &str) -> SMatrix<f64, R, C> {
        SMatrix::from_row_slice(self.values(name))
    }
}
