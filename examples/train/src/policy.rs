use std::{fmt::Write as _, num::ParseFloatError, path::Path};

use crate::scale::apply;

/// What a robot learned, in plain Rust. It needs no GPU, no Burn and no memory but its own, so it can run where the robot is.
///
/// It is a text file: first how to scale what it sees, and then each layer. 32 bits are written so that they come back exactly.
#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    pub(crate) scale: Vec<[f32; 2]>,
    pub(crate) layers: Vec<Layer>,
}

/// One layer: for each number that comes out, how much each that goes in counts, and an offset.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Layer {
    pub(crate) weights: Vec<Vec<f32>>,
    pub(crate) offsets: Vec<f32>,
}

/// A file that is no policy.
#[derive(Debug)]
pub enum BadPolicy {
    /// Nobody can read it.
    File(std::io::Error),
    /// Something in it is no number.
    Number(ParseFloatError),
    /// The layers do not fit together.
    Shape,
}

impl std::fmt::Display for BadPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::File(_) => write!(f, "nobody can read the file"),
            Self::Number(_) => write!(f, "something is no number"),
            Self::Shape => write!(f, "the layers do not fit together"),
        }
    }
}

impl std::error::Error for BadPolicy {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::File(error) => Some(error),
            Self::Number(error) => Some(error),
            Self::Shape => None,
        }
    }
}

impl From<std::io::Error> for BadPolicy {
    fn from(error: std::io::Error) -> Self {
        Self::File(error)
    }
}

impl From<ParseFloatError> for BadPolicy {
    fn from(error: ParseFloatError) -> Self {
        Self::Number(error)
    }
}

impl Policy {
    /// What to do about what one robot sees.
    ///
    /// # Panics
    ///
    /// If it sees more or fewer numbers than while it learned.
    #[must_use]
    pub fn does(&self, seen: &[f32]) -> Vec<f32> {
        assert_eq!(
            seen.len(),
            self.scale.len(),
            "it learned to see other things"
        );
        let mut x = seen.to_vec();
        apply(&self.scale, &mut x);
        for (i, layer) in self.layers.iter().enumerate() {
            let sum = |(weights, offset): (&Vec<f32>, &f32)| {
                weights.iter().zip(&x).map(|(w, x)| w * x).sum::<f32>() + offset
            };
            let mut next: Vec<f32> = layer.weights.iter().zip(&layer.offsets).map(sum).collect();
            if i + 1 < self.layers.len() {
                for x in &mut next {
                    *x = if *x > 0.0 { *x } else { x.exp_m1() };
                }
            }
            x = next;
        }
        x
    }

    /// Writes it to a file.
    ///
    /// # Errors
    ///
    /// If nobody can write there.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), BadPolicy> {
        let mut text = String::new();
        let mut line = |name: &str, numbers: &mut dyn Iterator<Item = f32>| {
            text.push_str(name);
            for x in numbers {
                // The shortest text that gives the same number again.
                write!(text, " {x:?}").expect("a string has room");
            }
            text.push('\n');
        };
        line("scale", &mut self.scale.iter().flatten().copied());
        for layer in &self.layers {
            line("offsets", &mut layer.offsets.iter().copied());
            line("weights", &mut layer.weights.iter().flatten().copied());
        }
        Ok(std::fs::write(path, text)?)
    }

    /// Reads it from a file.
    ///
    /// # Errors
    ///
    /// If nobody can read the file, or if it is no policy.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, BadPolicy> {
        let text = std::fs::read_to_string(path)?;
        let mut lines = text.lines().map(|line| {
            let mut words = line.split(' ');
            let name = words.next().unwrap_or_default();
            let numbers: Result<Vec<f32>, _> = words.map(str::parse).collect();
            numbers.map(|numbers| (name, numbers))
        });
        let mut next = |wanted: &str| match lines.next() {
            Some(Ok((name, numbers))) if name == wanted => Ok(Some(numbers)),
            Some(Err(error)) => Err(error.into()),
            Some(_) => Err(BadPolicy::Shape),
            None => Ok(None),
        };
        let scale = next("scale")?.ok_or(BadPolicy::Shape)?;
        let (pairs, []) = scale.as_chunks::<2>() else {
            return Err(BadPolicy::Shape);
        };
        let mut width = pairs.len();
        let mut layers = Vec::new();
        while let Some(offsets) = next("offsets")? {
            let weights = next("weights")?.ok_or(BadPolicy::Shape)?;
            if width == 0 || offsets.is_empty() || weights.len() != width * offsets.len() {
                return Err(BadPolicy::Shape);
            }
            let weights = weights.chunks(width).map(<[f32]>::to_vec).collect();
            width = offsets.len();
            layers.push(Layer { weights, offsets });
        }
        if layers.is_empty() {
            return Err(BadPolicy::Shape);
        }
        Ok(Self {
            scale: pairs.to_vec(),
            layers,
        })
    }
}
