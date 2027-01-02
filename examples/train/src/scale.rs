/// Makes all that a robot sees about equally large. It learns on the way how large each number usually is. (Running mean and variance.)
///
/// ```
/// use skeg_train::Scale;
///
/// // Two numbers: one around 1000, the other one tiny.
/// let mut scale = Scale::new(2);
/// scale.learn(&[900.0, 0.01, 1100.0, -0.01]);
/// let mut seen = [1100.0, -0.01];
/// scale.apply(&mut seen);
/// assert!((seen[0] - 1.0).abs() < 0.01 && (seen[1] + 1.0).abs() < 0.01);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Scale {
    count: f64,
    means: Vec<f64>,
    squares: Vec<f64>,
}

/// Further away from the usual than that, in standard deviations, nothing is believed.
const FAR: f32 = 10.0;

impl Scale {
    /// It knows nothing yet about these many numbers.
    #[must_use]
    pub fn new(size: usize) -> Self {
        Self {
            count: 0.0,
            means: vec![0.0; size],
            squares: vec![0.0; size],
        }
    }

    /// Learns from what some robots see, one after the other. (Welford's algorithm, for a batch.)
    pub fn learn(&mut self, seen: &[f32]) {
        for row in seen.chunks_exact(self.means.len()) {
            self.count += 1.0;
            for ((mean, square), x) in self.means.iter_mut().zip(&mut self.squares).zip(row) {
                let off = f64::from(*x) - *mean;
                *mean += off / self.count;
                *square += off * (f64::from(*x) - *mean);
            }
        }
    }

    /// What to take off each number, and by what to divide it then.
    #[must_use]
    pub fn numbers(&self) -> Vec<[f32; 2]> {
        let spread = |square: &f64| (square / self.count.max(1.0)).sqrt().max(1e-4);
        self.means
            .iter()
            .zip(&self.squares)
            .map(|(mean, square)| {
                // Who saw nothing changes nothing.
                let by = if self.count < 2.0 {
                    1.0
                } else {
                    spread(square)
                };
                [*mean as f32, by as f32]
            })
            .collect()
    }

    /// All that it knows, as text.
    pub(crate) fn text(&self) -> String {
        let line = |numbers: &[f64]| {
            let words: Vec<String> = numbers.iter().map(|x| format!("{x:?}")).collect();
            words.join(" ")
        };
        format!(
            "{:?}\n{}\n{}\n",
            self.count,
            line(&self.means),
            line(&self.squares)
        )
    }

    /// The same for a robot that also sees other numbers after these. They are about so large, and it will not learn more about them.
    pub(crate) fn more(&mut self, size: usize, large: f64) {
        self.means.resize(size, 0.0);
        self.squares.resize(size, large * large * self.count);
    }

    /// From the next lines of such a text, if they are right.
    pub(crate) fn read<'a>(lines: &mut impl Iterator<Item = &'a str>) -> Option<Self> {
        let mut lines = lines.map(|line| {
            let numbers: Option<Vec<f64>> = line.split(' ').map(|x| x.parse().ok()).collect();
            numbers
        });
        let mut next = || lines.next().flatten();
        let (count, means, squares) = (next()?, next()?, next()?);
        (count.len() == 1 && means.len() == squares.len()).then(|| Self {
            count: count[0],
            means,
            squares,
        })
    }

    /// Makes the numbers of one robot after the other about as large as 1.
    pub fn apply(&self, seen: &mut [f32]) {
        apply(&self.numbers(), seen);
    }
}

/// The same with known numbers.
pub(crate) fn apply(numbers: &[[f32; 2]], seen: &mut [f32]) {
    for row in seen.chunks_exact_mut(numbers.len()) {
        for (x, [mean, by]) in row.iter_mut().zip(numbers) {
            *x = ((*x - mean) / by).clamp(-FAR, FAR);
        }
    }
}
