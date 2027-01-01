//! What our estimators think of the sensors of a real `ANYmal` D.
//!
//! `py/anymal_real.py` starts this, and gives it one line for each step: the time in s, then angles, speeds and torques of the 12 joints, the gyroscope and the accelerometer. It answers with where the robot is, how it is turned (w first),
//! how fast it moves in the axes of its room, how hard each foot is pushed up, which feet stand (1 or 0), and what it thinks that the gyroscope says at rest.
//!
//! There can be up to 5 arguments, in the order of [`Numbers`]. If a line has 4 numbers more, these say which feet stand, instead of our own code.

use std::io::{BufRead, BufWriter, Write, stdin, stdout};

use anyhow::{Context, ensure};
use skeg::Elapsed;
use ua_legs::anymal::{FEELS, FEET, Feeler, Numbers};

fn main() -> anyhow::Result<()> {
    let mut numbers = Numbers::default();
    let Numbers {
        radius,
        slip,
        offset: [offset, drift],
        light,
    } = &mut numbers;
    for (number, given) in [radius, slip, offset, drift, light]
        .into_iter()
        .zip(std::env::args().skip(1))
    {
        *number = given.parse()?;
    }
    let mut feeler = Feeler::new(&numbers);
    let mut out = BufWriter::new(stdout().lock());
    let mut last: Option<f64> = None;
    for line in stdin().lock().lines() {
        let line = line?;
        let numbers = line
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<Vec<f64>, _>>()?;
        ensure!(
            numbers.len() == 1 + FEELS || numbers.len() == 1 + FEELS + FEET,
            "{} numbers",
            numbers.len()
        );
        let time = numbers[0];
        let feels = std::array::from_fn(|i| numbers[1 + i] as f32);
        let told = numbers
            .get(1 + FEELS..)
            .filter(|told| !told.is_empty())
            .map(|told| std::array::from_fn(|f| told[f] > 0.5));
        let since_last = last.map_or(0.0, |last| time - last) as f32;
        last = Some(time);
        let elapsed = Elapsed::seconds(since_last);
        let thought = feeler
            .step(&feels, told, elapsed)
            .with_context(|| format!("it feels nonsense at {time} s"))?;
        let turn = thought.state.pose.turn;
        let numbers = (thought.state.pose.place.iter().copied())
            .chain([turn.w, turn.i, turn.j, turn.k])
            .chain(thought.state.speeds.moving.iter().copied())
            .chain(thought.pushes.iter().map(|push| push.z))
            .chain(thought.standing.map(|stands| f32::from(u8::from(stands))))
            .chain(thought.offset.iter().copied());
        let line: Vec<String> = numbers.map(|x| x.to_string()).collect();
        writeln!(out, "{}", line.join(" "))?;
    }
    Ok(())
}
