//! How well did a robot learn to walk? Many of them are told the same thing, and it measures what they do. It only needs the policy, and neither Burn nor a graphics card.
//!
//! ```text
//! cargo run --release -p skeg-train --bin exam -- go2 output/go2/policy.txt
//! ```
//!
//! `--engine`, `--device`, `--count` and `--seed` are as for `teach`. These robots are others than those that learned. `--to walk.csv` writes where one of them was, and `py/train_show.py` shows that.

use std::fmt::Write as _;

use anyhow::{Context as _, bail};
use skeg_train::{Batch, Engine, Policy, Told, Walk, Worlds};

/// What they are told: ahead and to the left in m/s, and turning to the left in rad/s. If a robot did not learn to be that fast, as fast as it can.
const TOLD: [Told; 8] = [
    [0.0, 0.0, 0.0],
    [0.5, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [-0.5, 0.0, 0.0],
    [0.0, 0.4, 0.0],
    [0.0, 0.0, 1.0],
    [0.8, 0.0, 0.8],
    [0.5, -0.3, -0.5],
];
/// How long each part is, and how long they may take to get going, in s.
const LONG: f32 = 10.0;
const BEGINS: f32 = 2.0;

fn main() -> anyhow::Result<()> {
    let mut words = std::env::args().skip(1);
    let robot = words.next().context("which robot? There are go2 and g1")?;
    let policy = Policy::load(words.next().context("which policy?")?)?;
    let (mut count, mut seed, mut to) = (100, 1000, None);
    let (mut engine, mut card) = ("cores".to_owned(), "cuda:0".to_owned());
    while let Some(word) = words.next() {
        let value = words
            .next()
            .with_context(|| format!("{word} needs a value"))?;
        match word.as_str() {
            "--count" => count = value.parse()?,
            "--seed" => seed = value.parse()?,
            "--engine" => engine = value,
            "--device" => card = value,
            "--to" => to = Some(value),
            _ => bail!("nobody knows {word}"),
        }
    }
    let engine = match engine.as_str() {
        "warp" => Engine::Warp(card),
        "cores" => Engine::Cores,
        _ => bail!("an engine is warp or cores"),
    };
    let mut worlds = Walk::new(&robot, count, &engine, seed)?;
    let mut lines = String::new();
    println!("told: ahead, left, turning    does                     off by (RMS)         fell");
    for told in TOLD {
        let told = worlds.can(told);
        worlds.tell(told);
        let [mut seen, _] = worlds.start()?;
        let mut out = Batch::default();
        let step = worlds.machine().step;
        let (steps, begins) = ((LONG / step) as usize, (BEGINS / step) as usize);
        let (mut sums, mut squares, mut counts) = ([0.0_f64; 3], [0.0_f64; 3], 0.0);
        let mut fell = vec![false; count];
        for k in 0..steps {
            let does: Vec<f32> = seen
                .chunks(worlds.sees())
                .flat_map(|seen| policy.does(seen))
                .collect();
            worlds.step(&does, &mut out)?;
            seen.clone_from(&out.seen);
            for (i, fell) in fell.iter_mut().enumerate() {
                // Who fell stands again, but that does not count any more.
                *fell |= out.ended[i];
                if k >= begins && !*fell {
                    for (j, goes) in worlds.goes(i).into_iter().enumerate() {
                        sums[j] += f64::from(goes);
                        squares[j] += f64::from(goes - told[j]).powi(2);
                    }
                    counts += 1.0;
                }
            }
            if to.is_some() {
                for place in &worlds.moved().places[..worlds.machine().places] {
                    write!(lines, "{place:.4},")?;
                }
                writeln!(lines, "{},{},{}", told[0], told[1], told[2])?;
            }
        }
        let [a, b, c] = sums.map(|sum| sum / counts);
        let [d, e, f] = squares.map(|sum| (sum / counts).sqrt());
        let fell = fell.iter().filter(|fell| **fell).count();
        println!(
            "{:>6.2} {:>6.2} {:>6.2}   {a:>6.2} {b:>6.2} {c:>6.2}   {d:>6.2} {e:>6.2} {f:>6.2}   {fell:>4} of {count}",
            told[0], told[1], told[2]
        );
    }
    if let Some(to) = to {
        std::fs::write(&to, lines)?;
        println!("Where the first one was is in {to}");
    }
    Ok(())
}
