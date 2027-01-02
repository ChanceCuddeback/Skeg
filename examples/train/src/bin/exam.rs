//! How well did a robot learn to walk? Many of them are told the same thing, and it measures what they do. It only needs the policy, and neither Burn nor a graphics card.
//!
//! ```text
//! cargo run --release -p skeg-train --bin exam -- go2 output/go2/policy.txt
//! ```
//!
//! With `--ground rough`, they walk on each kind of rough ground, half as hard as the hardest of their course, and on the hardest. With the name of a kind, such as `stones`, they only walk on that. `--hard 1.5` takes ground that is harder than all of the course.
//!
//! `--eyes lidar` is for those that learned with one, and with `--eyes shut`, those see nothing.
//!
//! `--engine`, `--device`, `--count` and `--seed` are as for `teach`. These robots are others than those that learned. `--to walk.csv` writes where one of them was, and `py/train_show.py` shows that.

use std::fmt::Write as _;

use anyhow::{Context as _, bail};
use skeg_train::{Batch, Engine, Ground, Kind, Policy, Told, Walk, Worlds};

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
/// The same on rough ground.
const ROUGH: [Told; 3] = [[0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.3, 0.0]];
/// How long each part is, and how long they may take to get going, in s.
const LONG: f32 = 10.0;
const BEGINS: f32 = 2.0;

fn main() -> anyhow::Result<()> {
    let mut words = std::env::args().skip(1);
    let robot = words
        .next()
        .context("which robot? There are go2, anymal and g1")?;
    let policy = Policy::load(words.next().context("which policy?")?)?;
    let (mut count, mut seed, mut to) = (100, 1000, None);
    let (mut engine, mut card) = ("cores".to_owned(), "cuda:0".to_owned());
    let (mut place, mut hards) = ("level".to_owned(), vec![0.5, 1.0]);
    let mut eyes = "none".to_owned();
    while let Some(word) = words.next() {
        let value = words
            .next()
            .with_context(|| format!("{word} needs a value"))?;
        match word.as_str() {
            "--count" => count = value.parse()?,
            "--seed" => seed = value.parse()?,
            "--engine" => engine = value,
            "--device" => card = value,
            "--ground" => place = value,
            "--hard" => {
                let all: Result<_, _> = value.split(',').map(str::parse).collect();
                hards = all?;
            }
            "--eyes" => eyes = value,
            "--to" => to = Some(value),
            _ => bail!("nobody knows {word}"),
        }
    }
    let engine = match engine.as_str() {
        "warp" => Engine::Warp(card),
        "cores" => Engine::Cores,
        _ => bail!("an engine is warp or cores"),
    };
    anyhow::ensure!(
        ["none", "lidar", "shut"].contains(&eyes.as_str()),
        "eyes are none, lidar or shut"
    );
    let (mut lines, mut names, mut maps) = (String::new(), Vec::new(), Vec::new());
    let mut sights = String::new();
    let mut exam = |name: &str, ground: Option<Ground>, told: &[Told]| -> anyhow::Result<()> {
        if let Some(ground) = &ground {
            names.push(name.to_owned());
            maps.extend(ground.bytes());
        }
        let mut worlds = Walk::new(&robot, count, &engine, ground, seed)?;
        if eyes != "none" {
            worlds = worlds.with_lidar()?;
        }
        if eyes == "shut" {
            worlds.shut_eyes();
        }
        for told in told {
            let told = worlds.can(*told);
            let Found {
                does,
                off,
                fell,
                edges,
                hasty,
                way,
                saw,
            } = walk(&mut worlds, &policy, told)?;
            let [[a, b, c], [x, y, z], [d, e, f]] = [told, does, off];
            println!(
                "{name:<12} {a:>6.2} {b:>6.2} {c:>6.2}   {x:>6.2} {y:>6.2} {z:>6.2}   {d:>6.2} {e:>6.2} {f:>6.2}   {fell:>4} of {count}   {edges:>3.0} %    {hasty:>5.2} %"
            );
            lines += &way;
            sights += &saw;
        }
        Ok(())
    };
    println!(
        "{:<12} told: ahead, left, turning    does                     off by (RMS)         fell         on edges  too fast",
        "ground"
    );
    if place == "level" {
        exam("level", None, &TOLD)?;
    } else {
        let kinds = Kind::ALL.into_iter();
        let kinds =
            kinds.filter(|kind| place == "rough" || place == format!("{kind:?}").to_lowercase());
        for kind in kinds {
            for hard in &hards {
                let name = format!("{kind:?} {:.0} %", 100.0 * hard).to_lowercase();
                exam(&name, Some(Ground::only(kind, *hard, seed)), &ROUGH)?;
            }
        }
    }
    if let Some(to) = to {
        std::fs::write(&to, lines)?;
        // What it saw.
        let seen = format!("{to}.seen");
        if sights.is_empty() {
            let _ = std::fs::remove_file(seen);
        } else {
            std::fs::write(seen, sights)?;
        }
        // And the ground below it, for those who want to see that.
        let grounds = format!("{to}.grounds");
        if names.is_empty() {
            // Not that of an older exam.
            let _ = std::fs::remove_file(grounds);
        } else {
            let names = serde_json::to_string(&names)? + "\n";
            std::fs::write(grounds, [names.as_bytes(), &maps].concat())?;
        }
        println!("Where the first one was is in {to}");
    }
    Ok(())
}

/// How all of them walked.
struct Found {
    /// What they did on average, and how far that was from what they were told. (Root mean square.)
    does: Told,
    off: Told,
    fell: usize,
    /// How often a foot that stands does so on an edge, in %.
    edges: f32,
    /// How often a joint turns faster than its real motor can, in %.
    hasty: f32,
    /// Where the first one was, one line for each step.
    way: String,
    /// What it saw of the ground, as x, y and z of each point.
    saw: String,
}

/// All of them walk for a while as somebody tells them.
fn walk(worlds: &mut Walk, policy: &Policy, told: Told) -> anyhow::Result<Found> {
    worlds.tell(told);
    let [mut seen, _] = worlds.start()?;
    let (mut out, mut way) = (Batch::default(), String::new());
    let mut saw = String::new();
    let step = worlds.machine().step;
    let (steps, begins) = ((LONG / step) as usize, (BEGINS / step) as usize);
    let (mut sums, mut squares, mut counts) = ([0.0_f64; 3], [0.0_f64; 3], 0.0);
    let mut fell = vec![false; worlds.count()];
    let mut stands = [0, 0];
    let mut hasty = 0;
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
                let now = worlds.edges(i);
                stands = [stands[0] + now[0], stands[1] + now[1]];
                hasty += worlds.hasty(i);
                for (j, goes) in worlds.goes(i).into_iter().enumerate() {
                    sums[j] += f64::from(goes);
                    squares[j] += f64::from(goes - told[j]).powi(2);
                }
                counts += 1.0;
            }
        }
        for place in &worlds.moved().places[..worlds.machine().places] {
            write!(way, "{place:.4},")?;
        }
        writeln!(way, "{},{},{}", told[0], told[1], told[2])?;
        let points = worlds.sights(0);
        if !points.is_empty() {
            let points: Vec<_> = points.iter().flatten().map(|x| format!("{x:.3}")).collect();
            writeln!(saw, "{}", points.join(","))?;
        }
    }
    Ok(Found {
        does: sums.map(|sum| (sum / counts) as f32),
        off: squares.map(|sum| (sum / counts).sqrt() as f32),
        fell: fell.iter().filter(|fell| **fell).count(),
        hasty: 100.0 * hasty as f32 / (counts as f32 * worlds.machine().motors as f32),
        edges: 100.0 * stands[1] as f32 / stands[0].max(1) as f32,
        way,
        saw,
    })
}
