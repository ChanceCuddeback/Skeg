//! Teaches a robot to walk.
//!
//! ```text
//! cargo run --release -p skeg-train --features vulkan --bin teach -- go2
//! ```
//!
//! | | |
//! |---|---|
//! | `--count 4096` | so many robots at once |
//! | `--rounds 1500` | so many times, all of them take 24 steps, and it learns from that |
//! | `--hidden 256,128,64` | the sizes of the layers of its network |
//! | `--engine warp` | where `MuJoCo` runs: `warp` is a graphics card of NVIDIA, and `cores` are those of the CPU |
//! | `--ground rough` | on bumps, hills and loose stones, easy ones first. Otherwise, it is `level` |
//! | `--hard 1.5` | the hardest part of the rough ground is so many times as hard as usual |
//! | `--eyes open` | it sees the ground with all its lidars and cameras, if it has some. With `--from` what it learned without them, it goes on from there |
//! | `--device cuda:0` | which graphics card |
//! | `--to output/go2` | where it writes what it learned, every 50 rounds |
//! | `--from output/go2` | goes on from there |
//! | `--seed 1` | other luck |

use anyhow::{Context as _, bail};
use skeg_train::{Engine, Ground, Ppo, Settings, Walk, Worlds, device};

fn main() -> anyhow::Result<()> {
    let mut words = std::env::args().skip(1);
    let robot = words
        .next()
        .context("which robot? There are go2, anymal and g1")?;
    let (mut count, mut rounds, mut seed) = (4096, 1500, 1);
    let (mut engine, mut card) = ("warp".to_owned(), "cuda:0".to_owned());
    let (mut ground, mut hard) = ("level".to_owned(), 1.0);
    let (mut to, mut from) = (format!("output/{robot}"), None);
    let Settings {
        mut hidden,
        mut curious,
        ..
    } = Settings::default();
    let mut eyes = "none".to_owned();
    while let Some(word) = words.next() {
        let value = words
            .next()
            .with_context(|| format!("{word} needs a value"))?;
        match word.as_str() {
            "--count" => count = value.parse()?,
            "--rounds" => rounds = value.parse()?,
            "--hidden" => {
                let sizes: Result<_, _> = value.split(',').map(str::parse).collect();
                hidden = sizes?;
            }
            "--seed" => seed = value.parse()?,
            "--curious" => curious = value.parse()?,
            "--engine" => engine = value,
            "--device" => card = value,
            "--ground" => ground = value,
            "--hard" => hard = value.parse()?,
            "--eyes" => eyes = value,
            "--to" => to = value,
            "--from" => from = Some(value),
            _ => bail!("nobody knows {word}"),
        }
    }
    let engine = match engine.as_str() {
        "warp" => Engine::Warp(card),
        "cores" => Engine::Cores,
        _ => bail!("an engine is warp or cores"),
    };
    anyhow::ensure!(
        ["none", "open"].contains(&eyes.as_str()),
        "eyes are none or open"
    );
    let ground = match ground.as_str() {
        "level" => None,
        "rough" => Some(Ground::course(hard, seed)),
        _ => bail!("the ground is level or rough"),
    };
    let mut worlds = Walk::new(&robot, count, &engine, ground, seed)?;
    if eyes == "open" {
        worlds = worlds.with_eyes()?;
    }
    let settings = Settings {
        seed,
        hidden,
        curious,
        ..Settings::default()
    };
    let steps = settings.steps;
    let mut ppo = Ppo::new(settings, &worlds, &device());
    if let Some(from) = from {
        ppo = ppo.load(from)?;
        worlds.spread();
    }
    println!(
        "{:>6} {:>9} {:>7} {:>7} {:>7} {:>6} {:>8} {:>9} {:>7} {:>6}",
        "round",
        "steps",
        "reward",
        "total",
        "long, s",
        "fell",
        "tries",
        "steps/s",
        "learns",
        "ground"
    );
    for round in 1..=rounds {
        let its = ppo.learn(&mut worlds)?;
        if round == 1 || round % 10 == 0 {
            let all = (steps * worlds.count()) as f64;
            println!(
                "{round:>6} {:>9.2e} {:>7.4} {:>7.2} {:>7.1} {:>5.0}% {:>8.2} {:>9.0} {:>6.0}% {:>6.1}",
                all * f64::from(round),
                its.reward,
                its.total,
                its.long * worlds.machine().step,
                100.0 * its.failed,
                its.tries,
                all / (its.simulated + its.learned),
                100.0 * its.learned / (its.simulated + its.learned),
                worlds.grade(),
            );
        }
        if round % 50 == 0 || round == rounds {
            ppo.save(&to)?;
        }
    }
    println!("It is in {to}");
    Ok(())
}
