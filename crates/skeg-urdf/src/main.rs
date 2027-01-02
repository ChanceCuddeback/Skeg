//! Writes the robot of a URDF file as a Rust module for `skeg-body`.

use std::{env, fs, process::ExitCode};

use anyhow::{Context, bail};
use skeg_urdf::Robot;

const USAGE: &str = "\
Writes the robot of a URDF file as a Rust module for skeg-body.

    skeg-urdf robot.urdf [--hold JOINT=POSITION]... > src/robot.rs

--hold    Never move this joint, and leave it at this position, in rad or m. For fingers, for example.";

fn main() -> ExitCode {
    match run(env::args().skip(1)) {
        Ok(source) => {
            print!("{source}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("skeg-urdf: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(mut words: impl Iterator<Item = String>) -> anyhow::Result<String> {
    let (mut path, mut held) = (None, Vec::new());
    while let Some(word) = words.next() {
        if word == "--help" || word == "-h" {
            return Ok(format!("{USAGE}\n"));
        } else if word == "--hold" {
            let what = words.next().context("--hold needs JOINT=POSITION")?;
            let (joint, position) = what
                .rsplit_once('=')
                .with_context(|| format!("`{what}` is not JOINT=POSITION"))?;
            let position: f64 = position
                .parse()
                .with_context(|| format!("`{position}` is not a number"))?;
            held.push((joint.to_owned(), position));
        } else if word.starts_with('-') || path.is_some() {
            bail!("`{word}` is one too many\n\n{USAGE}");
        } else {
            path = Some(word);
        }
    }
    let path = path.with_context(|| format!("which file?\n\n{USAGE}"))?;
    let text = fs::read_to_string(&path).with_context(|| format!("cannot read {path}"))?;
    let mut robot = Robot::read(&text).with_context(|| path.clone())?;
    for (joint, position) in held {
        robot = robot.hold(&joint, position)?;
    }
    let source = robot.rust_source()?;
    for (i, joint) in robot.joints().iter().enumerate() {
        eprintln!("{i:3} {}", joint.name);
    }
    for link in robot.doubtful() {
        eprintln!("careful: no body has the mass and the inertia of link `{link}`");
    }
    Ok(source)
}
