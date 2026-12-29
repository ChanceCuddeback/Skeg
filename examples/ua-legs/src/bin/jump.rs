//! Two robots plan a jump of 30 cm with their whole bodies: one with four legs and 12 joints, and a humanoid with 29.
//!
//! The planner gets the full model of the robot, with a base that is free to turn. It says when the feet leave the ground and when they are back, and nothing about how to do that.
//! That the robot crouches, swings its arms and leans follows. The ground can only push and is a bit slippery, joints have ends, and motors are only as strong as they are. All of that
//! holds in the plan. Both robots use the same code.
//!
//! * Top: the plan from the side, at several times. Lines go from joint to joint.
//! * Bottom left: how high the center of mass is.
//! * Bottom right: how hard the ground pushes both of them, in terms of their weight.
//!
//! Run: `cargo run --release -p ua-legs --bin jump`. It draws plans from `tests/reference/jump.txt`. With `-- --plan`, it makes them again and writes that file. This takes 7 minutes.
//! With `-- --go2 0.24 0.32`, it plans jumps of a Go2 that take so many seconds in the air, and writes `tests/reference/go2_jump.txt`.

use anyhow::Context;
use skeg::optimize::Decision;
use skeg_body::{Floating, Foot, State};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};
use ua_legs::{
    four_legs, g1, go2,
    jump::{Planned, STEP, find},
    outline,
};

const HOPS: usize = 60;
const FILE: &str = "tests/reference/jump.txt";
const GO2: &str = "tests/reference/go2_jump.txt";

fn told<const N: usize>(who: &str, flight: f64, decision: Option<&Decision<f64, N>>) {
    match decision {
        Some(Decision { status, excess, .. }) => {
            println!("{who} for {flight:.3} s: {status:?}, and a limit is broken by {excess:.4}");
        }
        None => println!("{who} for {flight:.3} s: that was too much at once"),
    }
}

fn plan() -> anyhow::Result<()> {
    let start = std::time::Instant::now();
    let mut text = String::from(
        "# `cargo run --release -p ua-legs --bin jump -- --plan` wrote this. Do not edit.\n",
    );
    let control = four_legs::control::<f64>(0.4).with_center([true; 3]);
    let found = find::<_, _, _, 36, 44, HOPS>(
        &four_legs::jump(0.3, 0.4),
        |state, aim| control.step(state, aim),
        |flight, decision| told("four legs fly", flight, decision),
    );
    text += &Planned::new(&*found.context("four legs cannot do that")?).write("legs");
    println!("after {:.0} s", start.elapsed().as_secs_f64());
    let control = g1::control::<f64>(0.4).with_center([true; 3]);
    let found = find::<_, _, _, 70, 98, HOPS>(
        &g1::jump(0.3, 0.4),
        |state, aim| control.step(state, aim),
        |flight, decision| told("the humanoid flies", flight, decision),
    );
    text += &Planned::new(&*found.context("the humanoid cannot do that")?).write("humanoid");
    println!("after {:.0} s", start.elapsed().as_secs_f64());
    std::fs::write(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(FILE),
        text,
    )?;
    Ok(())
}

struct Drawn {
    side: LinePlot,
    time: Vec<f64>,
    height: Vec<f64>,
    push: Vec<f64>,
}

fn draw<const N: usize, const F: usize>(
    plan: &Planned<f64, N>,
    robot: &Floating<f64, N>,
    feet: &[Foot<f64>; F],
    apart: f64,
) -> Drawn {
    let mut plot = LinePlot::new()
        .x_label("time goes to the right")
        .y_label("z / m");
    for (i, k) in [0, 14, 21, 27, 33, 38, 60].into_iter().enumerate() {
        let shift = apart * i as f64;
        for ends in outline(robot, feet, &plan.states[k]) {
            let (x, z) = (ends.map(|x| x.x + shift), ends.map(|x| x.z));
            plot = plot.series(Series::line(&x, &z).color(PALETTE[i % 2]).width(2));
        }
    }
    let floor = [-apart, apart * 7.5];
    plot = plot
        .series(Series::line(&floor, &[0.0; 2]).color(RGBColor(120, 120, 120)))
        .x_range(-0.6 * apart, 7.0 * apart);
    // Only the ground and gravity change how it moves as a whole.
    let (mass, gravity) = (robot.total_mass(), 9.81);
    let up = |state: &State<f64, N>| robot.momentum(state)[0].z / mass;
    Drawn {
        side: plot,
        time: (0..plan.states.len()).map(|k| k as f64 * STEP).collect(),
        height: plan
            .states
            .iter()
            .map(|x| robot.center_of_mass(x).z)
            .collect(),
        push: plan
            .states
            .windows(2)
            .map(|pair| (up(&pair[1]) - up(&pair[0])) / STEP / gravity + 1.0)
            .collect(),
    }
}

/// The jumps of a Go2, each planned by somebody who knows its motors and by somebody who does not: `go2.0.24.knows` and `go2.0.24.naive`.
fn plan_for_a_go2(flights: &[String]) -> anyhow::Result<()> {
    let control = go2::control::<f64>(0.4).with_center([true; 3]);
    let mut text = String::from(
        "# `cargo run --release -p ua-legs --bin jump -- --go2` wrote this. Do not edit.\n",
    );
    for flight in flights {
        for (name, knows) in [("naive", false), ("knows", true)] {
            let start = std::time::Instant::now();
            let found = find::<_, _, _, 36, 44, HOPS>(
                &go2::jump(0.3, flight.parse()?, 0.4, knows),
                |state, aim| control.step(state, aim),
                |_, _| {},
            );
            let seconds = start.elapsed().as_secs_f64();
            if let Some(found) = found {
                println!("{name} for {flight} s: found after {seconds:.0} s");
                text += &Planned::new(&*found).write(&format!("go2.{flight}.{name}"));
            } else {
                println!("{name} for {flight} s: nothing after {seconds:.0} s");
            }
        }
    }
    std::fs::write(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(GO2),
        text,
    )?;
    Ok(())
}

/// Solvers of `skeg` keep everything on the stack. This only takes what it uses.
fn in_a_large_thread(
    plan: impl FnOnce() -> anyhow::Result<()> + Send + 'static,
) -> anyhow::Result<()> {
    let thread = std::thread::Builder::new()
        .stack_size(4 << 30)
        .spawn(plan)?;
    thread.join().expect("a planner that does not panic")
}

fn main() -> anyhow::Result<()> {
    let words: Vec<_> = std::env::args().skip(1).collect();
    if let Some(at) = words.iter().position(|word| word == "--go2") {
        return in_a_large_thread(move || plan_for_a_go2(&words[at + 1..]));
    }
    if std::env::args().any(|x| x == "--plan") {
        in_a_large_thread(plan)?;
    }
    let text =
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(FILE))?;
    let legs = Planned::read(&text, "legs").context("there is no plan for four legs")?;
    let humanoid = Planned::read(&text, "humanoid").context("there is no plan for the humanoid")?;
    let legs = draw(&legs, &four_legs::robot(), &four_legs::feet(0.4), 0.6);
    let humanoid = draw(&humanoid, &g1::robot(), &g1::feet(0.4), 0.6);
    let mut height = LinePlot::new()
        .title("Height of the center of mass, compared to the start")
        .x_label("time / s")
        .y_label("z / m");
    let mut push = LinePlot::new()
        .title("How hard the ground pushes")
        .x_label("time / s")
        .y_label("part of the weight");
    for (i, (drawn, name)) in [(&legs, "four legs"), (&humanoid, "humanoid")]
        .into_iter()
        .enumerate()
    {
        let higher: Vec<f64> = drawn.height.iter().map(|z| z - drawn.height[0]).collect();
        let most = higher.iter().fold(0.0_f64, |most, z| most.max(*z));
        println!("{name}: {:.0} cm higher in the air", 100.0 * most);
        height = height.series(
            Series::line(&drawn.time, &higher)
                .color(PALETTE[i])
                .label(name),
        );
        push = push.series(
            Series::line(&drawn.time[1..], &drawn.push)
                .color(PALETTE[i])
                .label(name),
        );
    }
    let path = skeg_lab_examples::output_path("ua-legs", "jump.png");
    Figure::new(2, 2)
        .panel_size(760, 460)
        .panel(legs.side.title("Four legs, 12 joints"))
        .panel(humanoid.side.title("Humanoid, 29 joints"))
        .panel(height)
        .panel(push)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
