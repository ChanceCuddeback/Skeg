//! Rapidly-exploring random trees and a roadmap (the notes' exercise "RRT Planning", with its obstacles, start and goal, and the
//! question of the planning chapter how well these swing up a pendulum).
//!
//! * Left: the tree goes around the obstacles, and the way (red) is crooked.
//! * Middle: a roadmap of the same scene answers any question about it. Its ways get close to the shortest one with more
//!   points, while an RRT stops at the first one that it finds. See the printed lengths.
//! * Right: a tree of motions of the pendulum with 3 N m, from hanging still to the top. All edges are motions that it can
//!   really make. The way there is wasteful, and only a start for something better.
//!
//! Run: `cargo run --release -p ua-feedback-planning --bin rrt`

use core::f64::consts::PI;

use rand::{SeedableRng, rngs::StdRng};
use skeg::nalgebra::{Matrix2, Vector1, Vector2};
use skeg::region::Region;
use skeg_lab_examples::timed;
use skeg_lab_optimal::{
    planning::{Ball, Bounds, Motions, Roadmap, Rrt},
    systems::Pendulum,
};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};
use ua_feedback_planning::{LIMIT, wrapped};

const GRAY: RGBColor = RGBColor(160, 160, 160);
const RED: RGBColor = RGBColor(200, 30, 30);

fn line(points: &[Vector2<f64>]) -> Series {
    let (x, y): (Vec<_>, Vec<_>) = points.iter().map(|x| (x[0], x[1])).unzip();
    Series::line(&x, &y)
}

fn length(path: &[Vector2<f64>]) -> f64 {
    path.windows(2).map(|ends| (ends[1] - ends[0]).norm()).sum()
}

fn scene(title: String, balls: &[Ball<2>]) -> LinePlot {
    let mut plot = LinePlot::new()
        .title(title)
        .x_label("x / m")
        .y_label("y / m")
        .x_range(-2.0, 15.0)
        .y_range(-2.0, 15.0);
    for ball in balls {
        let circle: Vec<_> = (0..=60)
            .map(|i| {
                let (sin, cos) = (f64::from(i) * PI / 30.0).sin_cos();
                ball.center + Vector2::new(cos, sin) * ball.radius
            })
            .collect();
        plot = plot.series(line(&circle).color(RGBColor(0, 0, 0)));
    }
    plot
}

fn main() -> anyhow::Result<()> {
    let balls = [
        (9.0, 6.0, 2.0),
        (9.0, 8.0, 1.0),
        (9.0, 10.0, 2.0),
        (4.0, 5.0, 2.0),
        (7.0, 5.0, 2.0),
        (4.0, 10.0, 1.0),
    ]
    .map(|(x, y, radius)| Ball {
        center: Vector2::new(x, y),
        radius,
    });
    let free = |a: &Vector2<f64>, b: &Vector2<f64>| !balls.iter().any(|ball| ball.blocks(a, b));
    let (start, goal) = (Vector2::new(11.0, 0.0), Vector2::new(6.0, 8.0));
    let bounds = Bounds {
        low: Vector2::repeat(-2.0),
        high: Vector2::repeat(15.0),
    };

    let rrt = Rrt {
        bounds,
        reach: 1.0,
        towards_goal: 0.05,
        most: 5000,
    };
    let mut rng = StdRng::seed_from_u64(7);
    let tree = timed("RRT", || rrt.grow(&start, &goal, free, &mut rng));
    let path: Vec<_> = tree
        .solution()
        .ok_or_else(|| anyhow::anyhow!("no way found"))?
        .iter()
        .map(|node| node.point)
        .collect();
    println!(
        "  {} nodes, a way of {:.2} m",
        tree.nodes.len(),
        length(&path)
    );
    let mut left = scene(format!("RRT, {:.1} m", length(&path)), &balls);
    for node in &tree.nodes {
        if let Some((from, ())) = node.from {
            left = left.series(
                line(&[tree.nodes[from].point, node.point])
                    .color(PALETTE[2])
                    .width(1),
            );
        }
    }
    left = left.series(line(&path).color(RED).width(3));

    let map = timed("Roadmap", || {
        Roadmap::new(&bounds, 600, 1.5, free, &mut rng)
    });
    let (total, path) = timed("Its answer", || map.path(&start, &goal, free))
        .ok_or_else(|| anyhow::anyhow!("no way found"))?;
    println!("  {} points, a way of {total:.2} m", map.points().len());
    let mut middle = scene(format!("Roadmap, {total:.1} m"), &balls);
    for (i, point) in map.points().iter().enumerate() {
        for &(j, _) in map.neighbors(i).iter().filter(|(j, _)| *j < i) {
            middle = middle.series(line(&[map.points()[j], *point]).color(GRAY).width(1));
        }
    }
    middle = middle.series(line(&path).color(RED).width(3));

    let ways: Vec<f64> = (0..50)
        .filter_map(|seed| {
            let tree = rrt.grow(&start, &goal, free, &mut StdRng::seed_from_u64(seed));
            let path: Vec<_> = tree.solution()?.iter().map(|node| node.point).collect();
            Some(length(&path))
        })
        .collect();
    let mean = ways.iter().sum::<f64>() / ways.len() as f64;
    println!("  {} other trees need {mean:.2} m on average", ways.len());
    for count in [600, 2000, 6000] {
        let mut rng = StdRng::seed_from_u64(1);
        let map = Roadmap::new(&bounds, count, 1.5, free, &mut rng);
        if let Some((total, _)) = map.path(&start, &goal, free) {
            println!("  Another roadmap with {count} points: {total:.2} m");
        }
    }

    let motions = Motions {
        system: Pendulum::default(),
        inputs: Bounds {
            low: Vector1::new(-LIMIT),
            high: Vector1::new(LIMIT),
        },
        seconds: 0.1,
        steps: 5,
        tries: 4,
    };
    let rrt = Rrt {
        bounds: Bounds {
            low: Vector2::new(-PI, -10.0),
            high: Vector2::new(PI, 10.0),
        },
        reach: 0.0,
        towards_goal: 0.05,
        most: 20_000,
    };
    let (still, up) = (Vector2::zeros(), Vector2::new(PI, 0.0));
    let scale =
        Region::new(still, Matrix2::new(1.0, 0.0, 0.0, 0.05), 1.0).with_angles([true, false]);
    let distance = |a: &Vector2<f64>, b: &Vector2<f64>| scale.value(&(b - a));
    let mut rng = StdRng::seed_from_u64(1);
    let tree = timed("RRT with dynamics", || {
        rrt.grow_with_dynamics(
            &motions,
            (&still, &up),
            distance,
            |x| distance(x, &up) < 0.01,
            |_, _| true,
            &mut rng,
        )
    });
    let path = tree
        .solution()
        .ok_or_else(|| anyhow::anyhow!("no way up"))?;
    let end = path[path.len() - 1].point;
    println!(
        "  {} nodes, {:.1} s to the top, where it is {:.3} rad off and turns with {:.2} rad/s",
        tree.nodes.len(),
        0.1 * (path.len() - 1) as f64,
        scale.offset(&(end - up))[0].abs(),
        end[1].abs()
    );
    let mut right = LinePlot::new()
        .title("Pendulum, RRT with dynamics")
        .x_label("angle / rad")
        .y_label("rate / (rad/s)")
        .x_range(-PI, PI)
        .y_range(-12.0, 12.0);
    let motion = |from: &Vector2<f64>, input| {
        let mut states = vec![*from];
        states.extend(motions.states(from, input));
        wrapped(&states, 0.0)
    };
    for node in &tree.nodes {
        if let Some((from, input)) = &node.from {
            for (x, y) in motion(&tree.nodes[*from].point, input) {
                right = right.series(Series::line(&x, &y).color(PALETTE[2]).width(1));
            }
        }
    }
    for ends in path.windows(2) {
        if let Some((_, input)) = &ends[1].from {
            for (x, y) in motion(&ends[0].point, input) {
                right = right.series(Series::line(&x, &y).color(RED).width(3));
            }
        }
    }

    let file = skeg_lab_examples::output_path("ua-feedback-planning", "rrt.png");
    Figure::new(1, 3)
        .panel_size(520, 500)
        .panel(left)
        .panel(middle)
        .panel(right)
        .save(&file)?;
    println!("Wrote {}", file.display());
    Ok(())
}
