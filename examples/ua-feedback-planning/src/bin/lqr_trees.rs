//! LQR-trees for the pendulum with a weak motor (section "Probabilistic feedback coverage" of the chapter on feedback
//! motion planning, which has no figure).
//!
//! The notes only sketch this. The system is their pendulum with 3 N m, where it would take 4.9 to lift it directly.
//!
//! * `lqr_trees.png`, left and middle: the states that some funnel covers, after 5 branches and in the end, and the plans
//!   in the middle of the funnels. Hanging down is at 0, and the root is at ±π. The first branches follow the
//!   ways that everything has to take, so the later ones are short: they only lead to the next branch.
//! * Right: the share of all states up to 10 rad/s that is covered, over the number of branches.
//!
//! The end is a run of the list of stages in the switch that also runs on a chip, from fresh random states.
//!
//! Run: `cargo run --release -p ua-feedback-planning --bin lqr_trees`

use core::f64::consts::PI;

use rand::{SeedableRng, rngs::StdRng};
use skeg::{Controller, Elapsed, nalgebra::Vector2, region::Switch};
use skeg_lab_optimal::{System, funnel::Search, lqr_trees::LqrTree, systems::Pendulum};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, colormap::lighten};
use ua_feedback_planning::{LIMIT, PERIOD, STEP, anywhere, growth, plan, top, wrapped};

/// Which states of a grid are covered, and the plans.
fn map(tree: &LqrTree<2, 1>) -> LinePlot {
    let grid = (0..90).flat_map(|i| {
        (0..90).map(move |j| {
            let part = |k: i32| (f64::from(k) + 0.5) / 45.0 - 1.0;
            Vector2::new(PI * part(i), 10.0 * part(j))
        })
    });
    let (x, y): (Vec<_>, Vec<_>) = grid
        .filter(|x| tree.covers(x))
        .map(|x| (x[0], x[1]))
        .unzip();
    let count = tree.branches().len();
    let mut plot = LinePlot::new()
        .title(format!("Covered with {count} branches"))
        .x_label("angle / rad")
        .y_label("rate / (rad/s)")
        .x_range(-PI, PI)
        .y_range(-10.0, 10.0)
        .series(Series::points(&x, &y).color(lighten(PALETTE[0], 0.7)));
    for branch in tree.branches() {
        let states: Vec<_> = branch.knots.iter().map(|knot| knot.region.center).collect();
        for (x, y) in wrapped(&states, 0.0) {
            plot = plot.series(Series::line(&x, &y).color(PALETTE[1]).width(1));
        }
    }
    plot
}

fn main() -> anyhow::Result<()> {
    let system = Pendulum::default();
    let mut rng = StdRng::seed_from_u64(1);
    let search = Search {
        period: PERIOD,
        streak: 500,
        most: 20_000,
    };
    let (gain, root) = top(&system, &search, &mut rng);
    println!("Root: works up to x'Sx = {:.2}", root.level);
    let mut tree = LqrTree::new(root, gain, LIMIT, STEP);
    let probes: Vec<_> = (0..5000).map(|_| anywhere(&mut rng)).collect();
    let share = |tree: &LqrTree<2, 1>| {
        100.0 * probes.iter().filter(|x| tree.covers(x)).count() as f64 / probes.len() as f64
    };

    let mut covered = vec![share(&tree)];
    let mut maps = Vec::new();
    let mut given_up = 0;
    // One branch at a time, to look at the tree in between.
    loop {
        let before = tree.branches().len();
        given_up += tree.cover(
            &system,
            anywhere,
            |x| plan(system, root, x),
            &growth(search),
            (300, before + 1),
            &mut rng,
        );
        if tree.branches().len() == before {
            break;
        }
        covered.push(share(&tree));
        if tree.branches().len() == 5 {
            maps.push(map(&tree));
        }
    }
    maps.push(map(&tree));
    let knots: usize = tree.branches().iter().map(|b| b.knots.len()).sum();
    for (count, share) in covered.iter().enumerate() {
        if count % 50 == 0 || count % 5 == 0 && count <= 20 {
            println!("  {count:>3} branches cover {share:.1} %");
        }
    }
    println!(
        "{} branches with {knots} knots cover {:.1} %. {given_up} starts got none.",
        tree.branches().len(),
        covered[covered.len() - 1]
    );

    // All together, as on a chip, with states that the tree has never seen.
    let stages = tree.stages();
    let (mut arrived, mut lost, mut starts, mut slowest) = (0, 0, 0, 0.0_f64);
    while starts < 1000 {
        let mut x = anywhere(&mut rng);
        if !tree.covers(&x) {
            continue;
        }
        starts += 1;
        let mut control = Switch::new(&stages);
        for k in 0..2000 {
            let Some(choice) = control.step(&x, Elapsed::seconds(PERIOD)) else {
                lost += 1;
                break;
            };
            if choice.stage == 0 && choice.fraction < 0.01 {
                arrived += 1;
                slowest = slowest.max(f64::from(k) * PERIOD);
                break;
            }
            x = system.step(&x, &choice.command, PERIOD);
        }
    }
    println!(
        "{arrived} of {starts} covered starts arrive at the top, {lost} get lost. The slowest takes {slowest:.1} s."
    );

    let counts: Vec<f64> = (0..covered.len()).map(|k| k as f64).collect();
    let mut figure = Figure::new(1, 3).panel_size(560, 460);
    for map in maps {
        figure = figure.panel(map);
    }
    let path = skeg_lab_examples::output_path("ua-feedback-planning", "lqr_trees.png");
    figure
        .panel(
            LinePlot::new()
                .title("Coverage")
                .x_label("branches")
                .y_label("covered / %")
                .y_range(0.0, 100.0)
                .series(Series::line(&counts, &covered)),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
