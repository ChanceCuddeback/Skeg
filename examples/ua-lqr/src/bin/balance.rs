//! One recipe balances the acrobot, the cart-pole and two quadrotors ("LQR for Acrobots, Cart-Poles, and Quadrotors" in
//! Tedrake's notes).
//!
//! First the experiment of the notebooks: random starts close to the goal, with the same costs. Then, for each system,
//! `balance.png` shows from how far away it still recovers. Two numbers of the start vary, and all others are those of the
//! goal. Motors have limits here. The ellipse is a level of the cost-to-go `xᵀSx`, the largest one without a failure
//! inside. Some starts of the acrobot recover far from it, after a swing. The points beyond it say how careful a guarantee from such an ellipse is, and in which directions.
//!
//! The limits, except that of the acrobot, and the maps are an experiment of this repository.
//!
//! Run: `cargo run --release -p ua-lqr --bin balance`

use core::f64::consts::PI;

use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg_lab_core::grid::linspace;
use skeg_lab_optimal::{
    System,
    lqr::{LqrError, Regulator, reachable, stabilize},
    nalgebra::{Matrix1, Matrix2, SMatrix, SVector, Vector1, Vector2, Vector3, Vector4, Vector6},
    quadrotor::Quadrotor,
    systems::{Acrobot, CartPole, PlanarQuadrotor},
};
use skeg_lab_plot::{Colormap, Figure, LinePlot, PALETTE, Series};
use ua_lqr::column;

/// A system with its regulator and the limits of its motors.
struct Balance<P, const N: usize, const M: usize> {
    system: P,
    hold: Regulator<N, M>,
    limits: (f64, f64),
}

/// The two numbers of the start that vary.
struct Slice<'a> {
    title: &'a str,
    axes: [usize; 2],
    names: [&'a str; 2],
    /// How far from the goal they go.
    reach: [f64; 2],
}

const DT: f64 = 0.01;
const SECONDS: f64 = 12.0;

impl<P: System<N, M>, const N: usize, const M: usize> Balance<P, N, M> {
    /// Whether it ends up at the goal.
    fn recovers(&self, start: SVector<f64, N>, (low, high): (f64, f64)) -> bool {
        let mut x = start;
        for _ in 0..(SECONDS / DT) as usize {
            let u = self.hold.command(&x).map(|u| u.clamp(low, high));
            x = self.system.step(&x, &u, DT);
            let off = x - self.hold.state;
            // Written so that NaN is a failure.
            if !off.iter().all(|v| v.abs() < 100.0) {
                return false;
            }
        }
        (x - self.hold.state).amax() < 0.05
    }

    /// The share of random starts that recover, without limits unless the notebook has some.
    fn notebook(&self, name: &str, spread: f64, limits: (f64, f64), rng: &mut StdRng) {
        const DRAWS: usize = 500;
        let good = (0..DRAWS)
            .filter(|_| {
                let off = SVector::from_fn(|_, _| spread * normal(rng));
                self.recovers(self.hold.state + off, limits)
            })
            .count();
        let (a, b) = self.system.jacobians(&self.hold.state, &self.hold.input);
        println!(
            "{name}: inputs reach {} of {N} directions; {:.1}% of {DRAWS} starts with a spread of {spread} recover",
            reachable(&a, &b).len(),
            100.0 * good as f64 / DRAWS as f64
        );
    }

    fn map(&self, slice: &Slice<'_>) -> LinePlot {
        const POINTS: usize = 41;
        let [i, j] = slice.axes;
        let mut good = (Vec::new(), Vec::new());
        let mut bad = (Vec::new(), Vec::new());
        let mut level = f64::INFINITY;
        for v in linspace(-slice.reach[1], slice.reach[1], POINTS) {
            for w in linspace(-slice.reach[0], slice.reach[0], POINTS) {
                let mut start = self.hold.state;
                start[i] += w;
                start[j] += v;
                let list = if self.recovers(start, self.limits) {
                    &mut good
                } else {
                    level = level.min(self.hold.cost_to_go(&start));
                    &mut bad
                };
                list.0.push(w);
                list.1.push(v);
            }
        }
        let s = Matrix2::new(
            self.hold.cost[(i, i)],
            self.hold.cost[(i, j)],
            self.hold.cost[(j, i)],
            self.hold.cost[(j, j)],
        );
        let factor = s.cholesky().expect("S is positive").l().transpose();
        let ring: Vec<_> = linspace(0.0, 2.0 * PI, 4000)
            .iter()
            .map(|t| {
                let on_circle = Vector2::new(t.cos(), t.sin()) * level.sqrt();
                factor
                    .solve_upper_triangular(&on_circle)
                    .expect("S is positive")
            })
            // Only what is inside the plot.
            .filter(|p| (0..2).all(|k| p[k].abs() < 1.05 * slice.reach[k]))
            .collect();
        println!(
            "{}: {:.0}% of the map recovers; no start with a cost-to-go below {level:.1} fails",
            slice.title,
            100.0 * good.0.len() as f64 / (POINTS * POINTS) as f64
        );
        LinePlot::new()
            .title(slice.title)
            .x_label(slice.names[0])
            .y_label(slice.names[1])
            .x_range(-1.05 * slice.reach[0], 1.05 * slice.reach[0])
            // Room for the legend.
            .y_range(-1.05 * slice.reach[1], 1.5 * slice.reach[1])
            .series(
                Series::points(&good.0, &good.1)
                    .label("recovers")
                    .color(PALETTE[0]),
            )
            .series(
                Series::points(&bad.0, &bad.1)
                    .label("falls")
                    .color(Colormap::Gray.color(0.8)),
            )
            .series(
                Series::points(&column(&ring, 0), &column(&ring, 1))
                    .label("equal cost-to-go")
                    .color(PALETTE[1])
                    .width(2),
            )
    }
}

/// From the normal distribution (the method of Box and Muller).
fn normal(rng: &mut StdRng) -> f64 {
    let (a, b): (f64, f64) = (rng.random(), rng.random());
    (-2.0 * (1.0 - a).ln()).sqrt() * (2.0 * PI * b).cos()
}

fn main() -> anyhow::Result<()> {
    let free = (f64::NEG_INFINITY, f64::INFINITY);
    let mut rng = StdRng::seed_from_u64(1);
    let q4 = SMatrix::from_diagonal(&Vector4::new(10.0, 10.0, 1.0, 1.0));
    let one = Matrix1::new(1.0);

    let acrobot = Acrobot::default();
    let upright = Vector4::new(PI, 0.0, 0.0, 0.0);
    let acrobot = Balance {
        hold: stabilize(&acrobot, &upright, &Vector1::zeros(), &q4, &one)?,
        system: acrobot,
        limits: (-10.0, 10.0),
    };
    let cart_pole = CartPole::default();
    let upright = Vector4::new(0.0, PI, 0.0, 0.0);
    let cart_pole = Balance {
        hold: stabilize(&cart_pole, &upright, &Vector1::zeros(), &q4, &one)?,
        system: cart_pole,
        limits: (-100.0, 100.0),
    };
    let planar = PlanarQuadrotor::default();
    let costs = Vector6::new(10.0, 10.0, 10.0, 1.0, 1.0, planar.arm / (2.0 * PI));
    let planar = Balance {
        hold: stabilize(
            &planar,
            &Vector6::zeros(),
            &planar.hover(),
            &SMatrix::from_diagonal(&costs),
            &Matrix2::new(0.1, 0.05, 0.05, 0.1),
        )?,
        // Rotors only push, and up to twice their share of the weight.
        limits: (0.0, 2.0 * planar.hover()[0]),
        system: planar,
    };
    let quadrotor = Quadrotor::default();
    let quadrotor = hovering(quadrotor)?;

    acrobot.notebook("acrobot", 0.05, acrobot.limits, &mut rng);
    cart_pole.notebook("cart-pole", 0.1, free, &mut rng);
    planar.notebook("planar quadrotor", 1.0, free, &mut rng);
    quadrotor.notebook("quadrotor", 0.5, free, &mut rng);

    let path = skeg_lab_examples::output_path("ua-lqr", "balance.png");
    Figure::new(2, 2)
        .panel_size(620, 520)
        .panel(acrobot.map(&Slice {
            title: "Acrobot, at most 10 N m",
            axes: [0, 1],
            names: ["shoulder (rad)", "elbow (rad)"],
            reach: [0.4, 0.8],
        }))
        .panel(cart_pole.map(&Slice {
            title: "Cart-pole, at most 100 N",
            axes: [1, 3],
            names: ["lean (rad)", "rate (rad/s)"],
            reach: [1.2, 6.0],
        }))
        .panel(planar.map(&Slice {
            title: "Planar quadrotor, thrust up to twice its weight",
            axes: [2, 5],
            names: ["lean (rad)", "rate (rad/s)"],
            reach: [PI, 25.0],
        }))
        .panel(quadrotor.map(&Slice {
            title: "Quadrotor, thrust up to twice its weight",
            axes: [3, 4],
            names: ["roll (rad)", "pitch (rad)"],
            reach: [PI, 1.5],
        }))
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}

fn hovering(system: Quadrotor) -> Result<Balance<Quadrotor, 12, 4>, LqrError> {
    let costs = SVector::from_fn(|i, _| if i < 6 { 10.0 } else { 1.0 });
    Ok(Balance {
        hold: system.hover_at(
            &Vector3::new(0.0, 0.0, 1.0),
            &SMatrix::from_diagonal(&costs),
            &SMatrix::identity(),
        )?,
        limits: (0.0, 2.0 * system.hover()[0]),
        system,
    })
}
