//! Orbital stabilization in transverse coordinates.
//!
//! A robot that walks should stay on its cycle, but it need not be anywhere at a certain time. Feedback that
//! tracks a cycle by the clock spends effort on catching up, and with few motors there may be little to spare.
//! *Transverse coordinates* leave time out: a state is described by the nearest place on the cycle (the *phase*) and
//! by its offset from there, perpendicular to the cycle, which has one direction less than the state.
//!
//! * [`transverse_linearization`] says how small offsets change along a [`Cycle`]. With the axes that it uses, which turn no
//!   more than the cycle makes them (parallel transport), it is simply `Πᵀ A Π`.
//! * [`OrbitLqr::transverse`] finds the best feedback for them (transverse LQR, from a periodic Riccati equation). It also
//!   works if the cycle has impacts, as in walking.
//! * [`OrbitLqr::timed`] is the usual feedback by the clock (time-varying LQR), for comparison.
//!
//! In a loop, the feedback needs a table of the cycle and of its gains, a search for the nearest entry, and one
//! matrix–vector product.
//!
//! # What it cannot do
//!
//! * It is valid near the cycle. Far away the nearest place can jump, or be the wrong one where the cycle comes close
//!   to itself.
//! * "Perpendicular" depends on the units of the states. If one state has much larger numbers than the others, scale it.
//! * It does not correct the phase, and it does not make sure that the state moves along the cycle at all.

use skeg::nalgebra::{SMatrix, SVector};
use skeg_lab_core::C64;

use crate::{
    System, Trajectory,
    hybrid::{
        Cycle, Hybrid, HybridError, InMode, LinearPiece, LinearSample, PeriodicLqr, Piece, between,
        multipliers, periodic_lqr, sample_times,
    },
};

/// The directions across a cycle at the samples of one of its pieces: `P = N − 1` perpendicular axes of length 1.
pub type Axes<const N: usize, const P: usize> = Vec<SMatrix<f64, N, P>>;

/// `P` axes that are perpendicular to the unit vector `along` and to each other: the columns of the mirror
/// (Householder) matrix that takes one of the coordinate axes to `along`, without that axis.
fn across<const N: usize, const P: usize>(along: &SVector<f64, N>) -> SMatrix<f64, N, P> {
    let largest = along.iamax();
    let mut normal = *along;
    // The sign that avoids a small difference of large numbers.
    normal[largest] += along[largest].signum();
    let factor = 2.0 / normal.norm_squared();
    SMatrix::from_fn(|row, column| {
        let column = column + usize::from(column >= largest);
        f64::from(u8::from(row == column)) - factor * normal[row] * normal[column]
    })
}

/// How the axes turn as the cycle goes on: against the turn of the direction `f / |f|`, and not otherwise.
fn turn<const N: usize, const M: usize, const P: usize>(
    system: &impl System<N, M>,
    x: &SVector<f64, N>,
    u: &SVector<f64, M>,
    axes: &SMatrix<f64, N, P>,
) -> SMatrix<f64, N, P> {
    let rates = system.f(x, u);
    let speed = rates.norm();
    let along = rates / speed;
    let bend = system.jacobians(x, u).0 * along;
    let bend = bend - along * along.dot(&bend);
    -along * (bend.transpose() * axes)
}

/// The axes at each sample of a piece.
fn moving_axes<const N: usize, const M: usize, const P: usize>(
    system: &impl System<N, M>,
    path: &Trajectory<N, M>,
    u: &SVector<f64, M>,
    steps: usize,
) -> Axes<N, P> {
    let times: Vec<f64> = sample_times(path, steps).collect();
    let along = |t: f64| system.f(&path.state(t), u).normalize();
    let mut axes = across(&along(times[0]));
    let mut all = vec![axes];
    for pair in times.windows(2) {
        let h = pair[1] - pair[0];
        let turn = |t: f64, axes: &SMatrix<f64, N, P>| turn(system, &path.state(t), u, axes);
        let half = pair[0] + 0.5 * h;
        let k1 = turn(pair[0], &axes);
        let k2 = turn(half, &(axes + k1 * (0.5 * h)));
        let k3 = turn(half, &(axes + k2 * (0.5 * h)));
        let k4 = turn(pair[1], &(axes + k3 * h));
        axes += (k1 + (k2 + k3) * 2.0 + k4) * (h / 6.0);
        // Remove what rounding and the step did to the right angles (Gram–Schmidt).
        let along = along(pair[1]);
        for column in 0..P {
            let mut axis: SVector<f64, N> = axes.column(column).into();
            axis -= along * along.dot(&axis);
            for other in 0..column {
                let other: SVector<f64, N> = axes.column(other).into();
                axis -= other * other.dot(&axis);
            }
            axes.set_column(column, &axis.normalize());
        }
        all.push(axes);
    }
    all
}

/// How small offsets across a cycle change along it (the transverse linearization), sampled at `2 steps + 1` even times
/// in each piece, and the axes that the offsets are measured along.
///
/// `weight` is the cost matrix `Q` in the coordinates of the state. Of it, only what is across the cycle counts.
///
/// `P` has to be `N − 1`, which is checked when the program is compiled.
pub fn transverse_linearization<const N: usize, const M: usize, const P: usize>(
    system: &impl Hybrid<N, M>,
    cycle: &Cycle<N, M>,
    steps: usize,
    weight: &SMatrix<f64, N, N>,
) -> (Vec<LinearPiece<P, M>>, Vec<Axes<N, P>>) {
    const { assert!(P + 1 == N, "one direction less than the state has") }
    let within = |piece: &Piece<N, M>| InMode {
        system,
        mode: piece.mode,
    };
    let axes: Vec<Axes<N, P>> = cycle
        .pieces
        .iter()
        .map(|piece| moving_axes(&within(piece), &piece.path, &cycle.input, steps))
        .collect();
    let pieces = cycle
        .pieces
        .iter()
        .enumerate()
        .map(|(i, piece)| {
            let samples = sample_times(&piece.path, steps)
                .zip(&axes[i])
                .map(|(t, axes)| {
                    let (a, b) = within(piece).jacobians(&piece.path.state(t), &cycle.input);
                    LinearSample {
                        a: axes.transpose() * a * axes,
                        b: axes.transpose() * b,
                        q: axes.transpose() * weight * axes,
                    }
                })
                .collect();
            let next = &axes[(i + 1) % axes.len()][0];
            LinearPiece {
                seconds: piece.path.end() - piece.path.start(),
                samples,
                jump: next.transpose() * cycle.jump(system, piece) * axes[i][2 * steps],
            }
        })
        .collect();
    (pieces, axes)
}

/// Costs and gains along one piece of a cycle, in the coordinates of the state.
#[derive(Clone, Debug, PartialEq)]
struct Lane<const N: usize, const M: usize> {
    mode: usize,
    path: Trajectory<N, M>,
    /// The states of the cycle at the same even times as costs and gains.
    states: Vec<SVector<f64, N>>,
    cost: Vec<SMatrix<f64, N, N>>,
    gains: Vec<SMatrix<f64, M, N>>,
}

/// A place on a cycle, and where the state is from there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place<const N: usize> {
    /// Which piece of the cycle.
    pub piece: usize,
    /// How far along the piece, from 0 to 1.
    pub part: f64,
    /// Seconds since the start of the cycle (the phase).
    pub phase: f64,
    /// The state minus that of the cycle there.
    pub offset: SVector<f64, N>,
}

/// Linear feedback that keeps a system on a cycle.
#[derive(Clone, Debug, PartialEq)]
pub struct OrbitLqr<const N: usize, const M: usize> {
    lanes: Vec<Lane<N, M>>,
    input: SVector<f64, M>,
    /// By how much small offsets change once around with this feedback, largest first.
    pub multipliers: Vec<C64>,
}

impl<const N: usize, const M: usize> OrbitLqr<N, M> {
    /// The best feedback for offsets across the cycle (transverse LQR), for use with [`by_state`](Self::by_state).
    ///
    /// `q` and `r` are the weights of the cost `∫ δᵀ Q δ + (u − u*)ᵀ R (u − u*)` of offsets `δ` across the cycle. Each piece
    /// is split into `steps` steps. With an input that does nothing, it finds the Lyapunov function of a stable cycle.
    ///
    /// The third type argument is `N − 1`: `OrbitLqr::transverse::<3>(…)` for 4 states.
    ///
    /// # Errors
    ///
    /// [`HybridError::NoGain`] if the input cannot stabilize the cycle.
    pub fn transverse<const P: usize>(
        system: &impl Hybrid<N, M>,
        cycle: &Cycle<N, M>,
        q: &SMatrix<f64, N, N>,
        r: &SMatrix<f64, M, M>,
        steps: usize,
    ) -> Result<Self, HybridError> {
        let (pieces, axes) = transverse_linearization::<N, M, P>(system, cycle, steps, q);
        let lqr = periodic_lqr(&pieces, r)?;
        Ok(Self::new(cycle, &lqr, |piece, k| axes[piece][2 * k]))
    }

    /// The best feedback for all directions, including the one along the cycle (time-varying LQR), for use with
    /// [`by_time`](Self::by_time).
    ///
    /// # Errors
    ///
    /// [`HybridError::NoGain`] if the input cannot stabilize the motion in time.
    pub fn timed(
        system: &impl Hybrid<N, M>,
        cycle: &Cycle<N, M>,
        q: &SMatrix<f64, N, N>,
        r: &SMatrix<f64, M, M>,
        steps: usize,
    ) -> Result<Self, HybridError> {
        let lqr = periodic_lqr(&cycle.linearize(system, steps, q), r)?;
        Ok(Self::new(cycle, &lqr, |_, _| {
            SMatrix::<f64, N, N>::identity()
        }))
    }

    /// Turns costs and gains for coordinates along `axes(piece, step)` into those for the state.
    fn new<const P: usize>(
        cycle: &Cycle<N, M>,
        lqr: &PeriodicLqr<P, M>,
        axes: impl Fn(usize, usize) -> SMatrix<f64, N, P>,
    ) -> Self {
        let lanes = cycle.pieces.iter().zip(&lqr.pieces).enumerate();
        let lanes = lanes
            .map(|(i, (piece, best))| {
                let steps = best.cost.len() - 1;
                let turned = |k: usize| axes(i, k).transpose();
                Lane {
                    mode: piece.mode,
                    path: piece.path.clone(),
                    states: sample_times(&piece.path, steps)
                        .step_by(2)
                        .map(|t| piece.path.state(t))
                        .collect(),
                    cost: (0..=steps)
                        .map(|k| turned(k).transpose() * best.cost[k] * turned(k))
                        .collect(),
                    gains: (0..=steps).map(|k| best.gains[k] * turned(k)).collect(),
                }
            })
            .collect();
        Self {
            lanes,
            input: cycle.input,
            multipliers: multipliers(&lqr.closed_loop),
        }
    }

    /// How long the cycle takes in seconds.
    pub fn seconds(&self) -> f64 {
        self.lanes[self.lanes.len() - 1].path.end()
    }

    /// The place on the cycle that is nearest to `x`, among those in the same mode.
    ///
    /// `None` if the cycle does not have this mode or `x` has NaN in it.
    pub fn locate(&self, mode: usize, x: &SVector<f64, N>) -> Option<Place<N>> {
        let mut best: Option<(f64, usize, f64)> = None;
        for (piece, lane) in self.lanes.iter().enumerate() {
            if lane.mode != mode {
                continue;
            }
            let steps = lane.states.len() - 1;
            // The nearest point of each straight line between two samples.
            for (k, ends) in lane.states.windows(2).enumerate() {
                let line = ends[1] - ends[0];
                let part = (line.dot(&(x - ends[0])) / line.norm_squared()).clamp(0.0, 1.0);
                let distance = (x - ends[0] - line * part).norm_squared();
                // Never true for NaN.
                if distance < best.map_or(f64::INFINITY, |(least, ..)| least) {
                    best = Some((distance, piece, (k as f64 + part) / steps as f64));
                }
            }
        }
        best.map(|(_, piece, part)| self.place(piece, part, x))
    }

    fn place(&self, piece: usize, part: f64, x: &SVector<f64, N>) -> Place<N> {
        let path = &self.lanes[piece].path;
        let phase = path.start() + part * (path.end() - path.start());
        Place {
            piece,
            part,
            phase,
            offset: x - path.state(phase),
        }
    }

    /// The input at a place.
    fn command(&self, place: &Place<N>) -> SVector<f64, M> {
        self.input - self.gain(place) * place.offset
    }

    /// The gain `K` of `u = u* − K δ` at a place, for the offset `δ` in the coordinates of the state.
    pub fn gain(&self, place: &Place<N>) -> SMatrix<f64, M, N> {
        between(&self.lanes[place.piece].gains, place.part)
    }

    /// The matrix `S` of the cost `δᵀ S δ` from a place on.
    pub fn cost(&self, place: &Place<N>) -> SMatrix<f64, N, N> {
        between(&self.lanes[place.piece].cost, place.part)
    }

    /// The input for the state `x`, wherever on the cycle it is, and the cost that is left (a Lyapunov function, which is 0 on
    /// the whole cycle). `None` as for [`locate`](Self::locate).
    pub fn by_state(&self, mode: usize, x: &SVector<f64, N>) -> Option<(SVector<f64, M>, f64)> {
        let place = self.locate(mode, x)?;
        let cost = place.offset.dot(&(self.cost(&place) * place.offset));
        Some((self.command(&place), cost))
    }

    /// The input for the state `x` if the cycle started `time` seconds ago (feedback by the clock).
    ///
    /// If the cycle has impacts, the state has to be in the same piece as the clock. Around an impact it is not.
    pub fn by_time(&self, time: f64, x: &SVector<f64, N>) -> SVector<f64, M> {
        let place = self.at_time(time, x);
        self.command(&place)
    }

    /// The place on the cycle `time` seconds after its start, and how far `x` is from there.
    pub fn at_time(&self, time: f64, x: &SVector<f64, N>) -> Place<N> {
        let time = time.rem_euclid(self.seconds());
        let after = self.lanes.partition_point(|lane| lane.path.start() <= time);
        let piece = after.max(1) - 1;
        let path = &self.lanes[piece].path;
        let part = (time - path.start()) / (path.end() - path.start());
        self.place(piece, part, x)
    }
}

#[cfg(test)]
mod tests {
    use skeg::{
        nalgebra::{Matrix1, Matrix2, Vector1, Vector2, Vector3},
        optimize::Number,
        real::Real,
    };

    use super::*;
    use crate::hybrid::{Precision, Section, find_cycle};

    /// The ring oscillator of the notes in a plane, with a third state that decays, and an input that pushes outward.
    struct Ring;

    const PULL: f64 = 0.5;
    const DECAY: f64 = 0.2;

    impl System<3, 1> for Ring {
        fn rates<S: Real, T: Number<S>>(&self, x: &Vector3<T>, u: &Vector1<T>) -> Vector3<T> {
            let radius = (x[0] * x[0] + x[1] * x[1]).sqrt();
            let outward = (T::one() / radius - T::one()) * T::constant(PULL) + u[0] / radius;
            Vector3::new(
                x[1] + x[0] * outward,
                x[1] * outward - x[0],
                -x[2] * T::constant(DECAY),
            )
        }
    }

    fn ring() -> (Section<Ring, 3>, Cycle<3, 1>) {
        let system = Section {
            system: Ring,
            normal: Vector3::new(1.0, 0.0, 0.0),
            offset: 0.0,
        };
        let guess = Vector3::new(0.0, -1.3, 0.2);
        let cycle = find_cycle(
            &system,
            &Precision::default(),
            0,
            &guess,
            &Vector1::zeros(),
            9.0,
        )
        .expect("a circle");
        (system, cycle)
    }

    #[test]
    fn a_ring_has_the_formulas_as_answers() {
        let (system, cycle) = ring();
        let turn = 2.0 * core::f64::consts::PI;
        assert!((cycle.seconds() - turn).abs() < 1e-9);
        assert!((cycle.start() - Vector3::new(0.0, -1.0, 0.0)).amax() < 1e-9);
        let (q, r) = (SMatrix::identity(), Matrix1::new(0.25));
        let lqr = OrbitLqr::transverse::<2>(&system, &cycle, &q, &r, 100).expect("stable");
        // Across the ring there are two separate equations, ẋ = −a x + u with a = PULL and ẋ = −DECAY x:
        // s² / r + 2 a s = 1 and 2 DECAY s = 1.
        let s = 0.25 * (-PULL + (PULL * PULL + 4.0_f64).sqrt());
        let x = Vector3::new(0.6 * 1.01, 0.8 * 1.01, 0.02);
        let (u, cost) = lqr.by_state(0, &x).expect("finite");
        // The gains turn with the ring. Straight lines between 100 samples of it are 1 − cos(π / 100) = 5e-4 too short.
        assert!((u[0] / (s / 0.25 * 0.01) + 1.0).abs() < 6e-4, "{u}");
        let by_hand = s * 0.01 * 0.01 + 0.02 * 0.02 / (2.0 * DECAY);
        assert!((cost / by_hand - 1.0).abs() < 2e-3, "{cost} {by_hand}");
        let rates = [DECAY, PULL + s / 0.25];
        for (value, rate) in lqr.multipliers.iter().zip(rates) {
            assert!((value.re - (-rate * turn).exp()).abs() < 1e-7);
        }
    }

    #[test]
    fn offsets_follow_the_transverse_linearization() {
        // Once around without an input, `A⊥` has to give the multipliers of the return map.
        let (system, cycle) = ring();
        let (pieces, axes) =
            transverse_linearization::<3, 1, 2>(&system, &cycle, 100, &SMatrix::identity());
        let along = Ring.f(&cycle.start(), &Vector1::zeros());
        assert!((axes[0][0].transpose() * along).amax() < 1e-12);
        let square: Matrix2<f64> = axes[0][57].transpose() * axes[0][57];
        assert!((square - Matrix2::identity()).amax() < 1e-12);
        let mut pieces = pieces;
        for sample in &mut pieces[0].samples {
            sample.b.fill(0.0);
        }
        let free = periodic_lqr(&pieces, &Matrix1::new(1.0)).expect("stable by itself");
        for (a, b) in multipliers(&free.closed_loop)
            .iter()
            .zip(cycle.multipliers())
        {
            assert!((a - b).norm() < 1e-7, "{a} {b}");
        }
    }

    #[test]
    fn only_feedback_by_the_clock_cares_about_time() {
        let (system, cycle) = ring();
        let (q, r) = (SMatrix::identity(), Matrix1::new(1.0));
        let across = OrbitLqr::transverse::<2>(&system, &cycle, &q, &r, 100).expect("stable");
        // On the cycle, wherever that is, there is nothing to do.
        let on = Vector3::new(0.6, 0.8, 0.0);
        let (u, cost) = across.by_state(0, &on).expect("finite");
        assert!(u.amax() < 1e-6 && cost < 1e-9);
        let place = across.locate(0, &on).expect("finite");
        assert!(across.by_time(place.phase, &on).amax() < 1e-6);
        assert!(
            (across.at_time(place.phase + across.seconds(), &on).phase - place.phase).abs() < 1e-9
        );
        // The push outward cannot change the time at which the ring is passed, so no clock can be kept.
        let timed = OrbitLqr::timed(&system, &cycle, &q, &r, 100);
        assert_eq!(timed.err(), Some(HybridError::NoGain));
        assert_eq!(across.by_state(1, &on), None);
        assert_eq!(across.by_state(0, &Vector3::new(f64::NAN, 0.0, 0.0)), None);
    }

    #[test]
    fn axes_across_are_perpendicular() {
        for along in [Vector2::new(1.0, 0.0), Vector2::new(-0.6, 0.8)] {
            let axis: SMatrix<f64, 2, 1> = across(&along);
            assert!(axis.dot(&along).abs() < 1e-15 && (axis.norm() - 1.0).abs() < 1e-15);
        }
    }
}
