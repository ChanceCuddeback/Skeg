//! The racetrack (S&B Exercise 5.12).
//!
//! A car on a grid must get from the start line to the finish line in as few steps as
//! possible without leaving the track. Its velocity is a whole number of cells per
//! step, 0 to 4 upward and 0 to 4 to the right. Each step the driver changes each
//! component by −1, 0 or +1, so there are nine actions, and every step costs −1.
//!
//! Rules that need care:
//!
//! * The velocity may be zero in both components only on the start line. An action
//!   that would stop the car elsewhere has no effect, and neither does the part of an
//!   action that would take a component outside 0–4.
//! * With probability 0.1 the action fails and the velocity stays as it is.
//! * The whole path of a move counts, not only its end. The path visits the cells
//!   nearest to the straight line from start to end, one per unit of the larger
//!   velocity component. Whichever comes first decides: a finish cell ends the
//!   episode, and a cell off the track sends the car back to a random start cell with
//!   zero velocity, while the episode goes on.
//!
//! The model is small enough to solve exactly: [`Racetrack::to_mdp`] gives it as a
//! [`FiniteMdp`], with 7301 states for the first track and 12 651 for the second.

use rand::rngs::Xoshiro256PlusPlus;
use rand::{Rng, RngExt, SeedableRng};

use crate::env::{DiscreteActions, DiscreteStates, Environment, Step};
use crate::mdp::{FiniteMdp, Outcome};
use crate::monte_carlo::ChosenStarts;

/// Velocity components run from 0 to this value.
pub const MAX_SPEED: usize = 4;
/// Number of values of one velocity component.
const SPEEDS: usize = MAX_SPEED + 1;
/// Number of velocities, and so of states per cell.
const VELOCITIES: usize = SPEEDS * SPEEDS;

const TRACK_1: &str = "\
###.............F
##..............F
##..............F
#...............F
................F
................F
..........#######
.........########
.........########
.........########
.........########
.........########
.........########
.........########
#........########
#........########
#........########
#........########
#........########
#........########
#........########
#........########
##.......########
##.......########
##.......########
##.......########
##.......########
##.......########
##.......########
###......########
###......########
###SSSSSS########
";

const TRACK_2: &str = "\
################...............F
#############..................F
############...................F
###########....................F
###########....................F
###########....................F
###########....................F
############...................F
#############..................F
##############................##
##############.............#####
##############............######
##############..........########
##############.........#########
#############..........#########
############...........#########
###########............#########
##########.............#########
#########..............#########
########...............#########
#######................#########
######.................#########
#####..................#########
####...................#########
###....................#########
##.....................#########
#......................#########
.......................#########
.......................#########
SSSSSSSSSSSSSSSSSSSSSSS#########
";

/// What occupies a cell of the map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackCell {
    /// Off the track (`#`).
    Off,
    /// Open track (`.`).
    Open,
    /// The start line (`S`), which can be driven on.
    Start,
    /// The finish line (`F`).
    Finish,
}

/// Position and velocity of the car.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Car {
    /// Row, with 0 at the top.
    pub row: usize,
    /// Column.
    pub col: usize,
    /// Rows moved upward per step.
    pub up: usize,
    /// Columns moved to the right per step.
    pub right: usize,
}

/// The velocity change of `action`, as `(up, right)`, each −1, 0 or +1.
///
/// # Panics
///
/// If `action` is not in `0..9`.
pub fn acceleration(action: usize) -> (i8, i8) {
    const CHANGE: [i8; 3] = [-1, 0, 1];
    assert!(action < 9, "racetrack action must be in 0..9, got {action}");
    (CHANGE[action / 3], CHANGE[action % 3])
}

/// How a move ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Landing {
    /// On the track, at this cell.
    Track(usize, usize),
    /// On or across the finish line, which was met at this cell.
    Finish(usize, usize),
    /// Off the track.
    Crash,
}

/// A racetrack, usable as an [`Environment`] and as an exact model.
#[derive(Clone, Debug)]
pub struct Racetrack {
    rows: usize,
    cols: usize,
    cells: Vec<TrackCell>,
    /// Compact number of each drivable cell; the inverse of `drivable`.
    numbers: Vec<Option<usize>>,
    /// `(row, col)` of each drivable (open or start) cell.
    drivable: Vec<(usize, usize)>,
    starts: Vec<(usize, usize)>,
    /// Probability that an action has no effect.
    pub failure: f64,
    /// Episodes are truncated after this many steps.
    pub max_steps: usize,
    rng: Xoshiro256PlusPlus,
    car: Car,
    steps: usize,
    done: bool,
    finished: bool,
}

impl Racetrack {
    /// A track from a map with one character per cell: `#` off the track, `.` open,
    /// `S` start and `F` finish. All lines must be equally long. The failure
    /// probability is 0.1 and the step limit 10 000.
    ///
    /// # Panics
    ///
    /// If the map is not a rectangle of these characters or has no start or finish.
    pub fn from_ascii(map: &str) -> Self {
        let lines: Vec<&str> = map.lines().collect();
        let cols = lines.first().map_or(0, |l| l.len());
        assert!(
            lines.iter().all(|l| l.len() == cols),
            "all lines of the map must be equally long"
        );
        let cells: Vec<TrackCell> = lines
            .iter()
            .flat_map(|l| l.chars())
            .map(|c| match c {
                '#' => TrackCell::Off,
                '.' => TrackCell::Open,
                'S' => TrackCell::Start,
                'F' => TrackCell::Finish,
                _ => panic!("unknown map character {c:?}"),
            })
            .collect();
        assert!(cells.contains(&TrackCell::Finish), "no finish line");
        let mut drivable = Vec::new();
        let mut starts = Vec::new();
        let numbers = cells
            .iter()
            .enumerate()
            .map(|(i, cell)| {
                let at = (i / cols, i % cols);
                if *cell == TrackCell::Start {
                    starts.push(at);
                }
                matches!(cell, TrackCell::Open | TrackCell::Start).then(|| {
                    drivable.push(at);
                    drivable.len() - 1
                })
            })
            .collect();
        let &(row, col) = starts.first().expect("no start line");
        Self {
            rows: lines.len(),
            cols,
            cells,
            numbers,
            drivable,
            starts,
            failure: 0.1,
            max_steps: 10_000,
            rng: Xoshiro256PlusPlus::seed_from_u64(0),
            car: Car {
                row,
                col,
                up: 0,
                right: 0,
            },
            steps: 0,
            done: true,
            finished: false,
        }
    }

    /// A track after the left one of S&B Fig. 5.5: a long straight and a right turn,
    /// 32 × 17 cells with 6 start cells.
    ///
    /// The outline agrees with an independent transcription of the figure, but it was
    /// not checked against the printed figure itself. Take it as a close copy.
    pub fn track_1() -> Self {
        Self::from_ascii(TRACK_1)
    }

    /// A track after the right one of S&B Fig. 5.5: a wide start that narrows and
    /// then opens into a right turn, 30 × 32 cells with 23 start cells.
    ///
    /// It has the character of the book's track. The outline was not verified cell by
    /// cell, so take it as a similar track, not the book's.
    pub fn track_2() -> Self {
        Self::from_ascii(TRACK_2)
    }

    /// Map height.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Map width.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// What is at `(row, col)`.
    ///
    /// # Panics
    ///
    /// If the cell is outside the map.
    pub fn cell(&self, row: usize, col: usize) -> TrackCell {
        assert!(row < self.rows && col < self.cols, "cell outside the map");
        self.cells[row * self.cols + col]
    }

    /// The car now. After finishing, its position is where it met the finish line.
    pub fn car(&self) -> Car {
        self.car
    }

    /// The state index of `car`, or `None` if it is not on the track.
    ///
    /// # Panics
    ///
    /// If a velocity component is above [`MAX_SPEED`].
    pub fn index(&self, car: Car) -> Option<usize> {
        assert!(
            car.up <= MAX_SPEED && car.right <= MAX_SPEED,
            "too fast: {car:?}"
        );
        if car.row >= self.rows || car.col >= self.cols {
            return None;
        }
        self.numbers[car.row * self.cols + car.col]
            .map(|n| n * VELOCITIES + car.up * SPEEDS + car.right)
    }

    /// The car in state `s`, or `None` for the terminal state.
    pub fn car_at(&self, s: usize) -> Option<Car> {
        self.drivable.get(s / VELOCITIES).map(|&(row, col)| Car {
            row,
            col,
            up: s % VELOCITIES / SPEEDS,
            right: s % SPEEDS,
        })
    }

    /// The states at the start line with zero velocity, from left to right. Every
    /// episode starts in one of them, each equally likely.
    pub fn start_line(&self) -> Vec<usize> {
        self.starts
            .iter()
            .filter_map(|&(row, col)| {
                self.index(Car {
                    row,
                    col,
                    up: 0,
                    right: 0,
                })
            })
            .collect()
    }

    fn terminal(&self) -> usize {
        self.drivable.len() * VELOCITIES
    }

    /// Whether the car stands still away from the start line. The rules never lead
    /// there.
    fn is_stalled(&self, car: Car) -> bool {
        car.up == 0 && car.right == 0 && self.cell(car.row, car.col) != TrackCell::Start
    }

    /// The car's velocity after a successful `action`.
    fn accelerate(&self, car: Car, action: usize) -> Car {
        let (up, right) = acceleration(action);
        let change = |v: usize, dv: i8| v.saturating_add_signed(dv.into()).min(MAX_SPEED);
        let new = Car {
            up: change(car.up, up),
            right: change(car.right, right),
            ..car
        };
        if self.is_stalled(new) { car } else { new }
    }

    /// Follow the straight path of one move and report the first thing that happens.
    fn travel(&self, car: Car) -> Landing {
        let n = car.up.max(car.right);
        for i in 1..=n {
            // The nearest cell to the fraction i/n of the way; halves round up.
            let part = |v: usize| (2 * i * v + n) / (2 * n);
            let col = car.col + part(car.right);
            let Some(row) = car.row.checked_sub(part(car.up)) else {
                return Landing::Crash;
            };
            if col >= self.cols {
                return Landing::Crash;
            }
            match self.cell(row, col) {
                TrackCell::Off => return Landing::Crash,
                TrackCell::Finish => return Landing::Finish(row, col),
                TrackCell::Open | TrackCell::Start => {}
            }
        }
        Landing::Track(car.row - car.up, car.col + car.right)
    }

    /// The exact transition model. States in which the car stands still away from the
    /// start line cannot be reached; they are marked terminal, so their value stays 0.
    pub fn to_mdp(&self) -> FiniteMdp {
        let mut mdp = FiniteMdp::new(self.terminal() + 1, 9);
        mdp.set_terminal(self.terminal());
        let start_line = self.start_line();
        for (s, car) in (0..self.terminal()).filter_map(|s| Some((s, self.car_at(s)?))) {
            if self.is_stalled(car) {
                mdp.set_terminal(s);
                continue;
            }
            for a in 0..9 {
                let mut outcomes = Vec::new();
                for (prob, moving) in [
                    (1.0 - self.failure, self.accelerate(car, a)),
                    (self.failure, car),
                ] {
                    if prob <= 0.0 {
                        continue;
                    }
                    let mut push = |prob, next| {
                        outcomes.push(Outcome {
                            prob,
                            next,
                            reward: -1.0,
                        });
                    };
                    match self.travel(moving) {
                        Landing::Track(row, col) => {
                            // Always true: a car on the track has an index.
                            if let Some(next) = self.index(Car { row, col, ..moving }) {
                                push(prob, next);
                            }
                        }
                        Landing::Finish(..) => push(prob, self.terminal()),
                        Landing::Crash => {
                            for &next in &start_line {
                                push(prob / start_line.len() as f64, next);
                            }
                        }
                    }
                }
                mdp.set(s, a, outcomes);
            }
        }
        mdp
    }

    /// Put the car on a random start cell at zero velocity.
    fn back_to_start(&mut self) {
        let (row, col) = self.starts[self.rng.random_range(0..self.starts.len())];
        self.car = Car {
            row,
            col,
            up: 0,
            right: 0,
        };
    }

    /// `[row, col, up, right]`.
    fn observation(&self) -> Vec<f64> {
        [self.car.row, self.car.col, self.car.up, self.car.right]
            .map(|v| v as f64)
            .to_vec()
    }

    fn begin<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(rng.random());
        self.steps = 0;
        self.done = false;
        self.finished = false;
    }
}

impl Environment for Racetrack {
    type Action = usize;

    fn observation_dim(&self) -> usize {
        4
    }

    /// Starts on a random start cell at zero velocity, and reseeds the track's own
    /// RNG from `rng`.
    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
        self.begin(rng);
        self.back_to_start();
        self.observation()
    }

    /// # Panics
    ///
    /// If `action` is not in `0..9` or the episode has ended.
    fn step(&mut self, action: usize) -> Step {
        assert!(!self.done, "step called on a finished episode; call reset");
        let wanted = self.accelerate(self.car, action);
        if !self.rng.random_bool(self.failure) {
            self.car = wanted;
        }
        match self.travel(self.car) {
            Landing::Track(row, col) => (self.car.row, self.car.col) = (row, col),
            Landing::Finish(row, col) => {
                (self.car.row, self.car.col) = (row, col);
                self.finished = true;
            }
            Landing::Crash => self.back_to_start(),
        }
        self.steps += 1;
        let truncated = !self.finished && self.steps >= self.max_steps;
        self.done = self.finished || truncated;
        Step {
            observation: self.observation(),
            reward: -1.0,
            terminated: self.finished,
            truncated,
        }
    }
}

impl DiscreteActions for Racetrack {
    /// See [`acceleration`] for their meaning.
    fn num_actions(&self) -> usize {
        9
    }
}

impl DiscreteStates for Racetrack {
    /// 25 velocities for every cell of the track, and one terminal state (the last).
    fn num_states(&self) -> usize {
        self.terminal() + 1
    }

    fn state(&self) -> usize {
        if self.finished {
            return self.terminal();
        }
        self.index(self.car).expect("the car is on the track")
    }
}

impl ChosenStarts for Racetrack {
    /// Every state that the rules allow, not only those on the start line.
    fn start_states(&self) -> Vec<usize> {
        (0..self.terminal())
            .filter(|&s| self.car_at(s).is_some_and(|car| !self.is_stalled(car)))
            .collect()
    }

    /// # Panics
    ///
    /// If `state` is terminal or has the car standing still away from the start line.
    fn reset_to<R: Rng + ?Sized>(&mut self, state: usize, rng: &mut R) -> Vec<f64> {
        let car = self.car_at(state).expect("start on the track");
        assert!(
            !self.is_stalled(car),
            "the car must move or be at the start"
        );
        self.begin(rng);
        self.car = car;
        self.observation()
    }
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;

    use super::*;
    use crate::mdp::{policy_evaluation, value_iteration};
    use crate::monte_carlo::{McControlConfig, on_policy_mc_control};

    /// Action index for a velocity change `(up, right)`.
    fn action(up: i8, right: i8) -> usize {
        (0..9)
            .find(|&a| acceleration(a) == (up, right))
            .expect("changes are −1, 0 or 1")
    }

    fn car(row: usize, col: usize, up: usize, right: usize) -> Car {
        Car {
            row,
            col,
            up,
            right,
        }
    }

    fn optimal_start_values(track: &Racetrack) -> Vec<f64> {
        let v = value_iteration(&track.to_mdp(), 1.0, 1e-10, 10_000).values;
        track.start_line().iter().map(|&s| v[s]).collect()
    }

    #[test]
    fn straight_road_takes_as_long_as_accelerating_does() {
        // Ten cells to the finish: 1 + 2 + 3 + 4 = 10, so four steps.
        let map = format!("F\n{}S", ".\n".repeat(9));
        let mut track = Racetrack::from_ascii(&map);
        track.failure = 0.0;
        assert!((optimal_start_values(&track)[0] + 4.0).abs() < 1e-9);
    }

    #[test]
    fn failing_actions_delay_a_start_geometrically() {
        // The finish is next to the start, and a failed action leaves the car there.
        let track = Racetrack::from_ascii("F\nS");
        assert!((optimal_start_values(&track)[0] + 1.0 / 0.9).abs() < 1e-9);
    }

    #[test]
    fn the_finish_line_is_met_along_the_path() {
        let track = Racetrack::from_ascii("....F###\nS...F###");
        // The end of this move is off the track, but the finish comes first.
        assert_eq!(track.travel(car(1, 2, 0, 4)), Landing::Finish(1, 4));
        assert_eq!(track.travel(car(1, 3, 1, 4)), Landing::Finish(1, 4));
        // Here the edge comes first: up 4 leaves the map.
        assert_eq!(track.travel(car(1, 0, 4, 1)), Landing::Crash);
    }

    #[test]
    fn corners_cannot_be_jumped() {
        let track = Racetrack::from_ascii("...F\n.#..\nS#..");
        // Both ends are on the track, the cells between are not.
        assert_eq!(track.travel(car(2, 0, 0, 2)), Landing::Crash);
        assert_eq!(track.travel(car(2, 0, 2, 2)), Landing::Crash);
        assert_eq!(track.travel(car(2, 0, 2, 0)), Landing::Track(0, 0));
    }

    #[test]
    fn a_crash_costs_a_step_and_returns_to_the_start() {
        let mut track = Racetrack::from_ascii("F#\n.#\nS#");
        track.failure = 0.0;
        let mut rng = StdRng::seed_from_u64(0);
        track.reset(&mut rng);
        let step = track.step(action(0, 1));
        assert!((step.reward + 1.0).abs() < 1e-12);
        assert!(!step.done());
        assert_eq!(track.car(), car(2, 0, 0, 0));
    }

    #[test]
    fn the_car_stops_only_on_the_start_line_and_keeps_within_the_speed_limit() {
        let track = Racetrack::track_1();
        let open = car(20, 5, 1, 0);
        assert_eq!(track.accelerate(open, action(-1, 0)), open);
        assert_eq!(track.accelerate(open, action(-1, 1)), car(20, 5, 0, 1));
        let start = car(31, 5, 0, 1);
        assert_eq!(track.accelerate(start, action(0, -1)), car(31, 5, 0, 0));
        let fast = car(20, 5, 4, 0);
        assert_eq!(track.accelerate(fast, action(1, -1)), fast);
    }

    #[test]
    fn maps_have_the_documented_size() {
        for (track, size, starts) in [
            (Racetrack::track_1(), (32, 17), 6),
            (Racetrack::track_2(), (30, 32), 23),
        ] {
            assert_eq!((track.rows(), track.cols()), size);
            assert_eq!(track.start_line().len(), starts);
            for s in 0..track.terminal() {
                assert_eq!(track.index(track.car_at(s).expect("a car")), Some(s));
            }
        }
    }

    #[test]
    fn simulation_follows_the_model() {
        let mut track = Racetrack::track_1();
        let mdp = track.to_mdp();
        let states = track.start_states();
        let mut rng = StdRng::seed_from_u64(0);
        let n = 2000;
        for k in 0..60 {
            let (s, a) = (states[k * states.len() / 60], k % 9);
            let mut freq = std::collections::HashMap::new();
            for _ in 0..n {
                track.reset_to(s, &mut rng);
                track.step(a);
                *freq.entry(track.state()).or_insert(0.0) += 1.0 / f64::from(n);
            }
            for o in mdp.outcomes(s, a) {
                *freq.entry(o.next).or_insert(0.0) -= o.prob;
            }
            // 0.06 is over five standard errors of a frequency from 2000 draws.
            assert!(freq.values().all(|d| d.abs() < 0.06), "state {s}: {freq:?}");
        }
    }

    #[test]
    fn monte_carlo_control_learns_a_small_track() {
        let mut track = Racetrack::from_ascii(
            "###....F\n##.....F\n#......F\n#...####\n#...####\n#...####\n#SSS####",
        );
        let cfg = McControlConfig {
            episodes: 60_000,
            q_init: -100.0,
            ..McControlConfig::default()
        };
        let mut rng = StdRng::seed_from_u64(0);
        let run = on_policy_mc_control(&mut track, &cfg, 0.2, &mut rng);
        let v = policy_evaluation(&track.to_mdp(), &run.policy, 1.0, 1e-9, 10_000);
        for (&s, best) in track.start_line().iter().zip(optimal_start_values(&track)) {
            // The best ε-soft policy keeps a distance from the edges, so the greedy
            // policy that comes out of it is good but not optimal.
            assert!(
                v[s] <= best + 1e-6,
                "better than optimal: {} > {best}",
                v[s]
            );
            assert!(v[s] > best - 1.0, "{} vs optimal {best}", v[s]);
        }
    }
}
