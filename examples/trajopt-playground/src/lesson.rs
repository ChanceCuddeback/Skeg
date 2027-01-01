//! Short lessons: what to look at, and the settings that show it.

use crate::plan::{Guess, State, Task};

/// Something to see.
#[derive(Clone, Copy, Debug)]
pub struct Lesson {
    /// What it is about.
    pub name: &'static str,
    /// What happens, and why.
    pub text: &'static str,
    /// Settings to compare. The first one is where it begins.
    pub variants: &'static [Variant],
}

/// Settings with a name.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Variant {
    /// What to call them.
    pub name: &'static str,
    knots: usize,
    torque: f64,
    price: f64,
    /// The angles between which the guess goes back and forth, in rad.
    via: &'static [f64],
    seconds: f64,
    /// What the real pendulum weighs, in kg.
    pub mass: f64,
    /// Whether the real pendulum is kept on the plan.
    pub has_feedback: bool,
}

impl Variant {
    /// What to plan.
    pub fn task(&self) -> Task {
        Task {
            knots: self.knots,
            torque: self.torque,
            price: self.price,
            guess: Guess {
                via: self.via.iter().map(|&x| State::new(x, 0.0)).collect(),
                seconds: self.seconds,
            },
        }
    }
}

/// In a hurry, from a straight line.
const HURRY: Variant = Variant {
    name: "Start again",
    knots: 21,
    torque: 3.0,
    price: 10.0,
    via: &[],
    seconds: 2.0,
    mass: 1.0,
    has_feedback: true,
};
/// All the time in the world.
const CALM: Variant = Variant {
    price: 0.0,
    ..HURRY
};
const ONE_SWING: Variant = Variant {
    name: "One swing",
    via: &[-1.0],
    seconds: 1.8,
    ..CALM
};
const TWO_SWINGS: Variant = Variant {
    name: "Two swings",
    via: &[1.0, -2.0],
    seconds: 4.0,
    ..CALM
};
/// Without feedback, one sees what the plan alone is worth.
const SPARSE: Variant = Variant {
    name: "6 knots",
    knots: 6,
    has_feedback: false,
    ..TWO_SWINGS
};
const HEAVY: Variant = Variant {
    name: "The plan alone",
    mass: 1.1,
    has_feedback: false,
    ..ONE_SWING
};

/// All lessons, in the order to go through them.
pub const LESSONS: [Lesson; 5] = [
    Lesson {
        name: "1. From a line to a swing",
        text: "The pendulum hangs down and should stand upright. The first guess is a straight line: a slow \
               rise without any torque. No pendulum does that. The thin blue lines show what it would really \
               do from each dot, and the red lines are the gaps to the next dot.\n\n\
               In each round, the solver moves all dots a bit, to close the gaps and to pay less. At first it \
               lifts the pendulum straight up, but the motor is too weak for that. Then it finds out to swing \
               back first. At the end, the real pendulum does it.",
        variants: &[HURRY],
    },
    Lesson {
        name: "2. A weak motor",
        text: "To hold the pendulum level takes 4.9 N m. With 6 N m, it goes straight up in 1.1 s. With \
               3 N m, it has to swing back once, and that takes 1.75 s.\n\n\
               With 2 N m, it gets stuck: no small change of this line closes the gaps. That does not mean that \
               there is no way. From a guess with two swings, it finds one that takes 2.6 s.",
        variants: &[
            Variant {
                name: "6 N m",
                torque: 6.0,
                ..HURRY
            },
            Variant {
                name: "3 N m",
                ..HURRY
            },
            Variant {
                name: "2 N m",
                torque: 2.0,
                ..HURRY
            },
            Variant {
                name: "2 N m, better guess",
                torque: 2.0,
                via: &[1.0, -2.0],
                seconds: 3.0,
                ..HURRY
            },
        ],
    },
    Lesson {
        name: "3. The guess decides",
        text: "Three guesses for the same problem end in three plans, which cost 8.80, 6.92 and 6.10. No small \
               change makes any of them cheaper, so the solver is happy with each. It does not know that there \
               are better ones.\n\n\
               Here, time is free, and more swings save torque. If a second costs 10, more swings do not pay, \
               and even the guess with two swings ends in the fast plan of 1.75 s.\n\n\
               Go back to the guess and drag its points to try your own.",
        variants: &[
            Variant {
                name: "Straight",
                ..CALM
            },
            ONE_SWING,
            TWO_SWINGS,
            Variant {
                name: "Hurry",
                price: 10.0,
                ..TWO_SWINGS
            },
        ],
    },
    Lesson {
        name: "4. Too few dots",
        text: "The solver only looks at the dots and at the middle between them. With 6 of them, it is done and \
               content, but gaps are left: in between, the pendulum does something else. It misses the top by \
               1.5 rad.\n\n\
               With 11 dots it still misses by 0.3 rad, and with 21 by 0.01 rad. Here nothing corrects the \
               pendulum, so that one sees how good the plan alone is. Even the best one tips over in the end.",
        variants: &[
            SPARSE,
            Variant {
                name: "11",
                knots: 11,
                ..SPARSE
            },
            Variant {
                name: "21",
                knots: 21,
                ..SPARSE
            },
        ],
    },
    Lesson {
        name: "5. A plan is not enough",
        text: "The plan is fine, but the real pendulum is 10 % heavier. It does not get enough speed, and \
               whoever only plays the torques misses the top by 4 rad.\n\n\
               With feedback, an LQR along the plan adds some torque wherever the pendulum is off, and it \
               arrives. Give it a shove on the way, too.\n\n\
               Another way is to plan again from where the pendulum is, again and again. That is model \
               predictive control.",
        variants: &[
            HEAVY,
            Variant {
                name: "With feedback",
                has_feedback: true,
                ..HEAVY
            },
        ],
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        plan::{Film, Outcome},
        play::Playback,
    };

    fn film(lesson: usize, variant: usize) -> Film {
        LESSONS[lesson].variants[variant].task().solve()
    }

    /// How far it is from the top when the plan is over.
    fn miss(lesson: usize, variant: usize) -> f64 {
        let settings = LESSONS[lesson].variants[variant];
        let film = film(lesson, variant);
        let mut run = Playback::new(film.plan().unwrap(), settings.torque).unwrap();
        run.mass = settings.mass;
        run.has_feedback = settings.has_feedback;
        run.advance(20.0);
        run.miss().unwrap()
    }

    fn lowest(film: &Film) -> f64 {
        let angles = film.last().path.states.iter().map(|x| x.x);
        angles.fold(0.0, f64::min)
    }

    #[track_caller]
    fn about(value: f64, said: f64, tolerance: f64) {
        assert!((value - said).abs() <= tolerance, "{value}, not {said}");
    }

    #[test]
    fn it_first_tries_to_lift_and_then_swings_back() {
        let film = film(0, 0);
        assert_eq!(film.outcome, Outcome::Solved);
        let lowest = |k: usize| {
            let angles = film.frames[k].path.states.iter().map(|x| x.x);
            angles.fold(0.0, f64::min)
        };
        assert!(lowest(1) > -0.2, "{}", lowest(1));
        assert!(lowest(film.frames.len() - 1) < -0.9);
        assert!(miss(0, 0) < 0.01);
    }

    #[test]
    fn a_weaker_motor_takes_longer() {
        let (strong, weak) = (film(1, 0), film(1, 1));
        about(strong.last().path.end(), 1.1, 0.05);
        assert!(lowest(&strong) > -1e-6);
        about(weak.last().path.end(), 1.75, 0.01);
        assert!(lowest(&weak) < -0.9);
        assert!(matches!(film(1, 2).outcome, Outcome::Stuck(_)));
        let better = film(1, 3);
        assert_eq!(better.outcome, Outcome::Solved);
        about(better.last().path.end(), 2.6, 0.05);
    }

    #[test]
    fn three_guesses_three_plans() {
        for (variant, cost) in [(0, 8.80), (1, 6.92), (2, 6.10)] {
            let film = film(2, variant);
            assert_eq!(film.outcome, Outcome::Solved);
            about(film.last().cost, cost, 0.005);
        }
        let (hurry, fast) = (film(2, 3), film(0, 0));
        about(hurry.last().path.end(), 1.75, 0.01);
        about(hurry.last().cost, fast.last().cost, 1e-6);
    }

    #[test]
    fn few_dots_leave_gaps() {
        let sparse = film(3, 0);
        assert_eq!(sparse.outcome, Outcome::Solved);
        assert!(sparse.last().worst_gap() > 0.5);
        for (variant, said, tolerance) in [(0, 1.5, 0.05), (1, 0.3, 0.05), (2, 0.01, 0.005)] {
            about(miss(3, variant), said, tolerance);
        }
    }

    #[test]
    fn only_feedback_copes_with_a_heavier_pendulum() {
        about(miss(4, 0), 4.0, 0.2);
        assert!(miss(4, 1) < 0.01);
    }
}
