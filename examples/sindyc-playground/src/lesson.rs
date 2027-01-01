//! Short lessons: what to look at, and the settings that show it.

use crate::{learn::Method, story::Recording};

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
    /// How to record.
    pub recording: Recording,
    /// How to look for the equation.
    pub method: Method,
}

const USUAL: Variant = Variant {
    name: "Start again",
    recording: Recording {
        seconds: 20.0,
        wiggle: 0.5,
        feedback: 0.0,
        noise: 0.002,
    },
    method: Method {
        knows_push: true,
        order: 3,
        threshold: 0.1,
    },
};

/// The usual one with another threshold.
const fn cut(name: &'static str, threshold: f64) -> Variant {
    Variant {
        name,
        method: Method {
            threshold,
            ..USUAL.method
        },
        ..USUAL
    }
}

/// The usual one with another recording.
const fn record(name: &'static str, recording: Recording) -> Variant {
    Variant {
        name,
        recording,
        ..USUAL
    }
}

/// All lessons, in the order to go through them.
pub const LESSONS: [Lesson; 6] = [
    Lesson {
        name: "1. Find the equation",
        text: "Somebody pushes a ball around, and SINDYc only sees numbers: position x, speed v and push u. It \
               has a list of 20 terms for each of the two equations, and fits how much of each there is. What \
               is below the red line is thrown out, and the rest is fitted again.\n\n\
               After 8 s, the five right terms are left. Then the equation has to say where the ball goes \
               under a push that it has never seen. At the end, an MPC knows only this equation, and \
               brings the ball onto the hill. It cannot push hard enough to go straight up.",
        variants: &[USUAL],
    },
    Lesson {
        name: "2. How much to throw out",
        text: "Few terms are easier to understand, and they are more likely to be the truth. But how few? At \
               0.001, 31 terms stay. Most of them only describe the noise. At 0.3, the friction is gone, because it is \
               0.2, and the prediction is good for only 3.6 s.\n\n\
               The MPC still reaches the hill, since it looks where the ball is and plans again. Move the \
               red line yourself: the measurements stay, and only the equation changes.",
        variants: &[cut("0.3", 0.3), cut("0.1", 0.1), cut("0.001", 0.001)],
    },
    Lesson {
        name: "3. Do not forget the push",
        text: "Plain SINDy does not know that somebody pushes. So it has to explain everything with x and v, and \
               finds terms that are not there. The prediction is wrong after 2.5 s.\n\n\
               And there is no u in the equation. For the MPC, that means that pushing changes nothing, so it \
               does not even try. SINDYc only puts u into the list of terms. That is all the difference.",
        variants: &[
            Variant {
                name: "SINDy",
                method: Method {
                    knows_push: false,
                    ..USUAL.method
                },
                ..USUAL
            },
            Variant {
                name: "SINDYc",
                ..USUAL
            },
        ],
    },
    Lesson {
        name: "4. Feedback hides the push",
        text: "Here, a controller pushes with u = -x while we record. Then nobody can tell whether the ball \
               slows down because of x or because of u: they are always the same. The fit has \
               countless answers, and takes a useless one.\n\n\
               The paper says what to do: add something to the push that does not depend on the ball. With a wiggle on top, \
               the five terms are back.",
        variants: &[
            record(
                "Feedback",
                Recording {
                    wiggle: 0.0,
                    feedback: 1.0,
                    ..USUAL.recording
                },
            ),
            record(
                "Feedback + wiggle",
                Recording {
                    wiggle: 0.3,
                    feedback: 1.0,
                    ..USUAL.recording
                },
            ),
        ],
    },
    Lesson {
        name: "5. Noise",
        text: "SINDYc needs to know how fast x and v change, and gets that from differences between \
               measurements. So small errors become large ones: errors of 0.03 here become about 0.6 in the \
               rates. Now 14 terms stay.\n\n\
               More data help, because errors cancel out. With 60 s instead of 20 s, the five right terms \
               are back, and the prediction is good for 8.2 s instead of 5.5 s.",
        variants: &[
            record(
                "20 s",
                Recording {
                    noise: 0.03,
                    ..USUAL.recording
                },
            ),
            record(
                "60 s",
                Recording {
                    noise: 0.03,
                    seconds: 60.0,
                    ..USUAL.recording
                },
            ),
        ],
    },
    Lesson {
        name: "6. Boring data",
        text: "If the ball hardly moves, x and x³ look the same: both are just almost 1. All 40 terms stay, and \
               the equation is useless anywhere else.\n\n\
               A stronger push shows more of the landscape. With 0.2, the ball gets out of the bottom of its \
               valley, and that is enough, although it never sees the other one. The equation still knows what is there.",
        variants: &[
            record(
                "Weak push",
                Recording {
                    wiggle: 0.05,
                    ..USUAL.recording
                },
            ),
            record(
                "Stronger push",
                Recording {
                    wiggle: 0.2,
                    ..USUAL.recording
                },
            ),
        ],
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ball::SECRET,
        learn::Found,
        story::{Phase, Story},
    };

    fn run(lesson: usize, variant: usize) -> Story {
        let Variant {
            recording, method, ..
        } = LESSONS[lesson].variants[variant];
        let mut story = Story::new(recording, method);
        while story.phase() != Phase::Over {
            story.advance(1);
            // Wrong equations blow up, and nobody can draw that.
            let drawn = story.plan().into_iter().chain(story.prediction());
            assert!(drawn.into_iter().all(|x| x.iter().all(|x| x.abs() < 20.0)));
        }
        story
    }

    fn terms(story: &Story) -> usize {
        story.found().unwrap().model.nnz()
    }

    /// Whether these are the terms of the ball and no others.
    fn is_right(found: &Found) -> bool {
        let model = &found.model;
        (model.exponents().iter().enumerate()).all(|(i, powers)| {
            let speed = *powers == [0, 1, 0];
            let force = SECRET.iter().any(|(p, _)| powers == p);
            (model.xi[(i, 0)] != 0.0) == speed && (model.xi[(i, 1)] != 0.0) == force
        })
    }

    #[track_caller]
    fn about(value: Option<f64>, said: f64) {
        assert!(value.is_some_and(|v| (v - said).abs() < 0.06), "{value:?}");
    }

    #[test]
    fn it_finds_the_equation_in_8_s_and_the_mpc_can_use_it() {
        let Variant {
            recording, method, ..
        } = USUAL;
        let mut story = Story::new(recording, method);
        story.advance(160);
        while story.phase() == Phase::Record {
            assert!(is_right(story.found().unwrap()), "{}", story.now());
            story.advance(1);
        }
        let story = run(0, 0);
        let found = story.found().unwrap();
        assert_eq!(found.names().len(), 20);
        for (powers, real) in SECRET {
            let row = found.model.exponents().iter().position(|p| *p == powers);
            assert!((found.model.xi[(row.unwrap(), 1)] - real).abs() < 0.005);
        }
        assert_eq!(story.lost_after(), None);
        assert!(story.arrived_after().is_some());
    }

    #[test]
    fn the_threshold_decides() {
        let (high, right, low) = (run(1, 0), run(1, 1), run(1, 2));
        assert_eq!((terms(&high), terms(&right), terms(&low)), (4, 5, 31));
        about(high.lost_after(), 3.6);
        assert!(
            [high, right, low]
                .iter()
                .all(|s| s.arrived_after().is_some())
        );
    }

    #[test]
    fn without_the_push_there_is_nothing_to_control() {
        let plain = run(2, 0);
        assert!(!is_right(plain.found().unwrap()));
        about(plain.lost_after(), 2.5);
        assert_eq!(plain.arrived_after(), None);
        let start = plain.pushes().len() - 240;
        assert!(plain.pushes()[start..].iter().all(|u| u.abs() < 1e-6));
        assert!(run(2, 1).arrived_after().is_some());
    }

    #[test]
    fn feedback_needs_a_wiggle() {
        let (alone, wiggled) = (run(3, 0), run(3, 1));
        assert!(alone.found().unwrap().confusion > 1e7);
        assert!(!is_right(alone.found().unwrap()));
        assert_eq!(alone.arrived_after(), None);
        assert!(wiggled.found().unwrap().confusion < 1e4);
        assert!(is_right(wiggled.found().unwrap()));
        assert_eq!(wiggled.lost_after(), None);
        assert!(wiggled.arrived_after().is_some());
    }

    #[test]
    fn more_data_help_against_noise() {
        let (short, long) = (run(4, 0), run(4, 1));
        assert_eq!(terms(&short), 14);
        about(short.lost_after(), 5.5);
        assert!(is_right(long.found().unwrap()));
        about(long.lost_after(), 8.2);
    }

    #[test]
    fn a_ball_that_hardly_moves_says_nothing() {
        let (weak, strong) = (run(5, 0), run(5, 1));
        assert_eq!(terms(&weak), 40);
        assert!(weak.lost_after().is_some_and(|t| t < 0.5));
        assert_eq!(weak.arrived_after(), None);
        assert!(is_right(strong.found().unwrap()));
        assert!(strong.samples().iter().all(|s| s.state.x > 0.0));
        assert_eq!(strong.lost_after(), None);
    }
}
