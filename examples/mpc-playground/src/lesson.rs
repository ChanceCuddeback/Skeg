//! Short lessons: what to look at, and the settings that show it.

use crate::sim::Settings;

/// Where the bricks have to go in every lesson, in m.
pub const TARGET: f64 = 4.0;

/// Something to see.
#[derive(Clone, Copy, Debug)]
pub struct Lesson {
    /// What it is about.
    pub name: &'static str,
    /// What happens, and why.
    pub text: &'static str,
    /// Settings to compare, each with a name. The first one is where it begins.
    pub variants: &'static [(&'static str, Settings)],
    /// Whether it starts to run by itself. Otherwise, it waits for a click on "Step".
    pub runs: bool,
}

/// An MPC that looks 4 s ahead, and a force of at most 1 N.
const USUAL: Settings = Settings {
    steps: 20,
    effort: 0.1,
    force_limit: 1.0,
    speed_limit: None,
    counts_rest: true,
    mass: 1.0,
};
/// Force costs next to nothing, so both push as hard as they can.
const EAGER: Settings = Settings {
    effort: 0.01,
    ..USUAL
};
/// Force is expensive, so that a short plan has no reason to push.
const GENTLE: Settings = Settings {
    effort: 1.0,
    ..USUAL
};
const SHORT: Settings = Settings {
    steps: 3,
    counts_rest: false,
    ..GENTLE
};

/// All lessons, in the order to go through them.
pub const LESSONS: [Lesson; 5] = [
    Lesson {
        name: "1. Plan, act, repeat",
        text: "Press Step a few times. The MPC (blue) works out the best forces for the next 20 steps and \
               where they lead: the dashed lines. Then it does only the first one, the filled bar. It looks \
               where the brick is now, and plans again.\n\n\
               The faint lines are old plans. They lie on top of each other as long as nothing unexpected \
               happens. Give it a shove, and see how the next plan starts from where the brick really is.",
        variants: &[("Start again", USUAL)],
        runs: false,
    },
    Lesson {
        name: "2. Brake in time",
        text: "Both want the same, and both have at most 1 N. But the LQR (orange) does not know about that \
               limit. It is simply cut off, so it brakes too late and slides 1.6 m too far.\n\n\
               The MPC knows that braking takes as long as speeding up. Its plan turns around half way.\n\n\
               With a strong motor and expensive force, the limit is never in the way. Then both do the same.",
        variants: &[
            ("Weak motor", EAGER),
            (
                "Strong motor",
                Settings {
                    force_limit: 5.0,
                    ..GENTLE
                },
            ),
        ],
        runs: true,
    },
    Lesson {
        name: "3. Keep a speed limit",
        text: "Now the brick must not be faster than 0.8 m/s. That is one more line in the problem that the \
               MPC solves. It speeds up to the limit, stays right there, and brakes at the end.\n\n\
               A gain cannot be told such a thing. The LQR does what it always does, and goes up to 2.3 m/s.",
        variants: &[
            (
                "0.8 m/s",
                Settings {
                    speed_limit: Some(0.8),
                    ..EAGER
                },
            ),
            ("No limit", EAGER),
        ],
        runs: true,
    },
    Lesson {
        name: "4. Look far enough ahead",
        text: "With 3 steps, it sees only 0.6 s. Nothing it does now moves the brick much until then, so it \
               pushes too little, and it brakes too late. It slides 2.5 m too far, then swings back, and is \
               still swinging half a minute later.\n\n\
               There are two ways out. Look further: 20 steps are enough here. Or keep the 3 steps, and add \
               what an LQR would pay from the end of the plan on. Then the end knows what comes after it.",
        variants: &[
            ("3 steps", SHORT),
            ("20 steps", Settings { steps: 20, ..SHORT }),
            (
                "3 steps + the rest",
                Settings {
                    counts_rest: true,
                    ..SHORT
                },
            ),
        ],
        runs: true,
    },
    Lesson {
        name: "5. Believe a wrong model",
        text: "The MPC believes that the brick weighs 1 kg. It weighs 2 kg, so a force does half as much. \
               Every plan promises to stop at the target, and the faint lines fan out because none of them \
               comes true. It slides 1.2 m too far.\n\n\
               Planning again still brings it there in the end. And some caution helps more: with at most \
               0.8 m/s, it goes only 0.2 m too far.",
        variants: &[
            ("2 kg", Settings { mass: 2.0, ..USUAL }),
            ("1 kg", USUAL),
            (
                "2 kg, 0.8 m/s",
                Settings {
                    mass: 2.0,
                    speed_limit: Some(0.8),
                    ..USUAL
                },
            ),
        ],
        runs: true,
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{Brick, Simulation};

    /// Both bricks after 20 s.
    fn after(lesson: usize, variant: usize) -> (Brick, Brick) {
        let mut sim = Simulation::new(LESSONS[lesson].variants[variant].1, TARGET).unwrap();
        for _ in 0..100 {
            sim.advance();
        }
        (sim.planned().clone(), sim.reacting().clone())
    }

    /// The same number with one digit after the point.
    fn rounds_to(x: f64, text: &str) -> bool {
        format!("{x:.1}") == text
    }

    #[test]
    fn the_lqr_slides_too_far_and_the_mpc_brakes_in_time() {
        let (planned, reacting) = after(1, 0);
        assert!(
            rounds_to(reacting.overshoot, "1.6"),
            "{}",
            reacting.overshoot
        );
        assert!(planned.overshoot < 0.15, "{}", planned.overshoot);
        // It turns around half way.
        let turn = planned.forces.iter().position(|f| *f < 0.0).unwrap();
        assert!((planned.states[turn].x - TARGET / 2.0).abs() < 0.3);
    }

    #[test]
    fn a_strong_motor_makes_both_the_same() {
        let (planned, reacting) = after(1, 1);
        assert!((planned.overshoot - reacting.overshoot).abs() < 0.01);
        assert!((planned.cost - reacting.cost).abs() < 0.01);
    }

    #[test]
    fn only_the_mpc_keeps_the_speed_limit() {
        let (planned, reacting) = after(2, 0);
        assert!(planned.top_speed < 0.801, "{}", planned.top_speed);
        assert!(
            rounds_to(reacting.top_speed, "2.3"),
            "{}",
            reacting.top_speed
        );
    }

    #[test]
    fn a_short_plan_fails_and_both_ways_out_work() {
        let (short, _) = after(3, 0);
        assert!(rounds_to(short.overshoot, "2.5"), "{}", short.overshoot);
        // It still swings after half a minute.
        let mut sim = Simulation::new(LESSONS[3].variants[0].1, TARGET).unwrap();
        for _ in 0..150 {
            sim.advance();
        }
        let last = &sim.planned().states[110..];
        assert!(last.iter().any(|x| x.x > TARGET + 0.5));
        assert!(last.iter().any(|x| x.x < TARGET - 0.5));
        for variant in [1, 2] {
            let (planned, _) = after(3, variant);
            assert!(planned.overshoot < 0.2, "{variant}: {}", planned.overshoot);
            assert!((planned.state().x - TARGET).abs() < 0.02, "{variant}");
        }
    }

    #[test]
    fn a_wrong_model_costs_something_but_it_gets_there() {
        let (heavy, _) = after(4, 0);
        assert!(rounds_to(heavy.overshoot, "1.2"), "{}", heavy.overshoot);
        assert!(
            (heavy.state().x - TARGET).abs() < 0.1,
            "{}",
            heavy.state().x
        );
        assert!(after(4, 1).0.overshoot < 0.15);
        let (careful, _) = after(4, 2);
        assert!(rounds_to(careful.overshoot, "0.2"), "{}", careful.overshoot);
    }
}
