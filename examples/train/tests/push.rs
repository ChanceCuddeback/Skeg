//! Does it learn what it should? For a mass on ice, the best answer is known.
use skeg_train::{BadPolicy, Batch, Policy, Ppo, Push, Settings, Worlds, advantages, device};

/// How hard to push for each m away and each m/s, if the cost of later steps counts less and less. (Discounted Riccati equation, solved by going back in time.)
fn best(later: f64) -> [f64; 2] {
    let h = f64::from(Push::STEP);
    let [a, b, c] = Push::COSTS.map(f64::from);
    // The cost that is still to come: p00 x² + 2 p01 x v + p11 v².
    let [mut p00, mut p01, mut p11] = [0.0_f64; 3];
    let mut gains = [0.0; 2];
    for _ in 0..20_000 {
        let hard = c + later * h * h * p11;
        gains = [later * h * p01, later * h * (h * p01 + p11)].map(|x| x / hard);
        let [k0, k1] = gains;
        // What a step does: x + h v, v − h (k0 x + k1 v).
        let [m10, m11] = [-h * k0, 1.0 - h * k1];
        let q00 = a + c * k0 * k0 + later * (p00 + 2.0 * p01 * m10 + p11 * m10 * m10);
        let q01 = c * k0 * k1 + later * (p00 * h + p01 * (m11 + h * m10) + p11 * m10 * m11);
        let q11 = b + c * k1 * k1 + later * (p00 * h * h + 2.0 * p01 * h * m11 + p11 * m11 * m11);
        [p00, p01, p11] = [q00, q01, q11];
    }
    gains
}

/// What it costs to come to rest from some places, if the later steps count less.
fn costs(mut force: impl FnMut([f32; 2]) -> f32, later: f32) -> f32 {
    let mut sum = 0.0;
    for start in [
        [1.0, 0.0],
        [-0.5, 1.0],
        [0.5, 0.5],
        [0.0, -1.0],
        [-1.0, -1.0],
    ] {
        let (mut state, mut counts) = (start, 1.0);
        for _ in 0..Push::LONG {
            let force = force(state);
            sum += counts * Push::cost(state, force);
            state = Push::next(state, force);
            counts *= later;
        }
    }
    sum
}

#[test]
fn it_learns_to_push_nearly_as_well_as_anybody_can() {
    let settings = Settings {
        hidden: vec![32, 32],
        later: 0.97,
        curious: 0.0,
        change: 0.003,
        tries: 0.5,
        ..Settings::default()
    };
    let later = settings.later;
    let [k0, k1] = best(f64::from(later)).map(|x| x as f32);
    let perfect = costs(|[x, v]| -k0 * x - k1 * v, later);
    // No other numbers do better, so this is really the best.
    for (a, b) in [(1.1, 1.0), (0.9, 1.0), (1.0, 1.1), (1.0, 0.9)] {
        assert!(costs(|[x, v]| -a * k0 * x - b * k1 * v, later) > perfect);
    }
    let lazy = costs(|_| 0.0, later);

    let mut worlds = Push::new(256, 1);
    let mut ppo = Ppo::new(settings, worlds.sees(), worlds.does(), &device());
    let mut learned = f32::INFINITY;
    for round in 0..200 {
        let report = ppo.learn(&mut worlds).unwrap();
        if round % 25 == 24 {
            let policy = ppo.policy();
            learned = costs(|state| policy.does(&state)[0], later);
            println!("{round}: {learned:.2}, best {perfect:.2}, lazy {lazy:.2}, {report:?}");
        }
    }
    assert!(learned < 1.03 * perfect, "{learned} {perfect}");
    assert!(learned > 0.999 * perfect, "{learned} {perfect}");
}

#[test]
fn a_step_is_as_good_as_all_that_came_of_it() {
    // One world, three steps, and it ends after the last one. With λ = 1, this is what really came out minus what it expected.
    let (rewards, expected) = ([1.0, 2.0, 3.0], [0.5, 0.25, 0.125]);
    let after = [0.25, 0.125, 9.0];
    let ends = [false, false, true];
    let all = advantages((&rewards, &expected, &after), (&ends, &ends), 1, (0.5, 1.0));
    assert_eq!(all, [1.0 + 1.0 + 0.75 - 0.5, 2.0 + 1.5 - 0.25, 3.0 - 0.125]);
    // With λ = 0, only the next step counts, and then its own guess.
    let next = advantages((&rewards, &expected, &after), (&ends, &ends), 1, (0.5, 0.0));
    assert_eq!(next, [1.0 + 0.125 - 0.5, 2.0 + 0.0625 - 0.25, 3.0 - 0.125]);
}

#[test]
fn who_runs_out_of_time_has_not_failed() {
    // Two worlds, two steps. In the first one, the time is up after the first step, and in the second one, it failed.
    let (rewards, expected, after) = ([1.0; 4], [0.0; 4], [10.0; 4]);
    let (ended, over) = ([false, true, false, false], [true, true, false, false]);
    let better = advantages(
        (&rewards, &expected, &after),
        (&ended, &over),
        2,
        (0.5, 1.0),
    );
    assert_eq!(better, [6.0, 1.0, 6.0, 6.0]);
}

#[test]
fn masses_start_again_by_themselves() {
    let mut worlds = Push::new(8, 3);
    let mut out = Batch::default();
    worlds.start().unwrap();
    let mut cuts = 0;
    for _ in 0..Push::LONG {
        worlds.step(&[0.0; 8], &mut out).unwrap();
        for i in 0..8 {
            let same = out.seen[2 * i..2 * i + 2] == out.last[2 * i..2 * i + 2];
            assert_eq!(same, !out.cut[i]);
            cuts += usize::from(out.cut[i]);
        }
    }
    // Each of them exactly once.
    assert_eq!(cuts, 8);
}

#[test]
fn what_it_learned_survives_a_file() {
    let settings = Settings {
        hidden: vec![16, 8],
        ..Settings::default()
    };
    let new = || Ppo::new(settings.clone(), 2, 1, &device());
    let mut worlds = Push::new(64, 1);
    let mut ppo = new();
    for _ in 0..3 {
        ppo.learn(&mut worlds).unwrap();
    }
    let folder = std::env::temp_dir().join(format!("skeg-train-{}", std::process::id()));
    ppo.save(&folder).unwrap();
    let policy = Policy::load(folder.join("policy.txt")).unwrap();
    assert_eq!(policy, ppo.policy());
    let again = new().load(&folder).unwrap();
    assert_eq!(policy, again.policy());
    assert_ne!(policy, new().policy());
    // Half of a file is no policy, and neither is one with a word in it.
    let text = std::fs::read_to_string(folder.join("policy.txt")).unwrap();
    let half = &text[..text.rfind(' ').unwrap()];
    std::fs::write(folder.join("half.txt"), half).unwrap();
    std::fs::write(folder.join("word.txt"), text.replacen('1', "x", 1)).unwrap();
    assert!(matches!(
        Policy::load(folder.join("half.txt")),
        Err(BadPolicy::Shape)
    ));
    assert!(matches!(
        Policy::load(folder.join("word.txt")),
        Err(BadPolicy::Number(_))
    ));
    assert!(matches!(
        Policy::load(folder.join("none.txt")),
        Err(BadPolicy::File(_))
    ));
    std::fs::remove_dir_all(folder).unwrap();
}
