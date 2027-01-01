//! Robots in `MuJoCo`. These need Python with `mujoco` and `mujoco-warp`, so they only run if somebody asks for them:
//!
//! ```text
//! cargo test --release -p skeg-train --test walk -- --ignored
//! ```
use skeg_train::{Batch, Engine, Moved, Mujoco, Walk, Worlds};

/// Many of them, each in another world, move their legs for a second.
fn moves(engine: &Engine) -> Vec<Moved> {
    const COUNT: usize = 16;
    let varies = r#"{"friction": [0.4, 1.2], "mass": [0.9, 1.1], "load": [0.0, 2.0], "rubs": [0.5, 2.0], "strong": [0.9, 1.1], "hard": [0.006, 0.02]}"#;
    let mut robots = Mujoco::new("go2", COUNT, engine, varies, 5).unwrap();
    let machine = robots.machine().clone();
    let all: Vec<usize> = (0..COUNT).collect();
    let places = machine.stands.repeat(COUNT);
    robots
        .put(&all, &places, &vec![0.0; COUNT * machine.speeds])
        .unwrap();
    let mut found = Vec::new();
    for k in 0..50_u8 {
        let goals: Vec<f32> = (0..COUNT * machine.motors)
            .map(|i| {
                let wave = (0.3 * f32::from(k) + i as f32).sin();
                machine.stands[7 + i % machine.motors] + 0.2 * wave
            })
            .collect();
        if k == 25 {
            // And one of them starts again in the middle of it.
            robots
                .put(&[3], &machine.stands, &vec![0.0; machine.speeds])
                .unwrap();
        }
        let mut moved = Moved::default();
        robots.step(&goals, &mut moved).unwrap();
        found.push(moved);
    }
    found
}

#[test]
#[ignore = "needs Python with mujoco-warp"]
fn both_engines_move_robots_in_the_same_way() {
    let (cores, warp) = (moves(&Engine::Cores), moves(&Engine::Warp("cpu".into())));
    for (a, b) in cores.iter().zip(&warp) {
        let most = a
            .places
            .iter()
            .zip(&b.places)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(most < 1e-3, "{most}");
    }
    // They did move, and not all in the same way.
    let last = &cores[49].places;
    assert!((last[0] - cores[0].places[0]).abs() > 1e-3);
    assert!((last[2] - last[19 + 2]).abs() > 1e-5);
    // All feet together carry about the weight of the robot, and up to 2 kg more.
    let push: f32 = cores
        .iter()
        .map(|moved| moved.feet[..4].iter().sum::<f32>())
        .sum::<f32>()
        / 50.0;
    assert!((110.0..190.0).contains(&push), "{push}");
}

#[test]
#[ignore = "needs Python with mujoco"]
fn who_falls_starts_again() {
    let mut worlds = Walk::new("go2", 32, &Engine::Cores, 1).unwrap();
    let [seen, known] = worlds.start().unwrap();
    assert_eq!(
        [seen.len(), known.len()],
        [32 * worlds.sees(), 32 * worlds.knows()]
    );
    let mut out = Batch::default();
    // With its legs pulled up like that, nobody stands for long.
    let pulled = [0.0, 6.0, -4.0].repeat(4 * 32);
    let mut fell = 0;
    for _ in 0..100 {
        worlds.step(&pulled, &mut out).unwrap();
        for i in 0..32 {
            if out.ended[i] {
                fell += 1;
                assert!(out.rewards[i] == 0.0 && !out.cut[i]);
                // It stands at its height again, and did nothing yet.
                let high = out.known[i * worlds.knows() + worlds.sees() + 3];
                assert!(
                    (high - worlds.machine().stands[2] - 0.02).abs() < 1e-4,
                    "{high}"
                );
                let did = &out.seen[i * worlds.sees() + 33..][..12];
                assert!(did.iter().all(|x| *x == 0.0));
            }
        }
        assert!(
            out.rewards
                .iter()
                .all(|reward| (0.0..0.06).contains(reward))
        );
    }
    assert!(fell >= 32, "{fell}");
}
