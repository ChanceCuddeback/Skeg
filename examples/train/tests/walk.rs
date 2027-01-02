//! Robots in `MuJoCo`. These need Python with `mujoco` and `mujoco-warp`, so they only run if somebody asks for them:
//!
//! ```text
//! cargo test --release -p skeg-train --test walk -- --ignored
//! ```
use skeg_train::{Batch, Engine, Ground, Kind, Machine, Moved, Mujoco, Walk, Worlds};

/// Many of them, each in another world, move their legs for a second.
fn moves(engine: &Engine) -> Vec<Moved> {
    moves_from(engine, None, [0.0; 2])
}

/// The same, on this ground and from there.
fn moves_from(engine: &Engine, ground: Option<&Ground>, [x, y]: [f32; 2]) -> Vec<Moved> {
    const COUNT: usize = 16;
    let varies = r#"{"friction": [0.4, 1.2], "mass": [0.9, 1.1], "load": [0.0, 2.0], "rubs": [0.5, 2.0], "strong": [0.9, 1.1], "hard": [0.006, 0.02]}"#;
    let mut robots = Mujoco::new("go2", COUNT, engine, varies, ground, 5).unwrap();
    let machine = robots.machine().clone();
    let all: Vec<usize> = (0..COUNT).collect();
    let mut stands = machine.stands.clone();
    (stands[0], stands[1]) = (x, y);
    if ground.is_some() {
        stands[2] += 0.06;
    }
    let places = stands.repeat(COUNT);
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
                .put(&[3], &stands, &vec![0.0; machine.speeds])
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
    let mut worlds = Walk::new("go2", 32, &Engine::Cores, None, 1).unwrap();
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

#[test]
#[ignore = "needs Python with mujoco"]
fn a_robot_with_two_legs_has_a_clock_and_feels_its_soles() {
    const COUNT: usize = 8;
    let mut worlds = Walk::new("g1", COUNT, &Engine::Cores, None, 1).unwrap();
    // It moves its legs, shoulders and elbows, and not its waist and wrists.
    assert_eq!((worlds.does(), worlds.machine().motors), (18, 29));
    worlds.tell([0.0; 3]);
    let [mut seen, _] = worlds.start().unwrap();
    let (sees, mut out) = (worlds.sees(), Batch::default());
    let still = vec![0.0; COUNT * 18];
    let mut pushes = 0.0;
    for _ in 0..20 {
        worlds.step(&still, &mut out).unwrap();
        pushes += worlds
            .moved()
            .feet
            .iter()
            .enumerate()
            .filter(|(k, _)| k % 20 < 8)
            .map(|(_, push)| push)
            .sum::<f32>();
        for (now, before) in out.seen.chunks(sees).zip(seen.chunks(sees)) {
            let [now, before] = [now, before].map(|seen| seen[sees - 1].atan2(seen[sees - 2]));
            // 0.02 s of a beat of 0.8 s.
            let on = (before - now).rem_euclid(core::f32::consts::TAU);
            assert!((on - core::f32::consts::TAU / 40.0).abs() < 1e-3, "{on}");
        }
        seen.clone_from(&out.seen);
    }
    assert!(out.ended.iter().all(|ended| !ended));
    let Machine { feet, feels, .. } = *worlds.machine();
    assert_eq!((feet, feels), (8, 8 + 2 * 6));
    // It stands on both feet, with its weight of 35.8 kg on them, and up to 10 % more or less.
    let push = pushes / (20 * COUNT) as f32;
    assert!((280.0..420.0).contains(&push), "{push}");
    let moved = worlds.moved();
    let places = moved.places.chunks(worlds.machine().places);
    for (all, place) in moved.feet.chunks(feels).zip(places) {
        let [left, right] = [&all[8..14], &all[14..]];
        // The left one is on its left, wherever it looks. Both are on the ground, and do not slip away.
        let turned = 2.0 * place[6].atan2(place[3]);
        let apart = (left[1] - right[1]) * turned.cos() - (left[0] - right[0]) * turned.sin();
        assert!((0.2..0.3).contains(&apart), "{apart}");
        for sole in [left, right] {
            assert!(sole[2].abs() < 0.02, "{sole:?}");
            assert!(sole[3..].iter().all(|v| v.abs() < 0.5), "{sole:?}");
        }
    }
}

#[test]
#[ignore = "needs Python with mujoco"]
fn it_lifts_the_foot_that_should_swing() {
    const COUNT: usize = 64;
    let mut worlds = Walk::new("g1", COUNT, &Engine::Cores, None, 2).unwrap();
    worlds.tell([0.5, 0.0, 0.0]);
    worlds.start().unwrap();
    let (sees, mut out) = (worlds.sees(), Batch::default());
    let nothing = vec![0.0; COUNT * 18];
    let mut lifted = [Vec::new(), Vec::new()];
    for time in 0..25 {
        worlds.step(&nothing, &mut out).unwrap();
        for (seen, feet) in out.seen.chunks(sees).zip(worlds.moved().feet.chunks(20)) {
            let beat = seen[sees - 2].atan2(seen[sees - 1]) / core::f32::consts::TAU;
            // In the middle of the swing of the left foot, and half a beat later, in that of the right one. Some began there, and their legs need a moment.
            for (k, middle) in [0.775, 0.275].into_iter().enumerate() {
                if time > 7 && (beat.rem_euclid(1.0) - middle).abs() < 0.05 {
                    lifted[k].push(feet[8 + 6 * k + 2] - feet[8 + 6 * (1 - k) + 2]);
                }
            }
        }
    }
    for lifted in lifted {
        let high = lifted.iter().sum::<f32>() / lifted.len() as f32;
        assert!(lifted.len() > 20 && high > 0.01, "{high}");
    }
}

#[test]
#[ignore = "needs Python with mujoco"]
fn the_teacher_knows_the_ground_as_it_is() {
    const COUNT: usize = 64;
    let ground = Ground::course(1.0, 3);
    let mut worlds = Walk::new("g1", COUNT, &Engine::Cores, Some(ground.clone()), 3).unwrap();
    // They fall down, and wherever a sole lies still on the ground then, the ground must be.
    worlds.tell([0.0; 3]);
    worlds.start().unwrap();
    let (nothing, mut out) = (vec![0.0; COUNT * worlds.does()], Batch::default());
    let (mut off, mut rough) = (Vec::new(), 0);
    for time in 0..25 {
        worlds.step(&nothing, &mut out).unwrap();
        // The last 18 numbers that the teacher knows are heights, and the eighth of them is right below the robot.
        let all = out.known.chunks(worlds.knows());
        for (known, place) in all.zip(worlds.moved().places.chunks(36)) {
            let below = ground.at([place[0], place[1]]) - place[2] + worlds.machine().stands[2];
            let looks = &known[worlds.knows() - 18..];
            assert!((looks[7] - below).abs() < 1e-5, "{looks:?} {below}");
        }
        for all in worlds.moved().feet.chunks(20) {
            for (push, sole) in [(&all[..4], &all[8..14]), (&all[4..8], &all[14..])] {
                // All four corners touch.
                if time > 15 && push.iter().all(|push| *push > 1.0) {
                    let high = ground.at([sole[0], sole[1]]);
                    rough += usize::from(high.abs() > 0.01);
                    off.push((sole[2] - high).abs());
                }
            }
        }
    }
    assert!(off.len() > 200 && rough > 50, "{} {rough}", off.len());
    let usual = off.iter().sum::<f32>() / off.len() as f32;
    assert!(usual < 0.01, "{usual}");
}

#[test]
#[ignore = "needs Python with mujoco"]
fn who_falls_gets_easier_ground() {
    let mut worlds = Walk::new("g1", 64, &Engine::Cores, Some(Ground::course(1.0, 1)), 1).unwrap();
    worlds.start().unwrap();
    let before = worlds.grade();
    let (nothing, mut out) = (vec![0.0; 64 * worlds.does()], Batch::default());
    for _ in 0..150 {
        worlds.step(&nothing, &mut out).unwrap();
    }
    let after = worlds.grade();
    assert!(before > 0.5 && after < 0.5 * before, "{before} {after}");
}

#[test]
#[ignore = "needs Python with mujoco-warp"]
fn both_engines_have_the_same_rough_ground() {
    let ground = Ground::only(Kind::Bumps, 1.0, 1);
    let [x, y] = ground.middle([3, 3]);
    let on = |engine: &Engine| moves_from(engine, Some(&ground), [x, y]);
    let (cores, warp) = (on(&Engine::Cores), on(&Engine::Warp("cpu".into())));
    // How high each of them is after half a second. Level ground below them would be centimetres off.
    let highs = |found: &[Moved]| -> Vec<f32> {
        found[24].places.chunks(19).map(|place| place[2]).collect()
    };
    let mut off: Vec<f32> = highs(&cores)
        .iter()
        .zip(highs(&warp))
        .map(|(a, b)| (a - b).abs())
        .collect();
    off.sort_by(f32::total_cmp);
    // Most are in the same place. Where a foot pushes the edge between two triangles of the map, the engines do not do quite the same, and while the legs kick around, that grows for some.
    assert!(off[8] < 2e-3 && off[15] < 0.03, "{off:?}");
}

#[test]
#[ignore = "needs Python with mujoco"]
fn its_arms_swing_against_its_legs() {
    const COUNT: usize = 64;
    let mut worlds = Walk::new("g1", COUNT, &Engine::Cores, None, 2).unwrap();
    worlds.tell([1.0, 0.0, 0.0]);
    worlds.start().unwrap();
    let (sees, mut out) = (worlds.sees(), Batch::default());
    let nothing = vec![0.0; COUNT * worlds.does()];
    let mut swings = [Vec::new(), Vec::new()];
    for time in 0..30 {
        worlds.step(&nothing, &mut out).unwrap();
        for (seen, place) in out.seen.chunks(sees).zip(worlds.moved().places.chunks(36)) {
            let beat = seen[sees - 2].atan2(seen[sees - 1]) / core::f32::consts::TAU;
            // When the left foot comes down ahead, the left arm is behind and the right one ahead. Half a beat later, it is the other way round. Arms need a moment to get there.
            for (k, comes) in [0.05, 0.55].into_iter().enumerate() {
                if time > 10 && (beat.rem_euclid(1.0) - comes).abs() < 0.05 {
                    // Shoulders turn to the back.
                    swings[k].push(place[7 + 15] - place[7 + 22]);
                }
            }
        }
    }
    let [left, right] = swings.map(|all| all.iter().sum::<f32>() / all.len() as f32);
    assert!(left > 0.2 && right < -0.2, "{left} {right}");
}

#[test]
#[ignore = "needs Python with mujoco"]
fn who_sees_stones_lifts_its_feet_higher() {
    // How far the knees bend at most while it marches, without all that it learned. It falls after a while, but until then it sees something.
    let bends = |kind, hard, shut| {
        let ground = Ground::only(kind, hard, 1);
        let worlds = Walk::new("g1", 32, &Engine::Cores, Some(ground), 1).unwrap();
        let mut worlds = worlds.with_lidar().unwrap();
        if shut {
            worlds.shut_eyes();
        }
        worlds.tell([0.5, 0.0, 0.0]);
        worlds.start().unwrap();
        let (nothing, mut out) = (vec![0.0; 32 * worlds.does()], Batch::default());
        let mut most = [0.0_f32; 32];
        for _ in 0..40 {
            worlds.step(&nothing, &mut out).unwrap();
            for (most, place) in most.iter_mut().zip(worlds.moved().places.chunks(36)) {
                *most = most.max(place[7 + 3]).max(place[7 + 9]);
            }
        }
        most.iter().sum::<f32>() / 32.0
    };
    let (level, stones) = (
        bends(Kind::Stones, 0.0, false),
        bends(Kind::Stones, 1.0, false),
    );
    let shut = bends(Kind::Stones, 1.0, true);
    assert!(
        stones > level + 0.05 && stones > shut + 0.05,
        "{level} {stones} {shut}"
    );
}

#[test]
#[ignore = "needs Python with mujoco"]
fn a_heavy_robot_comes_down_on_all_fours() {
    const COUNT: usize = 64;
    let ground = Ground::course(1.0, 1);
    let mut worlds = Walk::new("anymal", COUNT, &Engine::Cores, Some(ground), 1).unwrap();
    worlds.tell([0.0; 3]);
    worlds.start().unwrap();
    let (nothing, mut out) = (vec![0.0; COUNT * worlds.does()], Batch::default());
    let (mut push, mut count, mut good) = (0.0, 0.0, 0.0);
    // Later, its knees give way with such a load on it: they are soft, and it has to learn to hold itself.
    for time in 0..14 {
        worlds.step(&nothing, &mut out).unwrap();
        assert!(out.ended.iter().all(|ended| !ended), "one fell");
        if time >= 5 {
            push += worlds.moved().feet.iter().sum::<f32>();
            good += out.rewards.iter().sum::<f32>();
            count += COUNT as f32;
        }
    }
    // While its legs catch it, they push harder than 57 kg and up to 8 kg on its back.
    let push = push / count;
    assert!((500.0..1200.0).contains(&push), "{push}");
    // Even then, something is left of the 2.25 for each second that there are for who does what it was told. What its motors do must not eat all of it up, as it did before effort counted compared with how strong a robot is.
    let good = good / count / worlds.machine().step;
    assert!(good > 0.1, "{good}");
}

#[test]
#[ignore = "needs Python with mujoco-warp"]
fn motors_get_weaker_the_faster_they_turn() {
    // In both engines, somebody asks all joints of an ANYmal in the air to turn as far as possible. Without the limits of its motors, its shins would be at 72 rad/s at once. With them, they only go beyond 8.5 rad/s because they are so light that one step of the simulation is enough for that.
    for engine in [Engine::Cores, Engine::Warp("cpu".into())] {
        let mut robots = Mujoco::new("anymal", 2, &engine, "{}", None, 1).unwrap();
        let machine = robots.machine().clone();
        assert_eq!(machine.fastest, [8.5; 12]);
        let mut place = machine.stands.clone();
        place[2] = 3.0;
        let still = vec![0.0; 2 * machine.speeds];
        robots.put(&[0, 1], &place.repeat(2), &still).unwrap();
        let goals: Vec<f32> = (0..24)
            .map(|i| machine.stands[7 + i % 12] + if i % 3 == 2 { 3.0 } else { 0.0 })
            .collect();
        let (mut moved, mut most) = (Moved::default(), 0.0_f32);
        for _ in 0..10 {
            robots.step(&goals, &mut moved).unwrap();
            let knees = moved.speeds.chunks(18).flat_map(|row| &row[6..]);
            most = knees
                .skip(2)
                .step_by(3)
                .fold(most, |most, x| most.max(x.abs()));
        }
        assert!((8.5..18.0).contains(&most), "{engine:?}: {most}");
    }
}
