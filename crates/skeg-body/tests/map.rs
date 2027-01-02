//! The map of the ground against numpy and scipy, and on grounds whose answer is known exactly.

#[allow(dead_code, reason = "this needs only a part")]
mod common;

use common::Answers;
use skeg::nalgebra::{Vector2, Vector3};
use skeg_body::{HeightMap, Look, Spot, Terrain, Unknown};

const CASES: usize = 24;
const LOOK: Look<f64> = Look {
    cell: 0.04,
    foot: 0.1,
    rough: 0.02,
    steep: 0.3,
    wander: [0.01, 0.0],
    unsure: 0.05,
};
const ORIGIN: Vector2<f64> = Vector2::new(0.0, 0.0);

fn read() -> Answers {
    Answers::read(include_str!("reference/map.txt"))
}

/// Everything around the middle, seen exactly.
fn seen<const W: usize>(look: Look<f64>, ground: impl Fn(f64, f64) -> f64) -> HeightMap<f64, W> {
    let mut map = HeightMap::new(look);
    look_at(&mut map, ORIGIN, ground);
    map
}

fn look_at<const W: usize>(
    map: &mut HeightMap<f64, W>,
    from: Vector2<f64>,
    ground: impl Fn(f64, f64) -> f64,
) {
    let cell = map.look().cell;
    let middle = from.map(|x| (x / cell).floor());
    for (i, j) in (0..W * W).map(|k| (k / W, k % W)) {
        let [x, y] = [(i, middle.x), (j, middle.y)]
            .map(|(i, middle)| (middle + i as f64 - (W / 2) as f64 + 0.5) * cell);
        for _ in 0..2 {
            assert!(map.see(&Vector3::new(x, y, ground(x, y)), 0.001));
        }
    }
}

#[test]
fn many_readings_count_as_in_least_squares() {
    let answers = read();
    for case in 0..CASES {
        let all = |name: &str| answers.case(&format!("fusion.{name}"), case, CASES);
        let mut map = HeightMap::<f64, 8>::new(LOOK);
        // It does not believe the first one before somebody repeats it.
        assert!(map.see(&Vector3::new(0.01, 0.01, all("seen")[0]), all("noises")[0]));
        assert_eq!(map.height(&ORIGIN), None);
        for (i, (height, noise)) in all("seen").iter().zip(all("noises")).enumerate() {
            if i > 0 {
                assert!(map.go(&ORIGIN, all("waits")[i]));
            }
            assert!(map.see(&Vector3::new(0.01, 0.01, *height), *noise));
        }
        let (height, sigma) = map.height(&ORIGIN).unwrap();
        assert!((height - all("height")[0]).abs() < 1e-9);
        assert!((sigma - all("sigma")[0]).abs() < 1e-9);
    }
}

#[test]
fn a_foot_corrects_all_cells_as_in_a_normal_distribution() {
    let answers = read();
    for case in 0..CASES {
        let all = |name: &str| answers.case(&format!("feet.{name}"), case, CASES);
        let place = |i: usize| Vector2::new(0.01 + 0.04 * i as f64, -0.03);
        let mut map = HeightMap::<f64, 16>::new(LOOK);
        for (i, (height, wait)) in all("heights").iter().zip(all("waits")).enumerate() {
            for _ in 0..2 {
                assert!(map.see(&place(i).push(*height), 1e-6));
            }
            assert!(map.go(&ORIGIN, *wait));
        }
        let below = all("below")[0] as usize;
        assert!(map.feel(&[place(below).push(all("felt")[0])], 0.005));
        for (i, (after, its)) in all("after").iter().zip(all("sigmas")).enumerate() {
            let (height, sigma) = map.height(&place(i)).unwrap();
            assert!((height - after).abs() < 1e-7, "{height} and not {after}");
            assert!((sigma - its).abs() < 1e-7, "{sigma} and not {its}");
        }
    }
}

#[test]
fn patches_are_as_scipy_finds_them() {
    let answers = read();
    for case in 0..CASES {
        let all = |name: &str| answers.case(&format!("patch.{name}"), case, CASES);
        let (heights, noises) = (all("heights"), all("noises"));
        let look = Look {
            wander: [0.0; 2],
            ..LOOK
        };
        let mut map = HeightMap::<f64, 16>::new(look);
        for k in (0..256).filter(|k| noises[*k] > 0.0) {
            let [x, y] = [k / 16, k % 16].map(|i| (i as f64 - 7.5) * look.cell);
            for _ in 0..2 {
                assert!(map.see(&Vector3::new(x, y, heights[k]), noises[k]));
            }
        }
        let place = Vector2::from_column_slice(all("places"));
        let found = all("found");
        match map.spot(&place) {
            Some(Spot { height, up }) => {
                assert!((height - found[0]).abs() < 1e-8, "case {case}");
                let its = Vector3::from_column_slice(&found[1..]);
                assert!((up - its).norm() < 1e-8, "case {case}: {up} and not {its}");
            }
            None => assert!(found[3] == 0.0, "case {case}"),
        }
        let safe = Vector2::from_column_slice(all("safe"));
        match map.safe(&place, 0.2) {
            Some(place) => assert!((place - safe).norm() < 1e-9, "case {case}"),
            None => assert!(safe.x > 90.0, "case {case}"),
        }
    }
}

fn plane(x: f64, y: f64) -> f64 {
    0.3 + 0.1 * x - 0.2 * y
}

/// 10 cm up at 0.2 m, as at a stair.
fn step(x: f64, _: f64) -> f64 {
    if x > 0.2 { 0.1 } else { 0.0 }
}

#[test]
fn a_plane_is_exact_everywhere() {
    let map = seen::<32>(LOOK, plane);
    for place in [ORIGIN, Vector2::new(0.313, -0.207), Vector2::new(-0.5, 0.5)] {
        let Spot { height, up } = map.spot(&place).unwrap();
        assert!((height - plane(place.x, place.y)).abs() < 1e-12);
        let its = Vector3::new(-0.1, 0.2, 1.0).normalize();
        assert!((up - its).norm() < 1e-12);
        assert_eq!(map.safe(&place, 0.0), Some(place));
    }
    // It ends at 0.64 m, and a foot needs 0.1 m around it. A bit less if a quarter is unknown.
    assert_eq!(map.spot(&Vector2::new(0.68, 0.0)), None);
    assert_eq!(map.safe(&Vector2::new(2.0, 0.0), 0.5), None);
}

#[test]
fn it_is_as_good_with_small_numbers_far_away() {
    let mut map = HeightMap::<f32, 32>::new(Look {
        cell: 0.04,
        foot: 0.1,
        rough: 0.02,
        steep: 0.3,
        wander: [0.0, 0.01],
        unsure: 0.05,
    });
    let far = Vector2::new(100.0_f32, -50.0);
    assert!(map.go(&far, 0.0));
    for k in 0..1024 {
        let away = Vector2::new((k / 32) as f32 - 15.5, (k % 32) as f32 - 15.5) * 0.04;
        let place = far + away;
        for _ in 0..2 {
            assert!(map.see(&place.push(5.0 + away.x * 0.1), 0.001));
        }
    }
    let Spot { height, up } = map.spot(&far).unwrap();
    assert!((height - 5.0).abs() < 1e-4, "{height}");
    assert!((up.x + 0.0995).abs() < 1e-3, "{up}");
}

#[test]
fn a_foot_keeps_away_from_the_edge_of_a_step() {
    let look = Look {
        foot: 0.095,
        ..LOOK
    };
    let map = seen::<32>(look, step);
    assert!(map.is_good(&ORIGIN));
    assert!(map.is_good(&Vector2::new(0.4, 0.0)));
    // The cells next to the edge have their middle 2 cm from it, and count if the circle touches them.
    for (x, is_good) in [(0.1, true), (0.11, false), (0.29, false), (0.3, true)] {
        assert_eq!(map.is_good(&Vector2::new(x, 0.02)), is_good, "at {x} m");
    }
    // To the closer side of the two.
    let [before, behind] = [0.18, 0.22].map(|x| map.safe(&Vector2::new(x, 0.02), 0.2).unwrap());
    assert!((before - Vector2::new(0.1, 0.02)).norm() < 1e-9, "{before}");
    assert!((behind - Vector2::new(0.3, 0.02)).norm() < 1e-9, "{behind}");
    assert_eq!(map.safe(&Vector2::new(0.18, 0.02), 0.07), None);
}

#[test]
fn too_steep_is_not_good() {
    for (steep, is_good) in [(0.28, true), (0.32, false)] {
        let map = seen::<16>(LOOK, |_, y| y * f64::tan(steep));
        assert!(map.spot(&ORIGIN).is_some());
        assert_eq!(map.is_good(&ORIGIN), is_good);
    }
}

#[test]
fn it_goes_along_and_keeps_what_is_still_there() {
    let look = Look {
        wander: [0.0; 2],
        ..LOOK
    };
    // To all sides, by less than its width and by more, also at once.
    for to in [
        Vector2::new(0.21, 0.0),
        Vector2::new(-0.21, 0.13),
        Vector2::new(0.05, -0.33),
        Vector2::new(-0.63, -0.63),
        Vector2::new(0.65, 0.0),
        Vector2::new(3.0, -7.0),
    ] {
        let mut map = seen::<16>(look, plane);
        assert!(map.go(&to, 1.0));
        for k in 0..64 * 64 {
            let index = [k / 64, k % 64].map(|i| i - 32);
            let place = Vector2::from(index.map(|i| (f64::from(i) + 0.5) * look.cell));
            let middle = to.map(|x| (x / look.cell).floor());
            let was_there = index.iter().all(|i| (-8..8).contains(i));
            let is_there =
                (0..2).all(|axis| (-8.0..8.0).contains(&(f64::from(index[axis]) - middle[axis])));
            let height = map.height(&place).map(|(height, _)| height);
            let its = (was_there && is_there).then(|| plane(place.x, place.y));
            assert_eq!(height, its, "at {place} after it went to {to}");
        }
        // The new places are as good as the old ones.
        look_at(&mut map, to, plane);
        let height = map.spot(&to).unwrap().height;
        assert!((height - plane(to.x, to.y)).abs() < 1e-12);
    }
}

#[test]
fn it_forgets_with_time_and_with_the_way() {
    for (wander, to, seconds) in [([0.01, 0.0], 0.0, 1.0), ([0.0, 0.01], 0.01, 0.0)] {
        let mut map = seen::<16>(Look { wander, ..LOOK }, plane);
        let mut sigmas = [0.0; 26];
        let mut lost = None;
        // To and fro by 1 cm, 100 times for 1 m. So it stays in the same cell.
        let rounds = if to > 0.0 { 100 } else { 1 };
        for k in 1..27 {
            for i in 0..rounds {
                let x = if i % 2 == 0 { to } else { 0.0 };
                assert!(map.go(&Vector2::new(x, 0.0), seconds));
            }
            match map.height(&ORIGIN) {
                Some((_, sigma)) => sigmas[k - 1] = sigma,
                None => lost = lost.or(Some(k)),
            }
        }
        // It starts with 1 mm and grows by 1 cm for each s or m, with the root.
        assert!((sigmas[0] - f64::hypot(0.01, 0.001)).abs() < 2e-4);
        assert!((sigmas[15] - 0.04).abs() < 1e-3);
        assert_eq!(lost, Some(25), "after 5 cm, which is too much");
        assert_eq!(map.spot(&ORIGIN), None);
        assert!(!map.is_good(&ORIGIN));
    }
}

#[test]
fn it_still_works_after_hours() {
    let mut map = HeightMap::<f32, 16>::new(Look {
        cell: 0.04,
        foot: 0.1,
        rough: 0.02,
        steep: 0.3,
        wander: [0.01, 0.0],
        unsure: 0.05,
    });
    let place = Vector2::zeros();
    for _ in 0..100_000 {
        assert!(map.go(&place, 0.1));
        assert!(map.see(&Vector3::new(0.0, 0.0, 0.2), 0.01));
    }
    let (height, sigma) = map.height(&place).unwrap();
    assert!((height - 0.2).abs() < 1e-3, "{height}");
    // Between readings, it loses 3 mm, and a reading has 1 cm. So the variance settles where p = q / 2 + sqrt(q² / 4 + q r) after the wait.
    assert!(sigma > 1e-3 && sigma < 6e-3, "{sigma}");
    // Not seen for 1 minute, it forgets.
    for _ in 0..600 {
        assert!(map.go(&place, 0.1));
    }
    assert_eq!(map.height(&place), None);
}

#[test]
fn the_upper_side_of_an_edge_counts() {
    // Rays hit a cell with an edge above and below, in any order. 3 to 7 of 10 are above.
    for above in 3..8 {
        let (mut map, mut dice) = (HeightMap::<f64, 16>::new(LOOK), 7_u32);
        for _ in 0..100 {
            dice = dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let height = if (dice >> 16) % 10 < above { 0.1 } else { 0.0 };
            assert!(map.go(&ORIGIN, 0.02));
            assert!(map.see(&Vector3::new(0.01, 0.01, height), 0.005));
        }
        // Neither the lower side nor something in between.
        let (height, _) = map.height(&ORIGIN).unwrap();
        assert!((height - 0.1).abs() < 0.01, "{above} of 10: {height}");
    }
}

#[test]
fn one_wrong_point_changes_nothing_but_many_do() {
    // By less and by more than what counts as unknown.
    for wrong in [0.12, 0.4] {
        let mut map = seen::<16>(LOOK, |_, _| 0.0);
        let before = map.height(&ORIGIN);
        let at = |height| Vector3::new(0.01, 0.01, height);
        let height = |map: &HeightMap<f64, 16>| map.height(&ORIGIN).map(|(height, _)| height);
        // As a camera does that sees things in the air now and then: the ground stays as sure as it was.
        for k in 0..100 {
            assert!(map.see(&at(wrong), 0.005));
            assert_eq!(map.height(&ORIGIN).is_some(), before.is_some());
            assert!(map.see(&at(0.0), 0.005));
            assert!(map.height(&ORIGIN).unwrap().1 <= before.unwrap().1, "{k}");
        }
        // Two in a row that agree are right, as if somebody put a box there. Two that do not agree are not.
        assert!(map.see(&at(wrong), 0.005) && map.see(&at(wrong + 0.05), 0.005));
        assert!(height(&map).unwrap().abs() < 1e-12);
        assert!(map.see(&at(wrong + 0.05), 0.005));
        assert!((height(&map).unwrap() - wrong - 0.05).abs() < 1e-12);
        // If somebody takes it away, that takes longer, but it happens.
        for _ in 0..6 {
            assert!(map.see(&at(0.0), 0.005));
        }
        assert!((height(&map).unwrap() - wrong - 0.05).abs() < 0.01);
        for _ in 0..6 {
            assert!(map.see(&at(0.0), 0.005));
        }
        assert!(height(&map).unwrap().abs() < 0.01);
    }
}

#[test]
fn a_robot_that_drifts_still_knows_the_ground_around_its_feet() {
    // It saw a slope, walked 2 m to and fro, and now everything seems 3 cm higher than it did.
    let slope = |x: f64, _: f64| 0.1 * x;
    let look = Look {
        wander: [0.0, 0.02],
        ..LOOK
    };
    let mut map = seen::<16>(look, slope);
    for k in 0..200 {
        let x = if k % 2 == 0 { 0.01 } else { 0.0 };
        assert!(map.go(&Vector2::new(x, 0.0), 0.02));
    }
    // This cell is new, so it is right already.
    let new = Vector2::new(0.22, 0.22);
    for _ in 0..20 {
        assert!(map.see(&new.push(0.03 + slope(new.x, 0.0)), 0.004));
    }
    let foot = [(-0.05, 0.05), (0.05, 0.05), (-0.05, -0.05), (0.05, -0.05)]
        .map(|(x, y)| Vector3::new(x, y, 0.03 + slope(x, y)));
    assert!(map.feel(&foot, 0.002));
    for (x, y) in [(0.02, 0.02), (0.22, -0.22), (-0.22, 0.1), (new.x, new.y)] {
        let (height, _) = map.height(&Vector2::new(x, y)).unwrap();
        assert!((height - 0.03 - slope(x, y)).abs() < 1.5e-3, "{height}");
    }
    // Where nobody saw anything, it believes the foot at once.
    let mut other = HeightMap::<f64, 16>::new(LOOK);
    assert!(other.go(&ORIGIN, 9.0));
    assert!(other.feel(&[Vector3::new(0.0, 0.0, 0.5)], 0.002));
    let (height, sigma) = other.height(&ORIGIN).unwrap();
    assert!((height - 0.5).abs() < 1e-12 && (sigma - 0.002).abs() < 1e-9);
}

#[test]
fn a_foot_over_an_edge_does_not_lift_the_map() {
    let mut map = seen::<16>(LOOK, |x, _| if x < 0.0 { 0.15 } else { 0.0 });
    let before = map.clone();
    // The toes are in the air.
    let foot = [-0.05, 0.05].map(|x| Vector3::new(x, 0.0, 0.15));
    assert!(map.feel(&foot, 0.005));
    for x in [-0.05, 0.05, 0.2, -0.2] {
        let [now, before] = [&map, &before].map(|map| map.height(&Vector2::new(x, 0.0)));
        assert!((now.unwrap().0 - before.unwrap().0).abs() < 1e-12);
    }
    // But the ground is not above a foot. If it breaks through, the map learns that, there and only there.
    assert!(map.feel(&[Vector3::new(-0.05, 0.0, 0.0)], 0.005));
    for (x, its) in [(-0.05, 0.0), (-0.1, 0.15)] {
        let (height, _) = map.height(&Vector2::new(x, 0.0)).unwrap();
        assert!((height - its).abs() < 1e-12);
    }
}

#[test]
fn a_thing_in_the_air_is_not_the_ground() {
    let mut map = HeightMap::<f64, 16>::new(LOOK);
    // Points that do not agree with each other, where nobody sees the ground.
    for k in 0..20 {
        let height = 0.1 + 0.07 * f64::from(k * 7 % 11);
        assert!(map.see(&Vector3::new(0.0, 0.0, height), 0.005));
        assert_eq!(map.height(&ORIGIN), None);
    }
    // And two that do.
    for _ in 0..2 {
        assert!(map.see(&Vector3::new(0.0, 0.0, 0.02), 0.005));
    }
    assert!((map.height(&ORIGIN).unwrap().0 - 0.02).abs() < 1e-12);
}

#[test]
fn nonsense_changes_nothing() {
    let mut map = seen::<16>(LOOK, plane);
    let before = map.clone();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for i in 0..3 {
            let mut point = Vector3::new(0.0, 0.0, 0.3);
            point[i] = bad;
            assert!(!map.see(&point, 0.01));
            assert!(!map.feel(&[Vector3::zeros(), point], 0.01));
        }
        let point = Vector3::new(0.0, 0.0, 0.3);
        assert!(!map.see(&point, bad) && !map.feel(&[point], bad));
        assert!(!map.go(&ORIGIN, bad));
        assert!(!map.go(&Vector2::new(bad, 0.0), 0.1) && !map.go(&Vector2::new(0.0, bad), 0.1));
        assert_eq!(map.spot(&Vector2::new(0.0, bad)), None);
        assert_eq!(map.height(&Vector2::new(bad, 0.0)), None);
        assert_eq!(map.safe(&Vector2::new(bad, 0.0), 0.1), None);
    }
    let point = Vector3::new(0.0, 0.0, 0.3);
    assert!(!map.see(&point, 0.0) && !map.see(&point, -0.01) && !map.feel(&[point], 0.0));
    assert!(!map.go(&ORIGIN, -0.1) && !map.go(&Vector2::new(1e300, 0.0), 0.1));
    assert!(!map.go(&ORIGIN, 1e308) || map.height(&ORIGIN).is_none());
    // Far away is no nonsense, but not on the map.
    let mut map = before.clone();
    assert!(map.see(&Vector3::new(9.0, 0.0, 0.3), 0.01));
    assert!(map.feel(&[Vector3::new(0.0, -0.33, 0.3)], 0.01));
    assert_eq!(map, before);
}

#[test]
fn whoever_does_not_know_better_finds_every_place_fine() {
    struct Floor;
    impl Terrain<f64> for Floor {
        fn spot(&self, place: &Vector2<f64>) -> Option<Spot<f64>> {
            (place.x < 1.0).then_some(Spot {
                height: 0.0,
                up: Vector3::z(),
            })
        }
    }
    let map = seen::<32>(LOOK, step);
    let edge = Vector2::new(0.18, 0.02);
    assert_eq!(Floor.safe(&edge, 0.2), Some(edge));
    assert_eq!(Floor.safe(&Vector2::new(2.0, 0.0), 0.2), None);
    assert_eq!(Unknown.safe(&edge, 0.2), None);
    // The first one that knows the place decides, and that is also so if it finds nothing.
    assert_eq!((&map, Floor).safe(&edge, 0.2), map.safe(&edge, 0.2));
    assert_eq!((&map, Floor).safe(&edge, 0.05), None);
    let far = Vector2::new(0.9, 0.0);
    assert_eq!((&map, Floor).safe(&far, 0.2), Some(far));
}

#[test]
#[should_panic(expected = "a foot needs some cells")]
fn a_foot_smaller_than_a_cell_makes_no_sense() {
    let _ = HeightMap::<f64, 16>::new(Look { foot: 0.05, ..LOOK });
}

#[test]
#[should_panic(expected = "sizes must be finite")]
fn sizes_have_to_be_above_0() {
    let _ = HeightMap::<f64, 16>::new(Look { rough: 0.0, ..LOOK });
}

#[test]
fn it_says_nothing_about_ground_that_it_hardly_knows() {
    // It saw only what is behind a line. How much of the circle of a foot is that?
    let share = |line: f64| {
        let mut map = HeightMap::<f64, 16>::new(LOOK);
        let (mut all, mut known) = (0.0, 0.0);
        for k in 0..256 {
            let [x, y] = [k / 16, k % 16].map(|i| (f64::from(i) - 7.5) * 0.04);
            let is_below = x.hypot(y) <= 0.1;
            all += f64::from(u8::from(is_below));
            if x < line {
                known += f64::from(u8::from(is_below));
                for _ in 0..2 {
                    assert!(map.see(&Vector3::new(x, y, 0.0), 0.01));
                }
            }
        }
        (
            known / all,
            map.spot(&ORIGIN).is_some(),
            map.is_good(&ORIGIN),
        )
    };
    // 13 of 16 cells are not enough to stand on, but enough to say how high it is, and 8 of 16 are not.
    for (line, knows, is_good) in [(0.0, false, false), (0.05, true, false), (0.2, true, true)] {
        let (share, spot, good) = share(line);
        assert_eq!((spot, good), (knows, is_good), "{share} is known");
        assert_eq!(share >= 0.75, knows);
    }
}

#[test]
fn a_guess_is_no_place_for_a_foot() {
    let mut map = HeightMap::<f64, 32>::new(LOOK);
    let feet = [[0.0, 0.1], [0.0, -0.1], [0.1, 0.0]].map(|[x, y]| Vector3::new(x, y, 0.0));
    // It may be off by nearly as much as what still counts as known.
    assert!(map.guess(&feet, 0.4, 0.9 * LOOK.unsure));
    let origin = Vector2::zeros();
    assert!(map.spot(&origin).is_some() && !map.is_good(&origin));
    // After somebody looked, it is one.
    for (i, j) in (-10..10).flat_map(|i| (-10..10).map(move |j| (i, j))) {
        let point = Vector3::new(f64::from(i) + 0.5, f64::from(j) + 0.5, 0.0) * LOOK.cell;
        assert!(map.see(&point, 0.01));
    }
    assert!(map.is_good(&origin));
}

#[test]
fn a_guess_never_replaces_what_it_knows() {
    let mut map = HeightMap::<f64, 32>::new(LOOK);
    let known = Vector3::new(0.1, 0.02, 0.3);
    assert!(map.see(&known, 0.01) && map.see(&known, 0.01));
    let feet = [[0.0, 0.1], [0.0, -0.1], [0.1, 0.0], [-0.1, 0.0]];
    let feet = |rise: f64| feet.map(|[x, y]| Vector3::new(x, y, 0.1 + rise * x));
    assert!(map.guess(&feet(0.0), 0.2, 0.04));
    assert!((map.height(&known.xy()).unwrap().0 - 0.3).abs() < 1e-9);
    let (height, doubt) = map.height(&Vector2::new(-0.18, 0.18)).unwrap();
    assert!((height - 0.1).abs() < 1e-9 && (doubt - 0.04).abs() < 1e-9);
    assert_eq!(map.height(&Vector2::new(-0.3, 0.0)), None);
    // Whoever looks there knows better.
    let point = Vector3::new(-0.1, 0.1, 0.0);
    assert!(map.see(&point, 0.005));
    assert!(map.height(&point.xy()).unwrap().0 < 0.01);
    // Nonsense changes nothing.
    let before = map.clone();
    assert!(!map.guess(&[Vector3::new(f64::NAN, 0.0, 0.0)], 0.2, 0.04));
    assert!(!map.guess(&feet(0.0), 0.2, 0.0));
    assert!(!map.guess(&[], 0.2, 0.04));
    assert_eq!(map, before);
    // On a slope, it goes on as below the feet. One point does not say that.
    let mut map = HeightMap::<f64, 32>::new(LOOK);
    assert!(map.guess(&feet(0.2), 0.3, 0.04));
    let height = map.height(&Vector2::new(0.26, 0.02)).unwrap().0;
    assert!((height - 0.1 - 0.2 * 0.26).abs() < 0.01, "{height}");
    let mut map = HeightMap::<f64, 32>::new(LOOK);
    assert!(map.guess(&feet(0.2)[2..3], 0.3, 0.04));
    let height = map.height(&Vector2::new(0.26, 0.02)).unwrap().0;
    assert!((height - 0.12).abs() < 1e-9, "{height}");
    // Two points that are 2 cm apart and off by 5 mm do not say much, either.
    let mut map = HeightMap::<f64, 32>::new(LOOK);
    let close = [0.0, 0.02].map(|x| Vector3::new(x, 0.0, 0.25 * x));
    assert!(map.guess(&close, 0.3, 0.04));
    let height = map.height(&Vector2::new(0.26, 0.02)).unwrap().0;
    assert!(height > 0.0 && height < 0.03, "{height}");
}
