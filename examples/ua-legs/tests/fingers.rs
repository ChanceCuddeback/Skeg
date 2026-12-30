//! A humanoid that picks something up with its fingers: what it sees, what its fingers do, and what its hand weighs.

use skeg::{
    Elapsed,
    nalgebra::{SVector, UnitQuaternion, Vector2, Vector3},
};
use skeg_body::{Joints, Pose, State, Wish};
use ua_legs::{
    fingers::{self, Doing, FINGERS, Picker, Thing},
    g1,
    smooth::Smooth,
};

/// About ±1, always the same.
fn shaky(k: usize) -> f32 {
    ((k as f32 * 12.9898).sin() * 43_758.547).fract()
}

/// What a camera would see of a table, and of a can on it if there is one: its top, and its front.
fn sights(high: f32, can: Option<&Thing>) -> Vec<Vector3<f32>> {
    let mut points = vec![];
    for i in 0..60 {
        for j in 0..100 {
            let place = Vector2::new(0.6 + i as f32 * 0.01, j as f32 * 0.01 - 0.5);
            points.push(place.push(high));
        }
    }
    if let Some(can) = can {
        let (radius, middle) = (can.size.x, can.place.xy());
        let around = |angle: f32, far: f32| middle + Vector2::new(angle.cos(), angle.sin()) * far;
        for i in 0..24 {
            for j in 1..=6 {
                let far = radius * (j as f32 / 6.0).sqrt();
                let place = around(i as f32 * std::f32::consts::TAU / 24.0, far);
                points.push(place.push(high + can.size.y));
            }
            for j in 0..12 {
                let angle = (i as f32 / 23.0 + 0.5) * std::f32::consts::PI;
                points.push(around(angle, radius).push(high + can.size.y * j as f32 / 12.0));
            }
        }
    }
    for (k, point) in points.iter_mut().enumerate() {
        *point += Vector3::from_fn(|i, _| 0.003 * shaky(3 * k + i));
    }
    points
}

fn can(place: [f32; 2], high: f32, size: [f32; 2]) -> Thing {
    Thing {
        place: Vector3::new(place[0], place[1], high + size[1] / 2.0),
        size: size.into(),
    }
}

#[test]
fn it_finds_a_can_on_a_table() {
    for (place, high, size) in [
        ([0.75, 0.1], 0.7, [0.03, 0.15]),
        ([0.9, -0.2], 0.85, [0.021, 0.1]),
        ([0.7, 0.0], 0.65, [0.036, 0.22]),
    ] {
        let can = can(place, high, size);
        let seen = Thing::find(&sights(high, Some(&can))).unwrap();
        // Its camera sees only the front of it, but it knows where the middle is.
        assert!((seen.place - can.place).amax() < 0.008, "{seen:?}");
        assert!((seen.size - can.size).amax() < 0.008, "{seen:?}");
    }
    assert_eq!(Thing::find(&sights(0.7, None)), None);
    assert_eq!(Thing::find(&[]), None);
    // Its own hand next to the can is in the picture, too. So nobody knows what belongs to what.
    let can = can([0.75, 0.1], 0.7, [0.03, 0.15]);
    let mut points = sights(0.7, Some(&can));
    points.extend(
        (0..40).map(|k| Vector3::new(0.7, -0.05, 0.85) + Vector3::repeat(0.004 * shaky(k))),
    );
    assert_eq!(Thing::find(&points), None);
}

/// Its fingers are heavy for a hand, and the robot has to know that. Numbers from the model of the maker: 324 g for all of them.
#[test]
fn it_knows_what_its_fingers_weigh() {
    let with = fingers::robot().total_mass();
    let without = fingers::without_fingers().total_mass();
    let rubber = g1::robot().total_mass();
    assert!((with - without - 0.323_708).abs() < 1e-5);
    assert!(rubber < without);
}

/// How it goes on if its fingers are bent by `bent` after they closed. It stands still in front of a can that it sees, and always is where it wants to be.
fn story(bent: impl Fn(&Picker) -> f32, seconds: f32) -> (Picker, Vec<Doing>) {
    story_at(0.0, bent, seconds)
}

/// The same if its body moves with `speed` to the left and back all the time, but not far.
fn story_at(speed: f32, bent: impl Fn(&Picker) -> f32, seconds: f32) -> (Picker, Vec<Doing>) {
    let high = g1::standing::<f32>().pose.place.z;
    // The can is where it wants to have it, as seen from the middle between its feet.
    let feet = g1::feet::<f64>(1.0).map(|foot| {
        g1::robot()
            .point(&g1::standing::<f64>(), foot.link, &foot.at)
            .x as f32
    });
    let middle = feet.iter().sum::<f32>() / feet.len() as f32;
    let can = can([middle + 0.4, -0.17], 0.8, [0.03, 0.14]);
    let points: Vec<_> = sights(0.8, Some(&can)).iter().map(|p| (0.0, *p)).collect();
    let mut state: State<f32, 29> = g1::standing();
    state.pose.place = Vector3::new(0.0, 0.0, high);
    let mut picker = Picker::new();
    let mut story: Vec<Doing> = vec![];
    let step = Elapsed::seconds(0.01_f32).since_last;
    for k in 0..(seconds / step) as usize {
        // It stands so far in front of its goal at first.
        let is_near = k as f32 * step > 4.0;
        state.pose.place.x = if is_near { 0.0 } else { -0.28 };
        state.speeds.moving.y = speed * if k % 2 == 0 { 1.0 } else { -1.0 };
        let mut positions = SVector::<f32, FINGERS>::zeros();
        positions.fixed_rows_mut::<4>(3).fill(bent(&picker) / 4.0);
        let fingers = Joints {
            positions,
            speeds: SVector::zeros(),
        };
        picker.step(k as f32 * step, step, &state, points.iter(), &fingers);
        if story.last().is_none_or(|last| {
            std::mem::discriminant(last) != std::mem::discriminant(&picker.doing)
        }) {
            story.push(picker.doing);
        }
    }
    (picker, story)
}

const fn closes(picker: &Picker) -> bool {
    matches!(
        picker.doing,
        Doing::Grips { .. } | Doing::Lifts { .. } | Doing::Leaves { .. }
    )
}

#[test]
fn it_notices_an_empty_hand() {
    // Something keeps its fingers from closing all the way.
    let (_, full) = story(|picker| if closes(picker) { 4.0 } else { 0.0 }, 25.0);
    assert!(
        matches!(full.last(), Some(Doing::Leaves { .. })),
        "{full:?}"
    );
    assert!(
        !full
            .iter()
            .any(|doing| matches!(doing, Doing::Misses { .. }))
    );
    // Nothing does.
    let (_, empty) = story(|picker| if closes(picker) { 6.6 } else { 0.0 }, 25.0);
    assert!(
        empty
            .iter()
            .any(|doing| matches!(doing, Doing::Misses { .. }))
    );
    assert!(
        !empty
            .iter()
            .any(|doing| matches!(doing, Doing::Leaves { .. })),
        "{empty:?}"
    );
    // It slips away on the way, so its fingers close further.
    let slips = |picker: &Picker| match picker.doing {
        Doing::Grips { .. } | Doing::Lifts { .. } => 4.0,
        Doing::Leaves { .. } => 5.0,
        _ => 0.0,
    };
    let (_, lost) = story(slips, 25.0);
    let is_leaving = |doing: &Doing| matches!(doing, Doing::Leaves { .. });
    let left = lost.iter().position(is_leaving).unwrap();
    assert!(
        matches!(lost.get(left + 1), Some(Doing::Misses { .. })),
        "{lost:?}"
    );
}

#[test]
fn its_fingers_stay_where_they_have_something() {
    let bent = |by: f32| Joints {
        positions: SVector::from([0.0, 0.0, 0.0, by, by, by, by]),
        speeds: SVector::zeros(),
    };
    // Open fingers go back to straight.
    let open = Picker::new().grip(&bent(0.5));
    assert!(open.rows(3, 4).max() < -1.0);
    let (holds, _) = story(|picker| if closes(picker) { 4.0 } else { 0.0 }, 25.0);
    let pulls = holds.grip(&bent(1.0));
    // The thumb closes the other way.
    assert!(pulls[1] < -0.3 && pulls[2] < -0.3 && pulls.rows(3, 4).min() > 0.3);
    // If something pulls them open, they pull more, and if they go on closing, less.
    assert!(holds.grip(&bent(0.9))[3] > pulls[3] + 0.5);
    assert!(holds.grip(&bent(1.1))[3] < pulls[3] - 0.5);
}

#[test]
fn it_waits_until_it_stands_still() {
    let last = |speed| story_at(speed, |_| 0.0, 25.0).1.pop();
    assert!(matches!(last(0.2), Some(Doing::Waits { .. })));
    // Nobody stands perfectly still.
    let (_, calm) = story_at(0.01, |_| 0.0, 25.0);
    assert!(
        calm.iter()
            .any(|doing| matches!(doing, Doing::Passes { .. }))
    );
}

/// What it holds goes along with its body, but not with each step.
#[test]
fn it_does_not_shake_what_it_holds() {
    let wish = Wish {
        moving: Vector2::new(0.25, 0.0),
        turning: 0.0,
    };
    let step = 0.002_f32;
    let mut smooth = Smooth::new(Vector2::zeros(), 0.0);
    let mut most = 0.0_f32;
    for k in 0..5000 {
        let now = k as f32 * step;
        // Its hips go to the left and to the right by 4 cm, once per second.
        let sway = 0.04 * (now * std::f32::consts::TAU).sin();
        smooth.follow(step, Vector2::new(0.25 * now, sway), 0.0, &wish);
        if now > 5.0 {
            most = most.max(smooth.place.y.abs());
            assert!((smooth.place.x - 0.25 * now).abs() < 0.005);
        }
    }
    assert!(most < 0.01, "{most}");
    // If it stays, then so does the hand.
    let at = Pose {
        place: Vector3::new(0.4, -0.2, 0.1),
        turn: UnitQuaternion::identity(),
    };
    smooth.stay();
    let sought = smooth.carries(&at, 0.8);
    assert_eq!(sought.moving, Vector3::zeros());
    let place = smooth.place + Vector2::new(0.4, -0.2);
    assert!((sought.pose.place - place.push(0.9)).norm() < 1e-3);
}

#[test]
fn what_it_holds_goes_round_with_it() {
    let wish = Wish {
        moving: Vector2::zeros(),
        turning: 0.4,
    };
    let step = 0.002_f32;
    // It turns past the angle where π becomes −π.
    let mut smooth = Smooth::new(Vector2::zeros(), 2.5);
    let at = Pose {
        place: Vector3::new(0.4, 0.0, 0.0),
        turn: UnitQuaternion::identity(),
    };
    for k in 0..2500 {
        smooth.follow(step, Vector2::zeros(), 2.5 + 0.4 * step * k as f32, &wish);
    }
    let sought = smooth.carries(&at, 0.8);
    let wanted = Vector2::new(4.5_f32.cos(), 4.5_f32.sin()) * 0.4;
    assert!((sought.pose.place.xy() - wanted).norm() < 0.01);
    // As fast as the arm is long, and across it.
    assert!((sought.moving.norm() - 0.16).abs() < 0.005);
    assert!(sought.moving.xy().dot(&wanted).abs() < 0.005);
}
