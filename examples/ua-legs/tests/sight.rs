//! Whether the eyes of the humanoid are where Unitree says, and whether what they see ends up at the right place.

use std::fmt::Write;

use skeg::nalgebra::{UnitQuaternion, Vector2, Vector3};
use skeg_body::{State, Terrain};
use ua_legs::{g1, sight::Watch};

fn watch(feels: bool) -> Watch<29, 8> {
    let robot = g1::robot();
    Watch::new(
        &robot,
        g1::feet(1.0),
        0.0,
        &g1::eyes(),
        &g1::shape(),
        g1::map(),
        feels,
    )
}

/// The robot looks to the left and stands somewhere.
fn turned() -> State<f32, 29> {
    let mut state = g1::standing::<f32>();
    state.pose.turn = UnitQuaternion::from_scaled_axis(Vector3::z() * 0.5);
    state.pose.place += Vector3::new(0.3, -0.2, 0.0);
    state
}

#[test]
fn the_eyes_are_where_unitree_says() {
    let (robot, state) = (g1::robot().cast(), g1::standing::<f32>());
    let [lidar, camera] = g1::eyes().map(|eye| eye.cast().place(&robot, &state));
    // From `g1_29dof_rev_1_0.urdf`, if all joints of the waist are at 0: the torso is 4 mm behind the pelvis and 44 mm above it.
    let torso = state.pose.place + Vector3::new(-0.003_963_5, 0.0, 0.044);
    let places = [
        [0.000_283_5, 0.000_03, 0.428_434],
        [0.057_623_5, 0.017_53, 0.429_87],
    ];
    for (eye, place) in [lidar, camera].iter().zip(places) {
        assert!((eye.place - torso - Vector3::from(place)).norm() < 1e-5);
    }
    // The camera looks ahead and down by 47.6°, and the lidar hangs upside down.
    let (sin, cos) = 0.830_776_7_f32.sin_cos();
    assert!((camera.turn * Vector3::x() - Vector3::new(cos, 0.0, -sin)).norm() < 1e-5);
    assert!((camera.turn * Vector3::y() - Vector3::y()).norm() < 1e-5);
    assert!((lidar.turn * Vector3::z()).z < -0.99);
    assert!((lidar.turn * Vector3::x()).x > 0.99);
}

#[test]
fn points_end_up_where_the_robot_was_when_it_saw_them() {
    let mut watch = watch(true);
    let state = turned();
    let still = [false; 8];
    watch.step(0.0, &state, &still).unwrap();
    // The camera sees a slope around a point that is 0.7 m ahead of the robot. Its height is 0.1 for each m along x.
    let eye = g1::eyes()[1].cast().place(&g1::robot().cast(), &state);
    let ahead = state.pose.place + state.pose.turn * Vector3::x() * 0.7;
    let mut line = String::from("points 1 0.0");
    for k in 0..1600 {
        let away = Vector2::new((k / 40) as f32 - 19.5, (k % 40) as f32 - 19.5) * 0.015;
        let place = ahead.xy() + away;
        let point = eye.turn.inverse() * (place.push(0.1 * place.x) - eye.place);
        write!(line, " {} {} {}", point.x, point.y, point.z).unwrap();
    }
    // They come late. By then, it has gone on by 10 cm.
    let mut later = state;
    later.pose.place += Vector3::new(0.1, 0.0, 0.0);
    watch.step(0.1, &later, &still).unwrap();
    assert!(watch.listen(&line).unwrap());
    let spot = watch.map.spot(&ahead.xy()).unwrap();
    assert!((spot.height - 0.1 * ahead.x).abs() < 2e-3, "{spot:?}");
    assert!(
        (spot.up.x + 0.0995).abs() < 5e-3 && spot.up.y.abs() < 5e-3,
        "{spot:?}"
    );
    // Other lines are for somebody else, and nonsense is an error.
    assert!(!watch.listen("0.1 0.2").unwrap());
    assert!(watch.listen("points 1 0.0 1.0").is_err() && watch.listen("ask x").is_err());
    // An eye that does not exist sees nothing.
    assert!(watch.listen("points 7 0.0 1.0 0.0 0.0").unwrap());
}

/// Its eyes see its own legs, and cameras see things in the air that are not there. Neither is ground.
#[test]
fn it_does_not_take_itself_for_ground() {
    let state = turned();
    let robot = g1::robot().cast();
    let eye = g1::eyes()[0].cast().place(&robot, &state);
    let knee = robot.point(&state, Some(3), &Vector3::new(0.0, 0.15, 0.0));
    let ahead = state.pose.place + state.pose.turn * Vector3::x() * 0.8;
    let sees = |places: &[Vector3<f32>]| {
        let mut watch = watch(true);
        watch.step(0.0, &state, &[false; 8]).unwrap();
        let mut line = String::from("points 0 0.0");
        for place in places {
            let point = eye.turn.inverse() * (place - eye.place);
            write!(line, " {} {} {}", point.x, point.y, point.z).unwrap();
        }
        // It needs the same twice to believe in it.
        for _ in 0..2 {
            assert!(watch.listen(&line).unwrap());
        }
        places
            .iter()
            .filter(|place| watch.map.height(&place.xy()).is_some())
            .count()
    };
    let some = |place: Vector3<f32>, height: f32| {
        [[0.0, 0.0], [0.05, 0.0], [0.0, 0.05], [0.05, 0.05]]
            .map(|[x, y]| Vector3::new(place.x + x, place.y + y, height))
    };
    // Its shin, some ground next to it, and some in front of it.
    let shin = [0.0, 0.01, 0.02, 0.03].map(|z| knee + Vector3::z() * z);
    assert_eq!(sees(&shin), 0);
    assert_eq!(sees(&some(ahead, 0.0)), 4);
    // Half a metre above that, but alone.
    assert_eq!(sees(&some(ahead, 0.5)[..1]), 0);
    assert_eq!(sees(&some(ahead, 0.5)), 4);
}

#[test]
fn feet_tell_once_and_only_if_they_stand_firmly() {
    let place = |foot: usize| {
        let feet = g1::feet::<f32>(1.0);
        let state = turned();
        g1::robot()
            .cast()
            .point(&state, feet[foot].link, &feet[foot].at)
    };
    let left = core::array::from_fn(|f| f < 4);
    for feels in [true, false] {
        let mut watch = watch(feels);
        // Nobody stands, so it cannot even guess how high the floor is.
        watch.step(-0.1, &turned(), &[false; 8]).unwrap();
        assert_eq!(watch.map.height(&place(0).xy()), None);
        // Then it believes in a level floor around it, but not firmly.
        watch.step(0.0, &turned(), &left).unwrap();
        watch.step(0.09, &turned(), &left).unwrap();
        for foot in [0, 4] {
            let (height, sigma) = watch.map.height(&place(foot).xy()).unwrap();
            assert!(height.abs() < 1e-4 && sigma > 0.039);
        }
        watch.step(0.11, &turned(), &left).unwrap();
        // The soles are at a height of 0.
        let height = watch.map.height(&place(0).xy());
        let (at, sigma) = height.unwrap();
        assert!(at.abs() < 1e-4 && (sigma < 0.011) == feels, "{sigma}");
        // It does not say so again. By then, the map is a bit less sure than after the first time.
        watch.step(0.3, &turned(), &left).unwrap();
        let later = watch.map.height(&place(0).xy());
        assert!(height.is_none_or(|(_, sigma)| later.unwrap().1 >= sigma));
    }
}

#[test]
fn heights_are_less_sure_far_away() {
    let [lidar, camera] = g1::eyes().map(|eye| eye.cast());
    // Straight down, only the distance matters: 2 cm for the lidar, and 0.5 % for each m, squared, for the camera.
    let down = Vector3::new(0.0, 0.0, -2.0);
    assert!((lidar.doubt(&down) - 0.02).abs() < 1e-6);
    assert!((camera.doubt(&down) - 0.02).abs() < 1e-6);
    // 3 m ahead and 4 m down, a part of that is not up or down, and 0.01 rad make 3 cm.
    let away = Vector3::new(3.0, 0.0, -4.0);
    assert!((camera.doubt(&away) - 0.1_f32.hypot(0.03)).abs() < 1e-6);
}
