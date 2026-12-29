//! The ground that robots get tested on: does it do what it says?

mod floor;

use floor::{FIRM, Ground, World};
use skeg::nalgebra::{Matrix3, SVector, Vector3};
use skeg_body::{Base, Floating, Foot, Pose, State, Whole};

/// Puts something with a mass on the ground, `ahead` of where a robot would start, and looks where it is after 2 s.
fn after(ground: Ground, mass: f64, ahead: f64) -> Vector3<f64> {
    let start = Vector3::new(ahead, 0.0, ground.height(ahead));
    from(ground, mass, start)
}

fn from(ground: Ground, mass: f64, place: Vector3<f64>) -> Vector3<f64> {
    let base = Base {
        mass,
        center: Vector3::zeros(),
        inertia: Matrix3::identity() * 0.1,
    };
    let foot = Foot {
        link: None,
        at: Vector3::zeros(),
        friction: 1.0,
        strongest: 1000.0,
    };
    let mut pose = Pose::origin();
    pose.place = place;
    let start = State {
        pose,
        positions: SVector::zeros(),
        speeds: Whole::zeros(),
    };
    let mut world = World::<0, 1>::on(ground, Floating::new(base, []).unwrap(), [foot], start);
    for _ in 0..1000 {
        world.step(&SVector::zeros(), &Vector3::zeros());
    }
    world.state.pose.place
}

/// With 80 N, as much as a corner of a humanoid's foot carries.
#[test]
fn snow_gives_way_as_deep_as_it_says() {
    let mass = 80.0 / 9.81;
    let firm = after(FIRM, mass, 0.0).z;
    assert!(
        (firm + 0.004).abs() < 1e-3,
        "the springs give way by {firm} m"
    );
    for sink in [0.01, 0.02, 0.04] {
        let deep = firm - after(Ground { sink, ..FIRM }, mass, 0.0).z;
        println!("{deep:.4} m instead of {sink}");
        // It falls into it, so it goes a bit deeper.
        assert!(deep > 0.99 * sink && deep < 2.5 * sink);
        // Half of the mass goes half as deep.
        let half = firm / 2.0 - after(Ground { sink, ..FIRM }, mass / 2.0, 0.0).z;
        assert!((half / deep - 0.5).abs() < 0.1, "{half} m");
    }
}

#[test]
fn things_slide_down_if_it_is_too_steep() {
    for slope in [-10.0_f64, 5.0, 10.0] {
        let steep = slope.abs().to_radians().tan();
        for (friction, slides) in [(steep * 1.1, false), (steep * 0.9, true)] {
            let ground = Ground {
                slope,
                friction,
                ..FIRM
            };
            // Far enough from the edge that it stays on the slope.
            let went = after(ground, 5.0, 1.0).x - 1.0;
            println!("{slope}°, friction {friction:.3}: {went:.4} m");
            if slides {
                // Half of g, times the angle, times what friction leaves, for 2 s.
                let angle = slope.to_radians();
                let speeds_up = 9.81 * (steep - friction) * angle.cos().powi(2);
                assert!((went + slope.signum() * speeds_up * 2.0).abs() < 0.03);
            } else {
                assert!(went.abs() < 0.001);
            }
        }
    }
}

#[test]
fn stairs_carry_things_and_stop_them() {
    for rise in [0.1, -0.1] {
        let ground = Ground {
            stairs: [rise, 0.3],
            ..FIRM
        };
        // On the second one.
        let rests = after(ground, 5.0, 0.9);
        assert!((rests.z - 2.0 * rise).abs() < 0.004 && (rests.x - 0.9).abs() < 1e-6);
        // Somebody puts it 3 cm into the face of that one, a bit above the lower stair.
        let mut start = Vector3::new(0.7, 0.0, 0.01 + rise.min(0.0) * 2.0 + rise.max(0.0));
        start.x += 0.03 * rise.signum();
        let back = from(ground, 5.0, start);
        println!("{back}");
        assert!((back.x - 0.7) * rise < 0.0, "it is out again");
        let lower = if rise > 0.0 { rise } else { 2.0 * rise };
        assert!((back.z - lower).abs() < 0.004, "and on the lower stair");
    }
}
