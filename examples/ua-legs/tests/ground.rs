//! The ground that robots get tested on: does it do what it says?

mod floor;

use floor::{FIRM, Ground, World};
use skeg::nalgebra::{Matrix3, SVector, Vector3};
use skeg_body::{Base, Floating, Foot, Pose, State, Whole};

/// Puts something with a mass on the ground, `ahead` of where a robot would start, and looks where it is after 2 s.
fn after(ground: Ground, mass: f64, ahead: f64) -> Vector3<f64> {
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
    pose.place = Vector3::new(ahead, 0.0, ground.height(ahead));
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
                sink: 0.0,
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
