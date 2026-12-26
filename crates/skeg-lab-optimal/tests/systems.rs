//! The model systems against Drake's.

mod common;

use common::Reference;
use skeg_lab_optimal::{
    System,
    systems::{Acrobot, CartPole, Pendulum, PlanarQuadrotor, VanDerPol},
};

fn check<const N: usize, const M: usize>(name: &str, system: &impl System<N, M>) {
    let drake = Reference::new(include_str!("reference/systems.txt"));
    for i in 0..5 {
        let rates = system.f(
            &drake.vector(&format!("{name}{i}.x")),
            &drake.vector(&format!("{name}{i}.u")),
        );
        let gap = (rates - drake.vector(&format!("{name}{i}.rates"))).amax();
        assert!(gap < 1e-11 * (1.0 + rates.amax()), "{name}{i}: {gap}");
    }
}

#[test]
fn models_move_like_those_of_drake() {
    check("pendulum", &Pendulum::default());
    check("cart_pole", &CartPole::default());
    check("acrobot", &Acrobot::default());
    check("quadrotor", &PlanarQuadrotor::default());
    check("van_der_pol", &VanDerPol::default());
}
