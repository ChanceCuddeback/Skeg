//! Motors that you can buy, for all robots here.
//!
//! The numbers are those of Unitree, from `UnitreeActuatorCfg_…` in `unitree_actuators.py` of [`unitree_rl_lab`](https://github.com/unitreerobotics/unitree_rl_lab) at commit
//! `4960b84732b0`. (`Y1`, `Y2`, `X1` and `X2` there. That file is under the Apache License 2.0.) `py/motor_reference.py` compares them.

use skeg_body::Motor;

/// `Go2HV`: the one in a hip of a Go2.
pub fn go2() -> Motor<f64> {
    Motor::new(20.2, 23.4, 13.5, 30.0)
}

/// `N7520_14p3`: a large one of a G1, with a gear of 14.3.
pub fn n7520_14() -> Motor<f64> {
    Motor::new(71.0, 83.3, 22.63, 35.52)
}

/// `N7520_22p5`: the same with a gear of 22.5.
pub fn n7520_22() -> Motor<f64> {
    Motor::new(111.0, 131.0, 14.5, 22.7)
}

/// `N5020_16`: a small one of a G1.
pub fn n5020() -> Motor<f64> {
    Motor::new(24.8, 31.9, 30.86, 40.13)
}

/// `W4010_25`: the one in its wrists.
pub fn w4010() -> Motor<f64> {
    Motor::new(4.8, 8.6, 15.3, 24.76)
}

/// What the rotor of `N7520_14p3` and its gears add to the inertia of a joint, in kg m². The maker worked it out from the inertia of each part (`armature` there).
pub const ROTOR_N7520_14: f64 = 0.010_177_52;
/// The same for `N7520_22p5`.
pub const ROTOR_N7520_22: f64 = 0.025_101_925;
/// The same for `N5020_16`.
pub const ROTOR_N5020_16: f64 = 0.003_609_725;
/// The same for `W4010_25`.
pub const ROTOR_W4010_25: f64 = 0.004_25;
