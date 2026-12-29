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
