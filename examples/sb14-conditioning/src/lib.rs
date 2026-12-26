//! Shared pieces for the Sutton & Barto Chapter 14 examples.

use skeg_lab_rl::conditioning::Representation;

/// The three stimulus representations that the chapter compares, with a name for the legend.
/// The fading and the width of the microstimuli are those of Ludvig, Sutton & Kehoe (2008); the
/// number per stimulus is ours. The memory trace halves in 46 steps.
pub const REPRESENTATIONS: [(&str, Representation); 3] = [
    (
        "complete serial compound",
        Representation::CompleteSerialCompound,
    ),
    (
        "microstimuli",
        Representation::Microstimuli {
            count: 10,
            decay: 0.985,
            width: 0.08,
        },
    ),
    ("presence", Representation::Presence),
];
