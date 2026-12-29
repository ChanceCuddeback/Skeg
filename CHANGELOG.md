# Changelog

For now, this lists what programs with saved states have to know: every change of a format. The rest is in the pull
requests.

The states of controllers, filters and planners are saved without the names of their numbers. So each begins with the
number of its format, as one byte, and bytes with another number are refused. Whoever changes a format counts up
its number and adds a line here. `crates/skeg/tests/formats.rs` fails until the number and the layout in it are new.

## Not released yet

- **Each saved state begins with the number of its format.** States that were saved without one are refused. Those of `Health` and
  `Switch` are in format 101, because their old bytes could begin with a small number. All others are in format 1. What comes
  after the number has not changed.

## 0.1.1

- A filter saves the root of its covariance as well: `KalmanState`, and `LqgState` and `MheState`, which contain one. States of 0.1.0
  cannot be read.
