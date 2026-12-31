//! Compares plans with those that `py/foresight_reference.py` found in another way, for robots that stand, walk and run and that something has pushed.

mod common;

use common::Answers;
use skeg::{
    Elapsed,
    manifold::Pair,
    nalgebra::{Matrix3, SMatrix, SVector, UnitQuaternion, Vector2, Vector3},
    optimize::{AnyTask, Status},
};
use skeg_body::{
    Pose,
    foresight::{Ahead, Beat, Foresight, Lump, Outlook},
};

const ANSWERS: &str = include_str!("reference/foresight.txt");
const CASES: usize = 8;
const STEPS: usize = 12;
const SECONDS: f64 = 0.05;

type Task = Ahead<2, 10, STEPS>;
type Planner = Foresight<2, 10, 16, 17, STEPS>;

fn situation(answers: &Answers, case: usize) -> (Lump<2>, [Beat<2>; STEPS], Outlook<10>) {
    let get = |name: &str| answers.case(name, case, CASES);
    let robot = get("robots");
    let lump = Lump {
        mass: robot[0],
        inertia: Matrix3::from_row_slice(&robot[1..10]),
        sole: [robot[10], robot[11]],
        homes: [
            Vector2::new(robot[12], robot[13]),
            Vector2::new(robot[14], robot[15]),
        ],
        height: robot[16],
        gravity: 9.81,
    };
    let ground = robot[17];
    let two = |name: &str, k: usize| [get(name)[2 * k], get(name)[2 * k + 1]];
    let beats = core::array::from_fn(|k| Beat {
        stands: two("stands", k),
        shares: two("shares", k),
        moving: two("moving", k).into(),
        grounds: [ground; 2],
        bends: case >= 2,
        ..Beat::stands(ground + lump.height).looking(get("heading")[k])
    });
    let start = get("starts");
    let from = Pair(
        Pose {
            place: Vector3::from_column_slice(&start[..3]),
            turn: UnitQuaternion::from_scaled_axis(Vector3::from_column_slice(&start[3..6])),
        },
        SVector::from_column_slice(&start[6..16]),
    );
    (lump, beats, from)
}

fn prepared(answers: &Answers, case: usize, rounds: u32) -> (Planner, Outlook<10>) {
    let (lump, beats, from) = situation(answers, case);
    let mut planner = Planner::new(lump, SECONDS, rounds);
    let ahead = planner.ahead_mut();
    (ahead.friction, ahead.beats, ahead.end) = (0.5, beats, beats[STEPS - 1]);
    (planner, from)
}

/// What the whole plan costs.
fn cost(planner: &Planner, from: &Outlook<10>) -> f64 {
    let task: &Task = planner.ahead();
    let mut state = *from;
    let mut sum = 0.0;
    for (k, input) in planner.inputs().column_iter().enumerate() {
        let input: SVector<f64, 17> = input.into_owned();
        sum += AnyTask::<f64, 16, 17>::cost(task, k, &state, &input);
        state = AnyTask::<f64, 16, 17>::next(task, k, &state, &input);
    }
    sum + AnyTask::<f64, 16, 17>::final_cost(task, &state)
}

type Inputs = SMatrix<f64, 17, STEPS>;

fn best(answers: &Answers, case: usize) -> (f64, Inputs) {
    let inputs = Inputs::from_column_slice(answers.case("inputs", case, CASES));
    (answers.case("best", case, CASES)[0], inputs)
}

#[test]
fn no_plan_is_better_than_those_of_another_solver() {
    let answers = Answers::read(ANSWERS);
    for case in 0..CASES {
        let (best, inputs) = best(&answers, case);
        let (mut planner, from) = prepared(&answers, case, 200);
        planner.suggest(inputs);
        let decision = planner.step(&from, Elapsed::seconds(0.0)).unwrap();
        let found = cost(&planner, &from);
        println!("{case}: {found} and {best}, {:?}", decision.status);
        assert_eq!(decision.status, Status::Solved, "{case}");
        assert!((found - best).abs() < 1e-4 * best, "{case}: {found} {best}");
        let off = decision.input - inputs.column(0);
        assert!(off.amax() < 0.02, "{case}: {off}");
    }
}

#[test]
fn it_finds_these_plans_without_help() {
    let answers = Answers::read(ANSWERS);
    for case in 0..CASES {
        let (best, _) = best(&answers, case);
        let (mut planner, from) = prepared(&answers, case, 200);
        let decision = planner.step(&from, Elapsed::seconds(0.0)).unwrap();
        let found = cost(&planner, &from) / best;
        println!("{case}: {found}");
        assert_eq!(decision.status, Status::Solved, "{case}");
        // In case 1, there are two plans that no small change makes better, and it finds the better one.
        assert!(found < 1.001 && found > 0.99, "{case}: {found}");
    }
}
