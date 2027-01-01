//! One robot with two legs and one with four go where they should with a look ahead, on the simple floor of springs. They only know what their sensors say.

mod floor;
mod sensors;

use floor::{STEP, World};
use sensors::Sensors;
use skeg::{
    Elapsed,
    nalgebra::{Vector2, Vector3},
};
use skeg_body::{
    Brink, Pose, Seen, Spot, State, Step, Terrain, Unknown, Wish,
    foresight::Beat,
    stride::{Go, Move, Rhythm, Stride, Want},
};
use ua_legs::{explore::Explorer, four_legs, g1};

const STAYS: Wish<f64> = Wish {
    moving: Vector2::new(0.0, 0.0),
    turning: 0.0,
};

/// A humanoid does that for some time, and somebody pushes it from 3 s to 3.1 s. What comes back is where it is in each step, and whether any foot touches the ground.
fn humanoid(
    seconds: f64,
    push: Vector3<f64>,
    wants: impl Fn(f64) -> Want,
) -> Vec<(State<f64, 29>, bool)> {
    let start = g1::standing::<f64>();
    let mut world = World::new(g1::robot(), g1::feet(0.6), start);
    let mut sensors = Sensors::new(3, g1::sense(), g1::SENSOR.into(), &start);
    let mut strides = Box::new(g1::strides(&g1::robot(), 0.4));
    let (control, limbs) = (g1::strider(&g1::control(0.4)), g1::limbs());
    (0..(seconds / STEP) as u32)
        .map(|k| {
            let time = f64::from(k) * STEP;
            let touching = world.touching();
            let state = sensors.thinks(&world.state, touching);
            let seen = Seen {
                state: state.cast(),
                touching,
                wish: STAYS,
            };
            let go = strides
                .step(
                    &seen,
                    |later| wants(time + later),
                    &Unknown,
                    Elapsed::seconds(STEP),
                )
                .unwrap();
            let (aim, turning) = go.cast();
            let effort =
                g1::effort_ahead(&control, &limbs, &state, &aim, &turning, go.leaps).unwrap();
            let is_pushed = (3.0..3.1).contains(&time);
            world.step(
                &effort.torques,
                &if is_pushed { push } else { Vector3::zeros() },
            );
            // It only goes down that far for a leap.
            let least = if go.leaps.is_some() { 0.3 } else { 0.6 };
            assert!(world.state.pose.place.z > least, "it falls at {time:.2} s");
            (world.state, touching.contains(&true))
        })
        .collect()
}

fn walks(moving: Vector2<f64>, turning: f64) -> Want {
    Want {
        what: 0,
        wish: Wish { moving, turning },
    }
}

/// How far it goes from one time to another.
fn way<const N: usize>(run: &[(State<f64, N>, bool)], from: f64, to: f64) -> Vector3<f64> {
    let at = |time: f64| run[(time / STEP) as usize - 1].0.pose.place;
    at(to) - at(from)
}

#[test]
fn it_goes_where_it_should_and_stops() {
    let run = humanoid(8.0, Vector3::zeros(), |time| {
        let moves = (1.0..5.0).contains(&time);
        walks(Vector2::new(if moves { 0.4 } else { 0.0 }, 0.0), 0.0)
    });
    let (far, rest) = (way(&run, 2.5, 4.5), way(&run, 7.0, 8.0));
    println!("{far} {rest}");
    assert!((far.x - 0.8).abs() < 0.1, "{far}");
    assert!(rest.norm() < 0.02, "{rest}");
}

#[test]
fn it_jogs_and_flies_in_between() {
    let run = humanoid(8.0, Vector3::zeros(), |time| Want {
        what: usize::from((3.0..6.0).contains(&time)),
        ..walks(
            Vector2::new(
                match time {
                    t if !(1.0..=7.0).contains(&t) => 0.0,
                    t if !(3.0..=6.0).contains(&t) => 0.5,
                    _ => 1.0,
                },
                0.0,
            ),
            0.0,
        )
    });
    let flies = |from: f64, to: f64| {
        let part = &run[(from / STEP) as usize..(to / STEP) as usize];
        part.iter().filter(|(_, touches)| !touches).count() as f64 / part.len() as f64
    };
    let far = way(&run, 4.0, 6.0);
    println!("{far} {} {}", flies(1.5, 3.0), flies(4.0, 6.0));
    assert!((far.x - 2.0).abs() < 0.4, "{far}");
    assert!(flies(4.0, 6.0) > 0.03);
    assert!(flies(1.5, 3.0) < 0.01);
}

/// How long no foot touches the ground, in s.
fn airtime(run: &[(State<f64, 29>, bool)]) -> f64 {
    run.iter().filter(|(_, touches)| !touches).count() as f64 * STEP
}

/// It stands and does one leap, for as long as somebody still wants that.
fn leaps(what: usize) -> Vec<(State<f64, 29>, bool)> {
    humanoid(4.5, Vector3::zeros(), |time| Want {
        what: if (1.0..1.3).contains(&time) { what } else { 0 },
        ..walks(Vector2::zeros(), 0.0)
    })
}

#[test]
fn it_jumps_ahead_and_back() {
    for (what, far) in [(2, 0.4), (5, -0.3)] {
        let run = leaps(what);
        let (jumped, rest) = (way(&run, 0.9, 4.0), way(&run, 4.0, 4.5));
        println!("{jumped} {rest} {}", airtime(&run));
        assert!((jumped.x - far).abs() < 0.08, "{jumped}");
        assert!(jumped.y.abs() < 0.08, "{jumped}");
        assert!(rest.norm() < 0.03, "{rest}");
        assert!(airtime(&run) > 0.25);
    }
}

#[test]
fn it_turns_in_the_air() {
    let run = leaps(3);
    let ahead = run.last().unwrap().0.pose.turn * Vector3::x();
    let turned = ahead.y.atan2(ahead.x);
    println!("{turned}");
    assert!(
        (turned - core::f64::consts::FRAC_PI_2).abs() < 0.15,
        "{turned}"
    );
}

/// Level up to the edge at that x, and then so much higher, if it `knows` that.
struct Ledge {
    edge: f64,
    rises: f64,
    knows: bool,
    /// How high it is in front of the edge, and how close to the edge no foot can stand.
    level: f64,
    bad: f64,
}

const LEDGE: Ledge = Ledge {
    edge: 0.38,
    rises: 0.2,
    knows: true,
    level: 0.0,
    bad: 0.12,
};

impl Terrain<f64> for Ledge {
    fn spot(&self, place: &Vector2<f64>) -> Option<Spot<f64>> {
        let is_there = place.x > self.edge;
        (self.knows || !is_there).then(|| Spot {
            height: self.level + if is_there { self.rises } else { 0.0 },
            up: Vector3::z(),
        })
    }

    fn safe(&self, place: &Vector2<f64>, within: f64) -> Option<Vector2<f64>> {
        let off = place.x - self.edge;
        let x = if off.abs() >= self.bad {
            place.x
        } else {
            self.edge + self.bad.copysign(off)
        };
        let safe = Vector2::new(x, place.y);
        self.spot(&safe)
            .map(|_| safe)
            .filter(|safe| (safe - place).norm() <= within)
    }
}

#[test]
fn it_only_leaps_if_it_knows_where_it_lands() {
    let climbs = Want {
        what: 4,
        ..walks(Vector2::zeros(), 0.0)
    };
    let edge = LEDGE.edge;
    for rises in [0.2, -0.2] {
        let [blind, sees] = [false, true].map(|knows| {
            let ground = Ledge {
                rises,
                knows,
                ..LEDGE
            };
            at_once(&g1::standing(), &ground, climbs, 0.0)
        });
        assert!(blind.0.leaps.is_none());
        assert!(sees.0.leaps.is_some());
        // Its plan knows how high the ground is there, and it lands behind the edge, not on it.
        let (_, mut strides) = sees;
        let last = strides.planner_mut().ahead().beats[19];
        let level = strides.planner_mut().ahead().beats[0].grounds[0];
        assert!((last.grounds[0] - level - rises).abs() < 1e-9);
        let lands = last.places.map(|place| place.unwrap().x);
        println!("{lands:?}");
        assert!(
            lands.iter().all(|x| (x - edge - 0.12).abs() < 0.01),
            "{lands:?}"
        );
    }
    // It sees all of it, but there is no place for a foot.
    let ground = Ledge { bad: 0.4, ..LEDGE };
    assert!(
        at_once(&g1::standing(), &ground, climbs, 0.0)
            .0
            .leaps
            .is_none()
    );
    // Whoever has no eyes believes that the ground goes on.
    assert!(
        at_once(&g1::standing(), &Unknown, climbs, 0.0)
            .0
            .leaps
            .is_some()
    );
}

#[test]
fn it_lands_straight_ahead_or_waits() {
    /// Level ground with a bad strip straight ahead up to there, and good ground right beside it.
    struct Strip(f64);
    impl Terrain<f64> for Strip {
        fn spot(&self, _: &Vector2<f64>) -> Option<Spot<f64>> {
            Some(Spot {
                height: 0.0,
                up: Vector3::z(),
            })
        }
        fn safe(&self, place: &Vector2<f64>, within: f64) -> Option<Vector2<f64>> {
            if place.x < 0.2 || place.x > self.0 || place.y.abs() > 0.02 {
                Some(*place)
            } else {
                (within > 0.05).then(|| Vector2::new(place.x, 0.03))
            }
        }
    }
    let jumps = Want {
        what: 2,
        ..walks(Vector2::zeros(), 0.0)
    };
    let lands = |until: f64| {
        let (go, mut strides) = at_once(&g1::standing(), &Strip(until), jumps, 0.0);
        let places = strides.planner_mut().ahead().beats[19].places;
        go.leaps.map(|_| {
            places
                .iter()
                .fold(Vector2::zeros(), |sum, place| sum + place.unwrap())
                / places.len() as f64
        })
    };
    let usual = lands(0.0).unwrap();
    let further = lands(usual.x + 0.05).unwrap();
    assert!(further.y.abs() < 1e-6, "{further}");
    assert!(
        (0.05..0.08).contains(&(further.x - usual.x)),
        "{usual} {further}"
    );
    assert!(lands(usual.x + 0.5).is_none());
}

/// It leaps, but its body does not move at all, and its feet say that. What it does and plans after some time.
fn leaps_in_its_mind(seconds: f64, touches: bool) -> (Go<29, 8>, Box<g1::Strides>) {
    let mut strides = Box::new(g1::strides(&g1::robot(), 0.4));
    let mut go = None;
    for k in 0..=(seconds / STEP) as u32 {
        let seen = Seen {
            state: g1::standing(),
            touching: [touches || k == 0; 8],
            wish: STAYS,
        };
        let wants = |_| Want {
            what: 2,
            ..walks(Vector2::zeros(), 0.0)
        };
        go = strides.step(&seen, wants, &Unknown, Elapsed::seconds(STEP));
    }
    (go.unwrap(), strides)
}

#[test]
fn it_keeps_light_feet_on_the_ground_until_it_leaves() {
    // It gathers for 0.4 s, and may stretch that a bit.
    let (go, _) = leaps_in_its_mind(0.25, false);
    assert!(go.leaps.is_some());
    assert!(
        go.aim
            .feet
            .iter()
            .all(|foot| matches!(foot, Step::Stands(_)))
    );
}

#[test]
fn it_comes_to_rest_from_where_it_really_landed() {
    let high: f64 = g1::robot().center_of_mass(&g1::standing()).z;
    // By then, it would have landed 7 cm lower and would still go down fast. But it stands.
    let (go, mut strides) = leaps_in_its_mind(0.75, true);
    assert!(go.leaps.is_some());
    let beat = strides.planner_mut().ahead().beats[0];
    println!("{} {high} {}", beat.height, beat.rising);
    assert!((beat.height - high).abs() < 0.02, "{}", beat.height);
    assert!(beat.rising.abs() < 0.1, "{}", beat.rising);
}

#[test]
fn it_finds_edges() {
    let look =
        |ground: &Ledge, x: f64| Brink::ahead(ground, &Vector2::new(x, 0.0), &Vector2::x(), 1.0);
    let ground = |rises, knows| Ledge {
        edge: 0.5,
        rises,
        knows,
        level: 0.3,
        ..LEDGE
    };
    let brink = look(&ground(-0.2, true), 0.0).unwrap();
    let [next, rises] = brink.next.unwrap();
    assert!(
        (brink.ends - 0.38).abs() < 0.021 && (next - 0.62).abs() < 0.021,
        "{brink:?}"
    );
    assert!((rises + 0.2).abs() < 1e-9);
    assert!(look(&ground(-0.2, false), 0.0).unwrap().next.is_none());
    assert!(look(&ground(-0.2, true), 0.7).is_none());
    assert!(look(&ground(-0.2, true), -0.7).is_none());
}

#[test]
fn an_explorer_goes_to_the_edge_and_leaps_there() {
    let pose = |x: f64| Pose {
        place: Vector3::new(x, 0.0, 0.75),
        ..g1::standing::<f64>().pose
    };
    // What it wants after it stood there for that long.
    let wants = |rises: f64, knows: bool, x: f64, seconds: f64| {
        let ground = Ledge {
            edge: 1.0,
            rises,
            knows,
            ..LEDGE
        };
        let mut explorer = Explorer::new(g1::LIMITS);
        let mut want = None;
        for k in 0..=(seconds / 0.1) as u32 {
            want = Some(explorer.wants(f64::from(k) * 0.11, &pose(x), &ground, false));
        }
        let want = want.unwrap();
        (want.what, want.wish.moving.x)
    };
    let (up, down) = (0.73, 0.70);
    assert!(wants(0.2, true, -0.5, 1.5) == (0, 0.4));
    assert!(wants(0.2, true, 0.4, 1.5) == (0, 0.2));
    // Too close, so it goes back.
    let (what, ahead) = wants(0.2, true, 0.84, 1.5);
    assert!(what == 0 && ahead < 0.0, "{ahead}");
    // First it stands there for a while.
    assert_eq!(wants(0.2, true, up, 0.4), (0, 0.0));
    assert_eq!(wants(0.2, true, up, 1.5), (4, 0.0));
    assert_eq!(wants(-0.2, true, down, 1.5), (7, 0.0));
    // Too high, or nobody knows.
    assert_eq!(wants(0.5, true, up, 1.5), (0, 0.0));
    assert_eq!(wants(-0.2, false, up, 1.5), (0, 0.0));
    // That is no edge.
    assert_eq!(wants(0.02, true, up, 1.5), (0, 0.4));
}

#[test]
fn a_shove_makes_it_step() {
    for push in [
        Vector3::new(250.0, 0.0, 0.0),
        Vector3::new(0.0, 250.0, 0.0),
        Vector3::new(-250.0, 0.0, 0.0),
    ] {
        // With its battery, it needs up to 5 s until it stands still again.
        let run = humanoid(9.0, push, |_| walks(Vector2::zeros(), 0.0));
        let (shoved, rest) = (way(&run, 3.0, 7.0), way(&run, 8.5, 9.0));
        println!("{shoved} {rest}");
        assert!(shoved.norm() > 0.05, "{shoved}");
        assert!(rest.norm() < 0.02, "{rest}");
    }
}

/// What it wants to do at first in this state. If it does not stand, it has walked or jogged on the spot in its mind for so long.
fn at_once(
    state: &State<f64, 29>,
    ground: &impl Terrain<f64>,
    want: Want,
    seconds: f64,
) -> (Go<29, 8>, Box<g1::Strides>) {
    let mut strides = Box::new(g1::strides(&g1::robot(), 0.4));
    let mut go = None;
    for _ in 0..=(seconds / STEP) as u32 {
        let seen = Seen {
            state: *state,
            touching: [true; 8],
            wish: STAYS,
        };
        go = strides.step(&seen, |_| want, ground, Elapsed::seconds(STEP));
    }
    (go.unwrap(), strides)
}

#[test]
fn it_stops_turning_and_gets_upright() {
    let stays = walks(Vector2::zeros(), 0.0);
    let turns = |state: &State<f64, 29>| at_once(state, &Unknown, stays, 0.0).0.turning;
    let upright = g1::standing::<f64>();
    assert!(turns(&upright).norm() < 1.0);
    let mut state = upright;
    state.speeds.turning = Vector3::new(0.3, 0.0, 0.0);
    assert!(turns(&state).x < -2.0, "{}", turns(&state));
    // Its base is upright, but its trunk is not. The waist bends ahead.
    let mut state = upright;
    state.positions[14] += 0.3;
    assert!(turns(&state).y < -2.0, "{}", turns(&state));
}

#[test]
fn in_a_jog_the_ground_pushes_harder_while_it_can() {
    let jogs = Want {
        what: 1,
        ..walks(Vector2::new(0.5, 0.0), 0.0)
    };
    let (_, mut strides) = at_once(&g1::standing(), &Unknown, jogs, 0.0);
    // It leans at first. The last 15 of 20 steps are one round of 0.6 s, in which the ground carries its weight on average.
    let beats = &strides.planner_mut().ahead().beats[5..];
    let push = |beat: &Beat<2>| beat.shares.iter().sum::<f64>();
    let mean = beats.iter().map(push).sum::<f64>() / 15.0;
    assert!((mean - 1.0).abs() < 0.02, "{mean}");
    assert!(beats.iter().any(|beat| push(beat) > 1.2));
}

/// Goes up along x.
struct Slope(f64);

impl Terrain<f64> for Slope {
    fn spot(&self, place: &Vector2<f64>) -> Option<Spot<f64>> {
        Some(Spot {
            height: self.0 * place.x,
            up: Vector3::new(-self.0, 0.0, 1.0).normalize(),
        })
    }
}

#[test]
fn it_plans_to_go_up_with_the_ground() {
    let goes = walks(Vector2::new(0.5, 0.0), 0.0);
    let (_, mut strides) = at_once(&g1::standing(), &Slope(0.1), goes, 0.0);
    let beats = &strides.planner_mut().ahead().beats;
    // 19 steps of 0.04 s with 0.5 m/s.
    let up = beats[19].height - beats[0].height;
    assert!((up - 0.038).abs() < 1e-3, "{up}");
}

#[test]
fn the_plan_decides_how_long_a_step_takes() {
    // After how many steps a foot lifts for the second time, if it falls back all the time and it is that bad to change the time of a step.
    let lifts = |haste: f64, speed: f64| {
        let mut state = g1::standing::<f64>();
        state.speeds.moving.x = speed;
        let mut strides = Box::new(g1::strides(&g1::robot(), 0.4));
        strides.planner_mut().ahead_mut().tastes.haste = haste;
        let (mut flew, mut count) = ([false; 2], 0);
        let lifts = |_: &u32| {
            let seen = Seen {
                state,
                // Its feet tell nothing while they are in the air.
                touching: core::array::from_fn(|f| !flew[f / 4]),
                wish: STAYS,
            };
            let wants = |_| walks(Vector2::new(0.1, 0.0), 0.0);
            let go = strides.step(&seen, wants, &Unknown, Elapsed::seconds(STEP));
            let feet = go.unwrap().aim.feet;
            let flies = [0, 4].map(|f| matches!(feet[f], Step::Swings(_)));
            count += u32::from((0..2).any(|g| flies[g] && !flew[g]));
            flew = flies;
            count == 2
        };
        (0..1000).find(lifts).unwrap()
    };
    // It leans for 0.12 s, and then each step takes half of 0.7 s.
    let (usual, free) = (lifts(1e6, -0.6), lifts(0.2, -0.6));
    println!("{usual} {free}");
    assert!(usual.abs_diff(235) < 3, "{usual}");
    assert!(free + 10 < usual, "{usual} {free}");
}

#[test]
fn four_legs_trot_with_the_same_code() {
    // Its plans have 33 inputs, and the matrices for that do not fit on the stack of a test.
    let thread = std::thread::Builder::new().stack_size(1 << 26);
    thread.spawn(trot).unwrap().join().unwrap();
}

fn trot() {
    let (robot, start) = (four_legs::robot(), four_legs::standing::<f64>());
    let trot = Rhythm {
        seconds: 0.5,
        lands: [0.0, 0.5, 0.5, 0.0],
        stays: 0.55,
        lift: 0.05,
    };
    let mut strides = Box::new(Stride::<12, 4, 4, 14, 20, 33, 16, 1>::new(
        robot,
        four_legs::feet(1.0),
        [0, 1, 2, 3],
        [Move::Goes(trot)],
        &start,
        0.6,
    ));
    let control = four_legs::control::<f64>(0.4).with_center([true; 3]);
    let mut world = World::new(robot, four_legs::feet(0.6), start);
    let mut run = Vec::new();
    for k in 0..(6.0 / STEP) as u32 {
        let time = f64::from(k) * STEP;
        let seen = Seen {
            state: world.state,
            touching: world.touching(),
            wish: STAYS,
        };
        let wants = |later: f64| {
            let moves = (1.0..5.0).contains(&(time + later));
            walks(Vector2::new(if moves { 0.5 } else { 0.0 }, 0.0), 0.0)
        };
        let go = strides
            .step(&seen, wants, &Unknown, Elapsed::seconds(STEP))
            .unwrap();
        let pulls = go.pulls(&robot, &world.state, &[2.0, 2.0, 0.0]);
        let effort = control
            .step_towards::<3, 21, 0, 44>(&world.state, &go.aim, &pulls, &[])
            .unwrap();
        world.step(&effort.torques.cast(), &Vector3::zeros());
        run.push((world.state, true));
    }
    let far = way(&run, 2.5, 4.5);
    println!("{far} {}", world.state.pose.place);
    assert!((far.x - 1.0).abs() < 0.2, "{far}");
    assert!(world.state.pose.place.z > 0.8 * start.pose.place.z);
}

/// An edge as [`Ledge`], but what lies below a foot close to it is something between both sides, as for a real map.
struct Smeared(Ledge);

impl Terrain<f64> for Smeared {
    fn spot(&self, place: &Vector2<f64>) -> Option<Spot<f64>> {
        let Ledge {
            edge, rises, bad, ..
        } = self.0;
        let part = f64::midpoint((place.x - edge) / bad, 1.0);
        Some(Spot {
            height: rises * part.clamp(0.0, 1.0),
            up: if (0.0..1.0).contains(&part) {
                Vector3::new(-rises, 0.0, 2.0 * bad).normalize()
            } else {
                Vector3::z()
            },
        })
    }

    fn safe(&self, place: &Vector2<f64>, within: f64) -> Option<Vector2<f64>> {
        self.0.safe(place, within)
    }
}

#[test]
fn an_edge_is_no_slope() {
    let ground = Smeared(Ledge { edge: 0.2, ..LEDGE });
    let goes = walks(Vector2::new(0.4, 0.0), 0.0);
    let (go, mut strides) = at_once(&g1::standing(), &ground, goes, 0.0);
    // It does not plan to rise before it is there, and its feet push straight up.
    let beats = strides.planner_mut().ahead().beats;
    let up = beats.iter().map(|beat| beat.height - beats[0].height);
    assert!(up.fold(0.0, f64::max) < 1e-6);
    for foot in go.aim.feet {
        let Step::Stands(up) = foot else { panic!() };
        assert!((up - Vector3::z()).norm() < 1e-9, "{up}");
    }
}

#[test]
fn no_foot_steps_on_an_edge() {
    // It falls ahead, so its next step has to be long, and it would land on the edge.
    let lands = |ground: &Ledge| {
        let mut state = g1::standing::<f64>();
        state.speeds.moving.x = 0.6;
        let mut strides = Box::new(g1::strides(&g1::robot(), 0.4));
        let mut goal = None;
        for _ in 0..250 {
            let flies = goal.is_some();
            let seen = Seen {
                state,
                touching: core::array::from_fn(|f| f >= 4 || !flies),
                wish: STAYS,
            };
            let wants = |_| walks(Vector2::new(0.4, 0.0), 0.0);
            let go = strides
                .step(&seen, wants, ground, Elapsed::seconds(STEP))
                .unwrap();
            if let Some(g) = [0, 4]
                .iter()
                .position(|f| matches!(go.aim.feet[*f], Step::Swings(_)))
            {
                goal = Some(strides.goals()[g].x);
            }
        }
        goal.unwrap()
    };
    let free = lands(&Ledge { bad: 0.0, ..LEDGE });
    let edge = Ledge {
        edge: free + 0.05,
        ..LEDGE
    };
    let kept = lands(&edge);
    println!("{free} {kept}");
    assert!(kept < free - 0.04, "{free} {kept}");
}

#[test]
fn it_does_not_learn_from_a_start() {
    // It stands still and somebody wants it to be faster all the time. That is no error of the plan.
    let mut strides = Box::new(g1::strides(&g1::robot(), 0.4));
    let plan = |strides: &mut g1::Strides, wish: f64| {
        let seen = Seen {
            state: g1::standing(),
            touching: [true; 8],
            wish: STAYS,
        };
        let wants = |_| walks(Vector2::new(wish, 0.0), 0.0);
        strides
            .step(&seen, wants, &Unknown, Elapsed::seconds(STEP))
            .unwrap();
        strides.planner_mut().ahead().beats[0].moving.x - wish
    };
    let mut more = 0.0;
    for k in 0..1000 {
        more = plan(&mut strides, 0.1 + 0.0005 * f64::from(k));
    }
    // The last plan may be up to 5 steps old, and somebody wants a bit more in each step. If it had learned something, this would be above 0.
    assert!(more < 1e-9 && more > -0.0026, "{more}");
    // But if it stays too slow, it learns that.
    for _ in 0..1000 {
        more = plan(&mut strides, 0.6);
    }
    assert!(more > 0.05, "{more}");
}

#[test]
fn an_explorer_is_not_fooled_by_specks_and_passed_edges() {
    /// Level ground with a bad place, and an edge behind that.
    struct Speck(Ledge, f64);
    impl Terrain<f64> for Speck {
        fn spot(&self, place: &Vector2<f64>) -> Option<Spot<f64>> {
            self.0.spot(place)
        }
        fn safe(&self, place: &Vector2<f64>, within: f64) -> Option<Vector2<f64>> {
            self.0
                .safe(place, within)
                .filter(|place| (place.x - self.1).abs() > 0.1)
        }
    }
    let speed = |ground: &Speck, x: f64| {
        let pose = Pose {
            place: Vector3::new(x, 0.0, 0.75),
            ..g1::standing::<f64>().pose
        };
        let want = Explorer::new(g1::LIMITS).wants(0.0, &pose, ground, false);
        want.wish.moving.x
    };
    let ground = Speck(Ledge { edge: 1.0, ..LEDGE }, 0.6);
    // It slows down for the edge, although a speck comes first.
    assert!((speed(&ground, 0.4) - 0.2).abs() < 1e-9);
    // It stands too close, with its middle above the bad ground. Then it goes back.
    assert!(speed(&ground, 0.95) < 0.0);
    // It just got up there, so that edge does not matter any more.
    assert!((speed(&ground, 1.2) - 0.4).abs() < 1e-9);
    assert!((speed(&ground, 1.15) - 0.4).abs() < 1e-9);
}
