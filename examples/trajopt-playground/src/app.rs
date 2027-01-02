//! egui front end: lessons and controls on the left, the pendulum and its angle against its speed at the top, and the
//! torque and the gaps below.

use std::{f64::consts::PI, ops::RangeInclusive};

use eframe::egui::{self, Color32, CornerRadius, Key, RichText, Sense, Stroke, Vec2};
use egui_plot::{
    GridMark, HLine, Line, LineStyle, MarkerShape, Plot, PlotBounds, PlotPoints, PlotUi, Points,
    Polygon, VLine,
};

use crate::{
    lesson::LESSONS,
    plan::{Film, Frame, Outcome, State, TOP, Task},
    play::{Playback, REST},
};

const BLUE: Color32 = Color32::from_rgb(70, 150, 230);
const ORANGE: Color32 = Color32::from_rgb(230, 130, 40);
const GREEN: Color32 = Color32::from_rgb(20, 170, 125);
const GRAY: Color32 = Color32::from_rgb(140, 140, 140);
const RED: Color32 = Color32::from_rgb(220, 70, 60);
/// How many knots a plan can have.
const KNOTS: RangeInclusive<usize> = 4..=31;
/// The most points between the ends of a guess.
const MOST_POINTS: usize = 4;
/// How close the mouse must be to a point of the guess to grab it, in pixels.
const GRAB: f32 = 14.0;
/// How long the finished plan stands still before the pendulum plays it, in s.
const PAUSE: f64 = 1.0;
/// How much a shove changes the speed, in rad/s.
const SHOVE: f64 = 1.5;
/// Gaps smaller than this are as good as closed, in rad or rad/s.
const CLOSED: f64 = 1e-3;

/// The lowest and the highest angle and speed in a plot.
type Room = ((f64, f64), (f64, f64));

/// Whether time passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pace {
    Waiting,
    /// It waits again after this round of the solver.
    OneRound,
    Running,
}

/// The application state.
#[derive(Debug)]
pub struct TrajoptApp {
    task: Task,
    /// The guess of `task`, as the solver sees it.
    first: Frame,
    /// What became of it. `None` until somebody asks.
    film: Option<Film>,
    /// The round on the screen.
    round: usize,
    pace: Pace,
    /// Time since the last round, in rounds. At the end, time since then in seconds.
    waited: f64,
    /// Rounds per second.
    rate: f64,
    playback: Option<Playback>,
    /// Seconds of the pendulum per second.
    speed: f64,
    mass: f64,
    has_feedback: bool,
    /// The point of the guess that the mouse holds, and what the plot showed when it took it. The plot must not
    /// move meanwhile, or the point would run away from the mouse.
    grabbed: Option<(usize, Room)>,
    lesson: usize,
    variant: usize,
    message: Option<String>,
}

impl Default for TrajoptApp {
    fn default() -> Self {
        let settings = LESSONS[0].variants[0];
        let task = settings.task();
        Self {
            first: task.first(),
            task,
            film: None,
            round: 0,
            pace: Pace::Waiting,
            waited: 0.0,
            rate: 4.0,
            playback: None,
            speed: 0.5,
            mass: settings.mass,
            has_feedback: settings.has_feedback,
            grabbed: None,
            lesson: 0,
            variant: 0,
            message: None,
        }
    }
}

impl TrajoptApp {
    fn load(&mut self, lesson: usize, variant: usize) {
        let settings = LESSONS[lesson].variants[variant];
        self.lesson = lesson;
        self.variant = variant;
        self.mass = settings.mass;
        self.has_feedback = settings.has_feedback;
        self.set(settings.task());
        self.pace = Pace::Running;
    }

    /// Starts over with another task.
    fn set(&mut self, task: Task) {
        self.first = task.first();
        self.task = task;
        self.film = None;
        self.rewind();
    }

    /// Back to the guess.
    fn rewind(&mut self) {
        self.round = 0;
        self.waited = 0.0;
        self.pace = Pace::Waiting;
        self.playback = None;
        self.message = None;
    }

    /// What is on the screen.
    fn frame(&self) -> &Frame {
        self.film
            .as_ref()
            .map_or(&self.first, |film| &film.frames[self.round])
    }

    /// Whether the last round is on the screen.
    fn is_done(&self) -> bool {
        let film = self.film.as_ref();
        film.is_some_and(|film| self.round + 1 == film.frames.len())
    }

    /// Whether there is a plan on the screen.
    fn is_solved(&self) -> bool {
        let film = self.film.as_ref();
        self.is_done() && film.is_some_and(|film| film.outcome == Outcome::Solved)
    }

    fn play(&mut self) {
        let Some(plan) = self.film.as_ref().and_then(Film::plan) else {
            return;
        };
        match Playback::new(plan, self.task.torque) {
            Ok(playback) => {
                self.playback = Some(playback);
                self.pace = Pace::Running;
            }
            Err(e) => {
                self.message = Some(format!("no feedback along this plan: {e}"));
                self.pace = Pace::Waiting;
            }
        }
    }

    fn pass(&mut self, seconds: f64) {
        if self.pace == Pace::Waiting {
            return;
        }
        if let Some(playback) = &mut self.playback {
            playback.mass = self.mass;
            playback.has_feedback = self.has_feedback;
            playback.advance(seconds * self.speed);
            if playback.is_over() {
                self.pace = Pace::Waiting;
            }
            return;
        }
        let last = self
            .film
            .get_or_insert_with(|| self.task.solve())
            .frames
            .len()
            - 1;
        if self.round == last {
            self.waited += seconds;
            if !self.is_solved() || self.pace == Pace::OneRound {
                self.pace = Pace::Waiting;
            } else if self.waited >= PAUSE {
                self.play();
            }
            return;
        }
        self.waited += match self.pace {
            Pace::OneRound => 1.0,
            _ => seconds * self.rate,
        };
        while self.waited >= 1.0 && self.round < last {
            self.waited -= 1.0;
            self.round += 1;
        }
        if self.round == last {
            self.waited = 0.0;
        }
        if self.pace == Pace::OneRound {
            self.pace = Pace::Waiting;
            self.waited = 0.0;
        }
    }

    // ---------------------------------------------------------------- controls

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("Trajectory optimization playground");
        self.lesson_ui(ui);
        ui.separator();
        self.solver_ui(ui);
        ui.separator();
        self.task_ui(ui);
        ui.separator();
        self.real_ui(ui);
        if let Some(message) = &self.message {
            ui.colored_label(RED, message);
        }
    }

    fn lesson_ui(&mut self, ui: &mut egui::Ui) {
        for (i, lesson) in LESSONS.iter().enumerate() {
            if ui.selectable_label(i == self.lesson, lesson.name).clicked() {
                self.load(i, 0);
            }
        }
        ui.add_space(4.0);
        ui.label(LESSONS[self.lesson].text);
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            for (i, variant) in LESSONS[self.lesson].variants.iter().enumerate() {
                let is_on = i == self.variant && variant.task() == self.task;
                let button = egui::Button::new(variant.name).selected(is_on);
                if ui.add(button).clicked() {
                    self.load(self.lesson, i);
                }
            }
        });
    }

    fn solver_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let is_running = self.pace == Pace::Running;
            let name = match (is_running, &self.playback) {
                (true, _) => "Pause",
                (false, Some(run)) if run.is_over() => "Play again",
                (false, Some(_)) => "Go on",
                (false, None) if self.is_solved() => "Play the plan",
                (false, None) => "Solve",
            };
            let is_stuck = self.is_done() && !self.is_solved();
            if ui
                .add_enabled(!is_stuck, egui::Button::new(name))
                .on_hover_text("Space")
                .clicked()
            {
                self.toggle();
            }
            let can_step = !is_running && !self.is_done();
            if ui
                .add_enabled(can_step, egui::Button::new("One round"))
                .on_hover_text("Right arrow: one round of the solver")
                .clicked()
            {
                self.pace = Pace::OneRound;
            }
            if ui.button("Back to the guess").clicked() {
                self.rewind();
            }
        });
        ui.add(
            egui::Slider::new(&mut self.rate, 1.0..=30.0)
                .logarithmic(true)
                .max_decimals(0)
                .text("rounds per second"),
        );
    }

    fn toggle(&mut self) {
        if self.pace == Pace::Running {
            self.pace = Pace::Waiting;
            return;
        }
        let is_over = self.playback.as_ref().is_some_and(Playback::is_over);
        if is_over || (self.playback.is_none() && self.is_solved()) {
            self.play();
        } else {
            self.pace = Pace::Running;
        }
    }

    fn task_ui(&mut self, ui: &mut egui::Ui) {
        let mut task = self.task.clone();
        ui.horizontal(|ui| {
            ui.strong("Guess");
            let count = task.guess.via.len();
            let more = ui.add_enabled(count < MOST_POINTS, egui::Button::new("add a point"));
            if more.clicked() {
                let last = task.guess.via.last().copied().unwrap_or_default();
                task.guess.via.push((last + TOP) * 0.5);
            }
            let less = ui.add_enabled(count > 0, egui::Button::new("remove one"));
            if less.clicked() {
                task.guess.via.pop();
            }
        });
        ui.add(
            egui::Slider::new(&mut task.guess.seconds, 0.5..=6.0)
                .suffix(" s")
                .text("how long"),
        );
        ui.strong("Problem");
        ui.add(egui::Slider::new(&mut task.knots, KNOTS).text("dots (knots)"));
        ui.add(
            egui::Slider::new(&mut task.torque, 0.5..=8.0)
                .suffix(" N m")
                .text("most torque"),
        );
        ui.add(egui::Slider::new(&mut task.price, 0.0..=30.0).text("cost of a second"))
            .on_hover_text("Compared to a torque of 1 N m for a second.");
        if task != self.task {
            self.set(task);
        }
    }

    fn real_ui(&mut self, ui: &mut egui::Ui) {
        ui.strong("Real pendulum");
        ui.checkbox(&mut self.has_feedback, "feedback (LQR along the plan)");
        ui.add(
            egui::Slider::new(&mut self.mass, 0.7..=1.5)
                .suffix(" kg")
                .text("real mass"),
        )
        .on_hover_text("The plan always believes in 1 kg.");
        ui.add(
            egui::Slider::new(&mut self.speed, 0.1..=2.0)
                .logarithmic(true)
                .max_decimals(1)
                .suffix("×")
                .text("speed of time"),
        );
        ui.horizontal(|ui| {
            ui.label("Shove it");
            let can = self.playback.as_ref().is_some_and(|run| !run.is_over());
            for (name, side) in [("to the left", -1.0), ("to the right", 1.0)] {
                let button = ui.add_enabled(can, egui::Button::new(name));
                if button.clicked()
                    && let Some(run) = &mut self.playback
                {
                    // Down there, a growing angle moves it to the right. Up there, to the left.
                    run.shove(side * SHOVE * run.state().x.cos().signum());
                }
            }
        });
    }

    fn keys(&mut self, ui: &egui::Ui) {
        if ui.ctx().memory(|m| m.focused().is_some()) {
            return;
        }
        let is_stuck = self.is_done() && !self.is_solved();
        if !is_stuck && ui.input(|i| i.key_pressed(Key::Space)) {
            self.toggle();
        }
        if self.pace == Pace::Waiting
            && !self.is_done()
            && ui.input(|i| i.key_pressed(Key::ArrowRight))
        {
            self.pace = Pace::OneRound;
        }
    }

    // ---------------------------------------------------------------- the pendulum

    fn pendulum(&self, ui: &mut egui::Ui, size: f32) {
        let (response, painter) = ui.allocate_painter(Vec2::splat(size), Sense::hover());
        let rect = response.rect;
        painter.rect_filled(rect, CornerRadius::same(4), ui.visuals().extreme_bg_color);
        let pivot = rect.center();
        let length = size * 0.38;
        let bob = |angle: f64| {
            let (sin, cos) = angle.sin_cos();
            pivot + Vec2::new(sin as f32, cos as f32) * length
        };
        let rod = |angle: f64, color: Color32, width: f32, radius: f32| {
            painter.line_segment([pivot, bob(angle)], Stroke::new(width, color));
            painter.circle_filled(bob(angle), radius, color);
        };
        painter.circle_stroke(bob(PI), 13.0, Stroke::new(1.5, GREEN));
        if let Some(run) = &self.playback {
            let planned = run.planned().x;
            painter.line_segment([pivot, bob(planned)], Stroke::new(2.0, BLUE));
            painter.circle_stroke(bob(planned), 11.0, Stroke::new(2.0, BLUE));
            rod(run.state().x, ORANGE, 4.0, 9.0);
        } else {
            let states = &self.frame().path.states;
            for state in states {
                rod(state.x, BLUE.gamma_multiply(0.45), 1.5, 4.0);
            }
        }
        painter.circle_filled(pivot, 4.0, GRAY);
    }

    fn readouts(&self, ui: &mut egui::Ui) {
        let frame = self.frame();
        let gap = frame.worst_gap();
        let rows = [
            ("round", self.round.to_string()),
            ("largest gap", format!("{gap:.3}")),
            ("cost", format!("{:.2}", frame.cost)),
            ("takes", format!("{:.2} s", frame.path.end())),
        ];
        egui::Grid::new("readouts")
            .striped(true)
            .spacing([16.0, 5.0])
            .show(ui, |ui| {
                for (name, value) in rows {
                    ui.label(name);
                    ui.label(RichText::new(value).color(BLUE).strong());
                    ui.end_row();
                }
            });
        let (text, color) = self.verdict(gap);
        ui.colored_label(color, text);
    }

    /// What to make of it all.
    fn verdict(&self, gap: f64) -> (String, Color32) {
        if let Some(run) = &self.playback {
            return match run.miss() {
                None => ("Blue: the plan. Orange: the real one.".into(), ORANGE),
                Some(miss) if miss < 0.1 => (format!("Arrived, {miss:.3} rad off."), GREEN),
                Some(miss) => (format!("Missed the top by {miss:.1} rad."), RED),
            };
        }
        match self.film.as_ref().filter(|_| self.is_done()) {
            None if self.round == 0 => ("The guess. Red: gaps.".into(), GRAY),
            None => ("Solving…".into(), GRAY),
            Some(film) => match film.outcome {
                Outcome::Solved if gap < 0.02 => ("Solved, and the gaps are closed.".into(), GREEN),
                Outcome::Solved => ("Solved, but gaps are left.".into(), RED),
                Outcome::Stuck(_) => ("Stuck: no way near this guess.".into(), RED),
            },
        }
    }

    // ---------------------------------------------------------------- angle and speed

    fn phase_plot(&mut self, ui: &mut egui::Ui, height: f32) {
        let can_edit = self.round == 0 && self.playback.is_none();
        let mut via = self.task.guess.via.clone();
        let mut grabbed = self.grabbed.filter(|(i, _)| can_edit && *i < via.len());
        let (x, y) = grabbed.map_or_else(|| self.room(), |(_, room)| room);
        plot("phase", height)
            .x_axis_label("angle (rad): 0 is down, π is up")
            .y_axis_label("speed (rad/s)")
            .y_grid_spacer(egui_plot::uniform_grid_spacer(|_| [20.0, 5.0, 1.0]))
            .show(ui, |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([x.0, y.0], [x.1, y.1]));
                p.hline(HLine::new("", 0.0).color(GRAY).width(0.5));
                let response = p.response().clone();
                if can_edit {
                    if response.drag_started_by(egui::PointerButton::Primary)
                        && let Some(mouse) = response.interact_pointer_pos()
                    {
                        let far = |state: &State| {
                            p.screen_from_plot([state.x, state.y].into())
                                .distance(mouse)
                        };
                        grabbed = (0..via.len())
                            .filter(|&i| far(&via[i]) < GRAB)
                            .min_by(|&a, &b| far(&via[a]).total_cmp(&far(&via[b])))
                            .map(|i| (i, (x, y)));
                    }
                    if let (Some((i, _)), Some(mouse)) = (grabbed, p.pointer_coordinate())
                        && response.dragged_by(egui::PointerButton::Primary)
                    {
                        via[i] = State::new(mouse.x.clamp(x.0, x.1), mouse.y.clamp(y.0, y.1));
                    }
                }
                if !response.dragged() {
                    grabbed = None;
                }
                self.draw_phase(p, can_edit);
            });
        self.grabbed = grabbed;
        if via != self.task.guess.via {
            let mut task = self.task.clone();
            task.guess.via = via;
            self.set(task);
        }
    }

    fn draw_phase(&self, p: &mut PlotUi<'_>, can_edit: bool) {
        let frame = self.frame();
        let guess: Vec<[f64; 2]> = self.task.guess.points().iter().map(at).collect();
        p.line(
            Line::new("guess", guess)
                .color(GRAY)
                .style(LineStyle::Dashed { length: 6.0 })
                .width(1.5),
        );
        let quiet = if self.playback.is_some() { 0.6 } else { 1.0 };
        let blue = BLUE.gamma_multiply(quiet);
        for flight in &frame.flights {
            let way: Vec<[f64; 2]> = flight.iter().map(at).collect();
            p.line(solid("plan", way).color(blue).width(2.0));
        }
        for [end, next] in frame.gaps() {
            if (next - end).amax() > CLOSED {
                p.line(
                    solid("gap", vec![at(&end), at(&next)])
                        .color(RED)
                        .width(2.0),
                );
            }
        }
        let dots: Vec<[f64; 2]> = frame.path.states.iter().map(at).collect();
        p.points(Points::new("dots", dots).color(blue).radius(3.5));
        if can_edit {
            let via: Vec<[f64; 2]> = self.task.guess.via.iter().map(at).collect();
            p.points(
                Points::new("handles", via)
                    .shape(MarkerShape::Square)
                    .color(GRAY)
                    .radius(8.0),
            );
        }
        if let Some(run) = &self.playback {
            let mut way: Vec<[f64; 2]> = run
                .moments()
                .iter()
                .step_by(5)
                .map(|m| at(&m.state))
                .collect();
            way.push(at(&run.state()));
            p.line(solid("real", way).color(ORANGE).width(3.0));
            let here = vec![at(&run.state())];
            p.points(Points::new("real", here).color(ORANGE).radius(6.0));
        }
        p.points(
            Points::new("goal", vec![at(&TOP)])
                .shape(MarkerShape::Diamond)
                .color(GREEN)
                .radius(7.0),
        );
    }

    /// From where to where the plot of angle and speed has to go.
    fn room(&self) -> Room {
        let (mut x, mut y) = ((-1.5_f64, PI), (-4.0_f64, 8.0_f64));
        let frame = self.frame();
        let real = self.playback.as_ref().map_or(&[][..], Playback::moments);
        for state in (frame.path.states.iter())
            .chain(frame.flights.iter().flatten())
            .chain(&self.task.guess.via)
            .chain(real.iter().map(|m| &m.state))
        {
            x = (x.0.min(state.x), x.1.max(state.x));
            y = (y.0.min(state.y), y.1.max(state.y));
        }
        ((x.0 - 0.4, x.1 + 0.4), (y.0 - 1.0, y.1 + 1.0))
    }

    // ---------------------------------------------------------------- torque and gaps

    fn torque_plot(&self, ui: &mut egui::Ui, height: f32) {
        let path = &self.frame().path;
        let (limit, high) = (self.task.torque, self.task.torque * 1.35);
        let end = match &self.playback {
            Some(_) => path.end() + REST,
            None => path.end().max(2.0) * 1.05,
        };
        plot("torque", height)
            .x_axis_label("time (s)")
            .y_axis_label("torque (N m)")
            .y_grid_spacer(egui_plot::uniform_grid_spacer(|_| [4.0, 2.0, 1.0]))
            .show(ui, |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([0.0, -high], [end, high]));
                forbid(p, limit, high, end);
                p.hline(HLine::new("", 0.0).color(GRAY).width(0.5));
                let planned: Vec<[f64; 2]> = (path.times.iter().zip(&path.inputs))
                    .map(|(&t, u)| [t, u[0]])
                    .collect();
                p.line(solid("plan", planned.clone()).color(BLUE).width(2.0));
                p.points(Points::new("dots", planned).color(BLUE).radius(3.0));
                if let Some(run) = &self.playback {
                    let real: Vec<[f64; 2]> = (run.moments().iter().step_by(5))
                        .map(|m| [m.time, m.torque])
                        .collect();
                    p.line(solid("real", real).color(ORANGE).width(2.5));
                    p.vline(VLine::new("now", run.time()).color(GRAY).width(1.0));
                }
            });
    }

    fn gap_plot(&self, ui: &mut egui::Ui, height: f32) {
        let rounds = self.film.as_ref().map_or(0, |film| film.frames.len() - 1);
        let gaps: Vec<[f64; 2]> = match &self.film {
            Some(film) => (film.frames[..=self.round].iter().enumerate())
                .map(|(k, frame)| [k as f64, frame.worst_gap().max(1e-6).log10()])
                .collect(),
            None => vec![[0.0, self.first.worst_gap().max(1e-6).log10()]],
        };
        let high = gaps.iter().map(|g| g[1]).fold(1.0, f64::max) + 0.3;
        let low = gaps.iter().map(|g| g[1]).fold(-3.0, f64::min) - 0.3;
        let power = |mark: GridMark, _: &RangeInclusive<f64>| {
            let exponent = mark.value.round();
            if (mark.value - exponent).abs() < 1e-6 {
                format!("{}", 10_f64.powf(exponent))
            } else {
                String::new()
            }
        };
        plot("gaps", height)
            .x_axis_label("round")
            .x_grid_spacer(egui_plot::uniform_grid_spacer(|_| [100.0, 20.0, 5.0]))
            .y_axis_label("largest gap")
            .y_axis_formatter(power)
            .y_grid_spacer(egui_plot::uniform_grid_spacer(|_| [4.0, 2.0, 1.0]))
            .show(ui, |p| {
                let end = rounds.max(20) as f64 * 1.03;
                p.set_plot_bounds(PlotBounds::from_min_max([0.0, low], [end, high]));
                p.line(solid("gap", gaps.clone()).color(RED).width(2.0));
                p.points(Points::new("rounds", gaps).color(RED).radius(2.5));
            });
    }
}

/// A state as a point in the plot of angle and speed.
fn at(state: &State) -> [f64; 2] {
    [state.x, state.y]
}

/// A plot that only shows, and cannot be moved.
fn plot<'a>(id: &str, height: f32) -> Plot<'a> {
    Plot::new(id.to_owned())
        .height(height)
        .y_axis_min_width(44.0)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .allow_double_click_reset(false)
        .show_x(false)
        .show_y(false)
}

/// A line that may jump. Without this, the plot would fill the area between the points around each jump.
fn solid<'a>(name: &str, points: impl Into<PlotPoints<'a>>) -> Line<'a> {
    Line::new(name, points).allow_band(false)
}

/// Shades everything beyond a limit.
fn forbid(p: &mut PlotUi<'_>, limit: f64, high: f64, end: f64) {
    for side in [-1.0, 1.0] {
        let (near, far) = (side * limit, side * high);
        let area = vec![[0.0, near], [end, near], [end, far], [0.0, far]];
        p.polygon(
            Polygon::new("not allowed", area)
                .fill_color(RED.gamma_multiply(0.18))
                .stroke(Stroke::NONE),
        );
        p.hline(HLine::new("", near).color(RED).width(1.0));
    }
}

impl eframe::App for TrajoptApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.keys(ui);
        // After a pause of the window, do not try to catch up.
        self.pass(f64::from(ui.input(|i| i.stable_dt)).min(0.1));

        egui::Panel::left("controls")
            .resizable(true)
            .default_size(350.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.controls(ui));
            });
        egui::CentralPanel::default().show(ui, |ui| {
            let height = ui.available_height() - 12.0;
            let top = height * 0.6;
            let side = (top - 130.0).clamp(120.0, 260.0);
            ui.horizontal_top(|ui| {
                ui.vertical(|ui| {
                    ui.set_width(side);
                    self.pendulum(ui, side);
                    self.readouts(ui);
                });
                self.phase_plot(ui, top);
            });
            ui.columns(2, |cols| {
                self.torque_plot(&mut cols[0], height - top);
                self.gap_plot(&mut cols[1], height - top);
            });
        });
        if self.pace != Pace::Waiting {
            ui.ctx().request_repaint();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(app: &mut TrajoptApp, seconds: f64) {
        for _ in 0..(seconds * 50.0) as usize {
            app.pass(0.02);
        }
    }

    #[test]
    fn it_solves_then_plays_then_waits() {
        let mut app = TrajoptApp::default();
        run(&mut app, 1.0);
        assert!(app.film.is_none());
        app.load(0, 0);
        run(&mut app, 3.0);
        assert!((10..=12).contains(&app.round), "{}", app.round);
        run(&mut app, 3.5);
        assert!(app.is_solved());
        run(&mut app, 2.0);
        assert!(app.playback.is_some());
        run(&mut app, 10.0);
        assert!(app.playback.as_ref().is_some_and(Playback::is_over));
        assert_eq!(app.pace, Pace::Waiting);
        app.toggle();
        assert!(app.playback.as_ref().is_some_and(|run| run.time() == 0.0));
    }

    #[test]
    fn one_round_is_one_round() {
        let mut app = TrajoptApp::default();
        for round in 1..=3 {
            app.pace = Pace::OneRound;
            run(&mut app, 1.0);
            assert_eq!(app.round, round);
        }
    }

    #[test]
    fn a_change_goes_back_to_the_guess() {
        let mut app = TrajoptApp::default();
        app.load(0, 0);
        run(&mut app, 2.0);
        let mut task = app.task.clone();
        task.guess.via.push(State::new(-1.0, 0.0));
        app.set(task);
        assert_eq!((app.round, app.pace), (0, Pace::Waiting));
        assert_eq!(app.frame(), &app.task.first());
    }

    #[test]
    fn a_stuck_solver_stops_without_a_plan_to_play() {
        let mut app = TrajoptApp::default();
        app.load(1, 2);
        run(&mut app, 40.0);
        assert!(app.is_done() && !app.is_solved());
        assert!(app.playback.is_none());
        assert_eq!(app.pace, Pace::Waiting);
    }

    #[test]
    fn every_lesson_and_variant_loads() {
        let mut app = TrajoptApp {
            rate: 30.0,
            ..TrajoptApp::default()
        };
        for (i, lesson) in LESSONS.iter().enumerate() {
            for variant in 0..lesson.variants.len() {
                app.load(i, variant);
                run(&mut app, 30.0);
                assert_eq!(app.message, None);
                assert_eq!(app.pace, Pace::Waiting);
            }
        }
    }
}
