//! egui front end: lessons and controls on the left, the ice at the top, and position, speed and force over
//! time below.

use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Key, Pos2, Rect, RichText, Sense, Stroke,
    StrokeKind, Vec2,
};
use egui_plot::{
    HLine, Line, LineStyle, Plot, PlotBounds, PlotPoints, PlotUi, Points, Polygon, VLine,
};
use skeg::optimize::Status;

use crate::{
    lesson::{LESSONS, TARGET},
    sim::{BELIEVED_MASS, Brick, DT, LENGTHS, Plan, Settings, Simulation, State, slide},
};

const BLUE: Color32 = Color32::from_rgb(70, 150, 230);
const ORANGE: Color32 = Color32::from_rgb(230, 130, 40);
const GREEN: Color32 = Color32::from_rgb(20, 170, 125);
const GRAY: Color32 = Color32::from_rgb(140, 140, 140);
const RED: Color32 = Color32::from_rgb(220, 70, 60);
/// The ice ends this far from the middle, in m.
const ICE: f64 = 7.5;
/// The farthest target, in m.
const FARTHEST: f64 = 5.0;
/// How much of the past and of the future the plots show, in s.
const PAST: f64 = 5.0;
const FUTURE: f64 = 8.5;
/// How much a shove changes the speed, in m/s.
const SHOVE: f64 = 1.0;
/// How many points a step has in the plots, because it is a curve.
const SMOOTH: usize = 4;

/// One row of the readouts: its name, its unit, and where to find the number.
type Readout = (&'static str, &'static str, fn(&Brick) -> f64);

/// Whether time passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pace {
    /// The brick waits at the end of a step.
    Waiting,
    /// It stops after this step.
    OneStep,
    Running,
}

/// The application state.
#[derive(Debug)]
pub struct MpcApp {
    sim: Simulation,
    /// What the controls say. The simulation gets it at the end of a step.
    settings: Settings,
    target: f64,
    shove: f64,
    pace: Pace,
    /// How much of the present step is over, from 0 to 1.
    progress: f64,
    /// Simulated seconds per second.
    speed: f64,
    lesson: usize,
    variant: usize,
    shows_old: bool,
    shows_lqr: bool,
    message: Option<String>,
}

impl Default for MpcApp {
    fn default() -> Self {
        let settings = LESSONS[0].variants[0].1;
        Self {
            sim: Simulation::new(settings, TARGET).expect("the first lesson has controllers"),
            settings,
            target: TARGET,
            shove: 0.0,
            pace: Pace::Waiting,
            progress: 0.0,
            speed: 1.0,
            lesson: 0,
            variant: 0,
            shows_old: true,
            shows_lqr: false,
            message: None,
        }
    }
}

impl MpcApp {
    fn load(&mut self, lesson: usize, variant: usize) {
        self.lesson = lesson;
        self.variant = variant;
        self.settings = LESSONS[lesson].variants[variant].1;
        self.target = TARGET;
        // In the first lesson, one thing at a time.
        self.shows_lqr = lesson > 0;
        self.restart();
        self.pace = if LESSONS[lesson].runs {
            Pace::Running
        } else {
            Pace::Waiting
        };
    }

    fn restart(&mut self) {
        self.progress = 0.0;
        self.shove = 0.0;
        match Simulation::new(self.settings, self.target) {
            Ok(sim) => {
                self.sim = sim;
                self.message = None;
            }
            Err(e) => self.message = Some(e.to_string()),
        }
    }

    /// Tells the simulation what the user changed. Only between two steps, since a force that is already in use
    /// stays until its step is over.
    fn hand_over(&mut self) {
        match self.sim.change(self.settings, self.target) {
            Ok(()) => self.message = None,
            Err(e) => self.message = Some(e.to_string()),
        }
        if self.shove != 0.0 {
            self.sim.shove(self.shove);
            self.shove = 0.0;
        }
    }

    fn pass(&mut self, seconds: f64) {
        if self.progress == 0.0 {
            self.hand_over();
        }
        if self.pace == Pace::Waiting {
            return;
        }
        self.progress += seconds * self.speed / DT;
        while self.progress >= 1.0 {
            self.sim.advance();
            self.hand_over();
            self.progress -= 1.0;
            if self.pace == Pace::OneStep {
                self.pace = Pace::Waiting;
                self.progress = 0.0;
            }
        }
    }

    /// Seconds since the start.
    fn now(&self) -> f64 {
        (self.sim.step_count() as f64 + self.progress) * DT
    }

    /// Where a brick is within the present step.
    fn present(&self, brick: &Brick, force: f64) -> State {
        let mass = self.sim.settings().mass;
        slide(&brick.state(), force, mass, self.progress * DT)
    }

    // ---------------------------------------------------------------- controls

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("MPC playground");
        ui.label("A brick on ice. The force goes in, the position comes out.");
        ui.add_space(4.0);
        self.lesson_ui(ui);
        ui.separator();
        self.time_ui(ui);
        ui.separator();
        self.settings_ui(ui);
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
            for (i, (name, settings)) in LESSONS[self.lesson].variants.iter().enumerate() {
                let is_on = i == self.variant && *settings == self.settings;
                if ui.add(egui::Button::new(*name).selected(is_on)).clicked() {
                    self.load(self.lesson, i);
                }
            }
        });
    }

    fn time_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let is_running = self.pace == Pace::Running;
            let play = if is_running { "Pause" } else { "Play" };
            if ui.button(play).on_hover_text("Space").clicked() {
                self.toggle();
            }
            if ui
                .add_enabled(!is_running, egui::Button::new("Step"))
                .on_hover_text("Right arrow: do the first step of the plan, and plan again")
                .clicked()
            {
                self.pace = Pace::OneStep;
            }
            if ui.button("Restart").clicked() {
                self.restart();
            }
        });
        ui.horizontal(|ui| {
            ui.label("Shove it");
            for (name, side) in [("to the left", -1.0), ("to the right", 1.0)] {
                if ui.button(name).clicked() {
                    self.shove += side * SHOVE;
                }
            }
        });
        ui.add(
            egui::Slider::new(&mut self.speed, 0.1..=3.0)
                .logarithmic(true)
                .max_decimals(1)
                .suffix("×")
                .text("speed of time"),
        );
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.shows_old, "old plans");
            ui.checkbox(&mut self.shows_lqr, RichText::new("LQR").color(ORANGE));
        });
    }

    fn settings_ui(&mut self, ui: &mut egui::Ui) {
        let s = &mut self.settings;
        ui.horizontal(|ui| {
            ui.label("Plan");
            for steps in LENGTHS {
                ui.selectable_value(&mut s.steps, steps, steps.to_string());
            }
            ui.label(format!("steps = {:.1} s", s.steps as f64 * DT));
        });
        ui.checkbox(&mut s.counts_rest, "count what comes after the plan")
            .on_hover_text(
                "The end of the plan costs what an LQR would pay from there on (terminal cost). \
                 Otherwise it costs no more than any other step.",
            );
        ui.add(
            egui::Slider::new(&mut s.effort, 0.01..=10.0)
                .logarithmic(true)
                .text("cost of force"),
        )
        .on_hover_text("What 1 N costs, compared to being 1 m off.");
        ui.add(
            egui::Slider::new(&mut s.force_limit, 0.2..=5.0)
                .suffix(" N")
                .text("most force"),
        );
        let mut has_limit = s.speed_limit.is_some();
        let mut fastest = s.speed_limit.unwrap_or(0.8);
        ui.horizontal(|ui| {
            ui.checkbox(&mut has_limit, "");
            ui.add_enabled(
                has_limit,
                egui::Slider::new(&mut fastest, 0.2..=3.0)
                    .suffix(" m/s")
                    .text("top speed"),
            );
        });
        s.speed_limit = has_limit.then_some(fastest);
        ui.add(
            egui::Slider::new(&mut s.mass, 0.3..=3.0)
                .suffix(" kg")
                .text("real mass"),
        )
        .on_hover_text("Both controllers go on believing that it is 1 kg.");
        ui.add(
            egui::Slider::new(&mut self.target, -FARTHEST..=FARTHEST)
                .suffix(" m")
                .text(RichText::new("target").color(GREEN)),
        )
        .on_hover_text("Or drag it on the ice or in the plot of the position.");
    }

    fn toggle(&mut self) {
        self.pace = match self.pace {
            Pace::Running => Pace::OneStep,
            Pace::Waiting | Pace::OneStep => Pace::Running,
        };
    }

    fn keys(&mut self, ui: &egui::Ui) {
        if ui.ctx().memory(|m| m.focused().is_some()) {
            return;
        }
        if ui.input(|i| i.key_pressed(Key::Space)) {
            self.toggle();
        }
        if self.pace == Pace::Waiting && ui.input(|i| i.key_pressed(Key::ArrowRight)) {
            self.pace = Pace::OneStep;
        }
    }

    // ---------------------------------------------------------------- readouts

    fn readouts(&self, ui: &mut egui::Ui) {
        let (planned, reacting) = (self.sim.planned(), self.sim.reacting());
        egui::Grid::new("readouts")
            .striped(true)
            .spacing([16.0, 6.0])
            .show(ui, |ui| {
                ui.label(format!("{:.1} s", self.now()));
                ui.label(RichText::new("MPC").color(BLUE).strong());
                if self.shows_lqr {
                    ui.label(RichText::new("LQR").color(ORANGE).strong());
                }
                ui.end_row();
                let rows: [Readout; 3] = [
                    ("too far", "m", |b| b.overshoot),
                    ("top speed", "m/s", |b| b.top_speed),
                    ("cost so far", "", |b| b.cost),
                ];
                for (name, unit, value) in rows {
                    ui.label(name);
                    ui.label(format!("{:.2} {unit}", value(planned)));
                    if self.shows_lqr {
                        ui.label(format!("{:.2} {unit}", value(reacting)));
                    }
                    ui.end_row();
                }
            });
        let (text, color) = match self.sim.plan().status {
            Status::Solved => ("The plan keeps all limits.", GREEN),
            Status::Stuck => ("No plan can keep the speed limit from here.", RED),
            Status::OutOfTime => ("It had no time to find the best plan.", RED),
        };
        ui.colored_label(color, text);
    }

    // ---------------------------------------------------------------- the ice

    fn ice(&mut self, ui: &mut egui::Ui, size: Vec2) {
        let (response, painter) = ui.allocate_painter(size, Sense::click_and_drag());
        let rect = response.rect;
        let scale = f64::from(rect.width()) / (2.0 * ICE);
        let ground = rect.bottom() - 26.0;
        let at = |x: f64| rect.center().x + (x * scale) as f32;
        if let Some(pos) = response.interact_pointer_pos() {
            let x = f64::from(pos.x - rect.center().x) / scale;
            self.target = (x.clamp(-FARTHEST, FARTHEST) * 10.0).round() / 10.0;
        }

        let text = ui.visuals().text_color();
        painter.rect_filled(rect, CornerRadius::same(4), ui.visuals().extreme_bg_color);
        painter.line_segment(
            [
                Pos2::new(rect.left(), ground),
                Pos2::new(rect.right(), ground),
            ],
            Stroke::new(2.0, GRAY),
        );
        for x in -7..=7 {
            let x = f64::from(x);
            let top = Pos2::new(at(x), ground);
            painter.line_segment([top, top + Vec2::new(0.0, 5.0)], Stroke::new(1.0, GRAY));
            painter.text(
                top + Vec2::new(0.0, 7.0),
                Align2::CENTER_TOP,
                format!("{x}"),
                FontId::proportional(11.0),
                GRAY,
            );
        }

        // The target, as a flag.
        let foot = Pos2::new(at(self.target), ground);
        let tip = foot - Vec2::new(0.0, 62.0);
        painter.line_segment([foot, tip], Stroke::new(2.0, GREEN));
        painter.add(egui::Shape::convex_polygon(
            vec![tip, tip + Vec2::new(18.0, 7.0), tip + Vec2::new(0.0, 14.0)],
            GREEN,
            Stroke::NONE,
        ));

        let body = |x: f64, size: f32| {
            Rect::from_min_max(
                Pos2::new(at(x) - size, ground - 1.2 * size),
                Pos2::new(at(x) + size, ground),
            )
        };
        let arrow = |x: f64, force: f64, y: f32, color: Color32| {
            let length = (force.abs() / self.sim.settings().force_limit * 42.0) as f32;
            // A shorter one is only a dot.
            if length > 4.0 {
                let side = force.signum() as f32;
                let from = Pos2::new(at(x) + side * 20.0, ground - y);
                painter.arrow(from, Vec2::new(side * length, 0.0), Stroke::new(3.0, color));
            }
        };
        if self.shows_lqr {
            let state = self.present(self.sim.reacting(), self.sim.reaction());
            let stroke = Stroke::new(2.5, ORANGE);
            painter.rect_stroke(
                body(state.x, 17.0),
                CornerRadius::same(3),
                stroke,
                StrokeKind::Inside,
            );
            arrow(state.x, self.sim.reaction(), 28.0, ORANGE);
        }
        let plan = self.sim.plan();
        for state in &plan.states[1..] {
            painter.circle_filled(Pos2::new(at(state.x), ground - 10.0), 2.0, BLUE);
        }
        let state = self.present(self.sim.planned(), plan.forces[0]);
        painter.rect_filled(body(state.x, 17.0), CornerRadius::same(3), BLUE);
        arrow(state.x, plan.forces[0], 12.0, BLUE);

        painter.text(
            rect.left_top() + Vec2::new(10.0, 8.0),
            Align2::LEFT_TOP,
            self.caption(),
            FontId::proportional(14.0),
            text,
        );
        response.on_hover_text_at_pointer("Drag the target.");
    }

    /// What the controller does at the moment.
    fn caption(&self) -> String {
        let plan = self.sim.plan();
        let (steps, force) = (plan.forces.len(), plan.forces[0]);
        if self.pace == Pace::Waiting {
            format!(
                "Planned {steps} steps from here. Only the first one will be done: {force:+.2} N."
            )
        } else {
            format!(
                "Step {}: {force:+.2} N, the first of {steps} planned.",
                plan.start + 1
            )
        }
    }

    // ---------------------------------------------------------------- plots

    fn plots(&mut self, ui: &mut egui::Ui) {
        let height = ui.available_height() - 24.0;
        let start = (self.now() - PAST).max(0.0);
        let times = (start, start + PAST + FUTURE);
        self.position_plot(ui, height * 0.46, times);
        self.speed_plot(ui, height * 0.24, times);
        self.force_plot(ui, height * 0.30, times);
    }

    fn position_plot(&mut self, ui: &mut egui::Ui, height: f32, times: (f64, f64)) {
        let (low, high) = self.room();
        let mut target = None;
        plot("position", "position (m)", height).show(ui, |p| {
            p.set_plot_bounds(PlotBounds::from_min_max([times.0, low], [times.1, high]));
            self.target_line(p, times);
            self.states(p, |state| state.x);
            if p.response().dragged_by(egui::PointerButton::Primary)
                && let Some(pointer) = p.pointer_coordinate()
            {
                target = Some(pointer.y);
            }
        });
        if let Some(y) = target {
            self.target = (y.clamp(-FARTHEST, FARTHEST) * 10.0).round() / 10.0;
        }
    }

    /// From where to where the plot of the position has to go, so that nothing is cut off.
    fn room(&self) -> (f64, f64) {
        let seen = self
            .sim
            .step_count()
            .saturating_sub((PAST / DT) as usize + 1);
        let mut low = self.target.min(0.0);
        let mut high = self.target.max(0.0);
        let (planned, reacting) = (self.sim.planned(), self.sim.reacting());
        let lqr = reacting.states[seen..].iter().filter(|_| self.shows_lqr);
        for state in planned.states[seen..]
            .iter()
            .chain(&self.sim.plan().states)
            .chain(lqr)
        {
            low = low.min(state.x);
            high = high.max(state.x);
        }
        (low - 0.5, high + 0.5)
    }

    fn target_line(&self, p: &mut PlotUi<'_>, times: (f64, f64)) {
        let mut past: Vec<[f64; 2]> = Vec::new();
        for (k, target) in self.sim.targets().iter().enumerate() {
            let t = k as f64 * DT;
            past.extend([[t, *target], [t + DT, *target]]);
        }
        let begin = self.sim.step_count() as f64 * DT;
        past.extend([[begin, self.target], [times.1, self.target]]);
        p.line(
            Line::new("target", past)
                .color(GREEN)
                .style(LineStyle::Dashed { length: 4.0 })
                .width(1.5),
        );
    }

    fn speed_plot(&self, ui: &mut egui::Ui, height: f32, times: (f64, f64)) {
        let limit = self.sim.settings().speed_limit;
        let fastest = self.sim.planned().top_speed.max(limit.unwrap_or(0.0));
        let fastest = if self.shows_lqr {
            fastest.max(self.sim.reacting().top_speed)
        } else {
            fastest
        };
        let planned = self.sim.plan().states.iter().map(|s| s.y.abs());
        let high = planned.fold(fastest, f64::max).max(0.8) * 1.15;
        let marks = egui_plot::uniform_grid_spacer(|_| [4.0, 2.0, 1.0]);
        let plot = plot("speed", "speed (m/s)", height).y_grid_spacer(marks);
        plot.show(ui, |p| {
            p.set_plot_bounds(PlotBounds::from_min_max([times.0, -high], [times.1, high]));
            if let Some(limit) = limit {
                forbid(p, limit, high, times);
            }
            p.hline(HLine::new("", 0.0).color(GRAY).width(0.5));
            self.states(p, |state| state.y);
        });
    }

    /// What was, what is planned and what was planned, for a position or a speed.
    fn states(&self, p: &mut PlotUi<'_>, value: fn(&State) -> f64) {
        let now = self.now();
        if self.shows_old {
            for plan in self.sim.old_plans() {
                p.line(
                    Line::new("", curve(plan, value))
                        .color(BLUE.gamma_multiply(0.22))
                        .width(1.0),
                );
            }
        }
        if self.shows_lqr {
            let way = self.way(self.sim.reacting(), self.sim.reaction(), value);
            p.line(solid("LQR", way).color(ORANGE).width(2.0));
        }
        let plan = self.sim.plan();
        p.line(
            Line::new("plan", curve(plan, value))
                .color(BLUE)
                .style(LineStyle::dashed_dense())
                .width(1.5),
        );
        let steps: PlotPoints<'_> = (plan.states.iter().zip(plan.start..))
            .map(|(state, k)| [k as f64 * DT, value(state)])
            .collect();
        p.points(Points::new("plan", steps).color(BLUE).radius(2.0));
        let way = self.way(self.sim.planned(), plan.forces[0], value);
        p.line(solid("MPC", way).color(BLUE).width(3.0));
        p.vline(VLine::new("now", now).color(GRAY).width(1.0));
    }

    /// Where a brick really was, up to now.
    fn way(&self, brick: &Brick, force: f64, value: fn(&State) -> f64) -> PlotPoints<'static> {
        let mut points = Vec::with_capacity(2 * brick.states.len());
        for (k, state) in brick.states.iter().enumerate() {
            points.push([k as f64 * DT, value(state)]);
            if let Some(end) = brick.ends.get(k) {
                points.push([(k + 1) as f64 * DT, value(end)]);
            }
        }
        points.push([self.now(), value(&self.present(brick, force))]);
        points.into()
    }

    fn force_plot(&self, ui: &mut egui::Ui, height: f32, times: (f64, f64)) {
        let limit = self.sim.settings().force_limit;
        let high = limit * 1.35;
        let now = self.now();
        plot("force", "force (N)", height)
            .x_axis_label("time (s)")
            .show(ui, |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([times.0, -high], [times.1, high]));
                forbid(p, limit, high, times);
                p.hline(HLine::new("", 0.0).color(GRAY).width(0.5));
                let plan = self.sim.plan();
                // The only force that is ever used.
                let (from, force) = (plan.start as f64 * DT, plan.forces[0]);
                let to = from + DT;
                let bar = vec![[from, 0.0], [to, 0.0], [to, force], [from, force]];
                p.polygon(
                    Polygon::new("first step", bar)
                        .fill_color(BLUE.gamma_multiply(0.6))
                        .stroke(Stroke::new(1.5, BLUE)),
                );
                if self.shows_old {
                    for old in self.sim.old_plans() {
                        p.line(
                            solid("", stairs(&old.forces, old.start))
                                .color(BLUE.gamma_multiply(0.18))
                                .width(1.0),
                        );
                    }
                }
                let done = |forces: &[f64], force: f64| {
                    let mut all = forces.to_vec();
                    all.push(force);
                    let mut points = stairs(&all, 0);
                    if let Some(last) = points.last_mut() {
                        last[0] = now;
                    }
                    points
                };
                if self.shows_lqr {
                    let points = done(&self.sim.reacting().forces, self.sim.reaction());
                    p.line(solid("LQR", points).color(ORANGE).width(2.0));
                }
                p.line(
                    Line::new("plan", stairs(&plan.forces, plan.start))
                        .color(BLUE)
                        .style(LineStyle::dashed_dense())
                        .width(1.5),
                );
                let points = done(&self.sim.planned().forces, force);
                p.line(solid("MPC", points).color(BLUE).width(3.0));
                p.vline(VLine::new("now", now).color(GRAY).width(1.0));
            });
    }
}

/// A plot that only shows, and cannot be moved.
fn plot<'a>(id: &str, label: &'a str, height: f32) -> Plot<'a> {
    Plot::new(id.to_owned())
        .height(height)
        .y_axis_label(label)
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
fn forbid(p: &mut PlotUi<'_>, limit: f64, high: f64, (start, end): (f64, f64)) {
    for side in [-1.0, 1.0] {
        let (near, far) = (side * limit, side * high);
        let area = vec![[start, near], [end, near], [end, far], [start, far]];
        p.polygon(
            Polygon::new("not allowed", area)
                .fill_color(RED.gamma_multiply(0.18))
                .stroke(Stroke::NONE),
        );
        p.hline(HLine::new("", near).color(RED).width(1.0));
    }
}

/// Where a plan leads, between its steps as well. That is the way of a brick with the mass that the controller
/// believes in.
fn curve(plan: &Plan, value: fn(&State) -> f64) -> PlotPoints<'static> {
    let mut points = Vec::with_capacity(plan.forces.len() * SMOOTH + 1);
    for ((state, force), k) in plan.states.iter().zip(&plan.forces).zip(plan.start..) {
        for part in 0..SMOOTH {
            let seconds = part as f64 / SMOOTH as f64 * DT;
            let there = slide(state, *force, BELIEVED_MASS, seconds);
            points.push([k as f64 * DT + seconds, value(&there)]);
        }
    }
    if let Some(end) = plan.states.last() {
        points.push([(plan.start + plan.forces.len()) as f64 * DT, value(end)]);
    }
    points.into()
}

/// Forces that stay the same for a step each, from step `start` on.
fn stairs(forces: &[f64], start: usize) -> Vec<[f64; 2]> {
    let mut points = Vec::with_capacity(2 * forces.len());
    for (force, k) in forces.iter().zip(start..) {
        let t = k as f64 * DT;
        points.extend([[t, *force], [t + DT, *force]]);
    }
    points
}

impl eframe::App for MpcApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.keys(ui);
        // After a pause of the window, do not try to catch up.
        self.pass(f64::from(ui.input(|i| i.stable_dt)).min(0.1));

        egui::Panel::left("controls")
            .resizable(true)
            .default_size(330.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.controls(ui));
            });
        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                let size = Vec2::new((ui.available_width() - 270.0).max(300.0), 124.0);
                self.ice(ui, size);
                ui.vertical(|ui| self.readouts(ui));
            });
            self.plots(ui);
        });
        if self.pace != Pace::Waiting {
            ui.ctx().request_repaint();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_step_stops_after_one_step() {
        let mut app = MpcApp::default();
        app.pass(1.0);
        assert_eq!(app.sim.step_count(), 0);
        app.pace = Pace::OneStep;
        for _ in 0..50 {
            app.pass(0.016);
        }
        assert_eq!(app.sim.step_count(), 1);
        assert_eq!(app.pace, Pace::Waiting);
        assert!((app.now() - DT).abs() < 1e-12);
    }

    #[test]
    fn a_slow_screen_loses_no_steps() {
        let mut app = MpcApp {
            pace: Pace::Running,
            speed: 3.0,
            ..MpcApp::default()
        };
        for _ in 0..40 {
            app.pass(0.1);
        }
        assert!((app.now() - 12.0).abs() < 1e-9, "{}", app.now());
    }

    #[test]
    fn changes_wait_for_the_end_of_a_step() {
        let mut app = MpcApp {
            pace: Pace::Running,
            ..MpcApp::default()
        };
        app.pass(0.5 * DT);
        app.settings.steps = 5;
        app.target = -3.0;
        app.shove = SHOVE;
        app.pass(0.25 * DT);
        assert_eq!(app.sim.plan().forces.len(), 20);
        app.pass(0.5 * DT);
        assert_eq!(app.sim.plan().forces.len(), 5);
        assert!((app.sim.target() + 3.0).abs() < 1e-12);
        // 1 N for 0.2 s, and the shove.
        assert!((app.sim.planned().state().y - 1.2).abs() < 1e-9);
        assert!(app.shove.abs() < 1e-12);
    }

    #[test]
    fn changes_show_at_once_while_it_waits() {
        let mut app = MpcApp::default();
        app.settings.steps = 40;
        app.pass(0.0);
        assert_eq!(app.sim.plan().forces.len(), 40);
        assert!(app.sim.old_plans().is_empty());
    }

    #[test]
    fn every_lesson_and_variant_loads() {
        let mut app = MpcApp::default();
        for (i, lesson) in LESSONS.iter().enumerate() {
            for variant in 0..lesson.variants.len() {
                app.load(i, variant);
                app.pass(DT);
                assert_eq!(app.message, None);
                assert_eq!(app.sim.step_count(), usize::from(lesson.runs));
            }
        }
    }
}
