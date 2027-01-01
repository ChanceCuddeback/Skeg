//! egui front end: lessons and controls on the left, and the ball, the terms of its equation, and position and push
//! over time on the right.

use std::ops::RangeInclusive;

use eframe::egui::{self, Align2, Color32, CornerRadius, Key, Pos2, RichText, Sense, Stroke, Vec2};
use egui_plot::{
    Bar, BarChart, GridMark, HLine, Line, LineStyle, MarkerShape, Plot, PlotBounds, PlotUi, Points,
    Polygon, Text, VLine,
};

use crate::{
    ball::{DT, SECRET, height},
    control::STEP,
    learn::{Found, Method},
    lesson::LESSONS,
    story::{CONTROL, FAR, MOST, Phase, Recording, Story, TEST},
};

const BLUE: Color32 = Color32::from_rgb(70, 150, 230);
const ORANGE: Color32 = Color32::from_rgb(230, 130, 40);
const GREEN: Color32 = Color32::from_rgb(20, 170, 125);
const GRAY: Color32 = Color32::from_rgb(140, 140, 140);
const RED: Color32 = Color32::from_rgb(220, 70, 60);
/// The landscape goes this far to both sides.
const EDGE: f64 = 2.0;
/// The smallest and the largest coefficient in the plot, as powers of 10.
const SIZES: (f64, f64) = (-3.5, 1.2);
/// The thresholds to choose from.
const THRESHOLDS: RangeInclusive<f64> = 0.001..=3.0;
/// Above this, the terms cannot be told apart.
const CONFUSED: f64 = 1e7;
/// A plot has room for the names of this many terms.
const NAMED: usize = 20;

/// The application state.
#[derive(Debug)]
pub struct SindycApp {
    story: Story,
    recording: Recording,
    method: Method,
    is_running: bool,
    /// Simulated seconds per second.
    speed: f64,
    /// Time that was too short for a step, in s.
    left: f64,
    shows_truth: bool,
    lesson: usize,
    variant: usize,
}

impl Default for SindycApp {
    fn default() -> Self {
        let first = LESSONS[0].variants[0];
        Self {
            story: Story::new(first.recording, first.method),
            recording: first.recording,
            method: first.method,
            is_running: false,
            speed: 3.0,
            left: 0.0,
            shows_truth: true,
            lesson: 0,
            variant: 0,
        }
    }
}

impl SindycApp {
    fn load(&mut self, lesson: usize, variant: usize) {
        let settings = LESSONS[lesson].variants[variant];
        self.lesson = lesson;
        self.variant = variant;
        self.recording = settings.recording;
        self.method = settings.method;
        self.restart();
        self.is_running = true;
    }

    fn restart(&mut self) {
        self.story = Story::new(self.recording, self.method);
        self.left = 0.0;
    }

    fn toggle(&mut self) {
        if self.story.phase() == Phase::Over {
            self.restart();
            self.is_running = true;
        } else {
            self.is_running = !self.is_running;
        }
    }

    fn pass(&mut self, seconds: f64) {
        if !self.is_running {
            return;
        }
        self.left += seconds * self.speed;
        let steps = (self.left / DT) as usize;
        if steps > 0 {
            self.left -= steps as f64 * DT;
            self.story.advance(steps);
        }
        if self.story.phase() == Phase::Over {
            self.is_running = false;
        }
    }

    // ---------------------------------------------------------------- controls

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("SINDYc playground");
        self.lesson_ui(ui);
        ui.separator();
        self.time_ui(ui);
        ui.separator();
        self.settings_ui(ui);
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
                let is_on = i == self.variant
                    && variant.recording == self.recording
                    && variant.method == self.method;
                let button = egui::Button::new(variant.name).selected(is_on);
                if ui.add(button).clicked() {
                    self.load(self.lesson, i);
                }
            }
        });
    }

    fn time_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let name = match (self.is_running, self.story.phase()) {
                (true, _) => "Pause",
                (false, Phase::Over) => "Again",
                (false, _) => "Play",
            };
            if ui.button(name).on_hover_text("Space").clicked() {
                self.toggle();
            }
            if ui.button("Restart").clicked() {
                self.restart();
            }
            ui.checkbox(
                &mut self.shows_truth,
                RichText::new("the answer").color(GREEN),
            )
            .on_hover_text("What the ball really does. SINDYc never sees it.");
        });
        ui.add(
            egui::Slider::new(&mut self.speed, 0.5..=10.0)
                .logarithmic(true)
                .max_decimals(1)
                .suffix("×")
                .text("speed of time"),
        );
    }

    fn settings_ui(&mut self, ui: &mut egui::Ui) {
        let mut method = self.method;
        ui.strong("Equation");
        ui.add(
            egui::Slider::new(&mut method.threshold, THRESHOLDS)
                .logarithmic(true)
                .max_decimals(3)
                .text(RichText::new("throw out below").color(RED)),
        )
        .on_hover_text("Or drag the red line.");
        ui.horizontal(|ui| {
            ui.checkbox(&mut method.knows_push, "knows the push u");
            ui.separator();
            ui.label("powers up to");
            for order in 1..=4 {
                ui.selectable_value(&mut method.order, order, order.to_string());
            }
        });
        self.look_again(method);

        let mut recording = self.recording;
        ui.strong("Recording");
        ui.add(
            egui::Slider::new(&mut recording.seconds, 5.0..=60.0)
                .step_by(1.0)
                .suffix(" s")
                .text("how long"),
        );
        ui.add(egui::Slider::new(&mut recording.wiggle, 0.0..=1.0).text("wiggle"));
        ui.add(egui::Slider::new(&mut recording.feedback, 0.0..=2.0).text("feedback, u = -… x"));
        ui.add(
            egui::Slider::new(&mut recording.noise, 0.0..=0.1)
                .logarithmic(true)
                .smallest_positive(0.001)
                .max_decimals(3)
                .text("noise"),
        );
        if recording != self.recording {
            self.recording = recording;
            self.restart();
        }
    }

    fn look_again(&mut self, method: Method) {
        if method != self.method {
            self.method = method;
            // Otherwise, one would have to ask for the new test.
            self.is_running |= self.story.phase() == Phase::Over;
            self.story.look_again(method);
        }
    }

    fn keys(&mut self, ui: &egui::Ui) {
        let is_typing = ui.ctx().memory(|m| m.focused().is_some());
        if !is_typing && ui.input(|i| i.key_pressed(Key::Space)) {
            self.toggle();
        }
    }

    // ---------------------------------------------------------------- the ball

    fn landscape(&self, ui: &mut egui::Ui, size: Vec2) {
        let (response, painter) = ui.allocate_painter(size, Sense::hover());
        let rect = response.rect;
        painter.rect_filled(rect, CornerRadius::same(4), ui.visuals().extreme_bg_color);
        let painter = painter.with_clip_rect(rect);
        let wide = f64::from(rect.width()) / (2.0 * EDGE);
        // Steeper than it is, or one would hardly see the hill.
        let tall = f64::from(rect.height()) * 1.05;
        let at = |x: f64| {
            Pos2::new(
                rect.center().x + (x * wide) as f32,
                rect.bottom() - 14.0 - ((height(x) + 0.25) * tall) as f32,
            )
        };
        let ground: Vec<Pos2> = (-100..=100)
            .map(|k| at(f64::from(k) * EDGE / 100.0))
            .collect();
        painter.add(egui::Shape::line(ground, Stroke::new(3.0, GRAY)));

        let ball = |x: f64| at(x) - Vec2::new(0.0, 13.0);
        let top = at(0.0);
        let goal = [top, top - Vec2::new(0.0, 40.0)];
        painter.line_segment(goal, Stroke::new(2.0, GREEN));
        painter.add(egui::Shape::convex_polygon(
            vec![
                goal[1],
                goal[1] + Vec2::new(15.0, 6.0),
                goal[1] + Vec2::new(0.0, 12.0),
            ],
            GREEN,
            Stroke::NONE,
        ));
        for state in self.story.plan() {
            painter.circle_filled(ball(state.x), 2.0, BLUE);
        }
        let real = ball(self.story.ball().x);
        painter.circle_filled(real, 12.0, ORANGE);
        if self.story.phase() == Phase::Test
            && let Some(predicted) = self.story.prediction()
        {
            painter.circle_stroke(ball(predicted.x), 13.0, Stroke::new(2.5, BLUE));
        }
        if let Some(push) = self.story.pushes().last()
            && push.abs() > 0.03
        {
            let side = push.signum() as f32;
            let from = real + Vec2::new(side * 15.0, 0.0);
            let arrow = Vec2::new((push * 90.0) as f32, 0.0);
            painter.arrow(
                from,
                arrow,
                Stroke::new(3.0, ui.visuals().strong_text_color()),
            );
        }
    }

    fn caption(&self) -> &'static str {
        match self.story.phase() {
            Phase::Record => "Recording: somebody pushes the ball (orange).",
            Phase::Test => "Test: where is the ball under a new push? Blue: the equation.",
            Phase::Control => "Control: an MPC with this equation pushes. Blue: its plan.",
            Phase::Over => "The end.",
        }
    }

    // ---------------------------------------------------------------- the equation

    fn equation(&self, ui: &mut egui::Ui) {
        let (first, second) = match self.story.found() {
            Some(found) => {
                let equations = found.model.equations(found.variables());
                let is_long = |text: &String| text.chars().count() > 110;
                let terms = |j: usize| {
                    let all = (0..found.model.xi.nrows()).map(|i| found.model.xi[(i, j)]);
                    all.filter(|c| *c != 0.0).count()
                };
                let text = |j: usize| {
                    if is_long(&equations[j]) {
                        let name = ["x'", "v'"][j];
                        format!("{name} = … {} terms …", terms(j))
                    } else {
                        pretty(&equations[j])
                    }
                };
                (text(0), text(1))
            }
            None => ("x' = ?".into(), "v' = ?   It needs more data.".into()),
        };
        for line in [first, second] {
            ui.label(RichText::new(line).size(17.0).color(BLUE).strong());
        }
        // Always there, so that nothing jumps.
        let answer = if self.shows_truth {
            "The answer:  x' = v   and   v' = x - 0.2 v + u - x³"
        } else {
            " "
        };
        ui.label(RichText::new(answer).color(GREEN));
    }

    fn term_plot(&mut self, ui: &mut egui::Ui, height: f32) {
        let mut threshold = self.method.threshold;
        let found = self.story.found();
        let names = found.map(Found::names).unwrap_or_default();
        let count = names.len().max(NAMED);
        let color = ui.visuals().text_color();
        plot("terms", height)
            .y_axis_label("size in v'")
            .y_axis_formatter(power)
            .y_grid_spacer(egui_plot::uniform_grid_spacer(|_| [4.0, 2.0, 1.0]))
            .show_axes([false, true])
            .show_grid([false, true])
            .show(ui, |p| {
                let right = count as f64 - 0.4;
                let low = SIZES.0 - 0.7;
                p.set_plot_bounds(PlotBounds::from_min_max([-0.6, low], [right, SIZES.1]));
                for (i, name) in names.iter().enumerate() {
                    let place = [i as f64, SIZES.0 - 0.1].into();
                    let text = RichText::new(pretty(name)).size(13.0).color(color);
                    p.text(Text::new("", place, text).anchor(Align2::CENTER_TOP));
                }
                if let Some(found) = found {
                    let before = |i: usize| found.before[(i, 1)];
                    let after = |i: usize| found.model.xi[(i, 1)];
                    let rows = found.model.xi.nrows();
                    p.bar_chart(bars("before", rows, 0.8, GRAY.gamma_multiply(0.45), before));
                    p.bar_chart(bars("after", rows, 0.5, BLUE, after));
                    if self.shows_truth {
                        p.points(
                            Points::new("answer", truth(found))
                                .shape(MarkerShape::Diamond)
                                .color(GREEN)
                                .radius(6.0),
                        );
                    }
                }
                p.hline(
                    HLine::new("threshold", threshold.log10())
                        .color(RED)
                        .width(2.0),
                );
                if p.response().dragged_by(egui::PointerButton::Primary)
                    && let Some(mouse) = p.pointer_coordinate()
                {
                    threshold = 10_f64
                        .powf(mouse.y)
                        .clamp(*THRESHOLDS.start(), *THRESHOLDS.end());
                }
            });
        self.look_again(Method {
            threshold,
            ..self.method
        });
    }

    // ---------------------------------------------------------------- verdicts

    fn verdicts(&self, ui: &mut egui::Ui) {
        let phase = self.story.phase();
        ui.horizontal(|ui| {
            let found = self.story.found();
            if let Some(found) = found {
                let count = found.model.nnz();
                let all = 2 * found.model.xi.nrows();
                ui.label(format!("{count} of {all} terms left."));
                if found.confusion > CONFUSED {
                    ui.colored_label(RED, "Some terms cannot be told apart.");
                }
            }
            if phase != Phase::Record {
                let (text, color) = match self.story.lost_after() {
                    Some(t) => (format!("Prediction: off by {FAR} after {t:.1} s."), RED),
                    None if phase == Phase::Test => ("Prediction: good so far.".into(), GREEN),
                    None => (format!("Prediction: good for all {TEST} s."), GREEN),
                };
                ui.colored_label(color, text);
            }
            if phase == Phase::Over {
                let (text, color) = match self.story.arrived_after() {
                    Some(t) => (format!("MPC: on the hill after {t:.1} s."), GREEN),
                    None => ("MPC: not on the hill.".into(), RED),
                };
                ui.colored_label(color, text);
            }
        });
    }

    // ---------------------------------------------------------------- over time

    fn position_plot(&self, ui: &mut egui::Ui, height: f32) {
        let [test, control, end] = self.story.borders();
        plot("position", height)
            .y_axis_label("position x")
            .y_grid_spacer(egui_plot::uniform_grid_spacer(|_| [4.0, 2.0, 1.0]))
            .show(ui, |p| {
                let reach = (self.story.states().iter())
                    .fold(1.6, |most: f64, x| most.max(x.x.abs() * 1.3));
                p.set_plot_bounds(PlotBounds::from_min_max([0.0, -reach], [end, reach]));
                self.sections(p, reach);
                for (time, name) in [(0.0, "record"), (test, "test"), (control, "control")] {
                    let text = RichText::new(name).size(13.0).color(GRAY);
                    let place = [time + 0.3, reach].into();
                    p.text(Text::new("", place, text).anchor(Align2::LEFT_TOP));
                }
                p.hline(
                    HLine::new("goal", 0.0)
                        .color(GREEN.gamma_multiply(0.7))
                        .width(1.0),
                );
                let real: Vec<[f64; 2]> = (self.story.states().iter().enumerate())
                    .map(|(k, x)| [k as f64 * DT, x.x])
                    .collect();
                p.line(Line::new("real", real).color(ORANGE).width(4.0));
                let predicted: Vec<[f64; 2]> = (self.story.predicted().iter().enumerate())
                    .map(|(k, x)| [test + k as f64 * DT, x.x])
                    .collect();
                p.line(Line::new("equation", predicted).color(BLUE).width(1.8));
                let now = self.story.now();
                let plan: Vec<[f64; 2]> = (self.story.plan().iter().enumerate())
                    .map(|(k, x)| [now + (k + 1) as f64 * STEP, x.x])
                    .take_while(|[t, _]| *t <= control + CONTROL)
                    .collect();
                p.line(
                    Line::new("plan", plan)
                        .color(BLUE)
                        .style(LineStyle::dashed_dense())
                        .width(1.5),
                );
                if self.recording.noise > 0.005 {
                    let seen: Vec<[f64; 2]> = (self.story.samples().iter().enumerate())
                        .map(|(k, s)| [k as f64 * DT, s.state.x])
                        .collect();
                    p.points(Points::new("measured", seen).color(GRAY).radius(1.2));
                }
                p.vline(VLine::new("now", now).color(GRAY).width(1.0));
            });
    }

    fn push_plot(&self, ui: &mut egui::Ui, height: f32) {
        let [_, control, end] = self.story.borders();
        plot("push", height)
            .x_axis_label("time (s)")
            .y_axis_label("push u")
            .y_grid_spacer(egui_plot::uniform_grid_spacer(|_| [4.0, 2.0, 1.0]))
            .show(ui, |p| {
                let pushes = self.story.pushes();
                let reach = pushes
                    .iter()
                    .fold(1.1, |most: f64, u| most.max(u.abs() * 1.1));
                p.set_plot_bounds(PlotBounds::from_min_max([0.0, -reach], [end, reach]));
                self.sections(p, reach);
                for side in [-MOST, MOST] {
                    let limit = vec![[control, side], [end, side]];
                    p.line(Line::new("limit", limit).color(RED).width(1.0));
                }
                let all: Vec<[f64; 2]> = (pushes.iter().enumerate())
                    .map(|(k, u)| [k as f64 * DT, *u])
                    .collect();
                // The plot would fill the area around jumps otherwise.
                p.line(
                    Line::new("push", all)
                        .allow_band(false)
                        .color(GRAY)
                        .width(2.0),
                );
            });
    }

    /// Shades the test, so that one sees where the parts begin.
    fn sections(&self, p: &mut PlotUi<'_>, reach: f64) {
        let [test, control, _] = self.story.borders();
        let area = vec![
            [test, -reach],
            [control, -reach],
            [control, reach],
            [test, reach],
        ];
        p.polygon(
            Polygon::new("test", area)
                .fill_color(GRAY.gamma_multiply(0.15))
                .stroke(Stroke::NONE),
        );
        for border in [test, control] {
            p.vline(VLine::new("", border).color(GRAY).width(1.5));
        }
    }
}

/// The sizes of the terms of `v'` that are really there.
fn truth(found: &Found) -> Vec<[f64; 2]> {
    let mut points = Vec::new();
    for (row, powers) in found.model.exponents().iter().enumerate() {
        let power = |k: usize| powers.get(k).copied().unwrap_or(0);
        let here = [power(0), power(1), power(2)];
        if let Some((_, c)) = SECRET.iter().find(|(p, _)| *p == here) {
            points.push([row as f64, c.abs().log10()]);
        }
    }
    points
}

/// A bar for each coefficient that is not 0, on a logarithmic scale.
fn bars(
    name: &str,
    rows: usize,
    width: f64,
    color: Color32,
    size: impl Fn(usize) -> f64,
) -> BarChart {
    let bars = (0..rows)
        .filter(|&i| size(i) != 0.0 && size(i).is_finite())
        .map(|i| {
            let top = size(i).abs().log10().clamp(SIZES.0, SIZES.1);
            Bar::new(i as f64, top - SIZES.0)
                .base_offset(SIZES.0)
                .width(width)
                .fill(color)
                .stroke(Stroke::NONE)
        })
        .collect();
    BarChart::new(name, bars)
}

/// `x^3` as `x³`.
fn pretty(text: &str) -> String {
    text.replace("^2", "²")
        .replace("^3", "³")
        .replace("^4", "⁴")
}

/// 10 to the power of a mark.
fn power(mark: GridMark, _: &RangeInclusive<f64>) -> String {
    let exponent = mark.value.round();
    if (mark.value - exponent).abs() < 1e-6 && exponent > SIZES.0 {
        format!("{}", 10_f64.powf(exponent))
    } else {
        String::new()
    }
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

impl eframe::App for SindycApp {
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
            // What is left after the caption, the equations, the verdicts, and the gaps.
            let height = ui.available_height() - 120.0;
            ui.label(self.caption());
            self.landscape(ui, Vec2::new(ui.available_width(), height * 0.25));
            self.equation(ui);
            self.term_plot(ui, height * 0.32);
            self.verdicts(ui);
            self.position_plot(ui, height * 0.25);
            self.push_plot(ui, height * 0.18);
        });
        if self.is_running {
            ui.ctx().request_repaint();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(app: &mut SindycApp, seconds: f64) {
        for _ in 0..(seconds * 50.0) as usize {
            app.pass(0.02);
        }
    }

    #[test]
    fn it_waits_then_runs_then_stops() {
        let mut app = SindycApp::default();
        run(&mut app, 1.0);
        assert!(app.story.pushes().is_empty());
        app.toggle();
        run(&mut app, 2.0);
        assert!((app.story.now() - 6.0).abs() < 0.1, "{}", app.story.now());
        run(&mut app, 14.0);
        assert_eq!(app.story.phase(), Phase::Over);
        assert!(!app.is_running);
        app.toggle();
        assert!(app.is_running && app.story.pushes().is_empty());
    }

    #[test]
    fn another_threshold_keeps_the_recording() {
        let mut app = SindycApp::default();
        app.toggle();
        run(&mut app, 8.0);
        assert_eq!(app.story.phase(), Phase::Test);
        let found = app.story.found().map(|f| f.model.nnz());
        app.look_again(Method {
            threshold: 0.3,
            ..app.method
        });
        assert_eq!(app.story.samples().len(), 400);
        assert_ne!(app.story.found().map(|f| f.model.nnz()), found);
    }

    #[test]
    fn every_lesson_and_variant_runs_to_the_end() {
        let mut app = SindycApp {
            speed: 10.0,
            ..SindycApp::default()
        };
        for (i, lesson) in LESSONS.iter().enumerate() {
            for variant in 0..lesson.variants.len() {
                app.load(i, variant);
                run(&mut app, 9.0);
                assert_eq!(app.story.phase(), Phase::Over);
            }
        }
    }

    #[test]
    fn the_answer_is_where_its_terms_are() {
        let mut app = SindycApp::default();
        app.toggle();
        run(&mut app, 5.0);
        let found = app.story.found().unwrap();
        let named: Vec<String> = (truth(found).iter())
            .map(|[row, _]| found.names()[*row as usize].clone())
            .collect();
        assert_eq!(named, ["x", "v", "u", "x^3"]);
    }
}
