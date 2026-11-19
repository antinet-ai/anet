//! The sensor-pattern task on the pipeline (SEN-7): the window goes to the
//! exported scorer as one tensor, and the three errors come back and are
//! judged against the noise floor.

use crate::errors::ModesError;
use crate::floor::NoiseFloor;
use crate::urgency::UrgencyBands;
use crate::window::{SensorWindow, WINDOW_LENGTH};
use anet_decide::{ElementKind, InputShape, NamedTensor, TensorValue};
use anet_pipeline::{JsonTask, Task, TaskError, TaskInput, Verdict};
use anet_records::Answer;
use chrono::{DateTime, Utc};
use serde::Deserialize;
use std::collections::BTreeMap;

/// The model role the task needs and the task's own name.
pub const TASK_NAME: &str = "sensor-pattern";
/// The labels and the attribute of the task's answer (specs/0045, DST-8).
pub const REAL_LABEL: &str = "real";
pub const NOT_REAL_LABEL: &str = "not-real";
pub const URGENCY_ATTRIBUTE: &str = "urgency";
pub const INPUT_NAME: &str = "window";
pub const FORECAST_ERROR_OUTPUT: &str = "forecast_error";
pub const TIME_ERROR_OUTPUT: &str = "time_error";
pub const FREQUENCY_ERROR_OUTPUT: &str = "frequency_error";

/// Which of the scorer's three errors the site judges by. The exported
/// graph always returns all three; a disabled mode's error is ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScoringModes {
    forecast: bool,
    time: bool,
    frequency: bool,
}

impl ScoringModes {
    pub fn new(forecast: bool, time: bool, frequency: bool) -> Result<Self, ModesError> {
        if !(forecast || time || frequency) {
            return Err(ModesError::NoneEnabled);
        }
        Ok(Self {
            forecast,
            time,
            frequency,
        })
    }

    pub fn forecast(&self) -> bool {
        self.forecast
    }

    pub fn time(&self) -> bool {
        self.time
    }

    pub fn frequency(&self) -> bool {
        self.frequency
    }
}

/// Each sensor is judged against its own noise floor, keyed by the sensor
/// name its cases carry (specs/0078, MORE-2).
#[derive(Debug, Clone, PartialEq)]
pub struct PatternTaskConfig {
    pub floors: BTreeMap<String, NoiseFloor>,
    pub bands: UrgencyBands,
    pub modes: ScoringModes,
}

/// The ratios of the enabled modes and their maximum, which the verdict is
/// made from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Score {
    pub forecast_ratio: Option<f64>,
    pub time_ratio: Option<f64>,
    pub frequency_ratio: Option<f64>,
    pub combined_ratio: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PatternTask {
    config: PatternTaskConfig,
}

impl PatternTask {
    pub fn new(config: PatternTaskConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &PatternTaskConfig {
        &self.config
    }

    /// The noise floor of `sensor`; a sensor the settings give no
    /// reference for is refused, never judged against another's floor
    /// (specs/0078, MORE-3).
    pub fn floor_for(&self, sensor: &str) -> Result<NoiseFloor, TaskError> {
        self.config.floors.get(sensor).copied().ok_or_else(|| {
            TaskError::Case(format!(
                "the site settings give no reference for sensor {sensor}; add it under floors"
            ))
        })
    }

    /// Reads the three errors from the scorer's outputs and divides each
    /// enabled one by the floor of `sensor`.
    pub fn score(&self, sensor: &str, outputs: &[NamedTensor]) -> Result<Score, TaskError> {
        let modes = self.config.modes;
        let floor = self.floor_for(sensor)?;
        let ratio =
            |enabled: bool, name: &str, mode_floor: f64| -> Result<Option<f64>, TaskError> {
                if !enabled {
                    return Ok(None);
                }
                Ok(Some(read_error(outputs, name)? / mode_floor))
            };
        let forecast_ratio = ratio(
            modes.forecast,
            FORECAST_ERROR_OUTPUT,
            floor.forecast_floor(),
        )?;
        let time_ratio = ratio(modes.time, TIME_ERROR_OUTPUT, floor.reconstruction_floor())?;
        let frequency_ratio = ratio(
            modes.frequency,
            FREQUENCY_ERROR_OUTPUT,
            floor.reconstruction_floor(),
        )?;
        let combined_ratio = [forecast_ratio, time_ratio, frequency_ratio]
            .into_iter()
            .flatten()
            .fold(0.0, f64::max);
        Ok(Score {
            forecast_ratio,
            time_ratio,
            frequency_ratio,
            combined_ratio,
        })
    }
}

/// One output of shape [1], f32, finite and not negative, as an f64.
fn read_error(outputs: &[NamedTensor], name: &str) -> Result<f64, TaskError> {
    let output = outputs
        .iter()
        .find(|output| output.name == name)
        .ok_or_else(|| TaskError::Outputs(format!("no output named {name}")))?;
    let TensorValue::F32(values) = &output.value else {
        return Err(TaskError::Outputs(format!(
            "{name} is {}, not {}",
            output.value.kind(),
            ElementKind::F32
        )));
    };
    if output.shape != [1] || values.len() != 1 {
        return Err(TaskError::Outputs(format!(
            "{name} has shape {:?} with {} values, not one value of shape [1]",
            output.shape,
            values.len()
        )));
    }
    let error = f64::from(values[0]);
    if !error.is_finite() {
        return Err(TaskError::Outputs(format!(
            "{name} is {error}, which is not a finite number"
        )));
    }
    if error < 0.0 {
        return Err(TaskError::Outputs(format!(
            "{name} is {error}, which is negative for a squared error"
        )));
    }
    Ok(error)
}

/// |ratio − 1| / (ratio + 1), which is tanh(|ln ratio| / 2): zero at the
/// floor and rising towards one as the error moves away from it.
fn confidence_for(combined_ratio: f64) -> f64 {
    (combined_ratio - 1.0).abs() / (combined_ratio + 1.0)
}

impl PatternTask {
    /// The one input the scorer takes, fixed to a single window
    /// (specs/0024, FMT-12).
    pub fn declared_input_shapes() -> Vec<InputShape> {
        vec![InputShape {
            name: INPUT_NAME.to_string(),
            shape: vec![1, WINDOW_LENGTH, 1],
        }]
    }
}

impl Task for PatternTask {
    type Case = SensorWindow;

    fn name(&self) -> &str {
        TASK_NAME
    }

    fn input_shapes(&self) -> Vec<InputShape> {
        Self::declared_input_shapes()
    }

    fn build_input(&self, case: &SensorWindow) -> Result<TaskInput, TaskError> {
        self.floor_for(case.sensor())?;
        Ok(TaskInput {
            reference: case.reference(),
            tensors: vec![NamedTensor {
                name: INPUT_NAME.to_string(),
                shape: vec![1, WINDOW_LENGTH, 1],
                value: TensorValue::F32(case.samples().to_vec()),
            }],
        })
    }

    fn interpret(
        &self,
        case: &SensorWindow,
        outputs: &[NamedTensor],
    ) -> Result<Verdict, TaskError> {
        let score = self.score(case.sensor(), outputs)?;
        let label = if score.combined_ratio > 1.0 {
            REAL_LABEL
        } else {
            NOT_REAL_LABEL
        };
        let urgency = self.config.bands.urgency_for(score.combined_ratio);
        Ok(Verdict {
            answer: Answer {
                label: label.to_string(),
                attributes: [(URGENCY_ATTRIBUTE.to_string(), urgency.as_str().to_string())].into(),
                assignee: None,
            },
            confidence: confidence_for(score.combined_ratio),
        })
    }

    fn summarise(&self, case: &SensorWindow) -> String {
        let context = case.context();
        let count = context.len() as f64;
        let mean = context.iter().map(|value| f64::from(*value)).sum::<f64>() / count;
        let variance = context
            .iter()
            .map(|value| (f64::from(*value) - mean) * (f64::from(*value) - mean))
            .sum::<f64>()
            / count;
        let scored = case.scored_context();
        let lowest = scored.iter().copied().fold(f32::INFINITY, f32::min);
        let highest = scored.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        format!(
            "Sensor {}, {} samples ending at {}: the newest sample is {:.3}; the earlier samples average {:.3} with a standard deviation of {:.3}; the last {} of them range from {:.3} to {:.3}.",
            case.sensor(),
            WINDOW_LENGTH,
            case.next_sample_time().to_rfc3339(),
            case.next_sample(),
            mean,
            variance.sqrt(),
            scored.len(),
            lowest,
            highest
        )
    }
}

/// The task's site settings `config` over the service (specs/0023, VEN-1;
/// specs/0078, MORE-2): a reference series and scale for each sensor, the
/// urgency bands and the scoring modes. `floors` is a list so a repeated
/// sensor name is seen, where a JSON object would keep the last silently.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigJson {
    floors: Vec<SensorFloorJson>,
    bands: BandsJson,
    modes: ModesJson,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SensorFloorJson {
    sensor: String,
    reference: Vec<f32>,
    scale: f64,
}

/// One noise floor per sensor, refusing an empty list, an empty or
/// repeated name and an unsound reference, each with the sensor named.
fn floors_from(entries: Vec<SensorFloorJson>) -> Result<BTreeMap<String, NoiseFloor>, TaskError> {
    if entries.is_empty() {
        return Err(TaskError::Config(
            "floors: at least one sensor with its reference is needed".to_string(),
        ));
    }
    let mut floors = BTreeMap::new();
    for entry in entries {
        if entry.sensor.trim().is_empty() {
            return Err(TaskError::Config(
                "floors: a sensor name is empty".to_string(),
            ));
        }
        let floor = NoiseFloor::from_reference(&entry.reference, entry.scale).map_err(|error| {
            TaskError::Config(format!("floors: sensor {}: {error}", entry.sensor))
        })?;
        if floors.insert(entry.sensor.clone(), floor).is_some() {
            return Err(TaskError::Config(format!(
                "floors: sensor {} is given more than once",
                entry.sensor
            )));
        }
    }
    Ok(floors)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BandsJson {
    medium: f64,
    high: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModesJson {
    forecast: bool,
    time: bool,
    frequency: bool,
}

/// One case over the service: the sensor, the time of the newest sample
/// (RFC 3339) and the 513 samples, oldest first.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseJson {
    sensor: String,
    next_sample_time: String,
    samples: Vec<f32>,
}

impl JsonTask for PatternTask {
    const NAME: &'static str = TASK_NAME;

    fn from_config(config: &serde_json::Value) -> Result<Self, TaskError> {
        if config.get("floor").is_some() {
            return Err(TaskError::Config(
                "floor: one reference for the whole task is no longer taken; give floors, a list of {sensor, reference, scale}, one per sensor (specs/0078)".to_string(),
            ));
        }
        let parsed: ConfigJson = serde_json::from_value(config.clone())
            .map_err(|error| TaskError::Config(format!("config: {error}")))?;
        let floors = floors_from(parsed.floors)?;
        let bands = UrgencyBands::new(parsed.bands.medium, parsed.bands.high)
            .map_err(|error| TaskError::Config(format!("bands: {error}")))?;
        let modes = ScoringModes::new(
            parsed.modes.forecast,
            parsed.modes.time,
            parsed.modes.frequency,
        )
        .map_err(|error| TaskError::Config(format!("modes: {error}")))?;
        Ok(PatternTask::new(PatternTaskConfig {
            floors,
            bands,
            modes,
        }))
    }

    fn parse_case(&self, case: &serde_json::Value) -> Result<SensorWindow, TaskError> {
        let parsed: CaseJson = serde_json::from_value(case.clone())
            .map_err(|error| TaskError::Case(format!("case: {error}")))?;
        let next_sample_time = DateTime::parse_from_rfc3339(&parsed.next_sample_time)
            .map_err(|error| TaskError::Case(format!("next_sample_time: {error}")))?
            .with_timezone(&Utc);
        SensorWindow::new(parsed.sensor, next_sample_time, parsed.samples)
            .map_err(|error| TaskError::Case(format!("samples: {error}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn task(modes: ScoringModes) -> PatternTask {
        // Differences 1, 2, 4, 1: population variance 1.5; scale 2 gives a
        // floor of 3, a forecast floor of 3√2 and a reconstruction floor of 27.
        let floor = NoiseFloor::from_reference(&[0.0, 1.0, 3.0, 7.0, 8.0], 2.0).unwrap();
        PatternTask::new(PatternTaskConfig {
            floors: [("FT-7".to_string(), floor)].into(),
            bands: UrgencyBands::new(2.0, 5.0).unwrap(),
            modes,
        })
    }

    fn window_of(sensor: &str) -> SensorWindow {
        let samples: Vec<f32> = (0..WINDOW_LENGTH).map(|index| index as f32 * 0.5).collect();
        SensorWindow::new(
            sensor,
            Utc.with_ymd_and_hms(2026, 11, 4, 12, 30, 15).unwrap(),
            samples,
        )
        .unwrap()
    }

    fn window() -> SensorWindow {
        window_of("FT-7")
    }

    fn output(name: &str, value: f32) -> NamedTensor {
        NamedTensor {
            name: name.to_string(),
            shape: vec![1],
            value: TensorValue::F32(vec![value]),
        }
    }

    fn outputs(forecast: f32, time: f32, frequency: f32) -> Vec<NamedTensor> {
        vec![
            output(FORECAST_ERROR_OUTPUT, forecast),
            output(TIME_ERROR_OUTPUT, time),
            output(FREQUENCY_ERROR_OUTPUT, frequency),
        ]
    }

    fn all_modes() -> ScoringModes {
        ScoringModes::new(true, true, true).unwrap()
    }

    fn close(left: f64, right: f64) -> bool {
        (left - right).abs() < 1e-9
    }

    /// SEN-7: ratios below, at and above one.
    #[test]
    fn verdicts_follow_the_combined_ratio() {
        let task = task(all_modes());

        let below = task.interpret(&window(), &outputs(0.0, 13.5, 2.7)).unwrap();
        assert_eq!(below.answer.label, NOT_REAL_LABEL);
        assert_eq!(below.answer.attributes[URGENCY_ATTRIBUTE], "none");
        assert_eq!(below.answer.assignee, None);
        // Combined ratio 0.5: |0.5 − 1| / 1.5.
        assert!(close(below.confidence, 1.0 / 3.0), "{}", below.confidence);

        let at_floor = task.interpret(&window(), &outputs(0.0, 27.0, 0.0)).unwrap();
        assert_eq!(at_floor.answer.label, NOT_REAL_LABEL);
        assert_eq!(at_floor.confidence, 0.0);

        // Forecast error 3√2 × 10 gives a ratio of 10: high, confidence 9/11.
        let above = task
            .interpret(
                &window(),
                &outputs(30.0 * std::f64::consts::SQRT_2 as f32, 0.0, 0.0),
            )
            .unwrap();
        assert_eq!(above.answer.label, REAL_LABEL);
        assert_eq!(above.answer.attributes[URGENCY_ATTRIBUTE], "high");
        assert!(close(above.confidence, 9.0 / 11.0), "{}", above.confidence);

        // Time error 40.5 gives a ratio of 1.5: low.
        let low = task.interpret(&window(), &outputs(0.0, 40.5, 0.0)).unwrap();
        assert_eq!(low.answer.label, REAL_LABEL);
        assert_eq!(low.answer.attributes[URGENCY_ATTRIBUTE], "low");

        // Every error zero: certain normal.
        let silent = task.interpret(&window(), &outputs(0.0, 0.0, 0.0)).unwrap();
        assert_eq!(silent.answer.label, NOT_REAL_LABEL);
        assert_eq!(silent.confidence, 1.0);
    }

    /// SEN-7: only enabled modes count, and the score names each ratio.
    #[test]
    fn disabled_modes_are_ignored() {
        let time_only = task(ScoringModes::new(false, true, false).unwrap());
        let score = time_only
            .score("FT-7", &outputs(1000.0, 54.0, 1000.0))
            .unwrap();
        assert_eq!(score.forecast_ratio, None);
        assert!(close(score.time_ratio.unwrap(), 2.0));
        assert_eq!(score.frequency_ratio, None);
        assert!(close(score.combined_ratio, 2.0));
        let verdict = time_only
            .interpret(&window(), &outputs(1000.0, 54.0, 1000.0))
            .unwrap();
        assert_eq!(verdict.answer.attributes[URGENCY_ATTRIBUTE], "medium");

        // A disabled mode's output may be absent.
        let only_time_output = vec![output(TIME_ERROR_OUTPUT, 54.0)];
        assert!(time_only.interpret(&window(), &only_time_output).is_ok());

        assert_eq!(
            ScoringModes::new(false, false, false),
            Err(ModesError::NoneEnabled)
        );
    }

    /// SEN-7: malformed outputs are refused naming the output.
    #[test]
    fn malformed_outputs_are_refused() {
        let task = task(all_modes());
        let refusal = |outputs: Vec<NamedTensor>| -> String {
            match task.interpret(&window(), &outputs) {
                Err(TaskError::Outputs(message)) => message,
                other => panic!("{other:?}"),
            }
        };

        for missing in [
            FORECAST_ERROR_OUTPUT,
            TIME_ERROR_OUTPUT,
            FREQUENCY_ERROR_OUTPUT,
        ] {
            let without: Vec<NamedTensor> = outputs(1.0, 1.0, 1.0)
                .into_iter()
                .filter(|output| output.name != missing)
                .collect();
            assert_eq!(refusal(without), format!("no output named {missing}"));
        }

        let mut i32_output = outputs(1.0, 1.0, 1.0);
        i32_output[1].value = TensorValue::I32(vec![1]);
        assert_eq!(refusal(i32_output), "time_error is i32, not f32");

        let mut two_dimensional = outputs(1.0, 1.0, 1.0);
        two_dimensional[0].shape = vec![1, 1];
        assert_eq!(
            refusal(two_dimensional),
            "forecast_error has shape [1, 1] with 1 values, not one value of shape [1]"
        );

        let mut two_values = outputs(1.0, 1.0, 1.0);
        two_values[2].value = TensorValue::F32(vec![1.0, 2.0]);
        assert_eq!(
            refusal(two_values),
            "frequency_error has shape [1] with 2 values, not one value of shape [1]"
        );

        assert_eq!(
            refusal(outputs(1.0, f32::NAN, 1.0)),
            "time_error is NaN, which is not a finite number"
        );
        assert_eq!(
            refusal(outputs(1.0, 1.0, f32::INFINITY)),
            "frequency_error is inf, which is not a finite number"
        );
        assert_eq!(
            refusal(outputs(-0.5, 1.0, 1.0)),
            "forecast_error is -0.5, which is negative for a squared error"
        );
    }

    /// SEN-7: the input is the window as one tensor with the reference.
    #[test]
    fn the_input_is_the_whole_window() {
        let task = task(all_modes());
        let samples: Vec<f32> = (0..WINDOW_LENGTH).map(|index| index as f32 * 0.5).collect();
        let window = SensorWindow::new(
            "FT-7",
            Utc.with_ymd_and_hms(2026, 11, 4, 12, 30, 15).unwrap(),
            samples.clone(),
        )
        .unwrap();
        let input = task.build_input(&window).unwrap();
        assert_eq!(input.reference, "FT-7@2026-11-04T12:30:15+00:00");
        assert_eq!(
            input.tensors,
            vec![NamedTensor {
                name: "window".to_string(),
                shape: vec![1, 513, 1],
                value: TensorValue::F32(samples),
            }]
        );
        assert_eq!(task.name(), "sensor-pattern");
        let summary = task.summarise(&window);
        assert!(summary.starts_with("Sensor FT-7, 513 samples ending at 2026-11-04T12:30:15+00:00: the newest sample is 256.000;"), "{summary}");
        assert!(
            summary.ends_with("the last 64 of them range from 224.000 to 255.500."),
            "{summary}"
        );
    }

    fn config_with(floors: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "floors": floors,
            "bands": { "medium": 2.0, "high": 5.0 },
            "modes": { "forecast": true, "time": true, "frequency": true },
        })
    }

    fn config_refusal(config: serde_json::Value) -> String {
        match PatternTask::from_config(&config) {
            Err(TaskError::Config(message)) => message,
            other => panic!("{other:?}"),
        }
    }

    /// MORE-2: one window, judged against each sensor's own floor.
    #[test]
    fn each_sensor_is_judged_against_its_own_floor() {
        let task = PatternTask::from_config(&config_with(serde_json::json!([
            { "sensor": "quiet", "reference": [0.0, 1.0, 3.0, 7.0, 8.0], "scale": 2.0 },
            { "sensor": "noisy", "reference": [0.0, 10.0, 30.0, 70.0, 80.0], "scale": 2.0 },
        ])))
        .unwrap();
        // Quiet: time floor 27, so 40.5 is a ratio of 1.5. Noisy: the
        // differences are ten times larger, the floor 2700, the ratio 0.015.
        let quiet = task
            .interpret(&window_of("quiet"), &outputs(0.0, 40.5, 0.0))
            .unwrap();
        let noisy = task
            .interpret(&window_of("noisy"), &outputs(0.0, 40.5, 0.0))
            .unwrap();
        assert_eq!(quiet.answer.label, REAL_LABEL);
        assert_eq!(noisy.answer.label, NOT_REAL_LABEL);
        assert!(close(quiet.confidence, 0.2), "{}", quiet.confidence);
        assert!(noisy.confidence > 0.95, "{}", noisy.confidence);
    }

    /// MORE-3: a sensor with no reference is refused before the model
    /// runs and again when its outputs are read.
    #[test]
    fn a_sensor_without_a_reference_is_refused() {
        let task = task(all_modes());
        let unknown = window_of("PT-9");
        for refusal in [
            task.build_input(&unknown).map(|_| ()),
            task.interpret(&unknown, &outputs(1.0, 1.0, 1.0))
                .map(|_| ()),
        ] {
            match refusal {
                Err(TaskError::Case(message)) => {
                    assert!(message.contains("sensor PT-9"), "{message}")
                }
                other => panic!("{other:?}"),
            }
        }
    }

    /// MORE-3: empty, unnamed, repeated and unsound floors and the old
    /// single-reference form are refused, naming the sensor.
    #[test]
    fn unsound_floors_are_refused() {
        assert!(config_refusal(config_with(serde_json::json!([]))).contains("at least one sensor"));
        assert!(
            config_refusal(config_with(serde_json::json!([
                { "sensor": " ", "reference": [0.0, 1.0, 3.0], "scale": 1.0 },
            ])))
            .contains("name is empty")
        );
        assert!(
            config_refusal(config_with(serde_json::json!([
                { "sensor": "a", "reference": [0.0, 1.0, 3.0], "scale": 1.0 },
                { "sensor": "a", "reference": [0.0, 2.0, 3.0], "scale": 1.0 },
            ])))
            .contains("sensor a is given more than once")
        );
        assert!(
            config_refusal(config_with(serde_json::json!([
                { "sensor": "flat", "reference": [3.0, 3.0, 3.0, 3.0], "scale": 1.0 },
            ])))
            .contains("sensor flat")
        );
        let old_form = serde_json::json!({
            "floor": { "reference": [0.0, 1.0, 3.0], "scale": 1.0 },
            "bands": { "medium": 2.0, "high": 5.0 },
            "modes": { "forecast": true, "time": true, "frequency": true },
        });
        assert!(config_refusal(old_form).contains("give floors"));
    }
}
