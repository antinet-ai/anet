//! The object-detection task on the pipeline: one frame goes to a
//! single-stage detector exported with one `[1, 4 + classes, anchors]`
//! output (centre x, centre y, width, height, then one score per class,
//! without objectness and without built-in suppression), and the boxes
//! of the kinds the site tracks that pass its score and overlap settings
//! come back as the answer.

use crate::frame::CameraFrame;
use anet_decide::{ElementKind, InputShape, NamedTensor, TensorValue};
use anet_media::ImageBounds;
use anet_pipeline::{JsonTask, Task, TaskError, TaskInput, Verdict};
use anet_records::Answer;
use anet_records::records::{MAX_ATTRIBUTE_VALUE_BYTES, MAX_ATTRIBUTES};
use base64::Engine;
use chrono::{DateTime, Utc};
use serde::Deserialize;
use std::collections::BTreeMap;

pub const TASK_NAME: &str = "object-detection";
/// The label of an answer with no box above the site's score.
pub const NOTHING_LABEL: &str = "nothing";
pub const OBJECTS_ATTRIBUTE: &str = "objects";
/// Each kept box is one attribute, `box_1` upward, strongest first:
/// `<label> <score> <x> <y> <width> <height>` in the detector's square.
pub const BOX_ATTRIBUTE_PREFIX: &str = "box_";
pub const INPUT_SIDE_ATTRIBUTE: &str = "input_side";
/// The attributes left for boxes once the summary and the side are set.
pub const MAX_BOXES: usize = MAX_ATTRIBUTES - 2;

#[derive(Debug, Clone, PartialEq)]
pub struct DetectionTaskConfig {
    pub input_name: String,
    pub output_name: String,
    pub input_side: usize,
    pub labels: Vec<String>,
    /// Indexes into `labels` of the kinds the site tracks, in label order.
    /// Every other kind is left out of the boxes, the answer and the
    /// confidence.
    pub tracked_classes: Vec<usize>,
    pub min_score: f32,
    pub overlap_limit: f32,
    pub max_pixels: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub class: usize,
    pub score: f32,
    pub centre_x: f32,
    pub centre_y: f32,
    pub width: f32,
    pub height: f32,
}

impl Detection {
    fn area(&self) -> f32 {
        self.width * self.height
    }

    fn overlap(&self, other: &Detection) -> f32 {
        let left = (self.centre_x - self.width / 2.0).max(other.centre_x - other.width / 2.0);
        let right = (self.centre_x + self.width / 2.0).min(other.centre_x + other.width / 2.0);
        let top = (self.centre_y - self.height / 2.0).max(other.centre_y - other.height / 2.0);
        let bottom = (self.centre_y + self.height / 2.0).min(other.centre_y + other.height / 2.0);
        let intersection = (right - left).max(0.0) * (bottom - top).max(0.0);
        let union = self.area() + other.area() - intersection;
        if union <= 0.0 {
            return 0.0;
        }
        intersection / union
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DetectionTask {
    config: DetectionTaskConfig,
}

impl DetectionTask {
    pub fn new(config: DetectionTaskConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &DetectionTaskConfig {
        &self.config
    }

    /// The detector's one output, checked for its name, kind, shape and
    /// finite values.
    fn class_scores<'outputs>(
        &self,
        outputs: &'outputs [NamedTensor],
    ) -> Result<(&'outputs [f32], usize), TaskError> {
        let name = &self.config.output_name;
        let output = outputs
            .iter()
            .find(|output| &output.name == name)
            .ok_or_else(|| TaskError::Outputs(format!("no output named {name}")))?;
        let TensorValue::F32(values) = &output.value else {
            return Err(TaskError::Outputs(format!(
                "{name} is {}, not {}",
                output.value.kind(),
                ElementKind::F32
            )));
        };
        let rows = 4 + self.config.labels.len();
        let [1, found_rows, anchors] = output.shape[..] else {
            return Err(TaskError::Outputs(format!(
                "{name} has shape {:?}, not [1, {rows}, anchors]",
                output.shape
            )));
        };
        if found_rows != rows || values.len() != rows * anchors {
            return Err(TaskError::Outputs(format!(
                "{name} has shape {:?} with {} values, but {} labels need [1, {rows}, anchors]",
                output.shape,
                values.len(),
                self.config.labels.len()
            )));
        }
        if let Some(value) = values.iter().find(|value| !value.is_finite()) {
            return Err(TaskError::Outputs(format!(
                "{name} holds {value}, which is not a finite number"
            )));
        }
        Ok((values.as_slice(), anchors))
    }

    /// Every anchor's best tracked class above the site's score, then
    /// greedy suppression per class, strongest first.
    pub fn detect(&self, outputs: &[NamedTensor]) -> Result<Vec<Detection>, TaskError> {
        let (values, anchors) = self.class_scores(outputs)?;
        let at = |row: usize, anchor: usize| values[row * anchors + anchor];
        let mut candidates = Vec::new();
        for anchor in 0..anchors {
            let mut best_class = 0;
            let mut best_score = f32::NEG_INFINITY;
            for &class in &self.config.tracked_classes {
                let score = at(4 + class, anchor);
                if score > best_score {
                    best_score = score;
                    best_class = class;
                }
            }
            if best_score >= self.config.min_score {
                candidates.push(Detection {
                    class: best_class,
                    score: best_score,
                    centre_x: at(0, anchor),
                    centre_y: at(1, anchor),
                    width: at(2, anchor),
                    height: at(3, anchor),
                });
            }
        }
        candidates.sort_by(|left, right| right.score.total_cmp(&left.score));
        let mut kept: Vec<Detection> = Vec::new();
        for candidate in candidates {
            let suppressed = kept.iter().any(|existing| {
                existing.class == candidate.class
                    && existing.overlap(&candidate) > self.config.overlap_limit
            });
            if !suppressed {
                kept.push(candidate);
            }
        }
        Ok(kept)
    }

    /// The strongest score any anchor gives a tracked class.
    fn strongest_tracked_score(&self, outputs: &[NamedTensor]) -> Result<f32, TaskError> {
        let (values, anchors) = self.class_scores(outputs)?;
        let mut strongest = 0.0_f32;
        for &class in &self.config.tracked_classes {
            let row_start = (4 + class) * anchors;
            for &score in &values[row_start..row_start + anchors] {
                strongest = strongest.max(score);
            }
        }
        Ok(strongest)
    }

    fn label(&self, detection: &Detection) -> &str {
        &self.config.labels[detection.class]
    }
}

impl Task for DetectionTask {
    type Case = CameraFrame;

    fn name(&self) -> &str {
        TASK_NAME
    }

    fn input_shapes(&self) -> Vec<InputShape> {
        let side = self.config.input_side;
        vec![InputShape {
            name: self.config.input_name.clone(),
            shape: vec![1, 3, side, side],
        }]
    }

    fn build_input(&self, case: &CameraFrame) -> Result<TaskInput, TaskError> {
        let side = self.config.input_side;
        Ok(TaskInput {
            reference: case.reference(),
            tensors: vec![NamedTensor {
                name: self.config.input_name.clone(),
                shape: vec![1, 3, side, side],
                value: TensorValue::F32(case.letterboxed(side)),
            }],
        })
    }

    /// The answer is the strongest tracked box's label, with its score as
    /// the confidence; with no tracked box above the site's score the
    /// answer is `nothing`, with one minus the strongest tracked score seen
    /// as the confidence that nothing tracked is there.
    fn interpret(
        &self,
        _case: &CameraFrame,
        outputs: &[NamedTensor],
    ) -> Result<Verdict, TaskError> {
        let detections = self.detect(outputs)?;
        let mut attributes = BTreeMap::new();
        attributes.insert(
            INPUT_SIDE_ATTRIBUTE.to_string(),
            self.config.input_side.to_string(),
        );
        let Some(strongest) = detections.first() else {
            let strongest_score = self.strongest_tracked_score(outputs)?;
            attributes.insert(OBJECTS_ATTRIBUTE.to_string(), NOTHING_LABEL.to_string());
            return Ok(Verdict {
                answer: Answer {
                    label: NOTHING_LABEL.to_string(),
                    attributes,
                    assignee: None,
                },
                confidence: f64::from(1.0 - strongest_score.clamp(0.0, 1.0)),
            });
        };
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for detection in &detections {
            *counts.entry(self.label(detection)).or_default() += 1;
        }
        let summary = counts
            .iter()
            .map(|(label, count)| format!("{label}:{count}"))
            .collect::<Vec<_>>()
            .join(",");
        attributes.insert(OBJECTS_ATTRIBUTE.to_string(), truncate(summary));
        for (index, detection) in detections.iter().take(MAX_BOXES).enumerate() {
            attributes.insert(
                format!("{BOX_ATTRIBUTE_PREFIX}{}", index + 1),
                truncate(format!(
                    "{} {:.3} {:.1} {:.1} {:.1} {:.1}",
                    self.label(detection),
                    detection.score,
                    detection.centre_x - detection.width / 2.0,
                    detection.centre_y - detection.height / 2.0,
                    detection.width,
                    detection.height
                )),
            );
        }
        Ok(Verdict {
            answer: Answer {
                label: self.label(strongest).to_string(),
                attributes,
                assignee: None,
            },
            confidence: f64::from(strongest.score.clamp(0.0, 1.0)),
        })
    }

    fn summarise(&self, case: &CameraFrame) -> String {
        format!(
            "Camera {}, frame of {} by {} pixels taken at {}, checked by an object detector for these kinds of object: {}.",
            case.camera(),
            case.width(),
            case.height(),
            case.frame_time().to_rfc3339(),
            self.config
                .tracked_classes
                .iter()
                .map(|&class| self.config.labels[class].as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

/// Attribute values are bounded by the records; a summary of many kinds
/// is cut at a character boundary rather than refused.
fn truncate(value: String) -> String {
    let limit = MAX_ATTRIBUTE_VALUE_BYTES;
    if value.len() <= limit {
        return value;
    }
    let mut end = limit;
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    value[..end].to_string()
}

/// The task's site settings `config` over the service.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigJson {
    input_name: String,
    output_name: String,
    input_side: usize,
    labels: Vec<String>,
    tracked_labels: Vec<String>,
    min_score: f32,
    overlap_limit: f32,
    max_pixels: u64,
}

/// One case over the service: the camera, the frame time (RFC 3339) and
/// the frame as base64 PNG or JPEG.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseJson {
    camera: String,
    frame_time: String,
    image: String,
}

impl JsonTask for DetectionTask {
    const NAME: &'static str = TASK_NAME;

    fn from_config(config: &serde_json::Value) -> Result<Self, TaskError> {
        let parsed: ConfigJson = serde_json::from_value(config.clone())
            .map_err(|error| TaskError::Config(format!("config: {error}")))?;
        if parsed.labels.is_empty() {
            return Err(TaskError::Config("labels: at least one is needed".into()));
        }
        if let Some(label) = parsed.labels.iter().find(|label| {
            label.is_empty() || label.len() > 64 || label.contains(char::is_whitespace)
        }) {
            return Err(TaskError::Config(format!(
                "labels: {label:?} must be 1 to 64 bytes with no spaces"
            )));
        }
        if parsed.tracked_labels.is_empty() {
            return Err(TaskError::Config(
                "tracked_labels: at least one is needed".into(),
            ));
        }
        let mut tracked_classes = Vec::with_capacity(parsed.tracked_labels.len());
        for tracked in &parsed.tracked_labels {
            let class = parsed
                .labels
                .iter()
                .position(|label| label == tracked)
                .ok_or_else(|| {
                    TaskError::Config(format!(
                        "tracked_labels: {tracked:?} is not one of the labels"
                    ))
                })?;
            if tracked_classes.contains(&class) {
                return Err(TaskError::Config(format!(
                    "tracked_labels: {tracked:?} is named twice"
                )));
            }
            tracked_classes.push(class);
        }
        tracked_classes.sort_unstable();
        if !(32..=4096).contains(&parsed.input_side) || !parsed.input_side.is_multiple_of(32) {
            return Err(TaskError::Config(format!(
                "input_side: {} must be a multiple of 32 from 32 to 4096",
                parsed.input_side
            )));
        }
        if !(parsed.min_score > 0.0 && parsed.min_score < 1.0) {
            return Err(TaskError::Config(format!(
                "min_score: {} must be between 0 and 1",
                parsed.min_score
            )));
        }
        if !(parsed.overlap_limit > 0.0 && parsed.overlap_limit < 1.0) {
            return Err(TaskError::Config(format!(
                "overlap_limit: {} must be between 0 and 1",
                parsed.overlap_limit
            )));
        }
        if parsed.max_pixels == 0 {
            return Err(TaskError::Config("max_pixels: must be above 0".into()));
        }
        Ok(DetectionTask::new(DetectionTaskConfig {
            input_name: parsed.input_name,
            output_name: parsed.output_name,
            input_side: parsed.input_side,
            labels: parsed.labels,
            tracked_classes,
            min_score: parsed.min_score,
            overlap_limit: parsed.overlap_limit,
            max_pixels: parsed.max_pixels,
        }))
    }

    fn parse_case(&self, case: &serde_json::Value) -> Result<CameraFrame, TaskError> {
        let parsed: CaseJson = serde_json::from_value(case.clone())
            .map_err(|error| TaskError::Case(format!("case: {error}")))?;
        let frame_time: DateTime<Utc> = DateTime::parse_from_rfc3339(&parsed.frame_time)
            .map_err(|error| TaskError::Case(format!("frame_time: {error}")))?
            .with_timezone(&Utc);
        let encoded = base64::engine::general_purpose::STANDARD
            .decode(parsed.image.as_bytes())
            .map_err(|error| TaskError::Case(format!("image: not base64: {error}")))?;
        let bounds = ImageBounds {
            max_pixels: self.config.max_pixels,
        };
        CameraFrame::decode(parsed.camera, frame_time, &encoded, &bounds)
            .map_err(|error| TaskError::Case(format!("image: {error}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> CameraFrame {
        crate::frame::test_frame(2, 2, vec![0; 12])
    }

    fn task_tracking(tracked_classes: Vec<usize>) -> DetectionTask {
        DetectionTask::new(DetectionTaskConfig {
            input_name: "images".into(),
            output_name: "output0".into(),
            input_side: 640,
            labels: vec!["person".into(), "dog".into()],
            tracked_classes,
            min_score: 0.25,
            overlap_limit: 0.7,
            max_pixels: 4_000_000,
        })
    }

    fn task() -> DetectionTask {
        task_tracking(vec![0, 1])
    }

    /// Anchors as (cx, cy, w, h, person, dog), laid out row-major as the
    /// detector writes them.
    fn output(anchors: &[[f32; 6]]) -> Vec<NamedTensor> {
        let count = anchors.len();
        let mut values = vec![0.0; 6 * count];
        for (anchor, row) in anchors.iter().enumerate() {
            for (field, value) in row.iter().enumerate() {
                values[field * count + anchor] = *value;
            }
        }
        vec![NamedTensor {
            name: "output0".into(),
            shape: vec![1, 6, count],
            value: TensorValue::F32(values),
        }]
    }

    #[test]
    fn overlapping_boxes_of_one_class_are_suppressed() {
        let outputs = output(&[
            [100.0, 100.0, 50.0, 80.0, 0.9, 0.0],
            [102.0, 101.0, 50.0, 80.0, 0.8, 0.0],
            [400.0, 300.0, 60.0, 40.0, 0.1, 0.6],
            [10.0, 10.0, 5.0, 5.0, 0.2, 0.1],
        ]);
        let detections = task().detect(&outputs).unwrap();
        assert_eq!(detections.len(), 2);
        assert_eq!(detections[0].class, 0);
        assert_eq!(detections[1].class, 1);
    }

    #[test]
    fn the_verdict_names_the_strongest_box_and_lists_each() {
        let outputs = output(&[
            [100.0, 100.0, 50.0, 80.0, 0.9, 0.0],
            [400.0, 300.0, 60.0, 40.0, 0.1, 0.6],
        ]);
        let verdict = task().interpret(&frame(), &outputs).unwrap();
        assert_eq!(verdict.answer.label, "person");
        assert!((verdict.confidence - 0.9).abs() < 1e-6);
        let attributes = &verdict.answer.attributes;
        assert_eq!(attributes["objects"], "dog:1,person:1");
        assert_eq!(attributes["box_1"], "person 0.900 75.0 60.0 50.0 80.0");
        assert_eq!(attributes["input_side"], "640");
        verdict.answer.validate().unwrap();
    }

    #[test]
    fn an_empty_frame_is_nothing_with_its_own_confidence() {
        let outputs = output(&[[100.0, 100.0, 50.0, 80.0, 0.1, 0.05]]);
        let verdict = task().interpret(&frame(), &outputs).unwrap();
        assert_eq!(verdict.answer.label, NOTHING_LABEL);
        assert!((verdict.confidence - 0.9).abs() < 1e-6);
    }

    #[test]
    fn an_untracked_kind_gives_no_box_answer_or_confidence() {
        let person_only = task_tracking(vec![0]);
        let dog_and_weak_person = output(&[
            [400.0, 300.0, 60.0, 40.0, 0.1, 0.9],
            [100.0, 100.0, 50.0, 80.0, 0.2, 0.0],
        ]);
        let verdict = person_only
            .interpret(&frame(), &dog_and_weak_person)
            .unwrap();
        assert_eq!(verdict.answer.label, NOTHING_LABEL);
        assert!((verdict.confidence - 0.8).abs() < 1e-6);
        assert!(!verdict.answer.attributes.contains_key("box_1"));

        let dog_and_person = output(&[
            [400.0, 300.0, 60.0, 40.0, 0.1, 0.9],
            [100.0, 100.0, 50.0, 80.0, 0.6, 0.0],
        ]);
        let verdict = person_only.interpret(&frame(), &dog_and_person).unwrap();
        assert_eq!(verdict.answer.label, "person");
        assert!((verdict.confidence - 0.6).abs() < 1e-6);
        assert_eq!(verdict.answer.attributes["objects"], "person:1");
        assert!(!verdict.answer.attributes.contains_key("box_2"));
    }

    #[test]
    fn malformed_outputs_are_refused() {
        let mut outputs = output(&[[1.0, 1.0, 1.0, 1.0, 0.5, f32::NAN]]);
        assert!(task().interpret(&frame(), &outputs).is_err());
        outputs[0].shape = vec![1, 7, 1];
        assert!(task().interpret(&frame(), &outputs).is_err());
        assert!(task().interpret(&frame(), &[]).is_err());
    }

    #[test]
    fn config_and_case_are_checked() {
        let config = serde_json::json!({
            "input_name": "images", "output_name": "output0", "input_side": 640,
            "labels": ["person", "dog", "knife"], "tracked_labels": ["knife", "person"],
            "min_score": 0.25, "overlap_limit": 0.7, "max_pixels": 100
        });
        let parsed = DetectionTask::from_config(&config).unwrap();
        assert_eq!(parsed.config().tracked_classes, vec![0, 2]);
        for refused in [
            serde_json::json!([]),
            serde_json::json!(["cat"]),
            serde_json::json!(["person", "person"]),
        ] {
            let mut bad = config.clone();
            bad["tracked_labels"] = refused;
            assert!(DetectionTask::from_config(&bad).is_err());
        }
        let mut bad = config.clone();
        bad["min_score"] = serde_json::json!(1.5);
        assert!(DetectionTask::from_config(&bad).is_err());
        let case = serde_json::json!({
            "camera": "door", "frame_time": "2026-11-18T12:00:00Z", "image": "not base64!"
        });
        assert!(parsed.parse_case(&case).is_err());
    }
}
