//! The sensor-pattern application (specs/0013): one window of a sensor's
//! samples is scored by the exported TSPulse graph on the decision runtime,
//! and the task judges the newest samples against the sensor's own noise
//! floor. The crate reads nothing from a sensor or a source system; the
//! application hands it windows and reference series and gets verdicts.

pub mod errors;
pub mod floor;
pub mod task;
pub mod urgency;
pub mod window;

pub use errors::{BandsError, FloorError, ModesError, WindowError};
pub use floor::NoiseFloor;
pub use task::{
    FORECAST_ERROR_OUTPUT, FREQUENCY_ERROR_OUTPUT, INPUT_NAME, NOT_REAL_LABEL, PatternTask,
    PatternTaskConfig, REAL_LABEL, Score, ScoringModes, TASK_NAME, TIME_ERROR_OUTPUT,
    URGENCY_ATTRIBUTE,
};
pub use urgency::{Urgency, UrgencyBands};
pub use window::{CONTEXT_LENGTH, PATCH_LENGTH, SCORED_LENGTH, SensorWindow, WINDOW_LENGTH};
