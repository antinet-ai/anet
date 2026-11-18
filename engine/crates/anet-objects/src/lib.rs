//! The object-detection application: one camera frame is letterboxed for
//! a single-stage detector on the decision runtime, and the boxes that
//! pass the site's settings become the answer. The crate reads nothing
//! from a camera; the application hands it frames and gets verdicts.

pub mod frame;
pub mod task;

pub use frame::{CameraFrame, Letterbox};
pub use task::{
    BOX_ATTRIBUTE_PREFIX, Detection, DetectionTask, DetectionTaskConfig, INPUT_SIDE_ATTRIBUTE,
    MAX_BOXES, NOTHING_LABEL, OBJECTS_ATTRIBUTE, TASK_NAME,
};
