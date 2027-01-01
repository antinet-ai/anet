//! What a model takes, measured with the runtime's own code and not worked
//! out from the name of its architecture (specs/0191).

mod dry_run;
mod known;
mod known_projectors;
mod projector;
mod question;
pub mod wire;

pub(crate) use dry_run::account_of;
pub use dry_run::measure;
pub(crate) use known::between_measurements;
pub use known::{
    for_a_stored_model, is_for_a_stored_model, measure_here, measure_with, measured,
    only_what_is_known, wait_for_room, Measurer,
};
pub use known_projectors::{projector_beside, ProjectorProblem};
pub use projector::{
    projector_parameters, read_projector_answer, read_projector_question, set_up_projector,
    write_projector_answer, write_projector_question, ProjectorMemory, ProjectorQuestion,
    ProjectorRefusal,
};
pub use question::{
    CellStorage, ContextPair, MeasureError, MeasuredContext, MeasuredModel, MeasuredPair,
    Measurement, Question, Sides, WeightsMemory, WeightsPlace, Which,
};
