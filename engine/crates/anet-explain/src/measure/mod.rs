//! What a model takes, measured with the runtime's own code and not worked
//! out from the name of its architecture (specs/0191).

mod dry_run;
mod question;
mod settings;

pub use dry_run::measure;
pub use question::{
    CellStorage, ContextPair, HeaderPart, MeasureError, MeasuredContext, MeasuredModel,
    MeasuredPair, Measurement, Question, Sides, WeightsMemory, WeightsPlace, Which,
};
pub use settings::{ContextSettings, Purpose};
