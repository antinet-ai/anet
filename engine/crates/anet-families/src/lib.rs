//! A small model with random weights for each architecture the runtime has
//! settings for, written without any published file and loaded through the
//! engine as a signed model is (specs/0192, FAM-7). Its answers mean
//! nothing; what the engine computes one way can be compared with what it
//! computes another way, number by number.

pub mod compare;
mod signed;
mod small_model;

pub use signed::{SignedModels, StoreError};
pub use small_model::{
    Experts, LEFT_OUT, SmallModel, WriteError, architectures, experts_of, quantize,
    small_models_of, write,
};
