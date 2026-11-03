use crate::window::WINDOW_LENGTH;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum WindowError {
    #[error("A window holds {WINDOW_LENGTH} samples; this one holds {0}")]
    WrongLength(usize),
    #[error("The sample at position {position} is {value}, which is not a finite number")]
    NotFinite { position: usize, value: f32 },
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum FloorError {
    #[error("A noise floor needs a reference series of at least 3 samples; {0} were given")]
    TooShort(usize),
    #[error("The reference sample at position {position} is {value}, which is not a finite number")]
    NotFinite { position: usize, value: f32 },
    #[error("The floor scale must be a finite number above zero; {0} was given")]
    ScaleNotPositive(f64),
    #[error(
        "The reference series' first differences have zero variance, so it gives no noise floor"
    )]
    ConstantReference,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum BandsError {
    #[error(
        "Urgency bands must be finite ratios rising above one: medium {medium} and high {high} were given"
    )]
    NotRising { medium: f64, high: f64 },
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ModesError {
    #[error("At least one scoring mode must be enabled")]
    NoneEnabled,
}
