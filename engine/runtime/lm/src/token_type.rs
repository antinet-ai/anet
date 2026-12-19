//! Utilities for working with `lm_token_type` values.
use enumflags2::{bitflags, BitFlags};
use std::ops::{Deref, DerefMut};

/// A rust flavored equivalent of `lm_token_type`.
#[derive(Eq, PartialEq, Debug, Clone, Copy)]
#[bitflags]
#[repr(u32)]
#[allow(clippy::module_name_repetitions, missing_docs)]
pub enum LmTokenAttr {
    Unknown = anet_lm_sys::LM_TOKEN_ATTR_UNKNOWN as _,
    Unused = anet_lm_sys::LM_TOKEN_ATTR_UNUSED as _,
    Normal = anet_lm_sys::LM_TOKEN_ATTR_NORMAL as _,
    Control = anet_lm_sys::LM_TOKEN_ATTR_CONTROL as _,
    UserDefined = anet_lm_sys::LM_TOKEN_ATTR_USER_DEFINED as _,
    Byte = anet_lm_sys::LM_TOKEN_ATTR_BYTE as _,
    Normalized = anet_lm_sys::LM_TOKEN_ATTR_NORMALIZED as _,
    LStrip = anet_lm_sys::LM_TOKEN_ATTR_LSTRIP as _,
    RStrip = anet_lm_sys::LM_TOKEN_ATTR_RSTRIP as _,
    SingleWord = anet_lm_sys::LM_TOKEN_ATTR_SINGLE_WORD as _,
}

/// A set of `LmTokenAttrs`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmTokenAttrs(pub BitFlags<LmTokenAttr>);

impl Deref for LmTokenAttrs {
    type Target = BitFlags<LmTokenAttr>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for LmTokenAttrs {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl TryFrom<anet_lm_sys::lm_token_type> for LmTokenAttrs {
    type Error = LmTokenTypeFromIntError;

    fn try_from(value: anet_lm_sys::lm_vocab_type) -> Result<Self, Self::Error> {
        Ok(Self(BitFlags::from_bits(value as _).map_err(|e| {
            LmTokenTypeFromIntError::UnknownValue(e.invalid_bits())
        })?))
    }
}

/// An error type for `LmTokenType::try_from`.
#[derive(thiserror::Error, Debug, Eq, PartialEq)]
pub enum LmTokenTypeFromIntError {
    /// The value is not a valid `lm_token_type`.
    #[error("Unknown Value {0}")]
    UnknownValue(std::ffi::c_uint),
}
