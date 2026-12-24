//! Where this crate has no way to keep a program from the network and from other files, none is
//! started (specs/0170, CNX-8).

use crate::call::{CallError, CallLimits, CallResult, StopSignal};
use crate::connected_program::ProgramCap;
use crate::database_process::HelperProgram;
use anet_trust::{ConnectedProgram, ProgramTool};
use serde_json::Value;

/// No program runs here, so there is never one of these.
pub(crate) enum ProgramSession {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartFailure {
    pub error: CallError,
    pub last_words: Option<String>,
}

impl ProgramSession {
    pub(crate) fn start(
        _keeper: &HelperProgram,
        _cap: Option<&ProgramCap>,
        _program: &ConnectedProgram,
        _stop: &StopSignal,
    ) -> Result<Self, StartFailure> {
        Err(StartFailure {
            error: CallError::CannotConfine(format!(
                "programs are connected on Linux and macOS, and not yet on {}",
                std::env::consts::OS
            )),
            last_words: None,
        })
    }

    pub(crate) fn tools(&self, _stop: &StopSignal) -> Result<Vec<ProgramTool>, CallError> {
        match *self {}
    }

    pub(crate) fn call(
        &self,
        _tool: &str,
        _arguments: &Value,
        _limits: &CallLimits,
    ) -> Result<CallResult, CallError> {
        match *self {}
    }

    pub(crate) fn says_tools_changed(&self) -> bool {
        match *self {}
    }

    pub(crate) fn note_tools_changed(&self) {
        match *self {}
    }

    pub(crate) fn has_ended(&mut self) -> bool {
        match *self {}
    }

    pub(crate) fn last_words(&self) -> Option<String> {
        match *self {}
    }
}
