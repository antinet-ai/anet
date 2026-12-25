//! The actions the schema declares (ACC-16, ACC-23, ACC-24) and the
//! resources they apply to.

use super::roles::PrincipalKind;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    LoadModel,
    Decide,
    ReadExplanation,
    ActOnDecision,
    ReadDecisionRecords,
    ExportTrainingData,
    ImportBundle,
    PromoteModel,
    RollBackModel,
    ChangeThreshold,
    StartTraining,
    ShredRecords,
    ChangeSettings,
    ExportSecurityLog,
    ManagePrincipals,
    ManageRoles,
    ChangePolicy,
    EndSession,
    ChangePassword,
    Chat,
    ReadModels,
    UnloadModel,
    ManageBindings,
    Embed,
    ManageConnections,
    UseConnection,
    ApproveChange,
}

impl Action {
    pub const ALL: [Action; 27] = [
        Action::LoadModel,
        Action::Decide,
        Action::ReadExplanation,
        Action::ActOnDecision,
        Action::ReadDecisionRecords,
        Action::ExportTrainingData,
        Action::ImportBundle,
        Action::PromoteModel,
        Action::RollBackModel,
        Action::ChangeThreshold,
        Action::StartTraining,
        Action::ShredRecords,
        Action::ChangeSettings,
        Action::ExportSecurityLog,
        Action::ManagePrincipals,
        Action::ManageRoles,
        Action::ChangePolicy,
        Action::EndSession,
        Action::ChangePassword,
        Action::Chat,
        Action::ReadModels,
        Action::UnloadModel,
        Action::ManageBindings,
        Action::Embed,
        Action::ManageConnections,
        Action::UseConnection,
        Action::ApproveChange,
    ];

    /// Declared in the schema for the training-loop spec, with no
    /// operation bound to them yet (ACC-24).
    pub const RESERVED: [Action; 5] = [
        Action::ExportTrainingData,
        Action::PromoteModel,
        Action::RollBackModel,
        Action::ChangeThreshold,
        Action::StartTraining,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Action::LoadModel => "LoadModel",
            Action::Decide => "Decide",
            Action::ReadExplanation => "ReadExplanation",
            Action::ActOnDecision => "ActOnDecision",
            Action::ReadDecisionRecords => "ReadDecisionRecords",
            Action::ExportTrainingData => "ExportTrainingData",
            Action::ImportBundle => "ImportBundle",
            Action::PromoteModel => "PromoteModel",
            Action::RollBackModel => "RollBackModel",
            Action::ChangeThreshold => "ChangeThreshold",
            Action::StartTraining => "StartTraining",
            Action::ShredRecords => "ShredRecords",
            Action::ChangeSettings => "ChangeSettings",
            Action::ExportSecurityLog => "ExportSecurityLog",
            Action::ManagePrincipals => "ManagePrincipals",
            Action::ManageRoles => "ManageRoles",
            Action::ChangePolicy => "ChangePolicy",
            Action::EndSession => "EndSession",
            Action::ChangePassword => "ChangePassword",
            Action::Chat => "Chat",
            Action::ReadModels => "ReadModels",
            Action::UnloadModel => "UnloadModel",
            Action::ManageBindings => "ManageBindings",
            Action::Embed => "Embed",
            Action::ManageConnections => "ManageConnections",
            Action::UseConnection => "UseConnection",
            Action::ApproveChange => "ApproveChange",
        }
    }

    /// Permitted checks of these actions are recorded (ACC-19); the four
    /// decision actions are carried by the decision records already, and a
    /// chat, an embedding, a models listing or the use of a connection happens
    /// per request (specs/0015, SRV-24; specs/0023, VEN-21; specs/0170,
    /// CNX-13, which records each call instead). What is done with a change is
    /// recorded as such (specs/0177, CHG-28).
    pub fn is_recorded_when_permitted(self) -> bool {
        !matches!(
            self,
            Action::Decide
                | Action::ReadExplanation
                | Action::ReadDecisionRecords
                | Action::ActOnDecision
                | Action::Chat
                | Action::ReadModels
                | Action::Embed
                | Action::UseConnection
                | Action::ApproveChange
        )
    }
}

impl fmt::Display for Action {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// What an action is asked for. A principal resource is named; its kind
/// is looked up in the store when the check runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Resource<'a> {
    Engine,
    Task(&'a str),
    Principal(&'a str),
    Model(&'a str),
    Connection(&'a str),
}

impl Resource<'_> {
    pub(crate) fn to_owned(self) -> OwnedResource {
        match self {
            Resource::Engine => OwnedResource::Engine,
            Resource::Task(name) => OwnedResource::Task(name.to_string()),
            Resource::Principal(name) => OwnedResource::Principal(name.to_string()),
            Resource::Model(name) => OwnedResource::Model(name.to_string()),
            Resource::Connection(name) => OwnedResource::Connection(name.to_string()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum OwnedResource {
    Engine,
    Task(String),
    Principal(String),
    Model(String),
    Connection(String),
}

impl fmt::Display for OwnedResource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OwnedResource::Engine => formatter.write_str("Engine::\"site\""),
            OwnedResource::Task(name) => write!(formatter, "Task::{name:?}"),
            OwnedResource::Principal(name) => write!(formatter, "Principal::{name:?}"),
            OwnedResource::Model(name) => write!(formatter, "Model::{name:?}"),
            OwnedResource::Connection(name) => write!(formatter, "Connection::{name:?}"),
        }
    }
}

/// The Cedar entity a resource is, once a principal's kind is known.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ResourceEntity {
    Engine,
    Task(String),
    Principal {
        name: String,
        kind: PrincipalKind,
    },
    Model(String),
    Connection {
        name: String,
        is_for_everyone: bool,
        people: Vec<String>,
        programs: Vec<String>,
    },
}
