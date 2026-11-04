//! The vocabulary of specs/0014: the six well-known roles of OPC UA Part 3
//! (ACC-1), the two kinds of principal and the purposes a program can have.

use crate::errors::AccessError;
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Role {
    Observer,
    Operator,
    Engineer,
    Supervisor,
    ConfigureAdmin,
    SecurityAdmin,
}

impl Role {
    pub const ALL: [Role; 6] = [
        Role::Observer,
        Role::Operator,
        Role::Engineer,
        Role::Supervisor,
        Role::ConfigureAdmin,
        Role::SecurityAdmin,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Role::Observer => "Observer",
            Role::Operator => "Operator",
            Role::Engineer => "Engineer",
            Role::Supervisor => "Supervisor",
            Role::ConfigureAdmin => "ConfigureAdmin",
            Role::SecurityAdmin => "SecurityAdmin",
        }
    }

    pub fn parse(name: &str) -> Result<Self, AccessError> {
        Self::ALL
            .into_iter()
            .find(|role| role.name() == name)
            .ok_or_else(|| AccessError::UnknownRole(name.to_string()))
    }
}

impl fmt::Display for Role {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrincipalKind {
    Person,
    Program,
}

impl PrincipalKind {
    pub fn name(self) -> &'static str {
        match self {
            PrincipalKind::Person => "person",
            PrincipalKind::Program => "program",
        }
    }

    /// The Cedar entity type a principal of this kind is.
    pub(crate) fn entity_type(self) -> &'static str {
        match self {
            PrincipalKind::Person => "Person",
            PrincipalKind::Program => "Program",
        }
    }
}

impl fmt::Display for PrincipalKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// What a program is for, which is what its permissions follow from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProgramPurpose {
    Product,
    Training,
    Audit,
}

impl ProgramPurpose {
    pub const ALL: [ProgramPurpose; 3] = [
        ProgramPurpose::Product,
        ProgramPurpose::Training,
        ProgramPurpose::Audit,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ProgramPurpose::Product => "product",
            ProgramPurpose::Training => "training",
            ProgramPurpose::Audit => "audit",
        }
    }

    pub fn parse(name: &str) -> Result<Self, AccessError> {
        Self::ALL
            .into_iter()
            .find(|purpose| purpose.name() == name)
            .ok_or_else(|| AccessError::UnknownPurpose(name.to_string()))
    }
}

impl fmt::Display for ProgramPurpose {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}
