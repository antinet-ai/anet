//! What a refusal says to the person who meets it (specs/0165, OWN-7): what
//! was refused, in plain words, and the command that would permit it.

use super::actions::OwnedResource;
use super::{Action, Role};
use std::collections::BTreeSet;

/// The three levels a site starts with. The store holds them as the
/// well-known roles, so an older release still reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessLevel {
    Operator,
    Engineer,
    Admin,
}

impl AccessLevel {
    pub const ALL: [AccessLevel; 3] = [
        AccessLevel::Operator,
        AccessLevel::Engineer,
        AccessLevel::Admin,
    ];

    pub fn name(self) -> &'static str {
        match self {
            AccessLevel::Operator => "operator",
            AccessLevel::Engineer => "engineer",
            AccessLevel::Admin => "admin",
        }
    }

    pub fn roles(self) -> BTreeSet<Role> {
        match self {
            AccessLevel::Operator => BTreeSet::from([Role::Operator]),
            AccessLevel::Engineer => BTreeSet::from([Role::Engineer]),
            AccessLevel::Admin => BTreeSet::from(Role::ALL),
        }
    }

    /// The least level whose roles permit `action`.
    pub fn that_permits(action: Action) -> Self {
        match action {
            Action::Decide
            | Action::ReadExplanation
            | Action::ActOnDecision
            | Action::Chat
            | Action::Embed
            | Action::UseConnection
            | Action::ApproveChange
            | Action::ReadModels => AccessLevel::Operator,
            Action::LoadModel
            | Action::UnloadModel
            | Action::ImportBundle
            | Action::PromoteModel
            | Action::RollBackModel
            | Action::ReadDecisionRecords
            | Action::ExportTrainingData
            | Action::ChangeThreshold
            | Action::StartTraining => AccessLevel::Engineer,
            Action::ShredRecords
            | Action::ChangeSettings
            | Action::ExportSecurityLog
            | Action::ManagePrincipals
            | Action::ManageRoles
            | Action::ChangePolicy
            | Action::EndSession
            | Action::ChangePassword
            | Action::ManageConnections
            | Action::ManageBindings => AccessLevel::Admin,
        }
    }
}

/// The words `anet person` takes for `roles`: one level, or each role.
pub fn role_words(roles: &BTreeSet<Role>) -> Vec<String> {
    if *roles == AccessLevel::Admin.roles() {
        return vec![AccessLevel::Admin.name().to_string()];
    }
    roles
        .iter()
        .map(|role| match role {
            Role::Operator => AccessLevel::Operator.name().to_string(),
            Role::Engineer => AccessLevel::Engineer.name().to_string(),
            other => other.name().to_string(),
        })
        .collect()
}

/// The roles a word names: a level, or one role by its own name.
pub fn roles_named(word: &str) -> Option<BTreeSet<Role>> {
    if let Some(level) = AccessLevel::ALL
        .into_iter()
        .find(|level| level.name().eq_ignore_ascii_case(word))
    {
        return Some(level.roles());
    }
    Role::ALL
        .into_iter()
        .find(|role| role.name().eq_ignore_ascii_case(word))
        .map(|role| BTreeSet::from([role]))
}

fn deed(action: Action) -> &'static str {
    match action {
        Action::LoadModel => "load models",
        Action::Decide => "ask for decisions",
        Action::ReadExplanation => "read explanations of decisions",
        Action::ActOnDecision => "confirm, dismiss or reassign decisions",
        Action::ReadDecisionRecords => "read the decision records",
        Action::ExportTrainingData => "export training data",
        Action::ImportBundle => "add or remove models",
        Action::PromoteModel => "put a model into service",
        Action::RollBackModel => "take a model back to an older version",
        Action::ChangeThreshold => "change thresholds",
        Action::StartTraining => "start training",
        Action::ShredRecords => "erase decision records",
        Action::ChangeSettings => "change settings",
        Action::ExportSecurityLog => "export the security log",
        Action::ManagePrincipals => "manage people and programs",
        Action::ManageRoles => "change roles",
        Action::ChangePolicy => "change the access rules",
        Action::EndSession => "end this session",
        Action::ChangePassword => "change this password",
        Action::Chat => "chat with models",
        Action::ReadModels => "list the models",
        Action::UnloadModel => "unload models",
        Action::ManageBindings => "manage programs' accounts",
        Action::Embed => "make embeddings",
        Action::ManageConnections => "add or remove connections",
        Action::UseConnection => "use this connection",
        Action::ApproveChange => "decide on changes to this connection",
    }
}

/// `held` is the person's roles, or `None` for a program, which gets its
/// permissions from what it is for and can be given no role.
pub(crate) fn message(
    principal: &str,
    held: Option<&BTreeSet<Role>>,
    action: Action,
    resource: &OwnedResource,
) -> String {
    if let OwnedResource::Connection(connection) = resource {
        if held.is_none() && action == Action::ApproveChange {
            return format!(
                "the program {principal:?} may not decide on changes; only the person whose answer prepared one does"
            );
        }
        return format!(
            "the connection {connection:?} is not for {principal:?}; an admin names who may use it with `--for` in `anet connect`"
        );
    }
    let level = AccessLevel::that_permits(action);
    let deed = deed(action);
    let on = match resource {
        OwnedResource::Engine => String::new(),
        OwnedResource::Task(name)
        | OwnedResource::Model(name)
        | OwnedResource::Principal(name)
        | OwnedResource::Connection(name) => format!(" (on {name:?})"),
    };
    let level_name = level.name();
    let Some(held) = held else {
        return format!(
            "the program {principal:?} may not {deed}{on}; a person with the {level_name} role may, by signing in (`--as <person>` on the command line)"
        );
    };
    let wanted: BTreeSet<Role> = held.union(&level.roles()).copied().collect();
    if wanted == *held {
        return format!("{principal:?} may not {deed}{on}; the site's own access rules forbid it");
    }
    let name = if principal.contains(char::is_whitespace) {
        format!("{principal:?}")
    } else {
        principal.to_string()
    };
    format!(
        "{principal:?} may not {deed}{on}; that needs the {level_name} role, which an administrator gives with `anet person role {name} {}`",
        role_words(&wanted).join(" ")
    )
}
