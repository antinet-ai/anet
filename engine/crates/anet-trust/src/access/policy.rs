//! The rules (ACC-15 to ACC-18): the schema and base policies compiled into
//! the crate, the site's own policies, and one Cedar request per check.

use super::actions::{Action, ResourceEntity};
use super::principals::PrincipalRecord;
use super::roles::{PrincipalKind, Role};
use crate::errors::AccessError;
use cedar_policy::{
    Authorizer, Context, Decision, Entities, Entity, EntityId, EntityTypeName, EntityUid, PolicyId,
    PolicySet, Request, RestrictedExpression, Schema, ValidationMode, Validator,
};
use chrono::{DateTime, Utc};
use std::collections::{HashMap, HashSet};
use std::str::FromStr;

pub const SCHEMA_TEXT: &str = include_str!("access.cedarschema");
pub const BASE_POLICY_TEXT: &str = include_str!("base.cedar");
/// Site policies are small rule sets, and a bound keeps a pasted file from
/// exhausting the evaluator's stack.
pub const MAX_SITE_POLICY_BYTES: usize = 64 * 1024;

const ROLE_TYPE: &str = "Role";
const ENGINE_TYPE: &str = "Engine";
const ENGINE_ID: &str = "site";
const TASK_TYPE: &str = "Task";
const MODEL_TYPE: &str = "Model";
const CONNECTION_TYPE: &str = "Connection";
const ACTION_TYPE: &str = "Action";
const PURPOSE_ATTRIBUTE: &str = "purpose";
const EVERYONE_ATTRIBUTE: &str = "everyone";
const PEOPLE_ATTRIBUTE: &str = "people";
const PROGRAMS_ATTRIBUTE: &str = "programs";
const TIME_CONTEXT: &str = "time";
const ID_ANNOTATION: &str = "id";
const SITE_ID_PREFIX: &str = "site-";

pub(crate) struct PolicyEngine {
    schema: Schema,
    validator: Validator,
    base: PolicySet,
    authorizer: Authorizer,
}

/// What the authoriser said, with the ids of the policies that decided it.
pub(crate) enum Outcome {
    Allowed {
        policies: Vec<String>,
    },
    Denied {
        policies: Vec<String>,
    },
    Errored {
        policies: Vec<String>,
        errors: Vec<String>,
    },
}

impl PolicyEngine {
    pub(crate) fn new() -> Result<Self, AccessError> {
        let (schema, _warnings) = Schema::from_cedarschema_str(SCHEMA_TEXT)
            .map_err(|error| policy_error(format!("the schema does not parse: {error}")))?;
        let validator = Validator::new(schema.clone());
        let parsed = PolicySet::from_str(BASE_POLICY_TEXT)
            .map_err(|error| policy_error(format!("the base policies do not parse: {error}")))?;
        let mut base = PolicySet::new();
        for policy in parsed.policies() {
            let id = policy
                .annotation(ID_ANNOTATION)
                .ok_or_else(|| policy_error(format!("base policy {} has no @id", policy.id())))?;
            base.add(policy.new_id(PolicyId::new(id)))
                .map_err(|error| {
                    policy_error(format!("base policy {id} cannot be added: {error}"))
                })?;
        }
        let engine = Self {
            schema,
            validator,
            base,
            authorizer: Authorizer::new(),
        };
        engine.validate(&engine.base, "base")?;
        Ok(engine)
    }

    /// The base policies joined with the site's, validated together in
    /// strict mode (ACC-18).
    pub(crate) fn combine(&self, site_policy_text: &str) -> Result<PolicySet, AccessError> {
        if site_policy_text.len() > MAX_SITE_POLICY_BYTES {
            return Err(policy_error(format!(
                "the site policies are {} bytes, above the {MAX_SITE_POLICY_BYTES} byte limit",
                site_policy_text.len()
            )));
        }
        let site = PolicySet::from_str(site_policy_text)
            .map_err(|error| policy_error(format!("the site policies do not parse: {error}")))?;
        if site.templates().next().is_some() {
            return Err(policy_error(
                "the site policies hold a template, which the engine does not link".to_string(),
            ));
        }
        let mut combined = self.base.clone();
        for (index, policy) in site.policies().enumerate() {
            let id = match policy.annotation(ID_ANNOTATION) {
                Some(annotated) => format!("{SITE_ID_PREFIX}{annotated}"),
                None => format!("{SITE_ID_PREFIX}{index}"),
            };
            combined
                .add(policy.new_id(PolicyId::new(&id)))
                .map_err(|error| {
                    policy_error(format!("site policy {id} cannot be added: {error}"))
                })?;
        }
        self.validate(&combined, "combined")?;
        Ok(combined)
    }

    fn validate(&self, policies: &PolicySet, which: &str) -> Result<(), AccessError> {
        let result = self.validator.validate(policies, ValidationMode::Strict);
        let mut problems: Vec<String> = result
            .validation_errors()
            .map(|error| error.to_string())
            .collect();
        problems.extend(
            result
                .validation_warnings()
                .map(|warning| warning.to_string()),
        );
        if problems.is_empty() {
            return Ok(());
        }
        Err(policy_error(format!(
            "the {which} policies fail strict validation: {}",
            problems.join("; ")
        )))
    }

    /// One check: the principal with its roles, the action, the resource
    /// and the time, against the combined policies (ACC-15).
    pub(crate) fn decide(
        &self,
        policies: &PolicySet,
        principal: &PrincipalRecord,
        action: Action,
        resource: &ResourceEntity,
        target: Option<&PrincipalRecord>,
        now: DateTime<Utc>,
    ) -> Result<Outcome, AccessError> {
        let principal_uid = principal_uid(principal)?;
        let mut entities = Vec::with_capacity(Role::ALL.len() + 2);
        for role in Role::ALL {
            entities.push(Entity::new_no_attrs(role_uid(role)?, HashSet::new()));
        }
        entities.push(principal_entity(principal)?);
        let resource_uid = match resource {
            ResourceEntity::Engine => {
                let uid = uid(ENGINE_TYPE, ENGINE_ID)?;
                entities.push(Entity::new_no_attrs(uid.clone(), HashSet::new()));
                uid
            }
            ResourceEntity::Task(name) => {
                let uid = uid(TASK_TYPE, name)?;
                entities.push(Entity::new_no_attrs(uid.clone(), HashSet::new()));
                uid
            }
            ResourceEntity::Model(name) => {
                let uid = uid(MODEL_TYPE, name)?;
                entities.push(Entity::new_no_attrs(uid.clone(), HashSet::new()));
                uid
            }
            ResourceEntity::Connection {
                name,
                is_for_everyone,
                people,
                programs,
            } => {
                let uid = uid(CONNECTION_TYPE, name)?;
                let attributes = HashMap::from([
                    (
                        EVERYONE_ATTRIBUTE.to_string(),
                        RestrictedExpression::new_bool(*is_for_everyone),
                    ),
                    (
                        PEOPLE_ATTRIBUTE.to_string(),
                        principal_set(PrincipalKind::Person, people)?,
                    ),
                    (
                        PROGRAMS_ATTRIBUTE.to_string(),
                        principal_set(PrincipalKind::Program, programs)?,
                    ),
                ]);
                let connection =
                    Entity::new(uid.clone(), attributes, HashSet::new()).map_err(|error| {
                        policy_error(format!("connection {name} is not a valid entity: {error}"))
                    })?;
                entities.push(connection);
                uid
            }
            ResourceEntity::Principal { name, kind } => {
                if *name == principal.name {
                    principal_uid.clone()
                } else {
                    let target =
                        target.ok_or_else(|| AccessError::UnknownPrincipal(name.clone()))?;
                    entities.push(principal_entity(target)?);
                    uid(kind.entity_type(), name)?
                }
            }
        };
        let entities = Entities::from_entities(entities, Some(&self.schema)).map_err(|error| {
            policy_error(format!("the request's entities are not valid: {error}"))
        })?;
        let context = Context::from_pairs([(
            TIME_CONTEXT.to_string(),
            RestrictedExpression::new_long(now.timestamp()),
        )])
        .map_err(|error| policy_error(format!("the request's context is not valid: {error}")))?;
        let request = Request::new(
            principal_uid,
            uid(ACTION_TYPE, action.name())?,
            resource_uid,
            context,
            Some(&self.schema),
        )
        .map_err(|error| policy_error(format!("the request is not valid: {error}")))?;
        let response = self.authorizer.is_authorized(&request, policies, &entities);
        let policies: Vec<String> = response
            .diagnostics()
            .reason()
            .map(|id| id.to_string())
            .collect();
        let errors: Vec<String> = response
            .diagnostics()
            .errors()
            .map(|error| error.to_string())
            .collect();
        if !errors.is_empty() {
            return Ok(Outcome::Errored { policies, errors });
        }
        Ok(match response.decision() {
            Decision::Allow => Outcome::Allowed { policies },
            Decision::Deny => Outcome::Denied { policies },
        })
    }
}

fn policy_error(reason: String) -> AccessError {
    AccessError::Policy { reason }
}

fn uid(type_name: &str, id: &str) -> Result<EntityUid, AccessError> {
    let type_name = EntityTypeName::from_str(type_name)
        .map_err(|error| policy_error(format!("entity type {type_name} is not valid: {error}")))?;
    Ok(EntityUid::from_type_name_and_id(
        type_name,
        EntityId::new(id),
    ))
}

fn role_uid(role: Role) -> Result<EntityUid, AccessError> {
    uid(ROLE_TYPE, role.name())
}

fn principal_set(
    kind: PrincipalKind,
    names: &[String],
) -> Result<RestrictedExpression, AccessError> {
    let members = names
        .iter()
        .map(|name| {
            Ok(RestrictedExpression::new_entity_uid(uid(
                kind.entity_type(),
                name,
            )?))
        })
        .collect::<Result<Vec<_>, AccessError>>()?;
    Ok(RestrictedExpression::new_set(members))
}

fn principal_uid(principal: &PrincipalRecord) -> Result<EntityUid, AccessError> {
    uid(principal.kind.entity_type(), &principal.name)
}

fn principal_entity(principal: &PrincipalRecord) -> Result<Entity, AccessError> {
    let parents: HashSet<EntityUid> = principal
        .roles
        .iter()
        .map(|role| role_uid(*role))
        .collect::<Result<_, _>>()?;
    let mut attributes = HashMap::new();
    if principal.kind == PrincipalKind::Program {
        let purpose = principal
            .purpose
            .ok_or_else(|| policy_error(format!("program {} has no purpose", principal.name)))?;
        attributes.insert(
            PURPOSE_ATTRIBUTE.to_string(),
            RestrictedExpression::new_string(purpose.name().to_string()),
        );
    }
    Entity::new(principal_uid(principal)?, attributes, parents).map_err(|error| {
        policy_error(format!(
            "principal {} is not a valid entity: {error}",
            principal.name
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::access::principals::Credential;
    use crate::access::refusal::AccessLevel;
    use crate::access::roles::ProgramPurpose;
    use chrono::TimeZone;

    fn person(name: &str, roles: &[Role]) -> PrincipalRecord {
        PrincipalRecord {
            name: name.to_string(),
            kind: PrincipalKind::Person,
            purpose: None,
            roles: roles.iter().copied().collect(),
            enabled: true,
            credential: Credential::Password { phc: String::new() },
            failed_logins: Vec::new(),
            locked_until: None,
        }
    }

    fn program(name: &str, purpose: ProgramPurpose) -> PrincipalRecord {
        PrincipalRecord {
            name: name.to_string(),
            kind: PrincipalKind::Program,
            purpose: Some(purpose),
            roles: Default::default(),
            enabled: true,
            credential: Credential::Keys {
                keys_json: String::new(),
            },
            failed_logins: Vec::new(),
            locked_until: None,
        }
    }

    fn now() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 11, 4, 12, 0, 0).unwrap()
    }

    fn allowed(
        engine: &PolicyEngine,
        policies: &PolicySet,
        principal: &PrincipalRecord,
        action: Action,
        resource: &ResourceEntity,
        target: Option<&PrincipalRecord>,
    ) -> bool {
        match engine
            .decide(policies, principal, action, resource, target, now())
            .unwrap()
        {
            Outcome::Allowed { .. } => true,
            Outcome::Denied { .. } => false,
            Outcome::Errored { errors, .. } => panic!("policy error: {errors:?}"),
        }
    }

    /// ACC-16: the schema and the base policies pass strict validation.
    #[test]
    fn base_policies_validate_against_the_schema() {
        let engine = PolicyEngine::new().unwrap();
        assert!(engine.combine("").is_ok());
    }

    /// ACC-17: every (role or purpose, action) pair matches the table in
    /// the spec's Design.
    #[test]
    fn base_permissions_match_the_table() {
        use Action::*;
        let engine = PolicyEngine::new().unwrap();
        let policies = engine.combine("").unwrap();
        let engine_actions = [
            LoadModel,
            ReadDecisionRecords,
            ExportTrainingData,
            ImportBundle,
            PromoteModel,
            RollBackModel,
            StartTraining,
            ShredRecords,
            ChangeSettings,
            ExportSecurityLog,
            ManagePrincipals,
            ManageRoles,
            ChangePolicy,
            ReadModels,
            UnloadModel,
            ManageBindings,
            ManageConnections,
        ];
        let task_actions = [Decide, ReadExplanation, ActOnDecision, ChangeThreshold];
        let model_actions = [Chat, Embed];
        let table: Vec<(PrincipalRecord, Vec<Action>)> = vec![
            (
                person("observer", &[Role::Observer]),
                vec![ReadExplanation, ReadDecisionRecords, ReadModels],
            ),
            (
                person("operator", &[Role::Operator]),
                vec![
                    Decide,
                    ReadExplanation,
                    ActOnDecision,
                    Chat,
                    Embed,
                    ReadModels,
                ],
            ),
            (
                person("supervisor", &[Role::Supervisor]),
                vec![
                    Decide,
                    ReadExplanation,
                    ActOnDecision,
                    ReadDecisionRecords,
                    RollBackModel,
                    Chat,
                    Embed,
                    ReadModels,
                ],
            ),
            (
                person("engineer", &[Role::Engineer]),
                vec![
                    Decide,
                    ReadExplanation,
                    ChangeThreshold,
                    LoadModel,
                    ReadDecisionRecords,
                    ExportTrainingData,
                    ImportBundle,
                    PromoteModel,
                    RollBackModel,
                    StartTraining,
                    Chat,
                    Embed,
                    ReadModels,
                    UnloadModel,
                ],
            ),
            (
                person("configure-admin", &[Role::ConfigureAdmin]),
                vec![
                    Decide,
                    ChangeThreshold,
                    LoadModel,
                    ReadDecisionRecords,
                    ImportBundle,
                    PromoteModel,
                    RollBackModel,
                    ShredRecords,
                    ChangeSettings,
                    ManageConnections,
                    Chat,
                    Embed,
                    ReadModels,
                    UnloadModel,
                ],
            ),
            (
                person("security-admin", &[Role::SecurityAdmin]),
                vec![
                    ExportSecurityLog,
                    ManagePrincipals,
                    ManageRoles,
                    ChangePolicy,
                    ReadModels,
                    ManageBindings,
                ],
            ),
            (
                program("product", ProgramPurpose::Product),
                vec![
                    LoadModel,
                    ShredRecords,
                    Decide,
                    ReadExplanation,
                    Chat,
                    Embed,
                    ReadModels,
                    UnloadModel,
                ],
            ),
            (
                program("training", ProgramPurpose::Training),
                vec![
                    ExportTrainingData,
                    ImportBundle,
                    PromoteModel,
                    StartTraining,
                    ReadModels,
                ],
            ),
            (
                program("audit", ProgramPurpose::Audit),
                vec![ReadDecisionRecords, ExportSecurityLog, ReadModels],
            ),
        ];
        for (principal, permitted) in &table {
            for action in engine_actions {
                let got = allowed(
                    &engine,
                    &policies,
                    principal,
                    action,
                    &ResourceEntity::Engine,
                    None,
                );
                assert_eq!(
                    got,
                    permitted.contains(&action),
                    "{} and {action} on the engine",
                    principal.name
                );
            }
            for action in task_actions {
                let resource = ResourceEntity::Task("quality-check".to_string());
                let got = allowed(&engine, &policies, principal, action, &resource, None);
                assert_eq!(
                    got,
                    permitted.contains(&action),
                    "{} and {action} on a task",
                    principal.name
                );
            }
            for action in model_actions {
                let resource = ResourceEntity::Model("assistant".to_string());
                let got = allowed(&engine, &policies, principal, action, &resource, None);
                assert_eq!(
                    got,
                    permitted.contains(&action),
                    "{} and {action} on a model",
                    principal.name
                );
            }
        }
    }

    /// specs/0165, OWN-7: the level a refusal names permits the action, and
    /// no level below it does.
    #[test]
    fn a_refusal_names_the_least_level_that_permits_the_action() {
        let engine = PolicyEngine::new().unwrap();
        let policies = engine.combine("").unwrap();
        let other = person("other", &[Role::Observer]);
        for action in Action::ALL {
            let resource = match action {
                // Nobody changes another's password with this action, and
                // everybody their own.
                Action::ChangePassword => continue,
                Action::EndSession => ResourceEntity::Principal {
                    name: other.name.clone(),
                    kind: other.kind,
                },
                Action::Chat | Action::Embed => ResourceEntity::Model("assistant".to_string()),
                Action::UseConnection | Action::ApproveChange => connection_for(true, &[], &[]),
                Action::Decide
                | Action::ReadExplanation
                | Action::ActOnDecision
                | Action::ChangeThreshold => ResourceEntity::Task("quality-check".to_string()),
                _ => ResourceEntity::Engine,
            };
            let named = AccessLevel::that_permits(action);
            let permits = |level: AccessLevel| {
                let roles: Vec<Role> = level.roles().into_iter().collect();
                let holder = person("holder", &roles);
                allowed(&engine, &policies, &holder, action, &resource, Some(&other))
            };
            assert!(permits(named), "{} may not {action}", named.name());
            for lower in AccessLevel::ALL {
                if lower == named {
                    break;
                }
                assert!(!permits(lower), "{} may {action} too", lower.name());
            }
        }
    }

    fn connection_for(everyone: bool, people: &[&str], programs: &[&str]) -> ResourceEntity {
        let owned = |names: &[&str]| names.iter().map(|name| name.to_string()).collect();
        ResourceEntity::Connection {
            name: "notes".to_string(),
            is_for_everyone: everyone,
            people: owned(people),
            programs: owned(programs),
        }
    }

    /// specs/0170, CNX-14: a connection is for those it names, whatever
    /// their roles are, and no site policy opens it to others.
    #[test]
    fn a_connection_is_used_only_by_those_it_is_for() {
        let engine = PolicyEngine::new().unwrap();
        let policies = engine
            .combine("permit(principal, action, resource);")
            .unwrap();
        let admin = person("admin", &Role::ALL);
        let ada = person("ada", &[Role::Observer]);
        let shop = program("shop", ProgramPurpose::Product);
        // A program that has a person's name is not that person.
        let ada_program = program("ada", ProgramPurpose::Product);
        let may_use = |principal: &PrincipalRecord, connection: &ResourceEntity| {
            let action = Action::UseConnection;
            allowed(&engine, &policies, principal, action, connection, None)
        };
        let for_everyone = connection_for(true, &[], &[]);
        for principal in [&admin, &ada, &shop, &ada_program] {
            assert!(may_use(principal, &for_everyone), "{}", principal.name);
        }
        let for_two = connection_for(false, &["ada"], &["shop"]);
        assert!(may_use(&ada, &for_two) && may_use(&shop, &for_two));
        assert!(!may_use(&admin, &for_two) && !may_use(&ada_program, &for_two));
        let for_nobody = connection_for(false, &[], &[]);
        assert!(!may_use(&admin, &for_nobody) && !may_use(&shop, &for_nobody));
    }

    /// specs/0177, CHG-18: a person who may use the connection decides, and
    /// no program does, whatever a site's own rules say.
    #[test]
    fn a_change_is_decided_by_people_the_connection_is_for() {
        let engine = PolicyEngine::new().unwrap();
        let policies = engine
            .combine("permit(principal, action, resource);")
            .unwrap();
        let may_approve = |principal: &PrincipalRecord, connection: &ResourceEntity| {
            let action = Action::ApproveChange;
            allowed(&engine, &policies, principal, action, connection, None)
        };
        let for_two = connection_for(false, &["ada"], &["shop"]);
        let for_everyone = connection_for(true, &[], &[]);
        for role in Role::ALL {
            let (ada, ben) = (person("ada", &[role]), person("ben", &[role]));
            assert!(may_approve(&ada, &for_two) && may_approve(&ada, &for_everyone));
            assert!(!may_approve(&ben, &for_two) && may_approve(&ben, &for_everyone));
        }
        assert!(!may_approve(&person("admin", &Role::ALL), &for_two));
        for purpose in [
            ProgramPurpose::Product,
            ProgramPurpose::Training,
            ProgramPurpose::Audit,
        ] {
            let shop = program("shop", purpose);
            assert!(!may_approve(&shop, &for_two) && !may_approve(&shop, &for_everyone));
        }
    }

    /// ACC-17: sessions and passwords: one's own always, another's only as
    /// a SecurityAdmin, and never a password other than one's own.
    #[test]
    fn sessions_and_passwords_follow_ownership() {
        let engine = PolicyEngine::new().unwrap();
        let policies = engine.combine("").unwrap();
        let operator = person("operator", &[Role::Operator]);
        let other = person("other", &[Role::Operator]);
        let admin = person("security-admin", &[Role::SecurityAdmin]);
        let product = program("product", ProgramPurpose::Product);
        let own = |record: &PrincipalRecord| ResourceEntity::Principal {
            name: record.name.clone(),
            kind: record.kind,
        };
        assert!(allowed(
            &engine,
            &policies,
            &operator,
            Action::EndSession,
            &own(&operator),
            None
        ));
        assert!(allowed(
            &engine,
            &policies,
            &product,
            Action::EndSession,
            &own(&product),
            None
        ));
        assert!(!allowed(
            &engine,
            &policies,
            &operator,
            Action::EndSession,
            &own(&other),
            Some(&other)
        ));
        assert!(!allowed(
            &engine,
            &policies,
            &operator,
            Action::EndSession,
            &own(&product),
            Some(&product)
        ));
        assert!(!allowed(
            &engine,
            &policies,
            &product,
            Action::EndSession,
            &own(&operator),
            Some(&operator)
        ));
        assert!(allowed(
            &engine,
            &policies,
            &admin,
            Action::EndSession,
            &own(&other),
            Some(&other)
        ));
        assert!(allowed(
            &engine,
            &policies,
            &admin,
            Action::EndSession,
            &own(&product),
            Some(&product)
        ));
        assert!(allowed(
            &engine,
            &policies,
            &operator,
            Action::ChangePassword,
            &own(&operator),
            None
        ));
        assert!(!allowed(
            &engine,
            &policies,
            &admin,
            Action::ChangePassword,
            &own(&other),
            Some(&other)
        ));
        assert!(!allowed(
            &engine,
            &policies,
            &product,
            Action::ChangePassword,
            &own(&product),
            None
        ));
    }

    /// ACC-17: the forbids win over a site permit.
    #[test]
    fn forbids_beat_site_permits() {
        let engine = PolicyEngine::new().unwrap();
        let site = r#"
            permit(principal is Program, action == Action::"ActOnDecision", resource is Task);
            permit(principal in Role::"Operator", action == Action::"ManagePrincipals", resource is Engine);
            permit(principal in Role::"Observer", action == Action::"ExportSecurityLog", resource is Engine);
            permit(principal in Role::"Operator", action == Action::"ShredRecords", resource is Engine);
            permit(principal in Role::"Operator", action == Action::"ManageBindings", resource is Engine);
        "#;
        let policies = engine.combine(site).unwrap();
        let product = program("product", ProgramPurpose::Product);
        let operator = person("operator", &[Role::Operator]);
        let observer = person("observer", &[Role::Observer]);
        let task = ResourceEntity::Task("quality-check".to_string());
        assert!(!allowed(
            &engine,
            &policies,
            &product,
            Action::ActOnDecision,
            &task,
            None
        ));
        assert!(!allowed(
            &engine,
            &policies,
            &operator,
            Action::ManagePrincipals,
            &ResourceEntity::Engine,
            None
        ));
        assert!(!allowed(
            &engine,
            &policies,
            &observer,
            Action::ExportSecurityLog,
            &ResourceEntity::Engine,
            None
        ));
        assert!(allowed(
            &engine,
            &policies,
            &operator,
            Action::ShredRecords,
            &ResourceEntity::Engine,
            None
        ));
        assert!(!allowed(
            &engine,
            &policies,
            &operator,
            Action::ManageBindings,
            &ResourceEntity::Engine,
            None
        ));
    }

    /// ACC-18: a site policy that does not fit the schema is refused, and
    /// so is one above the size limit.
    #[test]
    fn invalid_site_policies_are_refused() {
        let engine = PolicyEngine::new().unwrap();
        let wrong_attribute =
            r#"permit(principal, action, resource) when { principal.level > 3 };"#;
        assert!(matches!(
            engine.combine(wrong_attribute),
            Err(AccessError::Policy { .. })
        ));
        let unknown_action = r#"permit(principal, action == Action::"Fly", resource);"#;
        assert!(matches!(
            engine.combine(unknown_action),
            Err(AccessError::Policy { .. })
        ));
        let huge = "// comment\n".repeat(MAX_SITE_POLICY_BYTES / 10);
        assert!(matches!(
            engine.combine(&huge),
            Err(AccessError::Policy { .. })
        ));
    }

    /// ACC-24: every reserved action is in the schema and the table.
    #[test]
    fn reserved_actions_are_in_the_schema_and_unused() {
        for action in Action::RESERVED {
            assert!(
                SCHEMA_TEXT.contains(action.name()),
                "{action} is missing from the schema"
            );
            assert!(BASE_POLICY_TEXT.contains(&format!("Action::\"{}\"", action.name())));
        }
        for action in Action::ALL {
            assert!(
                SCHEMA_TEXT.contains(action.name()),
                "{action} is missing from the schema"
            );
        }
    }

    /// TWI-12: a site policy that names the vision tier's actions still
    /// validates, and the base policies grant none of them.
    #[test]
    fn site_policies_naming_the_vision_actions_still_open() {
        let engine = PolicyEngine::new().unwrap();
        let legacy = r#"@id("cameras")
permit(principal in Role::"Engineer", action in [Action::"ViewVision", Action::"ManageCameras", Action::"ManageVisionTasks", Action::"ManageVisionLibraries", Action::"ManageVisionSystem"], resource is Engine);"#;
        assert!(engine.combine(legacy).is_ok());
        assert!(!BASE_POLICY_TEXT.contains("Vision"));
        assert!(!BASE_POLICY_TEXT.contains("ManageCameras"));
    }
}
