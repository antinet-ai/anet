//! People and programs as an administrator adds them while the service
//! runs (specs/0165): a person with the roles they need in one step, and a
//! program known by its operating-system account, with no key to handle.

use super::principals::{self, Credential, PrincipalRecord};
use super::{
    AccessControl, Action, Binding, Password, PeerAccount, PrincipalKind, ProgramPurpose, Resource,
    Role, Session, passwords,
};
use crate::errors::AccessError;
use crate::security_log::SecurityEventKind;
use std::collections::BTreeSet;

impl AccessControl {
    /// A person holding `roles` from the first login.
    pub fn add_person(
        &self,
        admin: &Session,
        name: &str,
        password: &Password,
        roles: &BTreeSet<Role>,
    ) -> Result<(), AccessError> {
        self.authorize(admin, Action::ManageRoles, Resource::Engine)?;
        self.insert_person(admin, name, password, roles)?;
        for role in roles {
            self.record_role_change(admin, name, SecurityEventKind::RoleAssigned, *role)?;
        }
        Ok(())
    }

    /// A person with no role yet.
    pub fn create_person(
        &self,
        admin: &Session,
        name: &str,
        password: &Password,
    ) -> Result<(), AccessError> {
        self.insert_person(admin, name, password, &BTreeSet::new())
    }

    fn insert_person(
        &self,
        admin: &Session,
        name: &str,
        password: &Password,
        roles: &BTreeSet<Role>,
    ) -> Result<(), AccessError> {
        self.authorize(admin, Action::ManagePrincipals, Resource::Engine)?;
        principals::validate_name(name)?;
        let normalised = passwords::normalise(password);
        passwords::check_rules(name, &normalised)?;
        let phc = passwords::hash(self.pepper.as_ref(), &normalised)?;
        let mut state = self.lock_state();
        self.change_principals(&mut state, |principals| {
            principals.insert_new(PrincipalRecord {
                name: name.to_string(),
                kind: PrincipalKind::Person,
                purpose: None,
                roles: roles.clone(),
                enabled: true,
                credential: Credential::Password { phc },
                failed_logins: Vec::new(),
                locked_until: None,
            })
        })?;
        self.record_change(admin, name, SecurityEventKind::PrincipalCreated, |event| {
            event.field("kind", PrincipalKind::Person.name())
        })
    }

    /// Replaces the roles a person holds. The site keeps an enabled
    /// SecurityAdmin, so its accounts can always be managed.
    pub fn set_roles(
        &self,
        admin: &Session,
        name: &str,
        roles: &BTreeSet<Role>,
    ) -> Result<(), AccessError> {
        self.authorize(admin, Action::ManageRoles, Resource::Engine)?;
        let mut state = self.lock_state();
        let record = state
            .principals
            .get(name)
            .ok_or_else(|| AccessError::UnknownPrincipal(name.to_string()))?;
        if record.kind != PrincipalKind::Person {
            return Err(AccessError::NotAPerson(name.to_string()));
        }
        if !roles.contains(&Role::SecurityAdmin)
            && record.is_enabled_security_admin()
            && state.principals.enabled_security_admins() == 1
        {
            return Err(AccessError::LastSecurityAdmin);
        }
        let held = record.roles.clone();
        self.change_principals(&mut state, |principals| {
            principals.existing_mut(name)?.roles = roles.clone();
            Ok(())
        })?;
        for role in roles.difference(&held) {
            self.record_role_change(admin, name, SecurityEventKind::RoleAssigned, *role)?;
        }
        for role in held.difference(roles) {
            self.record_role_change(admin, name, SecurityEventKind::RoleRevoked, *role)?;
        }
        Ok(())
    }

    /// A program that is whatever runs as `account` on this machine. It has
    /// no key, so its binding is the only way it signs in.
    pub fn add_local_program(
        &self,
        admin: &Session,
        name: &str,
        purpose: ProgramPurpose,
        account: &PeerAccount,
    ) -> Result<(), AccessError> {
        self.authorize(admin, Action::ManagePrincipals, Resource::Engine)?;
        self.authorize(admin, Action::ManageBindings, Resource::Engine)?;
        principals::validate_name(name)?;
        if !matches!(
            account,
            PeerAccount::Unix { .. } | PeerAccount::Windows { .. }
        ) {
            return Err(AccessError::NetworkBinding);
        }
        let mut state = self.lock_state();
        if let Some(bound) = state.bindings.get(account) {
            return Err(AccessError::AccountTaken {
                account: account.to_string(),
                program: bound.principal.clone(),
            });
        }
        self.change_principals(&mut state, |principals| {
            principals.insert_new(PrincipalRecord {
                name: name.to_string(),
                kind: PrincipalKind::Program,
                purpose: Some(purpose),
                roles: BTreeSet::new(),
                enabled: true,
                credential: Credential::OperatingSystemAccount,
                failed_logins: Vec::new(),
                locked_until: None,
            })
        })?;
        self.record_change(admin, name, SecurityEventKind::PrincipalCreated, |event| {
            event
                .field("kind", PrincipalKind::Program.name())
                .field("purpose", purpose.name())
        })?;
        self.change_bindings(&mut state, |bindings| {
            bindings.set(Binding {
                principal: name.to_string(),
                account: account.clone(),
                executable_sha256: None,
            });
            Ok(())
        })?;
        self.record_binding_change(admin, name, account, "set", false)
    }

    fn record_role_change(
        &self,
        admin: &Session,
        name: &str,
        kind: SecurityEventKind,
        role: Role,
    ) -> Result<(), AccessError> {
        self.record_change(admin, name, kind, |event| event.field("role", role.name()))
    }
}
