//! The model store's Windows access rules (specs/0002, WIN-3 and WIN-4),
//! written over a plain description of a security descriptor so they can be
//! tested on every platform.

use crate::errors::StoreError;
use std::path::Path;

pub(crate) const SYSTEM_SID: &str = "S-1-5-18";
pub(crate) const ADMINISTRATORS_SID: &str = "S-1-5-32-544";
// Only third parties state this SID; specs/0002 requires confirming it on
// Windows 10 and 11 before the ancestor rule is final.
pub(crate) const TRUSTED_INSTALLER_SID: &str =
    "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464";

// Win32 access-mask values, written out so the rules build on every
// platform. A Windows build checks each one against windows-sys below.
const DELETE: u32 = 0x0001_0000;
const WRITE_DAC: u32 = 0x0004_0000;
const WRITE_OWNER: u32 = 0x0008_0000;
const ACCESS_SYSTEM_SECURITY: u32 = 0x0100_0000;
const MAXIMUM_ALLOWED: u32 = 0x0200_0000;
const GENERIC_ALL: u32 = 0x1000_0000;
const GENERIC_EXECUTE: u32 = 0x2000_0000;
const GENERIC_WRITE: u32 = 0x4000_0000;
const GENERIC_READ: u32 = 0x8000_0000;
const FILE_DELETE_CHILD: u32 = 0x0000_0040;
const FILE_WRITE_DATA: u32 = 0x0000_0002;
const FILE_APPEND_DATA: u32 = 0x0000_0004;
const FILE_WRITE_EA: u32 = 0x0000_0010;
const FILE_WRITE_ATTRIBUTES: u32 = 0x0000_0100;
const FILE_GENERIC_READ: u32 = 0x0012_0089;
const FILE_GENERIC_WRITE: u32 = 0x0012_0116;
const FILE_GENERIC_EXECUTE: u32 = 0x0012_00A0;

#[cfg(windows)]
const _: () = {
    use windows_sys::Win32::Foundation as foundation;
    use windows_sys::Win32::Storage::FileSystem as file_system;
    use windows_sys::Win32::System::SystemServices as system_services;
    assert!(DELETE == file_system::DELETE);
    assert!(WRITE_DAC == file_system::WRITE_DAC);
    assert!(WRITE_OWNER == file_system::WRITE_OWNER);
    assert!(ACCESS_SYSTEM_SECURITY == system_services::ACCESS_SYSTEM_SECURITY);
    assert!(MAXIMUM_ALLOWED == system_services::MAXIMUM_ALLOWED);
    assert!(GENERIC_ALL == foundation::GENERIC_ALL);
    assert!(GENERIC_EXECUTE == foundation::GENERIC_EXECUTE);
    assert!(GENERIC_WRITE == foundation::GENERIC_WRITE);
    assert!(GENERIC_READ == foundation::GENERIC_READ);
    assert!(FILE_DELETE_CHILD == file_system::FILE_DELETE_CHILD);
    assert!(FILE_WRITE_DATA == file_system::FILE_WRITE_DATA);
    assert!(FILE_APPEND_DATA == file_system::FILE_APPEND_DATA);
    assert!(FILE_WRITE_EA == file_system::FILE_WRITE_EA);
    assert!(FILE_WRITE_ATTRIBUTES == file_system::FILE_WRITE_ATTRIBUTES);
    assert!(FILE_GENERIC_READ == file_system::FILE_GENERIC_READ);
    assert!(FILE_GENERIC_WRITE == file_system::FILE_GENERIC_WRITE);
    assert!(FILE_GENERIC_EXECUTE == file_system::FILE_GENERIC_EXECUTE);
};

/// The rights that let a principal rename or remove the next directory on
/// the path (`DELETE`, `FILE_DELETE_CHILD`), or grant itself those rights.
/// Adding new entries to a directory is harmless, like writing to a sticky
/// directory on Unix.
const REPLACING_RIGHTS: u32 =
    DELETE | FILE_DELETE_CHILD | WRITE_DAC | WRITE_OWNER | ACCESS_SYSTEM_SECURITY;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SecurityInfo {
    pub(crate) owner_sid: String,
    /// `None` is a NULL DACL, which grants everyone full access.
    pub(crate) dacl: Option<Vec<AccessEntry>>,
    pub(crate) dacl_protected: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AccessEntry {
    Allowed {
        sid: String,
        rights: u32,
        inherit_only: bool,
    },
    /// Deny entries can only take access away, so skipping them never lets
    /// the rules accept a descriptor they should refuse.
    Denied,
    /// Callback, object and compound allow entries, and any type that does
    /// not belong in a DACL.
    Unsupported { ace_type: u8 },
}

/// The accounts that may own and reach the store: SYSTEM, Administrators and
/// the engine's own account, listed once when the engine runs as one of the
/// other two.
pub(crate) fn store_account_sids(engine_sid: &str) -> Vec<&str> {
    let mut accounts = vec![SYSTEM_SID, ADMINISTRATORS_SID];
    if !accounts.contains(&engine_sid) {
        accounts.push(engine_sid);
    }
    accounts
}

/// The root must also block entries inherited from its parent, so that a
/// later change above the store cannot widen access to it.
pub(crate) fn check_store_root(
    path: &Path,
    security: &SecurityInfo,
    engine_sid: &str,
) -> Result<(), StoreError> {
    check_store_entry(path, security, engine_sid)?;
    if !security.dacl_protected {
        return Err(StoreError::UnprotectedDacl(path.to_path_buf()));
    }
    Ok(())
}

pub(crate) fn check_store_entry(
    path: &Path,
    security: &SecurityInfo,
    engine_sid: &str,
) -> Result<(), StoreError> {
    let store_accounts = store_account_sids(engine_sid);
    check_owner(path, security, &store_accounts)?;
    for entry in dacl_entries(path, security)? {
        match entry {
            AccessEntry::Denied => {}
            AccessEntry::Unsupported { ace_type } => {
                return Err(StoreError::UnsupportedAccessEntry {
                    path: path.to_path_buf(),
                    ace_type: *ace_type,
                });
            }
            // Inherit-only entries count as well, because they decide who
            // can reach the entries created inside later.
            AccessEntry::Allowed { sid, rights, .. } => {
                if !store_accounts.contains(&sid.as_str()) {
                    return Err(StoreError::UntrustedAccessEntry {
                        path: path.to_path_buf(),
                        sid: sid.clone(),
                        rights: map_generic_rights(*rights),
                    });
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn check_ancestor(
    path: &Path,
    security: &SecurityInfo,
    engine_sid: &str,
) -> Result<(), StoreError> {
    let mut ancestor_accounts = store_account_sids(engine_sid);
    ancestor_accounts.push(TRUSTED_INSTALLER_SID);
    check_owner(path, security, &ancestor_accounts)?;
    for entry in dacl_entries(path, security)? {
        match entry {
            AccessEntry::Denied => {}
            AccessEntry::Unsupported { ace_type } => {
                return Err(StoreError::UnsupportedAccessEntry {
                    path: path.to_path_buf(),
                    ace_type: *ace_type,
                });
            }
            // An inherit-only entry does not apply to this directory, and the
            // directory below it on the path is checked on its own.
            AccessEntry::Allowed {
                inherit_only: true, ..
            } => {}
            AccessEntry::Allowed {
                sid,
                rights,
                inherit_only: false,
            } => {
                let replacing = map_generic_rights(*rights) & REPLACING_RIGHTS;
                if replacing != 0 && !ancestor_accounts.contains(&sid.as_str()) {
                    return Err(StoreError::UnprotectedAncestorAcl {
                        path: path.to_path_buf(),
                        sid: sid.clone(),
                        rights: replacing,
                    });
                }
            }
        }
    }
    Ok(())
}

/// The rights that change a file's bytes, attributes or access rules, or
/// remove it so another can take its name.
const CHANGING_RIGHTS: u32 = FILE_WRITE_DATA
    | FILE_APPEND_DATA
    | FILE_WRITE_EA
    | FILE_WRITE_ATTRIBUTES
    | DELETE
    | WRITE_DAC
    | WRITE_OWNER
    | ACCESS_SYSTEM_SECURITY;

/// A file the engine reads and trusts but need not keep secret, such as a
/// vendor public key file (specs/0067, TMF-12): anyone may read it, only
/// SYSTEM, Administrators and the engine's account may change it.
pub(crate) fn check_read_only_file(
    path: &Path,
    security: &SecurityInfo,
    engine_sid: &str,
) -> Result<(), StoreError> {
    let mut changing_accounts = store_account_sids(engine_sid);
    changing_accounts.push(TRUSTED_INSTALLER_SID);
    check_owner(path, security, &changing_accounts)?;
    for entry in dacl_entries(path, security)? {
        match entry {
            AccessEntry::Denied => {}
            AccessEntry::Unsupported { ace_type } => {
                return Err(StoreError::UnsupportedAccessEntry {
                    path: path.to_path_buf(),
                    ace_type: *ace_type,
                });
            }
            AccessEntry::Allowed {
                inherit_only: true, ..
            } => {}
            AccessEntry::Allowed {
                sid,
                rights,
                inherit_only: false,
            } => {
                let changing = map_generic_rights(*rights) & CHANGING_RIGHTS;
                if changing != 0 && !changing_accounts.contains(&sid.as_str()) {
                    return Err(StoreError::WritableByOtherAccount {
                        path: path.to_path_buf(),
                        sid: sid.clone(),
                        rights: changing,
                    });
                }
            }
        }
    }
    Ok(())
}

/// An untrusted owner can always grant itself any right, because owners
/// implicitly hold `WRITE_DAC`.
fn check_owner(
    path: &Path,
    security: &SecurityInfo,
    trusted_accounts: &[&str],
) -> Result<(), StoreError> {
    if trusted_accounts.contains(&security.owner_sid.as_str()) {
        return Ok(());
    }
    Err(StoreError::UntrustedAclOwner {
        path: path.to_path_buf(),
        owner_sid: security.owner_sid.clone(),
    })
}

fn dacl_entries<'security>(
    path: &Path,
    security: &'security SecurityInfo,
) -> Result<&'security [AccessEntry], StoreError> {
    security
        .dacl
        .as_deref()
        .ok_or_else(|| StoreError::MissingDacl(path.to_path_buf()))
}

/// Turns generic rights into the file rights they stand for, counting
/// `GENERIC_ALL` and `MAXIMUM_ALLOWED` as every right.
fn map_generic_rights(rights: u32) -> u32 {
    if rights & (GENERIC_ALL | MAXIMUM_ALLOWED) != 0 {
        return u32::MAX;
    }
    let mut mapped = rights & !(GENERIC_READ | GENERIC_WRITE | GENERIC_EXECUTE);
    if rights & GENERIC_READ != 0 {
        mapped |= FILE_GENERIC_READ;
    }
    if rights & GENERIC_WRITE != 0 {
        mapped |= FILE_GENERIC_WRITE;
    }
    if rights & GENERIC_EXECUTE != 0 {
        mapped |= FILE_GENERIC_EXECUTE;
    }
    mapped
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENGINE_SID: &str = "S-1-5-80-1111111111-2222222222-3333333333-4444444444-5555555555";
    const OTHER_USER_SID: &str = "S-1-5-21-1000000000-2000000000-3000000000-1001";
    const USERS_SID: &str = "S-1-5-32-545";
    const AUTHENTICATED_USERS_SID: &str = "S-1-5-11";
    const EVERYONE_SID: &str = "S-1-1-0";
    const CREATOR_OWNER_SID: &str = "S-1-3-0";

    const FILE_ALL_ACCESS: u32 = 0x001F_01FF;
    const READ_AND_EXECUTE: u32 = FILE_GENERIC_READ | FILE_GENERIC_EXECUTE;
    const MODIFY: u32 = 0x0013_01BF;
    const FILE_ADD_FILE: u32 = 0x0002;
    const FILE_ADD_SUBDIRECTORY: u32 = 0x0004;
    const ACCESS_ALLOWED_CALLBACK_ACE_TYPE: u8 = 9;

    fn allowed(sid: &str, rights: u32) -> AccessEntry {
        AccessEntry::Allowed {
            sid: sid.to_string(),
            rights,
            inherit_only: false,
        }
    }

    fn inherit_only(sid: &str, rights: u32) -> AccessEntry {
        AccessEntry::Allowed {
            sid: sid.to_string(),
            rights,
            inherit_only: true,
        }
    }

    fn security(owner_sid: &str, entries: Vec<AccessEntry>) -> SecurityInfo {
        SecurityInfo {
            owner_sid: owner_sid.to_string(),
            dacl: Some(entries),
            dacl_protected: true,
        }
    }

    /// The descriptor the installer and the store give every store entry:
    /// `D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;<engine SID>)`.
    fn installer_descriptor(owner_sid: &str) -> SecurityInfo {
        security(
            owner_sid,
            vec![
                allowed(SYSTEM_SID, FILE_ALL_ACCESS),
                allowed(ADMINISTRATORS_SID, FILE_ALL_ACCESS),
                allowed(ENGINE_SID, FILE_ALL_ACCESS),
            ],
        )
    }

    /// `C:\` on Windows 10 as listed by DISA STIG V-220717.
    fn default_drive_root() -> SecurityInfo {
        security(
            TRUSTED_INSTALLER_SID,
            vec![
                allowed(ADMINISTRATORS_SID, FILE_ALL_ACCESS),
                allowed(SYSTEM_SID, FILE_ALL_ACCESS),
                allowed(USERS_SID, READ_AND_EXECUTE),
                inherit_only(AUTHENTICATED_USERS_SID, MODIFY),
                allowed(AUTHENTICATED_USERS_SID, FILE_ADD_SUBDIRECTORY),
                inherit_only(CREATOR_OWNER_SID, GENERIC_ALL),
            ],
        )
    }

    /// `C:\ProgramData` as reported by third parties.
    fn default_program_data() -> SecurityInfo {
        security(
            SYSTEM_SID,
            vec![
                allowed(SYSTEM_SID, FILE_ALL_ACCESS),
                allowed(ADMINISTRATORS_SID, FILE_ALL_ACCESS),
                inherit_only(CREATOR_OWNER_SID, FILE_ALL_ACCESS),
                allowed(USERS_SID, READ_AND_EXECUTE),
                allowed(
                    USERS_SID,
                    FILE_ADD_FILE | FILE_ADD_SUBDIRECTORY | FILE_WRITE_EA | FILE_WRITE_ATTRIBUTES,
                ),
            ],
        )
    }

    #[test]
    fn installer_descriptor_is_accepted_for_every_store_owner() {
        for owner in [ENGINE_SID, SYSTEM_SID, ADMINISTRATORS_SID] {
            let descriptor = installer_descriptor(owner);
            assert!(
                check_store_root(Path::new("store"), &descriptor, ENGINE_SID).is_ok(),
                "owner {owner} was refused"
            );
            assert!(check_store_entry(Path::new("store/bundles"), &descriptor, ENGINE_SID).is_ok());
        }
    }

    #[test]
    fn store_accounts_list_each_account_once() {
        assert_eq!(
            store_account_sids(ENGINE_SID),
            [SYSTEM_SID, ADMINISTRATORS_SID, ENGINE_SID]
        );
        assert_eq!(
            store_account_sids(SYSTEM_SID),
            [SYSTEM_SID, ADMINISTRATORS_SID]
        );
    }

    #[test]
    fn store_entry_owned_by_anyone_else_is_refused() {
        for owner in [OTHER_USER_SID, TRUSTED_INSTALLER_SID, USERS_SID] {
            let result =
                check_store_entry(Path::new("store"), &installer_descriptor(owner), ENGINE_SID);
            assert!(
                matches!(&result, Err(StoreError::UntrustedAclOwner { owner_sid, .. }) if owner_sid == owner),
                "owner {owner} gave {result:?}"
            );
        }
    }

    #[test]
    fn store_entry_granting_any_access_to_another_account_is_refused() {
        for extra in [
            allowed(USERS_SID, READ_AND_EXECUTE),
            allowed(AUTHENTICATED_USERS_SID, FILE_ADD_FILE),
            allowed(EVERYONE_SID, GENERIC_READ),
            inherit_only(USERS_SID, READ_AND_EXECUTE),
            inherit_only(CREATOR_OWNER_SID, FILE_ALL_ACCESS),
        ] {
            let mut descriptor = installer_descriptor(ENGINE_SID);
            descriptor.dacl.as_mut().unwrap().push(extra.clone());
            let result = check_store_entry(Path::new("store"), &descriptor, ENGINE_SID);
            assert!(
                matches!(result, Err(StoreError::UntrustedAccessEntry { .. })),
                "{extra:?} gave {result:?}"
            );
        }
    }

    #[test]
    fn store_entry_reports_mapped_rights() {
        let mut descriptor = installer_descriptor(ENGINE_SID);
        descriptor
            .dacl
            .as_mut()
            .unwrap()
            .push(allowed(USERS_SID, GENERIC_READ));
        let result = check_store_entry(Path::new("store"), &descriptor, ENGINE_SID);
        assert!(
            matches!(result, Err(StoreError::UntrustedAccessEntry { rights, .. }) if rights == FILE_GENERIC_READ),
            "{result:?}"
        );
    }

    #[test]
    fn deny_entries_are_skipped() {
        let mut descriptor = installer_descriptor(ENGINE_SID);
        descriptor
            .dacl
            .as_mut()
            .unwrap()
            .insert(0, AccessEntry::Denied);
        assert!(check_store_root(Path::new("store"), &descriptor, ENGINE_SID).is_ok());
    }

    #[test]
    fn null_dacl_is_refused_everywhere() {
        let mut descriptor = installer_descriptor(ENGINE_SID);
        descriptor.dacl = None;
        assert!(matches!(
            check_store_entry(Path::new("store"), &descriptor, ENGINE_SID),
            Err(StoreError::MissingDacl(_))
        ));
        assert!(matches!(
            check_ancestor(Path::new("C:\\"), &descriptor, ENGINE_SID),
            Err(StoreError::MissingDacl(_))
        ));
    }

    #[test]
    fn unsupported_entry_types_are_refused_everywhere() {
        let mut descriptor = installer_descriptor(ENGINE_SID);
        descriptor
            .dacl
            .as_mut()
            .unwrap()
            .push(AccessEntry::Unsupported {
                ace_type: ACCESS_ALLOWED_CALLBACK_ACE_TYPE,
            });
        assert!(matches!(
            check_store_entry(Path::new("store"), &descriptor, ENGINE_SID),
            Err(StoreError::UnsupportedAccessEntry { ace_type: 9, .. })
        ));
        assert!(matches!(
            check_ancestor(Path::new("C:\\"), &descriptor, ENGINE_SID),
            Err(StoreError::UnsupportedAccessEntry { ace_type: 9, .. })
        ));
    }

    #[test]
    fn unprotected_root_is_refused() {
        let mut descriptor = installer_descriptor(ENGINE_SID);
        descriptor.dacl_protected = false;
        assert!(check_store_entry(Path::new("store/bundles"), &descriptor, ENGINE_SID).is_ok());
        assert!(matches!(
            check_store_root(Path::new("store"), &descriptor, ENGINE_SID),
            Err(StoreError::UnprotectedDacl(_))
        ));
    }

    #[test]
    fn default_system_directories_are_accepted_as_ancestors() {
        assert!(check_ancestor(Path::new("C:\\"), &default_drive_root(), ENGINE_SID).is_ok());
        assert!(
            check_ancestor(
                Path::new("C:\\ProgramData"),
                &default_program_data(),
                ENGINE_SID
            )
            .is_ok()
        );
    }

    #[test]
    fn ancestor_giving_another_account_a_replacing_right_is_refused() {
        for (rights, expected) in [
            (DELETE, DELETE),
            (FILE_DELETE_CHILD, FILE_DELETE_CHILD),
            (WRITE_DAC, WRITE_DAC),
            (WRITE_OWNER, WRITE_OWNER),
            (MODIFY, DELETE),
            (
                FILE_ALL_ACCESS,
                DELETE | FILE_DELETE_CHILD | WRITE_DAC | WRITE_OWNER,
            ),
            (GENERIC_ALL, REPLACING_RIGHTS),
        ] {
            let mut ancestor = default_program_data();
            ancestor
                .dacl
                .as_mut()
                .unwrap()
                .push(allowed(USERS_SID, rights));
            let result = check_ancestor(Path::new("C:\\ProgramData"), &ancestor, ENGINE_SID);
            assert!(
                matches!(&result, Err(StoreError::UnprotectedAncestorAcl { sid, rights: found, .. }) if sid == USERS_SID && *found == expected),
                "rights {rights:#x} gave {result:?}"
            );
        }
    }

    #[test]
    fn ancestor_allows_adding_entries_and_generic_write() {
        let mut ancestor = default_program_data();
        ancestor
            .dacl
            .as_mut()
            .unwrap()
            .push(allowed(EVERYONE_SID, GENERIC_WRITE | GENERIC_READ));
        assert!(check_ancestor(Path::new("C:\\ProgramData"), &ancestor, ENGINE_SID).is_ok());
    }

    #[test]
    fn ancestor_owned_by_another_account_is_refused() {
        let mut squatted = default_program_data();
        squatted.owner_sid = OTHER_USER_SID.to_string();
        let result = check_ancestor(Path::new("C:\\ProgramData\\Vendor"), &squatted, ENGINE_SID);
        assert!(
            matches!(&result, Err(StoreError::UntrustedAclOwner { owner_sid, .. }) if owner_sid == OTHER_USER_SID),
            "{result:?}"
        );
    }
    #[test]
    fn read_only_file_may_be_read_by_anyone_and_changed_only_by_trusted_accounts() {
        let readable = security(
            ADMINISTRATORS_SID,
            vec![
                allowed(SYSTEM_SID, FILE_ALL_ACCESS),
                allowed(ADMINISTRATORS_SID, FILE_ALL_ACCESS),
                allowed(USERS_SID, READ_AND_EXECUTE),
                allowed(EVERYONE_SID, GENERIC_READ),
            ],
        );
        check_read_only_file(Path::new("vendor.json"), &readable, ENGINE_SID).unwrap();
        for rights in [
            MODIFY,
            GENERIC_WRITE,
            FILE_WRITE_DATA,
            FILE_APPEND_DATA,
            WRITE_DAC,
            DELETE,
        ] {
            let writable = security(
                ADMINISTRATORS_SID,
                vec![
                    allowed(SYSTEM_SID, FILE_ALL_ACCESS),
                    allowed(USERS_SID, rights),
                ],
            );
            assert!(matches!(
                check_read_only_file(Path::new("vendor.json"), &writable, ENGINE_SID),
                Err(StoreError::WritableByOtherAccount { .. })
            ));
        }
        let foreign_owner = security(OTHER_USER_SID, vec![allowed(SYSTEM_SID, FILE_ALL_ACCESS)]);
        assert!(matches!(
            check_read_only_file(Path::new("vendor.json"), &foreign_owner, ENGINE_SID),
            Err(StoreError::UntrustedAclOwner { .. })
        ));
    }
}
