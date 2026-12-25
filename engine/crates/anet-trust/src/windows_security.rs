//! Reads and sets Windows security descriptors for the model store and for
//! `anet-sign` (specs/0002).

use crate::windows_acl::{AccessEntry, SecurityInfo};
use std::ffi::c_void;
use std::fs::File;
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, BorrowedHandle, FromRawHandle, OwnedHandle};
use std::path::Path;
use std::ptr::{null, null_mut};
use windows_sys::Win32::Foundation::{
    ERROR_INSUFFICIENT_BUFFER, ERROR_SUCCESS, GENERIC_READ, GENERIC_WRITE, HANDLE,
    INVALID_HANDLE_VALUE, LocalFree,
};
use windows_sys::Win32::Security::Authorization::{
    ConvertSecurityDescriptorToStringSecurityDescriptorW, ConvertSidToStringSidW,
    ConvertStringSecurityDescriptorToSecurityDescriptorW, GetSecurityInfo, SDDL_REVISION_1,
    SE_FILE_OBJECT,
};
use windows_sys::Win32::Security::{
    ACCESS_ALLOWED_ACE, ACE_HEADER, ACL, ACL_SIZE_INFORMATION, AclSizeInformation,
    DACL_SECURITY_INFORMATION, GetAce, GetAclInformation, GetSecurityDescriptorControl,
    GetTokenInformation, INHERIT_ONLY_ACE, OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID,
    RevertToSelf, SE_DACL_PROTECTED, SECURITY_ATTRIBUTES, TOKEN_QUERY, TOKEN_USER, TokenUser,
};
use windows_sys::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, CREATE_NEW, CreateDirectoryW, CreateFileW, FILE_APPEND_DATA,
    FILE_ATTRIBUTE_NORMAL, FILE_ATTRIBUTE_REPARSE_POINT, FILE_ATTRIBUTE_TAG_INFO,
    FILE_CREATION_DISPOSITION, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
    FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    FileAttributeTagInfo, GetFileInformationByHandle, GetFileInformationByHandleEx,
    GetVolumeInformationByHandleW, OPEN_ALWAYS, OPEN_EXISTING, READ_CONTROL, SYNCHRONIZE,
};
use windows_sys::Win32::System::Pipes::ImpersonateNamedPipeClient;
use windows_sys::Win32::System::SystemServices::{
    ACCESS_ALLOWED_ACE_TYPE, ACCESS_DENIED_ACE_TYPE, ACCESS_DENIED_CALLBACK_ACE_TYPE,
    ACCESS_DENIED_CALLBACK_OBJECT_ACE_TYPE, ACCESS_DENIED_OBJECT_ACE_TYPE, FILE_PERSISTENT_ACLS,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThread, OpenProcess, OpenProcessToken, OpenThreadToken,
    PROCESS_QUERY_LIMITED_INFORMATION,
};

/// Memory that a Win32 call allocated with `LocalAlloc` for the caller.
struct LocalMemory(*mut c_void);

impl Drop for LocalMemory {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { LocalFree(self.0) };
        }
    }
}

/// The SID of the account this process runs as, from its token's user.
pub fn current_account_sid() -> io::Result<String> {
    let mut token: HANDLE = null_mut();
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let token = unsafe { OwnedHandle::from_raw_handle(token) };
    token_user_sid(&token)
}

/// The SID of the account at the client end of `pipe`, a connected server
/// instance (specs/0168, WSC-1). It comes from the context Windows keeps
/// with the pipe: the service's restricted account may not open the
/// processes of other accounts, and a process id can be used again.
pub fn pipe_client_account_sid(pipe: BorrowedHandle<'_>) -> io::Result<String> {
    if unsafe { ImpersonateNamedPipeClient(pipe.as_raw_handle()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let mut token: HANDLE = null_mut();
    // The token is opened with this process's own rights, because a client
    // that allows identification alone lends none.
    const AS_THIS_PROCESS: i32 = 1;
    let opened = match unsafe {
        OpenThreadToken(GetCurrentThread(), TOKEN_QUERY, AS_THIS_PROCESS, &mut token)
    } {
        0 => Err(io::Error::last_os_error()),
        _ => Ok(unsafe { OwnedHandle::from_raw_handle(token) }),
    };
    if unsafe { RevertToSelf() } == 0 {
        // This thread would go on serving as the client's account (WSC-2).
        std::process::abort();
    }
    token_user_sid(&opened?)
}

/// The SID of the account another process runs as, from its token's user.
pub fn process_account_sid(pid: u32) -> io::Result<String> {
    let process = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if process.is_null() {
        return Err(io::Error::last_os_error());
    }
    let process = unsafe { OwnedHandle::from_raw_handle(process) };
    let mut token: HANDLE = null_mut();
    if unsafe { OpenProcessToken(process.as_raw_handle(), TOKEN_QUERY, &mut token) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let token = unsafe { OwnedHandle::from_raw_handle(token) };
    token_user_sid(&token)
}

fn token_user_sid(token: &OwnedHandle) -> io::Result<String> {
    let mut needed = 0u32;
    if unsafe { GetTokenInformation(token.as_raw_handle(), TokenUser, null_mut(), 0, &mut needed) }
        == 0
    {
        let error = io::Error::last_os_error();
        if error.raw_os_error() != Some(ERROR_INSUFFICIENT_BUFFER as i32) {
            return Err(error);
        }
    }
    // A u64 buffer keeps TOKEN_USER and the SID that follows it aligned.
    let mut buffer = vec![0u64; (needed as usize).div_ceil(size_of::<u64>())];
    if unsafe {
        GetTokenInformation(
            token.as_raw_handle(),
            TokenUser,
            buffer.as_mut_ptr().cast(),
            needed,
            &mut needed,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    let token_user = unsafe { &*buffer.as_ptr().cast::<TOKEN_USER>() };
    sid_to_string(token_user.User.Sid)
}

/// A security descriptor granting full access to exactly `account_sids`,
/// kept alive for the `SECURITY_ATTRIBUTES` that point into it, for the
/// service's named pipe (specs/0015, SRV-1).
pub struct PipeSecurity {
    descriptor: LocalMemory,
}

// The descriptor is heap memory this value owns alone and frees in `Drop`;
// no thread affinity is attached to it, so the listener that holds it may
// move between the runtime's threads.
unsafe impl Send for PipeSecurity {}
unsafe impl Sync for PipeSecurity {}

impl PipeSecurity {
    pub fn for_accounts(account_sids: &[&str]) -> io::Result<Self> {
        Ok(Self {
            descriptor: security_descriptor(account_sids, false)?,
        })
    }

    pub fn attributes(&self) -> SECURITY_ATTRIBUTES {
        security_attributes(&self.descriptor)
    }
}

/// Creates a model store root the way the vendor's installer must: a
/// directory whose protected DACL gives full access to SYSTEM,
/// Administrators and the account the engine will run as (specs/0002).
pub fn create_store_root(path: &Path, engine_sid: &str) -> io::Result<()> {
    create_directory_for_accounts(path, &crate::windows_acl::store_account_sids(engine_sid))
}

/// Creates a directory whose protected DACL gives full access to exactly
/// `account_sids`, inherited by everything created inside it.
pub fn create_directory_for_accounts(path: &Path, account_sids: &[&str]) -> io::Result<()> {
    let descriptor = security_descriptor(account_sids, true)?;
    let attributes = security_attributes(&descriptor);
    let wide_path = wide(path);
    if unsafe { CreateDirectoryW(wide_path.as_ptr(), &attributes) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Creates a new file whose protected DACL gives full access to exactly
/// `account_sids`, failing if the file already exists.
pub fn create_new_file_for_accounts(path: &Path, account_sids: &[&str]) -> io::Result<File> {
    create_file_for_accounts(path, account_sids, CREATE_NEW)
}

/// Opens a file, creating it with a protected DACL that gives full access to
/// exactly `account_sids` if it does not exist yet. An existing file keeps
/// its DACL, so the caller must check it.
pub fn open_or_create_file_for_accounts(path: &Path, account_sids: &[&str]) -> io::Result<File> {
    create_file_for_accounts(path, account_sids, OPEN_ALWAYS)
}

fn create_file_for_accounts(
    path: &Path,
    account_sids: &[&str],
    disposition: FILE_CREATION_DISPOSITION,
) -> io::Result<File> {
    let descriptor = security_descriptor(account_sids, false)?;
    let attributes = security_attributes(&descriptor);
    create_file_with_access(
        path,
        GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        &attributes,
        disposition,
    )
}

/// Creates a security log record file. The handle holds `FILE_APPEND_DATA`
/// without `FILE_WRITE_DATA`, so every write lands at the end of the file
/// and nothing already written can be changed through it (specs/0003,
/// LOG-5), and the file gets the same protected DACL as a store file.
pub(crate) fn create_append_only_file_for_accounts(
    path: &Path,
    account_sids: &[&str],
) -> io::Result<File> {
    let descriptor = security_descriptor(account_sids, false)?;
    let attributes = security_attributes(&descriptor);
    create_file_with_access(
        path,
        APPEND_ONLY_ACCESS,
        FILE_SHARE_READ,
        &attributes,
        CREATE_NEW,
    )
}

/// Reopens the newest record file for appending with the same rights as
/// `create_append_only_file_for_accounts`. The existing DACL is kept.
pub(crate) fn open_existing_append_only_file(path: &Path) -> io::Result<File> {
    let wide_path = wide(path);
    let handle = unsafe {
        CreateFileW(
            wide_path.as_ptr(),
            APPEND_ONLY_ACCESS,
            FILE_SHARE_READ,
            null(),
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_handle(handle) })
}

const APPEND_ONLY_ACCESS: u32 = FILE_APPEND_DATA | FILE_READ_ATTRIBUTES | SYNCHRONIZE;

fn create_file_with_access(
    path: &Path,
    access: u32,
    share_mode: u32,
    attributes: &SECURITY_ATTRIBUTES,
    disposition: FILE_CREATION_DISPOSITION,
) -> io::Result<File> {
    let wide_path = wide(path);
    let handle = unsafe {
        CreateFileW(
            wide_path.as_ptr(),
            access,
            share_mode,
            attributes,
            disposition,
            FILE_ATTRIBUTE_NORMAL,
            null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_handle(handle) })
}

/// Opens a file or directory only to read its attributes and security,
/// without following a reparse point and without blocking anyone else.
pub(crate) fn open_for_inspection(path: &Path) -> io::Result<OwnedHandle> {
    let wide_path = wide(path);
    let handle = unsafe {
        CreateFileW(
            wide_path.as_ptr(),
            READ_CONTROL | FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            null(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
}

pub(crate) fn is_reparse_point(handle: &impl AsRawHandle) -> io::Result<bool> {
    let mut tag_info = FILE_ATTRIBUTE_TAG_INFO {
        FileAttributes: 0,
        ReparseTag: 0,
    };
    if unsafe {
        GetFileInformationByHandleEx(
            handle.as_raw_handle(),
            FileAttributeTagInfo,
            (&raw mut tag_info).cast(),
            size_of::<FILE_ATTRIBUTE_TAG_INFO>() as u32,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(tag_info.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0)
}

pub(crate) fn volume_keeps_acls(handle: &impl AsRawHandle) -> io::Result<bool> {
    let mut file_system_flags = 0u32;
    if unsafe {
        GetVolumeInformationByHandleW(
            handle.as_raw_handle(),
            null_mut(),
            0,
            null_mut(),
            null_mut(),
            &mut file_system_flags,
            null_mut(),
            0,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(file_system_flags & FILE_PERSISTENT_ACLS != 0)
}

pub(crate) fn link_count(handle: &impl AsRawHandle) -> io::Result<u32> {
    let mut information: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    if unsafe { GetFileInformationByHandle(handle.as_raw_handle(), &mut information) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(information.nNumberOfLinks)
}

/// Whether the open file or directory is owned by the account this process
/// runs as.
pub fn belongs_to_this_account(handle: &impl AsRawHandle) -> io::Result<bool> {
    Ok(read_security(handle)?.owner_sid == current_account_sid()?)
}

pub(crate) fn read_security(handle: &impl AsRawHandle) -> io::Result<SecurityInfo> {
    let mut owner: PSID = null_mut();
    let mut dacl: *mut ACL = null_mut();
    let mut descriptor: PSECURITY_DESCRIPTOR = null_mut();
    let status = unsafe {
        GetSecurityInfo(
            handle.as_raw_handle(),
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            &mut owner,
            null_mut(),
            &mut dacl,
            null_mut(),
            &mut descriptor,
        )
    };
    if status != ERROR_SUCCESS {
        return Err(io::Error::from_raw_os_error(status as i32));
    }
    // `owner` and `dacl` point into this allocation, so it must outlive them.
    let descriptor = LocalMemory(descriptor);

    let mut control = 0u16;
    let mut revision = 0u32;
    if unsafe { GetSecurityDescriptorControl(descriptor.0, &mut control, &mut revision) } == 0 {
        return Err(io::Error::last_os_error());
    }
    // A missing DACL and a NULL DACL both come back as a null pointer, and
    // both grant everyone full access.
    let entries = if dacl.is_null() {
        None
    } else {
        Some(read_dacl_entries(dacl)?)
    };
    Ok(SecurityInfo {
        owner_sid: sid_to_string(owner)?,
        dacl: entries,
        dacl_protected: control & SE_DACL_PROTECTED != 0,
    })
}

fn read_dacl_entries(dacl: *const ACL) -> io::Result<Vec<AccessEntry>> {
    let mut size = ACL_SIZE_INFORMATION {
        AceCount: 0,
        AclBytesInUse: 0,
        AclBytesFree: 0,
    };
    if unsafe {
        GetAclInformation(
            dacl,
            (&raw mut size).cast(),
            size_of::<ACL_SIZE_INFORMATION>() as u32,
            AclSizeInformation,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }

    let mut entries = Vec::with_capacity(size.AceCount as usize);
    for index in 0..size.AceCount {
        let mut ace: *mut c_void = null_mut();
        if unsafe { GetAce(dacl, index, &mut ace) } == 0 {
            return Err(io::Error::last_os_error());
        }
        let header = unsafe { &*ace.cast::<ACE_HEADER>() };
        let entry = match u32::from(header.AceType) {
            ACCESS_ALLOWED_ACE_TYPE => {
                let allowed = unsafe { &*ace.cast::<ACCESS_ALLOWED_ACE>() };
                // The SID starts at `SidStart` and runs past the end of the
                // struct, as the ACE layout defines.
                let sid = (&raw const allowed.SidStart).cast_mut().cast::<c_void>();
                AccessEntry::Allowed {
                    sid: sid_to_string(sid)?,
                    rights: allowed.Mask,
                    inherit_only: u32::from(header.AceFlags) & INHERIT_ONLY_ACE != 0,
                }
            }
            ACCESS_DENIED_ACE_TYPE
            | ACCESS_DENIED_OBJECT_ACE_TYPE
            | ACCESS_DENIED_CALLBACK_ACE_TYPE
            | ACCESS_DENIED_CALLBACK_OBJECT_ACE_TYPE => AccessEntry::Denied,
            _ => AccessEntry::Unsupported {
                ace_type: header.AceType,
            },
        };
        entries.push(entry);
    }
    Ok(entries)
}

/// The DACL of a file or directory written as SDDL, for diagnostics and
/// tests. A reparse point's own DACL is read, not its target's.
pub fn dacl_sddl(path: &Path) -> io::Result<String> {
    let handle = open_for_inspection(path)?;
    let mut descriptor: PSECURITY_DESCRIPTOR = null_mut();
    let status = unsafe {
        GetSecurityInfo(
            handle.as_raw_handle(),
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION,
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
            &mut descriptor,
        )
    };
    if status != ERROR_SUCCESS {
        return Err(io::Error::from_raw_os_error(status as i32));
    }
    let descriptor = LocalMemory(descriptor);

    let mut sddl: *mut u16 = null_mut();
    if unsafe {
        ConvertSecurityDescriptorToStringSecurityDescriptorW(
            descriptor.0,
            SDDL_REVISION_1,
            DACL_SECURITY_INFORMATION,
            &mut sddl,
            null_mut(),
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    let allocation = LocalMemory(sddl.cast());
    let text = unsafe { wide_to_string(sddl) };
    drop(allocation);
    text
}

fn sid_to_string(sid: PSID) -> io::Result<String> {
    let mut wide_sid: *mut u16 = null_mut();
    if unsafe { ConvertSidToStringSidW(sid, &mut wide_sid) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let allocation = LocalMemory(wide_sid.cast());
    let text = unsafe { wide_to_string(wide_sid) };
    drop(allocation);
    text
}

/// # Safety
///
/// `text` must point to a NUL-terminated UTF-16 string.
unsafe fn wide_to_string(text: *const u16) -> io::Result<String> {
    let mut length = 0;
    while unsafe { *text.add(length) } != 0 {
        length += 1;
    }
    String::from_utf16(unsafe { std::slice::from_raw_parts(text, length) })
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

/// `D:P` makes the DACL protected, so nothing is inherited from the parent.
/// `OI` and `CI` make directory entries flow down to what is created inside.
fn security_descriptor(account_sids: &[&str], inheritable: bool) -> io::Result<LocalMemory> {
    let inheritance = if inheritable { "OICI" } else { "" };
    let mut sddl = String::from("D:P");
    for sid in account_sids {
        sddl.push_str(&format!("(A;{inheritance};FA;;;{sid})"));
    }
    let wide_sddl: Vec<u16> = sddl.encode_utf16().chain(std::iter::once(0)).collect();
    let mut descriptor: PSECURITY_DESCRIPTOR = null_mut();
    if unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            wide_sddl.as_ptr(),
            SDDL_REVISION_1,
            &mut descriptor,
            null_mut(),
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(LocalMemory(descriptor))
}

fn security_attributes(descriptor: &LocalMemory) -> SECURITY_ATTRIBUTES {
    SECURITY_ATTRIBUTES {
        nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: descriptor.0,
        bInheritHandle: 0,
    }
}

fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}
