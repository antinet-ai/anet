//! Handing a site set up by the installer to the service's virtual account
//! (specs/0053, SVC-13): every entry's owner becomes Administrators and its
//! access list a protected one naming SYSTEM, Administrators and
//! `NT SERVICE\anet`, which is what the store's Windows check accepts.

use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use windows_sys::Win32::Foundation::{ERROR_SUCCESS, LocalFree};
use windows_sys::Win32::Security::Authorization::{
    ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
    SE_FILE_OBJECT, SetNamedSecurityInfoW,
};
use windows_sys::Win32::Security::{
    DACL_SECURITY_INFORMATION, GetSecurityDescriptorDacl, GetSecurityDescriptorOwner,
    LookupAccountNameW, OWNER_SECURITY_INFORMATION, PROTECTED_DACL_SECURITY_INFORMATION,
    PSECURITY_DESCRIPTOR, SID_NAME_USE,
};

fn wide(text: &std::ffi::OsStr) -> Vec<u16> {
    text.encode_wide().chain(std::iter::once(0)).collect()
}

/// The SID of an account name such as `NT SERVICE\anet`, as a string.
pub fn account_sid(account: &str) -> std::io::Result<String> {
    let name = wide(std::ffi::OsStr::new(account));
    let mut sid = vec![0u8; 256];
    let mut sid_bytes = sid.len() as u32;
    let mut domain = vec![0u16; 256];
    let mut domain_chars = domain.len() as u32;
    let mut kind: SID_NAME_USE = 0;
    // SAFETY: every buffer is passed with its size.
    if unsafe {
        LookupAccountNameW(
            std::ptr::null(),
            name.as_ptr(),
            sid.as_mut_ptr().cast(),
            &mut sid_bytes,
            domain.as_mut_ptr(),
            &mut domain_chars,
            &mut kind,
        )
    } == 0
    {
        return Err(std::io::Error::last_os_error());
    }
    let mut text: *mut u16 = std::ptr::null_mut();
    // SAFETY: the SID was filled above; the string is freed with LocalFree.
    if unsafe { ConvertSidToStringSidW(sid.as_mut_ptr().cast(), &mut text) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: the system returned a NUL-terminated string.
    let length = (0..)
        .take_while(|&index| unsafe { *text.add(index) } != 0)
        .count();
    let sid_text = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(text, length) });
    unsafe { LocalFree(text.cast()) };
    Ok(sid_text)
}

/// Gives `root` and everything under it to the service's account.
pub fn hand_to_service(root: &Path, service_sid: &str) -> std::io::Result<()> {
    let sddl = format!("O:BAD:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{service_sid})");
    let sddl = wide(std::ffi::OsStr::new(&sddl));
    let mut descriptor: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
    // SAFETY: the SDDL is NUL-terminated; the descriptor is freed below.
    if unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl.as_ptr(),
            SDDL_REVISION_1,
            &mut descriptor,
            std::ptr::null_mut(),
        )
    } == 0
    {
        return Err(std::io::Error::last_os_error());
    }
    let result = apply_tree(root, descriptor);
    unsafe { LocalFree(descriptor.cast()) };
    result
}

fn apply_tree(path: &Path, descriptor: PSECURITY_DESCRIPTOR) -> std::io::Result<()> {
    apply(path, descriptor)?;
    let metadata = std::fs::symlink_metadata(path)?;
    if metadata.is_dir() {
        for entry in std::fs::read_dir(path)? {
            apply_tree(&entry?.path(), descriptor)?;
        }
    }
    Ok(())
}

fn apply(path: &Path, descriptor: PSECURITY_DESCRIPTOR) -> std::io::Result<()> {
    let mut owner = std::ptr::null_mut();
    let mut owner_defaulted = 0;
    let mut dacl_present = 0;
    let mut dacl = std::ptr::null_mut();
    let mut dacl_defaulted = 0;
    // SAFETY: the descriptor came from the SDDL conversion above.
    unsafe {
        if GetSecurityDescriptorOwner(descriptor, &mut owner, &mut owner_defaulted) == 0
            || GetSecurityDescriptorDacl(
                descriptor,
                &mut dacl_present,
                &mut dacl,
                &mut dacl_defaulted,
            ) == 0
        {
            return Err(std::io::Error::last_os_error());
        }
    }
    let name = wide(path.as_os_str());
    // SAFETY: the owner and DACL point into the live descriptor.
    let code = unsafe {
        SetNamedSecurityInfoW(
            name.as_ptr(),
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION
                | DACL_SECURITY_INFORMATION
                | PROTECTED_DACL_SECURITY_INFORMATION,
            owner,
            std::ptr::null_mut(),
            dacl,
            std::ptr::null(),
        )
    };
    if code != ERROR_SUCCESS {
        return Err(std::io::Error::from_raw_os_error(code as i32));
    }
    Ok(())
}
