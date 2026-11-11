# 0002 Windows model store

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | Running the model store and verified model loading on Windows, the main operating system on factory machines |
| Affects | `anet-trust` (`store.rs`, `bundle.rs`, `errors.rs`, `Cargo.toml`), `anet-explain` (`llm.rs`), `anet-sign` (`main.rs`), the workspace `Cargo.toml`, and a patched copy of `llama-cpp-2` in `engine/patches/` |
| Approved by | Ibrahim Rayamah, 2026-11-03 |

## Intent

The model store must run on Windows with the same guarantees it gives on Linux. Only the engine's account, SYSTEM and Administrators may change what the store holds, and the bytes llama.cpp loads must be exactly the bytes that were verified, whatever any process short of an administrator or kernel code does after verification, including other processes running as the engine's own account.

## Context

Each fact says whether it was read from our code, read from third-party source code, documented by Microsoft, or reported by a third party. All were checked on 2026-11-03.

### Our code

- `ModelStore::new` refuses to open on Windows with `StoreError::AccessChecksUnsupported`, because the owner and permission checks exist only for Unix (`store.rs`, `ensure_private` and `ensure_ancestors_protected`).
- On Unix the store accepts the root, `bundles`, `staging`, `state.json` and `store.lock` only when they belong to the engine's account and grant nothing to group or other. It accepts each directory above the root only when root or the engine's account owns it and others cannot write to it, unless it carries the sticky bit. Bundle files are not checked one by one, because the private directories already keep others out.
- On Linux each bundle file is copied into a sealed memory file before it is hashed, and llama.cpp loads that copy. On every other platform the stored file is hashed in place and then opened again by path, so whoever can write the file or redirect the path between the two steps changes what loads.
- `anet-explain`'s `Model` does not keep the `VerifiedBundle` after loading. That is safe on Linux because the copy is sealed, and it lets a GPU load free the copy once the weights are on the GPU.
- `make_read_only` only sets the read-only attribute on Windows.
- `anet-sign` creates its key directory and key files on Windows without setting an ACL, so they take whatever the parent directory passes down.
- Bundle file names may only use ASCII letters, digits, `.`, `_` and `-`, may not end with `.`, and may not be a Windows device name, so no name can reach an alternate data stream or a device (`manifest.rs`, `validate_file_name`).
- `windows-sys` 0.61.2, maintained by Microsoft, is already in `Cargo.lock` through `tempfile`, `rustix` and others. No workspace crate depends on it directly.

### llama.cpp and its Rust binding

Read from the source pinned by `llama-cpp-sys-2` 0.1.154:

- On Windows llama.cpp opens a model by path through `_wfopen` and maps it read-only (`CreateFileMappingA` with `PAGE_READONLY`, `MapViewOfFile` with `FILE_MAP_READ`) through the handle behind that `FILE*` (`src/llama-mmap.cpp`, `ggml/src/ggml.c`).
- `llama_model_load_from_file_ptr(FILE *, params)` loads from a `FILE*` that is already open, reads and maps through that `FILE*`'s handle, and never closes it (`src/llama.cpp`, `src/llama-model-loader.cpp`, `src/llama-mmap.cpp`).
- `llama-cpp-sys-2` generates bindings for every `llama_*` function. `llama-cpp-2` keeps `LlamaModel`'s pointer private and offers only `load_from_file` by path, both in 0.1.154 and in the latest release, 0.1.160 (docs.rs).
- The C runtime turns a `HANDLE` into a `FILE*` with `_open_osfhandle` and `_fdopen`, which `libc` 0.2.186, the locked version, exposes as `open_osfhandle` and `fdopen`.

### Windows file sharing on NTFS

- Documented: an open that leaves out `FILE_SHARE_WRITE` fails if the file already has a file mapping with write access, even after every handle to it is closed ([CreateFileW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew), [MmDoesFileHaveUserWritableReferences](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/nf-ntifs-mmdoesfilehaveuserwritablereferences)). Microsoft's FastFAT sample does this check in `FatCheckShareAccess`. No NTFS-specific statement was found, because NTFS is closed source.
- Documented: while such a handle is open, nobody can open the file for writing, and a writable mapping needs a write handle, so the file's bytes cannot change through the file API ([CreateFileMappingW](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-createfilemappingw), [MS-FSA 2.1.5.1.2.2](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-fsa/8c0e3f4f-0729-49f4-a14d-7f7add593819)).
- Documented: leaving out `FILE_SHARE_DELETE` stops the file being deleted or renamed, and a rename that would replace it fails while any handle to it is open ([DeleteFileW](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-deletefilew), [MS-FSA FileRenameInformation](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-fsa/87f86c9b-6c2a-4803-84b7-131a74a434fa)). Whether a POSIX-semantics rename can still replace it is stated only by third parties (Rust PR 131072), who say it cannot.
- Documented: NTFS refuses to rename a directory when it or any directory below it contains an open file ([MS-FSA 2.1.4.2](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-fsa/133840e4-778e-44ca-9b41-da2323615075) and footnote 186), so an open bundle file pins every directory on its path.
- Documented: `SeBackupPrivilege` and `SeRestorePrivilege` skip the DACL check but not the sharing check ([MS-FSA 2.1.5.1](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-fsa/8ada5fbe-db4e-49fd-aef6-20d54b748e40)). Kernel code can skip sharing checks, and administrators can write a volume directly.
- Documented: anyone with `FILE_WRITE_DATA` or `FILE_WRITE_ATTRIBUTES` on an empty directory can make it a junction without any privilege, while a non-empty directory cannot become one ([MS-FSA set reparse point](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-fsa/4aeefef8-92c3-4abc-af7a-a610caf8a165), [RedirectionGuard](https://www.microsoft.com/en-us/msrc/blog/2025/06/redirectionguard-mitigating-unsafe-junction-traversal-in-windows)). Inferred from the same rules: a junction's own reparse data can be rewritten while a file behind it is open, because the open pins the target's directories, not the junction. A second open by path can therefore reach a different file even while the verified file is pinned.
- Documented: remote file servers do not enforce Windows share modes ([Elastic, False File Immutability](https://www.elastic.co/security-labs/false-file-immutability)).
- Read from the Rust 1.98 standard library: `File::open` shares reading, writing and deletion, `OpenOptionsExt::share_mode` changes that, nothing in `OpenOptions` sets a security descriptor, and `fs::canonicalize` returns a `\\?\` path from `GetFinalPathNameByHandleW`.

### Windows access control

- Documented: the owner of an object implicitly has `WRITE_DAC`, so an untrusted owner can always grant itself any right, and a new object is owned by the creating token's default owner ([Owner of a New Object](https://learn.microsoft.com/en-us/windows/win32/secauthz/owner-of-a-new-object)). Seen in Git for Windows' source (commit 3f7207e2): for an elevated administrator that default owner is the Administrators group, not the user.
- Documented: on Windows 10 and 11 clients, Everyone holds "Bypass traverse checking" by default, so a directory's DACL does not keep anyone away from a file whose own DACL lets them in ([Bypass traverse checking](https://learn.microsoft.com/en-us/previous-versions/windows/it-pro/windows-10/security/threat-protection/security-policy-settings/bypass-traverse-checking)). Unlike on Unix, private directories do not protect the files inside them.
- Documented: a NULL DACL grants everyone full access, and an empty DACL grants nothing ([Null DACLs and Empty DACLs](https://learn.microsoft.com/en-us/windows/win32/secauthz/null-dacls-and-empty-dacls)).
- Documented: renaming or deleting an entry needs `DELETE` on it or `FILE_DELETE_CHILD` on its directory, while `FILE_ADD_FILE` and `FILE_ADD_SUBDIRECTORY` only let a principal add new entries ([MS-FSA FileRenameInformation](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-fsa/87f86c9b-6c2a-4803-84b7-131a74a434fa)). This is the Windows counterpart of a sticky directory.
- Documented: an ACE marked inherit-only does not apply to its own object, and generic rights in an ACE must be mapped with the file generic mapping ([ACE inheritance rules](https://learn.microsoft.com/en-us/windows/win32/secauthz/ace-inheritance-rules)). Files support only the plain and callback allow and deny ACE types.
- Documented: an explicit DACL still merges in the parent's inheritable entries unless it is protected ([DACL for a New Object](https://learn.microsoft.com/en-us/windows/win32/secauthz/dacl-for-a-new-object)), and `CreateFileW` ignores a security descriptor when it opens an existing file.
- Reported by third parties: `C:\ProgramData` lets ordinary users create folders, and the creator owns what they create, so a user can create a vendor's folder before the installer does ([Almond, file operation abuse](https://offsec.almond.consulting/intro-to-file-operation-abuse-on-Windows.html), CVE-2025-64669). The owner and ACL checks catch such a folder.
- Reported by third parties: TrustedInstaller's SID is `S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464`, and a Windows 7 listing shows it owning `C:\` and `C:\Program Files` ([Helge Klein](https://helgeklein.com/blog/windows-7-default-file-system-permissions-listing/)). No Microsoft page states either, and Windows 10 and 11 were not checked.

## Scope

In scope, on Windows only:

- The access checks `ModelStore::new` runs on the store, its entries and every directory above it.
- The security descriptor of every directory and file the store creates.
- How `verified_bundle` opens and hashes bundle files, and how `anet-explain` hands the verified file to llama.cpp and keeps it pinned.
- The security descriptor of the key directory and key files `anet-sign` creates.

Out of scope:

- Creating the store root. As on Unix, it must already exist. The vendor's installer creates it with the descriptor given in the design.
- macOS, which is a development platform only and keeps hashing in place.
- Split GGUF models, which have their own TODO entry.
- Hardening the vendor's Windows service account, which goes into the deployment guide.
- Administrators, SYSTEM, Backup Operators and kernel drivers, which can bypass any check, just as root can on Linux.

## Requirements

Written in EARS form. Every requirement except WIN-12 applies WHERE the engine runs on Windows. These terms are used:

- **Store accounts** are the engine's own account (the user SID of its process token), SYSTEM (`S-1-5-18`) and Administrators (`S-1-5-32-544`).
- **Ancestor accounts** are the store accounts plus TrustedInstaller.
- **Store entries** are the store root, `bundles`, `staging`, `state.json` and `store.lock`.
- **Replacing rights** are `DELETE`, `FILE_DELETE_CHILD`, `WRITE_DAC`, `WRITE_OWNER` and `ACCESS_SYSTEM_SECURITY`, after generic rights are mapped with the file generic mapping, with `GENERIC_ALL` and `MAXIMUM_ALLOWED` counted as every right.

| ID | Requirement |
|---|---|
| WIN-1 | IF the canonical store root is a network path, or its volume does not keep persistent ACLs, THEN `ModelStore::new` SHALL refuse to open the store. |
| WIN-2 | IF the canonical store root, any directory above it or any store entry is a reparse point, THEN `ModelStore::new` SHALL refuse to open the store. |
| WIN-3 | `ModelStore::new` SHALL open the store only when every store entry is owned by a store account, has a DACL, has no allow entry for any other account (inherit-only entries included), and has no allow entry of a type other than the plain allowed type, and when the root's DACL is protected from inheritance. |
| WIN-4 | `ModelStore::new` SHALL open the store only when every directory above the root is owned by an ancestor account, has a DACL, has no allow entry of a type other than the plain allowed type, and gives no other account a replacing right through an allow entry that applies to the directory itself. |
| WIN-5 | IF a check in WIN-1 to WIN-4 fails, THEN `ModelStore::new` SHALL return an error that names the path and the reason, including the SID and the rights of any ACL entry that failed. |
| WIN-6 | WHEN the store creates a directory or file, it SHALL create it with a protected DACL that grants full access to the store accounts only, set in the same call that creates it. |
| WIN-7 | WHEN `verified_bundle` checks a bundle file, it SHALL open the file for reading with a share mode that allows only other readers, and SHALL hash the file through that handle. |
| WIN-8 | IF that open fails because the file is open for writing or deletion or mapped writable elsewhere, or IF the opened file is a reparse point or has more than one name, THEN `verified_bundle` SHALL fail with an error that names the file. |
| WIN-9 | WHILE a model loaded from a verified bundle is in use, the engine SHALL keep that bundle's verified handles open. |
| WIN-10 | WHEN `get_model` loads a model, llama.cpp SHALL read the entry file only through its verified handle, and SHALL NOT open the file's path again. |
| WIN-11 | WHEN `anet-sign` creates a key directory or key file, it SHALL create it with a protected DACL that grants access only to the account running `anet-sign`. |
| WIN-12 | WHERE the engine runs on Linux, Android or macOS, the store, verification and model loading SHALL behave as they did before this change. |

## Verification

Rows marked "On Windows" run on a real x86 Windows 10 or 11 IoT machine, which also covers the open items of spec 0001. None has run yet, because no such machine is available here. The Windows code is built on this Mac with `cargo-xwin`: `anet-trust` and `anet-sign` straight from the repository, and `anet-explain` from a scratch copy with only llama.cpp's Vulkan backend turned off, because the Vulkan SDK is not installed here.

| ID | How it is shown | Evidence so far |
|---|---|---|
| WIN-1 | On Windows: a store root on a FAT32 or exFAT volume, on an SMB share and on a mapped network drive is each refused. | Tests `store_on_a_volume_without_acls_is_refused`, `store_on_a_network_share_is_refused` and `store_on_a_mapped_network_drive_is_refused` in `anet-trust/tests/windows_store.rs`, ignored until `ANET_TEST_FAT_DIR`, `ANET_TEST_SMB_DIR` and `ANET_TEST_MAPPED_DRIVE_DIR` name such directories. The code is written, and it compiles, passes clippy with `-D warnings` and links for `x86_64-pc-windows-msvc`. Not run. |
| WIN-2 | On Windows: a root that is a junction target reached through the junction opens through its canonical path, and a root, ancestor or store entry that is itself a junction, symbolic link or mount folder is refused. | Tests `store_reached_through_a_junction_works_at_its_real_path`, `store_entry_that_is_a_junction_is_refused`, `bundle_directory_replaced_by_a_junction_is_refused`, and the ignored `bundle_file_replaced_by_a_symbolic_link_is_refused` (needs the symbolic-link privilege) and `store_under_a_mount_folder_is_refused` (needs `ANET_TEST_MOUNT_FOLDER_DIR`). The code is written, and it compiles, passes clippy with `-D warnings` and links for `x86_64-pc-windows-msvc`. Not run. |
| WIN-3 | Unit tests on every platform feed the rule hand-built descriptors: an extra allow entry for Users, Authenticated Users or Everyone, an inherit-only allow entry for Users, an untrusted owner, a NULL DACL, a callback allow entry, an unprotected root and generic rights, and check each is refused while the installer's descriptor is accepted. On Windows: the same cases on real directories. | macOS: the `windows_acl` unit tests for every listed case pass. On Windows: `root_granting_another_account_access_is_refused`, `root_without_inheritance_protection_is_refused`, `root_with_a_null_dacl_is_refused`, `root_with_a_conditional_entry_is_refused` and `state_file_granting_another_account_access_is_refused`. The test is written and links for Windows, but has not run. |
| WIN-4 | Unit tests on every platform: the default ACLs of `C:\` and `C:\ProgramData` are accepted, and an ancestor where Users hold `DELETE`, `FILE_DELETE_CHILD`, `WRITE_DAC` or `WRITE_OWNER`, or an ancestor owned by another user, is refused. On Windows: a vendor folder pre-created in `C:\ProgramData` by an ordinary user is refused, and the real default ACLs of Windows 10 and 11 are accepted. | macOS: the `windows_acl` unit tests pass, using the default ACLs as published by DISA and third parties. On Windows: every store test runs under `%TEMP%` and so checks its real ancestors, plus `store_under_program_data_opens`, `ancestor_letting_another_account_replace_its_entries_is_refused`, and the ignored `store_under_a_folder_another_account_owns_is_refused` (needs `ANET_TEST_SQUATTED_DIR`). The test is written and links for Windows, but has not run. |
| WIN-5 | The unit tests above check the error variant and the SID and rights it carries. | macOS: passing for the access-rule errors. The errors for WIN-1, WIN-2 and WIN-8 exist and build for Windows, but no test has raised them yet. |
| WIN-6 | On Windows: every directory and file the store creates, including `store.lock`, `state.json`, staging and bundle directories and bundle files, has exactly the protected DACL, under the engine running as LocalSystem, as a virtual service account and as an ordinary user. | Test `store_creates_every_entry_with_the_protected_dacl`, run once as an ordinary user and again as LocalSystem and as a virtual service account. The code is written, and it compiles, passes clippy with `-D warnings` and links for `x86_64-pc-windows-msvc`. Not run. |
| WIN-7 | On Windows: while a bundle is verified, another process cannot open its files for writing. | Test `verified_bundle_keeps_others_from_writing_its_files`. The code is written, and it compiles, passes clippy with `-D warnings` and links for `x86_64-pc-windows-msvc`. Not run. |
| WIN-8 | On Windows: verification fails with the named error when another process holds a bundle file open for writing, holds it open with delete access, or keeps a writable view mapped after closing its handles, and when a bundle file has a second hard link or is a symbolic link. | Tests `bundle_file_open_for_writing_elsewhere_is_refused`, `bundle_file_open_for_deletion_elsewhere_is_refused`, `bundle_file_mapped_writable_after_its_handles_closed_is_refused` and `bundle_file_with_a_second_name_is_refused`, with the symbolic link under WIN-2. The code is written, and it compiles, passes clippy with `-D warnings` and links for `x86_64-pc-windows-msvc`. Not run. |
| WIN-9 | On Windows: while a loaded model is in use, writing, truncating, deleting, renaming or replacing its file (`MoveFileEx`, `ReplaceFile`, POSIX-semantics rename) fails, and so does renaming any directory on its path. After the model is dropped they succeed. | Tests `verified_bundle_pins_its_file_and_every_directory_above_it` in `anet-trust` and `llm::tests::loaded_model_keeps_its_stored_file_pinned` in `anet-explain`. The code is written, and it compiles, passes clippy with `-D warnings` and links for `x86_64-pc-windows-msvc`. Not run. |
| WIN-10 | On every platform: the patched `LlamaModel::load_from_file_ptr` loads the real test model through an open `FILE*`, with and without memory mapping, and the result matches a load by path. On Windows: a model loads through its handle with and without memory mapping, on the CPU and the GPU, and a bundle directory replaced by a junction is refused, so no junction can sit between verification and loading. | macOS: `llm::tests::model_loads_through_an_open_file_pointer` passes with Qwen3 0.6B, matching parameter count, size, vocabulary and training context in both modes. On Windows: the same test, `llm::tests::loaded_model_keeps_its_stored_file_pinned` and every test that loads the shared model go through the verified handle, and `bundle_directory_replaced_by_a_junction_is_refused` covers the junction case. The Windows load path compiles, passes clippy and links with llama.cpp's CPU backend for Windows, but has not run. |
| WIN-11 | On Windows: `anet-sign` key directories and files carry exactly the protected DACL for the running account. | Test `key_files_are_reachable_only_by_the_account_that_made_them` in `anet-sign`. The code is written, and it compiles, passes clippy with `-D warnings` and links for `x86_64-pc-windows-msvc`. Not run. |
| WIN-12 | The existing `anet-trust` and `anet-explain` test suites pass on macOS and on Linux in Docker, and clippy passes for the Linux and Android targets. | macOS with the final code: `anet-trust` passes (45 unit tests and both integration suites), `anet-sign` passes (4 tests), and `anet-explain` passes with the real model (30 unit tests and 5 doc tests, 1 ignored), with clippy clean. `x86_64-linux-android`: clippy clean with `-D warnings` for all three crates. Linux in Docker (`rust:1-bookworm`, offline, locked) on 2026-11-03: `anet-trust` passes (45 unit tests and 28 store tests, the Windows suite compiling to no tests), `anet-sign` passes (1 test), and `anet-explain` passes with the real model from a CPU-only copy (30 unit tests and 5 doc tests, 1 ignored). |

## Design

- **Dependency.** `anet-trust` and `anet-sign` add `windows-sys` 0.61.2 as a Windows-only dependency, with the features `Win32_Foundation`, `Win32_Security`, `Win32_Security_Authorization`, `Win32_Storage_FileSystem`, `Win32_System_SystemServices` and `Win32_System_Threading`. It is Microsoft's own raw binding and is already in the lock file.
- **Rules as pure functions.** The Windows code reads each security descriptor into a plain description (owner SID, whether a DACL exists, whether it is protected, and each entry's type, flags, mapped rights and SID). The entry rule and the ancestor rule are pure functions over that description, so they are unit-tested on every platform, as the Unix rules are today.
- **Reading a descriptor.** Each path component is opened with `CreateFileW` for `READ_CONTROL` and `FILE_READ_ATTRIBUTES`, with `FILE_FLAG_BACKUP_SEMANTICS` and `FILE_FLAG_OPEN_REPARSE_POINT`, sharing everything so the check never blocks anyone. The code reads the reparse tag (`GetFileInformationByHandleEx` with `FileAttributeTagInfo`), the descriptor (`GetSecurityInfo`) and the volume flags (`GetVolumeInformationByHandleW`, `FILE_PERSISTENT_ACLS`) from that handle. The engine's SID comes from `GetTokenInformation` with `TokenUser`. A canonical root that starts with `\\?\UNC\` is a network path.
- **Creating entries.** Directories and files are created with `CreateDirectoryW` and `CreateFileW` (`CREATE_NEW`) and this descriptor, built from SDDL with `ConvertStringSecurityDescriptorToSecurityDescriptorW`. The installer uses the same descriptor for the store root.
  - Directories: `D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;<engine SID>)`
  - Files: `D:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;FA;;;<engine SID>)`
  - The engine's own entry is left out when the engine runs as SYSTEM, and no owner is given, so the token's default owner applies.
- **Verified files.** On Windows, `VerifiedFile` holds the `File` that was opened with `share_mode(FILE_SHARE_READ)` and `FILE_FLAG_OPEN_REPARSE_POINT`. After opening, the code checks the reparse tag and the link count (`GetFileInformationByHandle`), then hashes through the same handle. A sharing violation becomes a typed error that names the file.
- **Loading through the handle.** `anet-explain` duplicates the entry file's handle, turns the duplicate into a `FILE*` with `_open_osfhandle` and `_fdopen`, and passes it to `llama_model_load_from_file_ptr`. The `FILE*` closes once loading returns, because llama.cpp's read-only mapping stays valid without it. On Windows, `Model` keeps the `VerifiedBundle`, whose pinned handles are released only after the `LlamaModel` is dropped. Linux and Android keep today's behaviour, where the bundle is dropped after loading so a GPU load frees its sealed copy.
- **The `FILE*` constructor.** The repository carries a copy of `llama-cpp-2` 0.1.154 under `engine/patches/`, applied through `[patch.crates-io]`, that adds one unsafe function, `LlamaModel::load_from_file_ptr`. The same function goes upstream as a pull request, and the local copy is removed once a release contains it.
- **Memory mapping.** Windows loads keep memory mapping on, as they do now. Pages are read from the pinned file, which no file-API writer can change. Only administrators or kernel code writing the volume directly could change them, and both are outside the boundary.
- **Errors.** New `StoreError` variants carry SIDs as strings and rights as masks, alongside the Unix variants that carry user IDs. `AccessChecksUnsupported` stays for platforms that are neither Unix nor Windows.
- **anet-sign.** On Windows, the key directory is created with `D:P(A;OICI;FA;;;<user SID>)` and each key file with `D:P(A;;FA;;;<user SID>)`, matching the owner-only `0700` and `0600` modes it uses on Unix.

Alternatives considered:

- **Reopening the model by path while the verified handle pins the file.** Rejected. The handle stops the file and its directories changing, but a junction anywhere on the path can be retargeted, so a second open by path can reach a different file.
- **Copying each bundle file into memory before hashing, as on Linux.** Rejected. Windows has no sealed memory files, so a copy in a shared section could still be written by the engine's own account, and anonymous memory would cost the full model size for as long as it is loaded.
- **Loading with memory mapping off.** Not chosen. It would only add protection against administrators and kernel code, which can bypass the engine in other ways, and it costs memory that cannot be reclaimed.
- **Letting new entries inherit the root's DACL instead of setting one at creation.** Not chosen. Inheritance depends on how the root's entries are flagged, while an explicit descriptor gives every entry the same DACL whatever the root holds.

## Risks and decisions

- The check that a writable mapping blocks a deny-write open is documented for the Win32 API and seen in FastFAT, but not stated for NTFS or ReFS. WIN-8's test settles it.
- Whether a POSIX-semantics rename can replace a file held without delete sharing is stated only by third parties. WIN-9's test settles it.
- An engine running as LocalService or NetworkService shares that SID with other Windows services, which then count as the engine's account, just as a shared user ID would on Unix. The deployment guide must recommend a virtual service account.
- Strict ACL rules refuse stores whose DACLs were extended, for example by backup software or domain groups. That fails closed, and the installer must set the exact descriptor.
- Antivirus software that holds a bundle file open for writing makes verification fail until it lets go. That also fails closed.
- A volume mounted into a folder puts a mount point on the path, which WIN-2 refuses. The store must sit on a volume with a drive letter.
- Because every account can bypass traverse checking, a bundle file whose DACL a store account later widens becomes readable to others even though its directories stay private. Integrity does not depend on file DACLs, because WIN-7 to WIN-10 pin and hash the bytes, but the models' confidentiality rests on WIN-6 and on store accounts not widening it. As on Unix, bundle files are not checked one by one.
- TrustedInstaller's SID and the owners of `C:\` and `C:\ProgramData` come from third parties and must be confirmed on Windows 10 and 11 before the ancestor rule is final.
- The Windows builds on this Mac turn off llama.cpp's Vulkan backend and use aws-lc's prebuilt NASM objects. A release build on the Windows machine must use the Vulkan SDK and a real NASM, and must pass the same lint.
- The `FILE*` must come from the same C runtime as llama.cpp. The MSVC build links the shared Universal C Runtime by default, which this assumes and WIN-10's test checks.

Decisions made at review:

1. **How `llama-cpp-2` gains a `FILE*` constructor.** A small pull request goes upstream adding an unsafe `LlamaModel::load_from_file_ptr`, and until a release contains it the same change is carried as a local copy of `llama-cpp-2` 0.1.154 through `[patch.crates-io]`. Keeping only the local copy was rejected, because it would have to be redone on every upgrade.
2. **Where the Windows checks run.** On a real x86 Windows 10 or 11 IoT machine, which also covers the open items of spec 0001. A Windows virtual machine on this Mac was rejected, because it cannot show x86 CPU behaviour. Building for Windows from this Mac with `cargo-xwin` would need LLVM and acceptance of Microsoft's licence for the CRT and SDK files it downloads, which is a separate approval.
3. **Administrators count as a store account**, because files an elevated administrator creates are owned by the Administrators group, and Administrators can take ownership of anything regardless, as root can on Unix.

## Status log

- 2026-11-03: Draft written from reading our code, llama.cpp and the Rust standard library, and from research into Windows file sharing and access control.
- 2026-11-03: Approved by Ibrahim Rayamah, who accepted the recommended answer to each open question.
- 2026-11-03: The patched `llama-cpp-2` and the access rules were written and checked as recorded above. The Windows-only code waits for a way to build for Windows, because it cannot be compiled on this Mac without `cargo-xwin` or a Windows machine.
- 2026-11-03: With `cargo-xwin` installed, all Windows code for WIN-1 to WIN-11 was written, and it compiles, passes clippy and links for Windows. The `FILE*` now closes as soon as loading returns, instead of living as long as the model, because the bundle's pinned handle already keeps the file pinned. The spec stays Approved until the Windows rows run on a real machine.
- 2026-11-03: The Windows tests for every row were written. Writing them corrected two "How it is shown" entries that did not match their requirements: WIN-8 now tests a handle with delete access, as the requirement says, because a reader that only withholds delete sharing cannot change the file. WIN-10's junction case now tests that a junction on the bundle path is refused, because the store's checks already rule out the retargeting the old entry described.
- 2026-11-03: The Linux half of WIN-12 was run in Docker and recorded in its evidence row. The spec stays Approved until the Windows rows run.
- 2026-11-03: The patched copy of `llama-cpp-2` printed 24 upstream warnings (deprecated uses, unused imports, dead code, missing docs) on every build, because Cargo shows a path dependency's warnings while it caps a registry crate's with `--cap-lints allow`. Decided by delegation from Ibrahim Rayamah: the copy's own manifest now caps them (`[lints.rust] warnings = "allow"`, `[lints.clippy] all = "allow"`), which is the treatment the same code gets from crates.io; the engine's crates keep the workspace lints. Checked: `cargo check -p anet-explain` prints no warning and `cargo clippy -p anet-explain --all-targets -- -D warnings` is clean. The copy goes away with the upstream release that contains utilityai/llama-cpp-rs#1188.
- 2026-11-03: Implemented. Every check that can run here has run and passed, as the evidence rows record. Still owed, listed in TODO.md under "Not yet verified" and run on the Windows PC when the specs are gone over again there: every Windows row, WIN-1 to WIN-11, and the Windows half of WIN-12. Decided by Ibrahim Rayamah: a check that needs a machine not at hand does not hold a spec at Approved.
- 2026-11-11: Windows run, native (Windows 11 Pro 22631 on an Intel Core i5-11400H (6 physical cores, 12 logical processors, 32 GB), MSVC 2022 Build Tools 14.44 with Ninja, Rust 1.99.1, Vulkan SDK 1.4.363, the OpenVINO 2026.4.1 Windows archive (`22982.07f9c262b05`, SHA-256 checked), the test models and runtime under a protected `C:\am` and `TMP` there, branch `windows-native-pass`). `cargo test -p anet-trust -p anet-sign -p anet-explain` with `TEST_MODEL`: `anet-trust` 56 of 56 unit tests and `tests/windows_store.rs` 19 of 19 with 6 ignored, `anet-sign` 6 of 6, `anet-explain` 54 of 54. Findings, fixed on the branch: a model loaded through the verified handle (WIN-10) was read from the middle of the file, because the duplicated handle shares its position with the pinned one that verification had read to the end, so llama.cpp refused every stored model; the stream is now rewound before the handoff. A test compared the plain path with the store's canonical `\\?\` path; fixed in the test. The store's checks held on real Windows and refused three unsafe places a site could choose: a folder synced by OneDrive (OneDrive drops the protected flag and adds inherited entries, `UnprotectedDacl`), a folder made directly under `C:\` (Authenticated Users may delete inside it, `UnprotectedAncestorAcl` with rights 0x10000), and anything under a user profile whose root grants a sandboxed app's capability SID full control (rights 0xD0040). Still owed: the 6 ignored tests with the `ANET_TEST_*` directories (FAT, SMB, mapped drive, mounted VHDX, squatted directory), and the runs as LocalSystem and as a virtual service account.
