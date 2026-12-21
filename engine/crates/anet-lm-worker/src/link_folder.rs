//! A private folder of links to the sealed copies (specs/0107 NAB-4), for a runtime that reads its
//! model by file name from a folder: each name is a link to `/proc/self/fd/<n>`, which resolves to
//! the sealed copy the service verified, so the runtime reads nothing else. The folder is the
//! worker's alone (mode 0700) and lives only while the model loads.

use std::os::fd::{AsRawFd, BorrowedFd};
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};

const PRIVATE_MODE: u32 = 0o700;
/// How many names are tried before giving up on a fresh one.
const NAME_ATTEMPTS: u32 = 64;

/// The folder, removed by `remove` once the runtime has read it.
pub struct LinkFolder {
    root: PathBuf,
    removed: bool,
}

fn private_folder(path: &Path) -> std::io::Result<()> {
    std::fs::DirBuilder::new().mode(PRIVATE_MODE).create(path)?;
    // The process's file-creation mask can only narrow the mode; it is set exactly.
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(PRIVATE_MODE))
}

impl LinkFolder {
    /// A new folder under `parent` named `<prefix>-<process>-<n>`; an existing name is never
    /// reused, so a folder another process placed there is never entered.
    pub fn create(parent: &Path, prefix: &str) -> std::io::Result<Self> {
        let started = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.subsec_nanos())
            .unwrap_or(0);
        for attempt in 0..NAME_ATTEMPTS {
            let root = parent.join(format!(
                "{prefix}-{}-{}",
                std::process::id(),
                started.wrapping_add(attempt)
            ));
            match private_folder(&root) {
                Ok(()) => {
                    return Ok(Self {
                        root,
                        removed: false,
                    });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!(
                "no fresh folder name under {} after {NAME_ATTEMPTS} attempts",
                parent.display()
            ),
        ))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// A private folder at `relative` inside the root, each part created.
    pub fn folder(&self, relative: &Path) -> std::io::Result<PathBuf> {
        let mut path = self.root.clone();
        for part in relative.components() {
            let std::path::Component::Normal(part) = part else {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("{} is not a plain relative path", relative.display()),
                ));
            };
            path.push(part);
            match private_folder(&path) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
        Ok(path)
    }

    /// `folder/name` as a link to the descriptor's `/proc/self/fd` name.
    pub fn link(
        &self,
        folder: &Path,
        name: &str,
        descriptor: BorrowedFd<'_>,
    ) -> std::io::Result<()> {
        if !folder.starts_with(&self.root)
            || name.contains('/')
            || name.is_empty()
            || matches!(name, "." | "..")
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("{name:?} in {} is not inside the folder", folder.display()),
            ));
        }
        let target = format!("/proc/self/fd/{}", descriptor.as_raw_fd());
        std::os::unix::fs::symlink(target, folder.join(name))
    }

    /// The folder and its links removed; the sealed copies stay open in the worker.
    pub fn remove(mut self) -> std::io::Result<()> {
        self.removed = true;
        std::fs::remove_dir_all(&self.root)
    }
}

impl Drop for LinkFolder {
    /// A load that failed before `remove` still leaves nothing behind; a failure here has no
    /// caller to go to, so it is written to the worker's standard error, which the service keeps.
    fn drop(&mut self) {
        if !self.removed
            && let Err(error) = std::fs::remove_dir_all(&self.root)
        {
            eprintln!(
                "the link folder {} could not be removed: {error}",
                self.root.display()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsFd;

    #[test]
    fn links_resolve_to_the_descriptors_and_the_folder_goes() {
        let scratch = std::env::temp_dir();
        let source_path = scratch.join(format!("link-folder-source-{}", std::process::id()));
        std::fs::write(&source_path, b"weights").unwrap();
        let source = std::fs::File::open(&source_path).unwrap();
        std::fs::remove_file(&source_path).unwrap();

        let folder = LinkFolder::create(&scratch, "link-folder-test").unwrap();
        let root = folder.root().to_path_buf();
        let mode = std::fs::metadata(&root).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, PRIVATE_MODE);
        let kernels = folder.folder(Path::new("xclbins/model")).unwrap();
        folder
            .link(&kernels, "layer.xclbin", source.as_fd())
            .unwrap();
        // The file was deleted from its own folder; the link still reads it through the descriptor.
        assert_eq!(
            std::fs::read(kernels.join("layer.xclbin")).unwrap(),
            b"weights"
        );
        assert!(folder.folder(Path::new("../outside")).is_err());
        assert!(folder.link(&scratch, "x", source.as_fd()).is_err());
        assert!(folder.link(&kernels, ".", source.as_fd()).is_err());
        assert!(folder.link(&kernels, "..", source.as_fd()).is_err());
        folder.remove().unwrap();
        assert!(!root.exists());
    }

    #[test]
    fn a_failed_load_leaves_nothing_behind() {
        let folder = LinkFolder::create(&std::env::temp_dir(), "link-folder-drop").unwrap();
        let root = folder.root().to_path_buf();
        drop(folder);
        assert!(!root.exists());
    }
}
