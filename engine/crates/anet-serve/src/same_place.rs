//! Whether two paths lead to the same place.

use std::io;
use std::path::Path;

/// Whether `inner` is `outer` or lies inside it. Folders are compared by
/// their identity, since one folder can have several spellings.
pub(crate) fn is_within(inner: &Path, outer: &Path) -> io::Result<bool> {
    for ancestor in inner.ancestors() {
        if is_same_file(ancestor, outer)? {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(unix)]
pub(crate) fn is_same_file(one: &Path, other: &Path) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let (one, other) = (one.metadata()?, other.metadata()?);
    Ok((one.dev(), one.ino()) == (other.dev(), other.ino()))
}

/// Both are resolved paths, which Windows gives in one spelling.
#[cfg(windows)]
pub(crate) fn is_same_file(one: &Path, other: &Path) -> io::Result<bool> {
    Ok(one == other)
}
