//! The start of the file that describes a folder, which every search of the folder begins with
//! (specs/0201, WIC-7). A model asked about "this project" searches for words such as "project",
//! which the file that says what the folder is need not hold.

use crate::call::{PassageStart, cut_to};
use crate::folder::{PASSAGE_END, heading_of};
use crate::folder_draft::FolderDraft;
use crate::folder_files::{FileList, FolderFiles};

/// How much of the file that describes a folder a search's result begins
/// with (specs/0201, WIC-7).
const MOST_TOP_START_BYTES: usize = 1200;
/// How the name of a file that describes its folder begins, in capitals or
/// not.
const DESCRIBING_NAME_START: &str = "readme";

/// The start of the file at a folder's top that says what the folder is.
pub(crate) struct TopStart {
    pub(crate) file: String,
    /// The file's first lines, the last without its line break.
    pub(crate) text: String,
    pub(crate) last_line: usize,
}

impl TopStart {
    /// The start under its heading, as a search's result begins with it.
    pub(crate) fn shown(&self) -> String {
        format!(
            "{}{}{PASSAGE_END}",
            heading_of(&self.file, 1, self.last_line),
            self.text
        )
    }
}

/// Whether `passages` holds one that begins with the first line of `file`.
pub(crate) fn is_start_among(passages: &[PassageStart], file: &str) -> bool {
    passages
        .iter()
        .any(|passage| passage.file == file && passage.first_line == 1)
}

/// The start of the first file at the folder's top that describes the folder
/// and can be read as text, in at most `max_bytes` and ending with a whole
/// line. `None` where there is no such file, where it is empty, or where not
/// even its first line fits.
pub(crate) fn top_start_of(
    list: &FileList,
    files: &FolderFiles,
    draft: &FolderDraft,
    max_bytes: usize,
) -> Option<TopStart> {
    let describes_the_folder = |path: &&String| {
        !path.contains('/')
            && path
                .get(..DESCRIBING_NAME_START.len())
                .is_some_and(|start| start.eq_ignore_ascii_case(DESCRIBING_NAME_START))
    };
    let (file, whole) = list
        .paths
        .iter()
        .filter(describes_the_folder)
        .find_map(|path| Some((path, draft.read_text(files, path).ok()?)))?;
    let fitting = cut_to(&whole, max_bytes.min(MOST_TOP_START_BYTES));
    let whole_lines = if fitting.len() == whole.len() {
        fitting
    } else {
        &fitting[..=fitting.rfind('\n')?]
    };
    let text = whole_lines.trim_end();
    if text.is_empty() {
        return None;
    }
    Some(TopStart {
        file: file.clone(),
        text: text.to_string(),
        last_line: text.lines().count(),
    })
}
