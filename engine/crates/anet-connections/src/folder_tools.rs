//! The tools of a connected folder as a model is offered them, with what the folder holds
//! (specs/0170, CNX-10; specs/0201, WIC-1).

use crate::call::ConnectedTool;
use crate::folder::{Folder, READ_TOOL, SEARCH_TOOL};
use crate::folder_description::may_be_named;
use serde_json::json;

impl Folder {
    /// The folder's own name between quotes, where it may stand in a prompt.
    fn named(&self) -> String {
        let name = self.path.file_name().and_then(|name| name.to_str());
        match name.filter(|name| may_be_named(name)) {
            Some(name) => format!("the folder \"{name}\""),
            None => "the folder".to_string(),
        }
    }

    pub fn tools(&self) -> Vec<ConnectedTool> {
        let folder = self.named();
        let what_it_holds = match &self.description {
            Some(description) => format!(" {}", description.text()),
            None => String::new(),
        };
        let (read_by_name, file_name) = match &self.description {
            Some(_) => (
                " A file at its top can be read by its name.",
                "The file's name, as search returned it or as the folder's top names it",
            ),
            None => ("", "The file's name as search returned it"),
        };
        vec![
            ConnectedTool {
                name: SEARCH_TOOL.to_string(),
                description: format!(
                    "Search the files of {folder}, which the person who asks has connected.\
                     {what_it_holds} Call it before answering whenever a question is about this \
                     folder, what it is for or anything in it, also where a general answer is at \
                     hand. Returns the best passages with their file and line numbers. What the \
                     files do not say is not known: say so and do not guess."
                ),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The words to look for"
                        }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }),
            },
            ConnectedTool {
                name: READ_TOOL.to_string(),
                description: format!(
                    "Read a file of {folder}, whole or from one line to another.{read_by_name}"
                ),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "file": {
                            "type": "string",
                            "description": file_name
                        },
                        "first_line": { "type": "integer", "minimum": 1 },
                        "last_line": { "type": "integer", "minimum": 1 }
                    },
                    "required": ["file"],
                    "additionalProperties": false
                }),
            },
        ]
    }
}
