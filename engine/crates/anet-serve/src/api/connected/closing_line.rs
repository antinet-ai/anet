//! The line the engine itself writes below an answer that asked to change something (specs/0177,
//! CHG-12, CHG-13), so that what became of it never rests on the model's word.

use crate::api::types::ApiMessage;
use serde_json::Value;

const WAITS_START: &str = "[A change to \"";
const WAITS_END: &str = "\" is waiting for your yes. See it and decide with: anet changes]";
const NOTHING_START: &str = "[Nothing was changed in \"";
const NOTHING_END: &str = "\".]";

pub(super) fn waits(connection: &str) -> String {
    format!("{WAITS_START}{connection}{WAITS_END}")
}

pub(super) fn nothing_changed(connection: &str) -> String {
    format!("{NOTHING_START}{connection}{NOTHING_END}")
}

/// Takes the engine's lines out of earlier answers, which the model would
/// otherwise take for its own words and write itself.
pub fn take_out_closing_lines(messages: &mut [ApiMessage]) {
    for message in messages
        .iter_mut()
        .filter(|message| message.role == "assistant")
    {
        match &mut message.content {
            Value::String(text) => shorten(text),
            Value::Array(parts) => {
                if let Some(Value::String(text)) =
                    parts.last_mut().and_then(|part| part.get_mut("text"))
                {
                    shorten(text);
                }
            }
            _ => {}
        }
    }
}

fn shorten(text: &mut String) {
    let mut kept = text.len();
    loop {
        let before = text[..kept].trim_end();
        let last_line = before.rfind('\n').map_or(0, |end| end + 1);
        if !is_closing_line(&before[last_line..]) {
            break;
        }
        kept = before[..last_line].trim_end().len();
    }
    text.truncate(kept);
}

fn is_closing_line(line: &str) -> bool {
    [(WAITS_START, WAITS_END), (NOTHING_START, NOTHING_END)]
        .into_iter()
        .any(|(start, end)| {
            line.strip_prefix(start)
                .and_then(|rest| rest.strip_suffix(end))
                .is_some_and(|connection| !connection.contains('"'))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shortened(text: &str) -> String {
        let mut text = text.to_string();
        shorten(&mut text);
        text
    }

    #[test]
    fn only_the_engines_own_last_lines_go() {
        let line = waits("notes");
        assert_eq!(shortened(&format!("Done.\n\n{line}")), "Done.");
        assert_eq!(shortened(&line), "");
        let both = format!("Done.\n\n{line}\n{}\n", nothing_changed("shop"));
        assert_eq!(shortened(&both), "Done.");
        for kept in [
            "Done.",
            "Done.\n",
            "[Nothing was changed]",
            &format!("{line}\nand more"),
            &format!("I wrote {line}"),
        ] {
            assert_eq!(shortened(kept), *kept);
        }
    }
}
