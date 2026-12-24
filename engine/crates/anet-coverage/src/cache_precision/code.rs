//! Questions about a bundle of source files whose answers are read out of
//! the source itself (specs/0173, Measurement B, task 2): the signature of
//! a function, the value of a constant, the caller of a function and the
//! line that follows a cut.

use super::items::{Document, Expected, Question, words_of};
use super::seeded::SeededNumbers;
use std::collections::{HashMap, HashSet};

const LINES_SHOWN: usize = 3;
const SHORTEST_NEXT_LINE: usize = 20;
const SHORTEST_VALUE: usize = 3;

/// `question_count` questions about the source, the four kinds in turn,
/// or `None` where the source does not hold enough of each kind.
pub(super) fn ask_about(
    source: &str,
    first_item: usize,
    question_count: usize,
    numbers: &mut SeededNumbers,
) -> Option<Document> {
    let lines: Vec<&str> = source.lines().collect();
    let mut kinds = [
        signatures(&lines),
        constants(&lines),
        callers(&lines),
        next_lines(&lines),
    ];
    for kind in &mut kinds {
        numbers.shuffle(kind);
    }
    let questions = (first_item..first_item + question_count)
        .map(|item| kinds[item % kinds.len()].pop())
        .collect::<Option<Vec<_>>>()?;
    Some(Document {
        text: source.to_string(),
        questions,
    })
}

/// The name a line defines a function under.
fn function_defined_in(line: &str) -> Option<&str> {
    let start = line.trim_start();
    if start.starts_with("//") {
        return None;
    }
    let (before, after) = start.split_once("fn ")?;
    let is_definition = before
        .split_whitespace()
        .all(|word| word.starts_with("pub") || ["async", "const", "unsafe"].contains(&word));
    let name = words_of(after).next()?;
    (is_definition && after.starts_with(name)).then_some(name)
}

fn defined_once<'source>(lines: &[&'source str]) -> HashSet<&'source str> {
    let mut definitions: HashMap<&str, usize> = HashMap::new();
    for name in lines.iter().filter_map(|line| function_defined_in(line)) {
        *definitions.entry(name).or_default() += 1;
    }
    definitions
        .into_iter()
        .filter(|(_, count)| *count == 1)
        .map(|(name, _)| name)
        .collect()
}

fn signatures(lines: &[&str]) -> Vec<Question> {
    let known = defined_once(lines);
    lines
        .iter()
        .filter_map(|line| {
            let name = function_defined_in(line).filter(|name| known.contains(name))?;
            let signature = line.trim().strip_suffix('{')?.trim();
            let signature = &signature[signature.find("fn ")?..];
            Some(Question {
                text: format!(
                    "What is the full signature of the function `{name}`? Answer with the signature alone, on one line, from `fn` to its return type."
                ),
                expected: Expected::Text(signature.to_string()),
            })
        })
        .collect()
}

fn constants(lines: &[&str]) -> Vec<Question> {
    let read = |line: &str| -> Option<(String, String)> {
        let line = line.trim();
        let (before, value) = line.strip_suffix(';')?.split_once(" = ")?;
        let (before, _) = before.split_once(": ")?;
        let (visibility, name) = before.split_once("const ")?;
        let is_constant = visibility.is_empty() || visibility.starts_with("pub");
        (is_constant && !name.contains(' ')).then(|| (name.to_string(), value.to_string()))
    };
    let mut told: HashMap<String, usize> = HashMap::new();
    for (name, _) in lines.iter().filter_map(|line| read(line)) {
        *told.entry(name).or_default() += 1;
    }
    lines
        .iter()
        .filter_map(|line| read(line))
        .filter(|(name, value)| told[name] == 1 && value.len() >= SHORTEST_VALUE)
        .map(|(name, value)| Question {
            text: format!(
                "What value is the constant `{name}` given in the source? Answer with the value alone, exactly as it is written."
            ),
            expected: Expected::Text(value),
        })
        .collect()
}

/// A function whose lines are being read.
#[derive(Clone, Copy)]
struct Body<'source> {
    name: &'source str,
    /// What stands before its first word, and so before its closing brace.
    indent: &'source str,
}

/// Where a function's name stands besides its definition.
#[derive(Clone, Copy)]
struct Mention<'source> {
    inside: Option<&'source str>,
    /// A name without arguments behind it can be a variable's.
    is_call: bool,
}

fn is_call(code: &str, name: &str) -> bool {
    let end = name.as_ptr() as usize - code.as_ptr() as usize + name.len();
    code[end..].starts_with('(')
}

/// Functions that are named once besides their definition, where another
/// function calls them.
fn callers(lines: &[&str]) -> Vec<Question> {
    let known = defined_once(lines);
    let mut mentions: HashMap<&str, Vec<Mention<'_>>> = HashMap::new();
    let mut inside: Option<Body<'_>> = None;
    for line in lines {
        let code = line.split("//").next().unwrap_or(line);
        let defined = function_defined_in(line);
        if let Some(name) = defined {
            inside = Some(Body {
                name,
                indent: &line[..line.len() - line.trim_start().len()],
            });
        }
        for name in words_of(code).filter(|name| known.contains(name) && defined != Some(*name)) {
            mentions.entry(name).or_default().push(Mention {
                inside: inside.map(|body| body.name),
                is_call: is_call(code, name),
            });
        }
        let ends_here = match (defined, inside) {
            (Some(_), _) => code.trim_end().ends_with(['}', ';']),
            (None, Some(body)) => line.strip_prefix(body.indent) == Some("}"),
            (None, None) => false,
        };
        if ends_here {
            inside = None;
        }
    }
    let mut once: Vec<(&str, &str)> = mentions
        .into_iter()
        .filter_map(|(name, places)| match places.as_slice() {
            [
                Mention {
                    inside: Some(caller),
                    is_call: true,
                },
            ] if *caller != name && known.contains(caller) => Some((name, *caller)),
            _ => None,
        })
        .collect();
    once.sort_unstable();
    once.into_iter()
        .map(|(name, caller)| Question {
            text: format!(
                "Which function calls the function `{name}`? Answer with the name of that function alone."
            ),
            expected: Expected::Name(caller.to_string()),
        })
        .collect()
}

fn next_lines(lines: &[&str]) -> Vec<Question> {
    let mut seen: HashMap<&[&str], usize> = HashMap::new();
    for shown in lines.windows(LINES_SHOWN) {
        *seen.entry(shown).or_default() += 1;
    }
    lines
        .windows(LINES_SHOWN + 1)
        .filter(|window| {
            let (shown, next) = window.split_at(LINES_SHOWN);
            seen[shown] == 1
                && shown.iter().all(|line| !line.trim().is_empty())
                && next[0].trim().len() >= SHORTEST_NEXT_LINE
        })
        .map(|window| {
            let (shown, next) = window.split_at(LINES_SHOWN);
            Question {
                text: format!(
                    "These lines stand in the source:\n\n{}\n\nWhich line follows them there? Answer with that one line alone.",
                    shown.join("\n")
                ),
                expected: Expected::Text(next[0].trim().to_string()),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str = "\
const LIMIT: u32 = 4_096;
pub(crate) const NAME: &str = \"anet\";
const SMALL: u32 = 4;

/// fn told_in_a_comment() {
pub fn read(path: &Path) -> Result<Vec<u8>, Error> {
    let file = open_whole(path)?;
    let bytes = check_whole(file);
    Ok(bytes)
}

fn open_whole(path: &Path) -> File {
    File::open(path)
}

async fn twice() {
    let total = open_other() + open_other();
}

fn open_other() -> u32 {
    7
}

fn only_named_in_a_comment() -> u32 { 8 }

impl Reader {
    fn first(&self) -> u32 {
        // only_named_in_a_comment() is not called here
        named_after_its_function
    }
}

static TABLE: Table = Table::of(used_outside());

fn used_outside() -> u32 {
    9
}

fn named_like_a_variable() -> u32 {
    let called_twice = 10;
    called_twice
}

fn called_twice() -> u32 {
    11
}

fn on_one_line() -> u32 { called_on_one_line() }

fn called_on_one_line() -> u32 {
    12
}
";

    #[test]
    fn the_answers_are_those_of_the_source() {
        let lines: Vec<&str> = SOURCE.lines().collect();
        let signature = &signatures(&lines)[0];
        assert!(signature.text.contains("`read`"));
        assert_eq!(
            signature.expected,
            Expected::Text("fn read(path: &Path) -> Result<Vec<u8>, Error>".to_string())
        );
        let values: Vec<Expected> = constants(&lines)
            .into_iter()
            .map(|question| question.expected)
            .collect();
        assert_eq!(
            values,
            [
                Expected::Text("4_096".to_string()),
                Expected::Text("\"anet\"".to_string())
            ]
        );
        let answers: Vec<(bool, bool, Expected)> = callers(&lines)
            .into_iter()
            .map(|question| {
                (
                    question.text.contains("`called_on_one_line`"),
                    question.text.contains("`open_whole`"),
                    question.expected,
                )
            })
            .collect();
        assert_eq!(
            answers,
            [
                (true, false, Expected::Name("on_one_line".to_string())),
                (false, true, Expected::Name("read".to_string())),
            ]
        );
        assert!(next_lines(&lines).iter().any(|question| question.expected
            == Expected::Text("let bytes = check_whole(file);".to_string())));
        let mut numbers = SeededNumbers::new(1);
        assert_eq!(
            ask_about(SOURCE, 0, 4, &mut numbers)
                .unwrap()
                .questions
                .len(),
            4
        );
        assert!(ask_about(SOURCE, 0, 40, &mut numbers).is_none());
    }
}
