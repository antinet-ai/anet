//! The toolchain's notices for the Rust standard library as plain text
//! (specs/0181, OPR-2 d). The toolchain ships them as one HTML page.

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum NoticesError {
    #[error("the page has no body")]
    NoBody,
    #[error("a tag is not closed: {0}")]
    OpenTag(String),
    #[error("the character reference &{0} is unknown")]
    UnknownReference(String),
    #[error("the page names no library")]
    Empty,
}

const LINE_TAGS: [&str; 9] = [
    "p", "div", "h1", "h2", "h3", "li", "ul", "details", "summary",
];

/// The words of `page` in order. Text inside `<pre>` keeps its lines and
/// spaces, which licence texts are written with; elsewhere runs of spaces
/// become one, and each block starts a line.
pub fn plain_text(page: &str) -> Result<String, NoticesError> {
    let body_start = page.find("<body>").ok_or(NoticesError::NoBody)? + "<body>".len();
    let body_end = page.rfind("</body>").ok_or(NoticesError::NoBody)?;
    let mut rest = page.get(body_start..body_end).ok_or(NoticesError::NoBody)?;
    let mut text = String::with_capacity(rest.len());
    let mut in_preformatted = false;
    while !rest.is_empty() {
        let tag_start = rest.find('<').unwrap_or(rest.len());
        let (words, from_tag) = rest.split_at(tag_start);
        push_words(&mut text, &resolved(words)?, in_preformatted);
        if from_tag.is_empty() {
            break;
        }
        let tag_end = from_tag
            .find('>')
            .ok_or_else(|| NoticesError::OpenTag(from_tag.chars().take(40).collect()))?;
        let tag = &from_tag[1..tag_end];
        let name = tag
            .trim_start_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or_default();
        if name == "pre" {
            in_preformatted = !tag.starts_with('/');
            start_line(&mut text);
        } else if LINE_TAGS.contains(&name) {
            start_line(&mut text);
        }
        rest = &from_tag[tag_end + 1..];
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(NoticesError::Empty);
    }
    Ok(format!("{trimmed}\n"))
}

fn start_line(text: &mut String) {
    if !text.is_empty() && !text.ends_with('\n') {
        text.push('\n');
    }
}

fn push_words(text: &mut String, words: &str, in_preformatted: bool) {
    if in_preformatted {
        text.push_str(words);
        return;
    }
    if words.starts_with(char::is_whitespace) && !text.ends_with([' ', '\n']) {
        text.push(' ');
    }
    let mut first = true;
    for word in words.split_whitespace() {
        if !first {
            text.push(' ');
        }
        text.push_str(word);
        first = false;
    }
    if !first && words.ends_with(char::is_whitespace) {
        text.push(' ');
    }
}

/// `words` with its character references resolved. An unknown one fails,
/// so a page of another make is refused and not copied wrongly.
fn resolved(words: &str) -> Result<String, NoticesError> {
    let mut text = String::with_capacity(words.len());
    let mut rest = words;
    while let Some(start) = rest.find('&') {
        text.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        let unknown = || NoticesError::UnknownReference(after.chars().take(12).collect());
        let end = after.find(';').ok_or_else(unknown)?;
        let reference = &after[..end];
        let character = match reference {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            numbered => numbered
                .strip_prefix('#')
                .and_then(|number| match number.strip_prefix('x') {
                    Some(hexadecimal) => u32::from_str_radix(hexadecimal, 16).ok(),
                    None => number.parse().ok(),
                })
                .and_then(char::from_u32)
                .ok_or_else(unknown)?,
        };
        text.push(character);
        rest = &after[end + 1..];
    }
    text.push_str(rest);
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_becomes_its_words_and_keeps_the_lines_of_licence_texts() {
        let page = "<html><head><title>T</title></head>\n<body>\n<h3>lib-1.0</h3>\n    \
            <p><b>URL:</b> <a href=\"https://example.org\">https://example.org</a></p>\n\
            <p><b>Authors:</b> A &#60;a@example.org&#62;</p>\n<details><summary><code>LICENSE</code></summary>\
            <pre>\nThe &#34;Software&#34;\n\n   1. Keep   this.\n</pre></details></body></html>";
        assert_eq!(
            plain_text(page).unwrap(),
            "lib-1.0\nURL: https://example.org\nAuthors: A <a@example.org>\nLICENSE\n\nThe \"Software\"\n\n   1. Keep   this.\n"
        );
    }

    #[test]
    fn a_page_of_another_make_is_refused() {
        assert_eq!(plain_text("plain words"), Err(NoticesError::NoBody));
        assert_eq!(
            plain_text("<body> <p></p></body>"),
            Err(NoticesError::Empty)
        );
        assert_eq!(
            plain_text("<body>a &nbsp; b</body>"),
            Err(NoticesError::UnknownReference("nbsp; b".to_string()))
        );
    }
}
