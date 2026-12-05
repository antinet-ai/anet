use std::borrow::Cow;

const BLOCK_START: &str = "{%";
const BLOCK_END: &str = "%}";
const VARIABLE_START: &str = "{{";
const VARIABLE_END: &str = "}}";
const COMMENT_START: &str = "{#";
const COMMENT_END: &str = "#}";

/// The training-only statement that opens a span of the assistant's own
/// tokens (the `return_assistant_tokens_mask` extension), and the block that
/// writes its contents unchanged in its place.
const GENERATION_OPEN: (&str, &str) = ("generation", "if true");
const GENERATION_CLOSE: (&str, &str) = ("endgeneration", "endif");

/// A statement tag whose whole body is one keyword, located in the template.
struct KeywordTag {
    keyword_start: usize,
    keyword_end: usize,
    tag_end: usize,
}

/// The template text the engine compiles: every `generation` and
/// `endgeneration` statement becomes `if true` and `endif` inside its own
/// delimiters, so the whitespace control the template asked for is kept and a
/// missing partner is the unmatched block the template library already refuses
/// (specs/0135). A template without the markers comes back unchanged.
pub(crate) fn prepare_template_text(template: &str) -> Cow<'_, str> {
    let replacements = find_generation_keywords(template);
    if replacements.is_empty() {
        return Cow::Borrowed(template);
    }
    let mut prepared = String::with_capacity(template.len() + replacements.len() * 2);
    let mut copied_up_to = 0;
    for (keyword_start, keyword_end, replacement) in replacements {
        prepared.push_str(&template[copied_up_to..keyword_start]);
        prepared.push_str(replacement);
        copied_up_to = keyword_end;
    }
    prepared.push_str(&template[copied_up_to..]);
    Cow::Owned(prepared)
}

/// Walks the template as the library's lexer does: template data, comments,
/// raw sections, output expressions and statements. Only a statement whose
/// whole body is a marker is reported, so the words inside strings,
/// expressions or other statements stay as written. Scanning stops at the
/// first construct that never ends; the library then refuses the template
/// with its own compile error.
fn find_generation_keywords(template: &str) -> Vec<(usize, usize, &'static str)> {
    let mut replacements = Vec::new();
    let mut position = 0;
    while let Some(offset) = template[position..].find('{') {
        let tag_start = position + offset;
        let rest = &template[tag_start..];
        let next_position = if rest.starts_with(COMMENT_START) {
            template[tag_start + COMMENT_START.len()..]
                .find(COMMENT_END)
                .map(|end| tag_start + COMMENT_START.len() + end + COMMENT_END.len())
        } else if rest.starts_with(VARIABLE_START) {
            find_expression_end(template, tag_start + VARIABLE_START.len(), VARIABLE_END)
        } else if rest.starts_with(BLOCK_START) {
            let body_start = tag_start + BLOCK_START.len();
            if let Some(raw_tag) = match_keyword_tag(template, body_start, "raw") {
                find_raw_section_end(template, raw_tag.tag_end)
            } else if let Some(tag) = match_keyword_tag(template, body_start, GENERATION_OPEN.0) {
                replacements.push((tag.keyword_start, tag.keyword_end, GENERATION_OPEN.1));
                Some(tag.tag_end)
            } else if let Some(tag) = match_keyword_tag(template, body_start, GENERATION_CLOSE.0) {
                replacements.push((tag.keyword_start, tag.keyword_end, GENERATION_CLOSE.1));
                Some(tag.tag_end)
            } else {
                find_expression_end(template, body_start, BLOCK_END)
            }
        } else {
            Some(tag_start + 1)
        };
        match next_position {
            Some(next) => position = next,
            None => break,
        }
    }
    replacements
}

/// Matches a statement whose body is only `keyword`, as the library matches
/// `raw`: an optional `-` or `+`, whitespace, the keyword, whitespace, an
/// optional `-` or `+`, then `%}`. `body_start` is just past `{%`.
fn match_keyword_tag(template: &str, body_start: usize, keyword: &str) -> Option<KeywordTag> {
    let bytes = template.as_bytes();
    let mut cursor = body_start;
    if matches!(bytes.get(cursor), Some(b'-' | b'+')) {
        cursor += 1;
    }
    cursor = skip_ascii_whitespace(bytes, cursor);
    if !template[cursor..].starts_with(keyword) {
        return None;
    }
    let keyword_start = cursor;
    let keyword_end = cursor + keyword.len();
    cursor = skip_ascii_whitespace(bytes, keyword_end);
    if matches!(bytes.get(cursor), Some(b'-' | b'+')) {
        cursor += 1;
    }
    if !template[cursor..].starts_with(BLOCK_END) {
        return None;
    }
    Some(KeywordTag {
        keyword_start,
        keyword_end,
        tag_end: cursor + BLOCK_END.len(),
    })
}

/// The end of a raw section: just past the first `endraw` statement, whose
/// inside the library never reads as template syntax.
fn find_raw_section_end(template: &str, contents_start: usize) -> Option<usize> {
    let mut position = contents_start;
    while let Some(offset) = template[position..].find(BLOCK_START) {
        let body_start = position + offset + BLOCK_START.len();
        if let Some(endraw_tag) = match_keyword_tag(template, body_start, "endraw") {
            return Some(endraw_tag.tag_end);
        }
        position = body_start;
    }
    None
}

/// The end of an output expression or a statement: just past the first
/// `end_delimiter` outside string literals and open brackets, as the
/// library's lexer finds it.
fn find_expression_end(template: &str, body_start: usize, end_delimiter: &str) -> Option<usize> {
    let bytes = template.as_bytes();
    let mut cursor = body_start;
    let mut bracket_depth: usize = 0;
    while cursor < bytes.len() {
        // The delimiter is looked for before the byte is read as a bracket,
        // as the lexer does, so `{{ {'a': 1}}}` ends at the last two braces.
        if bracket_depth == 0 && template[cursor..].starts_with(end_delimiter) {
            return Some(cursor + end_delimiter.len());
        }
        match bytes[cursor] {
            quote @ (b'"' | b'\'') => {
                cursor = find_string_end(bytes, cursor + 1, quote)?;
                continue;
            }
            b'(' | b'[' | b'{' => bracket_depth += 1,
            b')' | b']' | b'}' if bracket_depth > 0 => bracket_depth -= 1,
            _ => {}
        }
        cursor += 1;
    }
    None
}

/// Just past the closing quote of a string literal whose contents start at
/// `contents_start`; a backslash escapes the next byte.
fn find_string_end(bytes: &[u8], contents_start: usize, quote: u8) -> Option<usize> {
    let mut cursor = contents_start;
    while cursor < bytes.len() {
        match bytes[cursor] {
            b'\\' => cursor += 2,
            byte if byte == quote => return Some(cursor + 1),
            _ => cursor += 1,
        }
    }
    None
}

fn skip_ascii_whitespace(bytes: &[u8], mut cursor: usize) -> usize {
    while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
        cursor += 1;
    }
    cursor
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_template_without_markers_is_returned_unchanged() {
        let template = "{%- for message in messages -%}{{ message.content }}{%- endfor -%}";
        let prepared = prepare_template_text(template);
        assert!(matches!(prepared, Cow::Borrowed(_)));
        assert_eq!(prepared, template);
    }

    #[test]
    fn every_whitespace_control_form_keeps_its_own_markers() {
        let cases = [
            (
                "{%- generation -%}x{%- endgeneration -%}",
                "{%- if true -%}x{%- endif -%}",
            ),
            (
                "{% generation %}x{% endgeneration %}",
                "{% if true %}x{% endif %}",
            ),
            (
                "{%+ generation +%}x{%+ endgeneration +%}",
                "{%+ if true +%}x{%+ endif +%}",
            ),
            ("{%generation%}x{%endgeneration%}", "{%if true%}x{%endif%}"),
            (
                "{%-\n  generation\n-%}x{%- endgeneration %}",
                "{%-\n  if true\n-%}x{%- endif %}",
            ),
        ];
        for (template, expected) in cases {
            assert_eq!(prepare_template_text(template), expected, "{template:?}");
        }
    }

    #[test]
    fn the_words_elsewhere_stay_as_written() {
        let untouched = [
            "{{ \"{% generation %}\" }}",
            "{{ '{% endgeneration %}' }}",
            "{% set generation = 1 %}{{ generation }}",
            "{# {% generation %} #}",
            "{% raw %}{% generation %}{% endraw %}",
            "{%- raw -%}{% endgeneration %}{%- endraw -%}",
            "{% generations %}",
            "{% if x == \"%}{% generation %}\" %}{% endif %}",
            "{{ {'a': '}}{% generation %}'} }}",
            "{{ {'a': 1}}}{{ '{% generation %}' }}",
            "generation endgeneration",
        ];
        for template in untouched {
            assert_eq!(prepare_template_text(template), template, "{template:?}");
        }
    }

    #[test]
    fn a_marker_after_a_raw_section_is_still_prepared() {
        let template = "{% raw %}{% generation %}{% endraw %}{% generation %}x{% endgeneration %}";
        let expected = "{% raw %}{% generation %}{% endraw %}{% if true %}x{% endif %}";
        assert_eq!(prepare_template_text(template), expected);
    }

    #[test]
    fn an_unpaired_marker_is_still_replaced() {
        assert_eq!(prepare_template_text("{% generation %}x"), "{% if true %}x");
        assert_eq!(
            prepare_template_text("x{% endgeneration %}"),
            "x{% endif %}"
        );
    }

    #[test]
    fn scanning_stops_at_an_unterminated_construct() {
        let template = "{{ 'open {% generation %}";
        assert_eq!(prepare_template_text(template), template);
    }
}
