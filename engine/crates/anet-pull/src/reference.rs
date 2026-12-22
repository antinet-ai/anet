use crate::PullError;

/// What a person typed after `anet pull`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelReference {
    /// `qwen3` or `qwen3:4b`, resolved through the signed catalog.
    Catalog { name: String, tag: Option<String> },
    /// `hf.co/<owner>/<repository>[:<quantisation>]`.
    Hub {
        repository: String,
        quantisation: Option<String>,
    },
}

const HUB_PREFIXES: [&str; 4] = [
    "https://huggingface.co/",
    "https://hf.co/",
    "huggingface.co/",
    "hf.co/",
];

impl ModelReference {
    pub fn parse(text: &str) -> Result<Self, PullError> {
        let text = text.trim();
        if let Some(rest) = HUB_PREFIXES
            .iter()
            .find_map(|prefix| text.strip_prefix(prefix))
        {
            return parse_hub(rest);
        }
        if text.contains('/') {
            return Err(PullError::Reference(format!(
                "{text:?} is neither a catalog name such as qwen3:4b nor hf.co/<owner>/<repository>"
            )));
        }
        let (name, tag) = split_tag(text);
        if !is_catalog_word(name) {
            return Err(PullError::Reference(format!(
                "{name:?} is not a model name; names use a to z, 0 to 9, '.', '-' and '_'"
            )));
        }
        if let Some(tag) = tag
            && !is_catalog_word(tag)
        {
            return Err(PullError::Reference(format!(
                "{tag:?} is not a tag; tags use a to z, 0 to 9, '.', '-' and '_'"
            )));
        }
        Ok(Self::Catalog {
            name: name.to_string(),
            tag: tag.map(str::to_string),
        })
    }
}

fn parse_hub(rest: &str) -> Result<ModelReference, PullError> {
    let (repository, quantisation) = split_tag(rest);
    let mut parts = repository.split('/');
    let (Some(owner), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(PullError::Reference(format!(
            "{repository:?} is not <owner>/<repository>"
        )));
    };
    for part in [owner, name] {
        if !is_hub_word(part) {
            return Err(PullError::Reference(format!(
                "{part:?} in {repository:?} holds a character a repository name cannot have"
            )));
        }
    }
    if let Some(quantisation) = quantisation
        && !is_hub_word(quantisation)
    {
        return Err(PullError::Reference(format!(
            "{quantisation:?} is not a quantisation name such as Q4_K_M"
        )));
    }
    Ok(ModelReference::Hub {
        repository: repository.to_string(),
        quantisation: quantisation.map(str::to_string),
    })
}

fn split_tag(text: &str) -> (&str, Option<&str>) {
    match text.split_once(':') {
        Some((name, tag)) => (name, Some(tag)),
        None => (text, None),
    }
}

pub(crate) fn is_catalog_word(word: &str) -> bool {
    !word.is_empty()
        && word.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"._-".contains(&byte)
        })
}

/// The characters the hub allows in an owner, repository or file name; any
/// other character, a slash or a percent sign above all, would change the
/// URL the name is put into.
pub(crate) fn is_hub_word(word: &str) -> bool {
    !word.is_empty()
        && !word.starts_with('.')
        && word
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_names_and_tags_parse() {
        assert_eq!(
            ModelReference::parse("qwen3:4b").unwrap(),
            ModelReference::Catalog {
                name: "qwen3".to_string(),
                tag: Some("4b".to_string())
            }
        );
        assert_eq!(
            ModelReference::parse("gpt-oss").unwrap(),
            ModelReference::Catalog {
                name: "gpt-oss".to_string(),
                tag: None
            }
        );
    }

    #[test]
    fn hub_references_parse_in_every_spelling() {
        let expected = ModelReference::Hub {
            repository: "LiquidAI/LFM2-8B-A1B-GGUF".to_string(),
            quantisation: Some("Q4_K_M".to_string()),
        };
        for text in [
            "hf.co/LiquidAI/LFM2-8B-A1B-GGUF:Q4_K_M",
            "huggingface.co/LiquidAI/LFM2-8B-A1B-GGUF:Q4_K_M",
            "https://huggingface.co/LiquidAI/LFM2-8B-A1B-GGUF:Q4_K_M",
        ] {
            assert_eq!(ModelReference::parse(text).unwrap(), expected, "{text}");
        }
    }

    #[test]
    fn names_that_would_change_a_url_are_refused() {
        for text in [
            "hf.co/owner/repo/extra",
            "hf.co/owner",
            "hf.co/owner/re%2fpo",
            "hf.co/../repo",
            "hf.co/owner/repo:Q4?x=1",
            "Qwen3",
            "qwen3:4B",
            "owner/repo",
            "",
        ] {
            assert!(
                ModelReference::parse(text).is_err(),
                "{text:?} was accepted"
            );
        }
    }
}
