//! Which of a bundle's files the runtime reads (specs/0100 ILM-5): the model's IR and weights named
//! by the entry, the tokenizer and detokenizer the converter writes, and the stop tokens of the
//! generation configuration, when the bundle holds one.

pub const TOKENIZER_MODEL: &str = "openvino_tokenizer.xml";
pub const TOKENIZER_WEIGHTS: &str = "openvino_tokenizer.bin";
pub const DETOKENIZER_MODEL: &str = "openvino_detokenizer.xml";
pub const DETOKENIZER_WEIGHTS: &str = "openvino_detokenizer.bin";
pub const GENERATION_CONFIGURATION: &str = "generation_config.json";

/// The position in the handed files of each file the runtime reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Selected {
    pub model: usize,
    pub weights: usize,
    pub tokenizer_model: usize,
    pub tokenizer_weights: usize,
    pub detokenizer_model: usize,
    pub detokenizer_weights: usize,
    pub generation_configuration: Option<usize>,
}

/// The files of a bundle whose entry is `entry`, or the first one it lacks.
pub fn select(entry: &str, names: &[String]) -> Result<Selected, String> {
    let stem = entry
        .strip_suffix(".xml")
        .ok_or_else(|| format!("the entry {entry} is not OpenVINO IR (.xml)"))?;
    let weights = format!("{stem}.bin");
    let position = |name: &str| {
        names
            .iter()
            .position(|candidate| candidate == name)
            .ok_or_else(|| format!("the bundle holds no {name}, which the model needs"))
    };
    Ok(Selected {
        model: position(entry)?,
        weights: position(&weights)?,
        tokenizer_model: position(TOKENIZER_MODEL)?,
        tokenizer_weights: position(TOKENIZER_WEIGHTS)?,
        detokenizer_model: position(DETOKENIZER_MODEL)?,
        detokenizer_weights: position(DETOKENIZER_WEIGHTS)?,
        generation_configuration: names
            .iter()
            .position(|candidate| candidate == GENERATION_CONFIGURATION),
    })
}

/// The tokens that end an answer, from a generation configuration's `eos_token_id`, which is one
/// number or a list of them.
pub fn stop_tokens(configuration: &[u8]) -> Result<Vec<i64>, String> {
    let value: serde_json::Value = serde_json::from_slice(configuration)
        .map_err(|error| format!("{GENERATION_CONFIGURATION} is not JSON: {error}"))?;
    match value.get("eos_token_id") {
        None | Some(serde_json::Value::Null) => Ok(Vec::new()),
        Some(serde_json::Value::Number(number)) => Ok(vec![number.as_i64().ok_or_else(|| {
            format!("{GENERATION_CONFIGURATION} names eos_token_id {number}, not a token")
        })?]),
        Some(serde_json::Value::Array(numbers)) => numbers
            .iter()
            .map(|number| {
                number.as_i64().ok_or_else(|| {
                    format!("{GENERATION_CONFIGURATION} names eos_token_id {number}, not a token")
                })
            })
            .collect(),
        Some(other) => Err(format!(
            "{GENERATION_CONFIGURATION} names eos_token_id {other}, not a token"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|name| name.to_string()).collect()
    }

    #[test]
    fn a_whole_bundle_is_selected() {
        let bundle = names(&[
            "config.json",
            "qwen3.xml",
            "qwen3.bin",
            TOKENIZER_MODEL,
            TOKENIZER_WEIGHTS,
            DETOKENIZER_MODEL,
            DETOKENIZER_WEIGHTS,
            GENERATION_CONFIGURATION,
        ]);
        assert_eq!(
            select("qwen3.xml", &bundle).unwrap(),
            Selected {
                model: 1,
                weights: 2,
                tokenizer_model: 3,
                tokenizer_weights: 4,
                detokenizer_model: 5,
                detokenizer_weights: 6,
                generation_configuration: Some(7),
            }
        );
    }

    #[test]
    fn a_missing_file_is_named() {
        let bundle = names(&["qwen3.xml", "qwen3.bin", TOKENIZER_MODEL, TOKENIZER_WEIGHTS]);
        let error = select("qwen3.xml", &bundle).unwrap_err();
        assert!(error.contains(DETOKENIZER_MODEL), "{error}");
        let error = select("qwen3.gguf", &bundle).unwrap_err();
        assert!(error.contains("not OpenVINO IR"), "{error}");
    }

    #[test]
    fn stop_tokens_are_one_number_or_a_list() {
        assert_eq!(stop_tokens(br#"{"eos_token_id": 7}"#).unwrap(), [7]);
        assert_eq!(
            stop_tokens(br#"{"eos_token_id": [151645, 151643]}"#).unwrap(),
            [151645, 151643]
        );
        assert!(stop_tokens(br#"{}"#).unwrap().is_empty());
        assert!(stop_tokens(br#"{"eos_token_id": "x"}"#).is_err());
        assert!(stop_tokens(b"not json").is_err());
    }
}
