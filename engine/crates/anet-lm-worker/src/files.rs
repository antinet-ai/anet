//! Which of a bundle's files the Intel runtime reads (specs/0100 ILM-5, specs/0108 INP-8): the
//! model's IR and weights named by the entry, the tokenizer and detokenizer the converter writes,
//! the stop tokens of the generation configuration, when the bundle holds one, and on the NPU the
//! blob compiled on the build machine with its provenance.

pub const TOKENIZER_MODEL: &str = "openvino_tokenizer.xml";
pub const TOKENIZER_WEIGHTS: &str = "openvino_tokenizer.bin";
pub const DETOKENIZER_MODEL: &str = "openvino_detokenizer.xml";
pub const DETOKENIZER_WEIGHTS: &str = "openvino_detokenizer.bin";
pub const GENERATION_CONFIGURATION: &str = "generation_config.json";
pub const NPU_BLOB: &str = "npu_model.blob";
pub const NPU_PROVENANCE: &str = "npu_model.json";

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
    /// The NPU blob and its provenance, selected only for the NPU.
    pub npu: Option<NpuFiles>,
}

/// The positions of the NPU blob and its provenance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NpuFiles {
    pub blob: usize,
    pub provenance: usize,
}

/// The files of a bundle whose entry is `entry`, or the first one it lacks; `for_npu` also asks
/// for the NPU blob and its provenance.
pub fn select(entry: &str, names: &[String], for_npu: bool) -> Result<Selected, String> {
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
        npu: if for_npu {
            Some(NpuFiles {
                blob: position(NPU_BLOB).map_err(|reason| {
                    format!("{reason} on the NPU; it is compiled on the build machine by anet-convert-lm --npu-platform")
                })?,
                provenance: position(NPU_PROVENANCE)?,
            })
        } else {
            None
        },
    })
}

/// What the build machine recorded of an NPU blob (specs/0108 INP-7): the NPU platform and the
/// driver version it was compiled for.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
pub struct NpuProvenance {
    pub platform: String,
    pub driver_version: u32,
    pub openvino_version: String,
    pub max_prompt_len: u32,
    pub blob_sha256: String,
}

pub fn npu_provenance(bytes: &[u8]) -> Result<NpuProvenance, String> {
    let provenance: NpuProvenance = serde_json::from_slice(bytes).map_err(|error| {
        format!("{NPU_PROVENANCE} does not name the platform, driver, OpenVINO version, max_prompt_len, and blob_sha256: {error}")
    })?;
    if provenance.platform.trim().is_empty() {
        return Err(format!("{NPU_PROVENANCE} has an empty platform"));
    }
    if provenance.openvino_version.trim().is_empty() {
        return Err(format!("{NPU_PROVENANCE} has an empty openvino_version"));
    }
    if provenance.max_prompt_len == 0 {
        return Err(format!(
            "{NPU_PROVENANCE} max_prompt_len must be greater than 0"
        ));
    }
    if provenance.blob_sha256.len() != 64
        || !provenance
            .blob_sha256
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(format!(
            "{NPU_PROVENANCE} blob_sha256 must be 64 hexadecimal characters"
        ));
    }
    Ok(provenance)
}

/// specs/0108 INP-8: a blob runs only on the driver it was compiled for.
pub fn check_npu_driver(
    provenance: &NpuProvenance,
    site_driver_version: u32,
) -> Result<(), String> {
    if provenance.driver_version == site_driver_version {
        return Ok(());
    }
    Err(format!(
        "{NPU_BLOB} was compiled for NPU driver version {} ({}), and this machine's NPU driver is version {site_driver_version}; compile the model again for this driver",
        provenance.driver_version, provenance.platform
    ))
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
            select("qwen3.xml", &bundle, false).unwrap(),
            Selected {
                model: 1,
                weights: 2,
                tokenizer_model: 3,
                tokenizer_weights: 4,
                detokenizer_model: 5,
                detokenizer_weights: 6,
                generation_configuration: Some(7),
                npu: None,
            }
        );
    }

    #[test]
    fn the_npu_needs_its_blob_and_provenance() {
        let mut bundle = names(&[
            "qwen3.xml",
            "qwen3.bin",
            TOKENIZER_MODEL,
            TOKENIZER_WEIGHTS,
            DETOKENIZER_MODEL,
            DETOKENIZER_WEIGHTS,
        ]);
        let error = select("qwen3.xml", &bundle, true).unwrap_err();
        assert!(
            error.contains(NPU_BLOB) && error.contains("--npu-platform"),
            "{error}"
        );
        bundle.push(NPU_BLOB.to_string());
        let error = select("qwen3.xml", &bundle, true).unwrap_err();
        assert!(error.contains(NPU_PROVENANCE), "{error}");
        bundle.push(NPU_PROVENANCE.to_string());
        assert_eq!(
            select("qwen3.xml", &bundle, true).unwrap().npu,
            Some(NpuFiles {
                blob: 6,
                provenance: 7
            })
        );
    }

    #[test]
    fn a_blob_for_another_driver_is_refused_naming_both() {
        let provenance = npu_provenance(
            br#"{"platform":"NPU4000","driver_version":1688,"openvino_version":"2026.4.1","compiler_version":7,"max_prompt_len":1024,"min_response_len":128,"blob_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}"#,
        )
        .unwrap();
        assert_eq!(provenance.driver_version, 1688);
        check_npu_driver(&provenance, 1688).unwrap();
        let error = check_npu_driver(&provenance, 1712).unwrap_err();
        assert!(error.contains("1688") && error.contains("1712"), "{error}");
        assert!(npu_provenance(br#"{"platform":"NPU4000"}"#).is_err());
        assert!(npu_provenance(
            br#"{"platform":"","driver_version":1688,"openvino_version":"2026.4.1","max_prompt_len":1024,"blob_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}"#,
        ).is_err());
        assert!(npu_provenance(
            br#"{"platform":"NPU4000","driver_version":1688,"openvino_version":"","max_prompt_len":1024,"blob_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}"#,
        ).is_err());
        assert!(npu_provenance(
            br#"{"platform":"NPU4000","driver_version":1688,"openvino_version":"2026.4.1","max_prompt_len":0,"blob_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}"#,
        ).is_err());
        assert!(npu_provenance(
            br#"{"platform":"NPU4000","driver_version":1688,"openvino_version":"2026.4.1","max_prompt_len":1024,"blob_sha256":"00"}"#,
        ).is_err());
    }

    #[test]
    fn a_missing_file_is_named() {
        let bundle = names(&["qwen3.xml", "qwen3.bin", TOKENIZER_MODEL, TOKENIZER_WEIGHTS]);
        let error = select("qwen3.xml", &bundle, false).unwrap_err();
        assert!(error.contains(DETOKENIZER_MODEL), "{error}");
        let error = select("qwen3.gguf", &bundle, false).unwrap_err();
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
