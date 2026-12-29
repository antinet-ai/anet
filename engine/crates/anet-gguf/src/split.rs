//! Models published in several GGUF files (specs/0154). The first part holds
//! the model's metadata and `split.count`; every part holds `split.no`, its
//! position from 0, and its own tensors.

use crate::{GgufHeader, MetadataValue};

pub const SPLIT_NO_KEY: &str = "split.no";
pub const SPLIT_COUNT_KEY: &str = "split.count";
pub const SPLIT_TENSORS_COUNT_KEY: &str = "split.tensors.count";

/// Why a list of files is not one split model's parts in order.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SplitError {
    #[error("No files were given")]
    NoFiles,
    #[error("{key} in part {position} is a {found}, not the {expected} GGUF writers store")]
    WrongKeyType {
        key: &'static str,
        position: usize,
        expected: &'static str,
        found: &'static str,
    },
    #[error("The first file given is part {part} of a split model; give its first part")]
    NotTheFirstPart { part: u32 },
    #[error("The model is in one file, so {given} files cannot be its parts")]
    NotSplit { given: usize },
    #[error("The model is in {expected} parts, but {given} files were given")]
    PartCount { expected: u32, given: usize },
    #[error("File {position} of the parts has no {SPLIT_NO_KEY}, so it is not a split part")]
    NotAPart { position: usize },
    #[error("File {position} of the parts is split part {found}")]
    OutOfOrder { position: usize, found: u32 },
    #[error(
        "File {position} says its model is in {found} parts, but the first part says {expected}"
    )]
    OtherSplitSet {
        position: usize,
        expected: u32,
        found: u32,
    },
    #[error(
        "The first part does not say how many tensors the parts hold ({SPLIT_TENSORS_COUNT_KEY})"
    )]
    NoTensorCount,
    #[error("The parts hold {found} tensors, but the first part says {expected}")]
    TensorCount { expected: u64, found: u64 },
    #[error("Tensor {0:?} is in more than one part")]
    DuplicateTensor(String),
}

/// How many parts the model of `header` is in: 1 for a file with no
/// `split.count`.
pub fn split_count(header: &GgufHeader) -> Result<u32, SplitError> {
    match header.get(SPLIT_COUNT_KEY) {
        None => Ok(1),
        Some(MetadataValue::U16(count)) => Ok(u32::from(*count)),
        Some(other) => Err(SplitError::WrongKeyType {
            key: SPLIT_COUNT_KEY,
            position: 1,
            expected: "u16",
            found: other.type_name(),
        }),
    }
}

fn split_no(header: &GgufHeader, position: usize) -> Result<Option<u32>, SplitError> {
    match header.get(SPLIT_NO_KEY) {
        None => Ok(None),
        Some(MetadataValue::U16(part)) => Ok(Some(u32::from(*part))),
        Some(other) => Err(SplitError::WrongKeyType {
            key: SPLIT_NO_KEY,
            position,
            expected: "u16",
            found: other.type_name(),
        }),
    }
}

/// Checks that `headers` are one model's parts in order, as the runtime's
/// loader will (specs/0154, SPL-1, SPL-7), and merges them: the first
/// part's metadata with every part's tensors. A model in one file is a list
/// of one and comes back as it is. The merged tensors' offsets are each from
/// the start of their own part's data section, so they say nothing about
/// where a tensor lies; the sizes and names are what an estimate reads.
pub fn merge_split_parts(mut headers: Vec<GgufHeader>) -> Result<GgufHeader, SplitError> {
    if headers.is_empty() {
        return Err(SplitError::NoFiles);
    }
    let expected = split_count(&headers[0])?;
    if expected <= 1 {
        if headers.len() != 1 {
            return Err(SplitError::NotSplit {
                given: headers.len(),
            });
        }
        return Ok(headers.remove(0));
    }
    if let Some(part) = split_no(&headers[0], 1)?
        && part != 0
    {
        return Err(SplitError::NotTheFirstPart { part: part + 1 });
    }
    if headers.len() != expected as usize {
        return Err(SplitError::PartCount {
            expected,
            given: headers.len(),
        });
    }
    for (index, header) in headers.iter().enumerate() {
        let position = index + 1;
        let part = split_no(header, position)?.ok_or(SplitError::NotAPart { position })?;
        if part as usize != index {
            return Err(SplitError::OutOfOrder {
                position,
                found: part + 1,
            });
        }
        if index > 0
            && let Some(MetadataValue::U16(count)) = header.get(SPLIT_COUNT_KEY)
            && u32::from(*count) != expected
        {
            return Err(SplitError::OtherSplitSet {
                position,
                expected,
                found: u32::from(*count),
            });
        }
    }
    let tensor_count = match headers[0].get(SPLIT_TENSORS_COUNT_KEY) {
        Some(MetadataValue::I32(count)) if *count >= 0 => *count as u64,
        Some(MetadataValue::I32(_)) | None => return Err(SplitError::NoTensorCount),
        Some(other) => {
            return Err(SplitError::WrongKeyType {
                key: SPLIT_TENSORS_COUNT_KEY,
                position: 1,
                expected: "i32",
                found: other.type_name(),
            });
        }
    };
    let mut merged = headers.remove(0);
    let mut names = merged
        .tensors
        .iter()
        .map(|tensor| tensor.name.clone())
        .collect::<std::collections::BTreeSet<_>>();
    for part in headers {
        for tensor in &part.tensors {
            if !names.insert(tensor.name.clone()) {
                return Err(SplitError::DuplicateTensor(tensor.name.clone()));
            }
        }
        merged.data_size += part.data_size;
        merged.tensors.extend(part.tensors);
        merged.files.extend(part.files);
    }
    let found = merged.tensors.len() as u64;
    if found != tensor_count {
        return Err(SplitError::TensorCount {
            expected: tensor_count,
            found,
        });
    }
    Ok(merged)
}

/// A split part's file name, `<prefix>-NNNNN-of-MMMMM.gguf`, as published
/// split models are named.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitPartName<'name> {
    pub prefix: &'name str,
    /// From 1.
    pub part: u32,
    pub count: u32,
}

impl SplitPartName<'_> {
    /// The name of part `part` of the same set.
    pub fn sibling(&self, part: u32) -> String {
        format!("{}-{part:05}-of-{:05}.gguf", self.prefix, self.count)
    }
}

/// Reads a split part's file name; `None` for any other name.
pub fn split_part_name(name: &str) -> Option<SplitPartName<'_>> {
    let stem = name.strip_suffix(".gguf")?;
    let (head, count) = stem.rsplit_once("-of-")?;
    let (prefix, part) = head.rsplit_once('-')?;
    let five_digits =
        |text: &str| text.len() == 5 && text.bytes().all(|byte| byte.is_ascii_digit());
    if prefix.is_empty() || !five_digits(part) || !five_digits(count) {
        return None;
    }
    let part = part.parse::<u32>().ok()?;
    let count = count.parse::<u32>().ok()?;
    if part == 0 || count < 2 || part > count {
        return None;
    }
    Some(SplitPartName {
        prefix,
        part,
        count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TensorInfo;
    use crate::types::TensorType;
    use std::collections::BTreeMap;

    fn part(part: u16, count: u16, tensors: &[&str]) -> GgufHeader {
        let mut metadata = BTreeMap::new();
        metadata.insert(SPLIT_NO_KEY.to_string(), MetadataValue::U16(part));
        metadata.insert(SPLIT_COUNT_KEY.to_string(), MetadataValue::U16(count));
        if part == 0 {
            metadata.insert(SPLIT_TENSORS_COUNT_KEY.to_string(), MetadataValue::I32(6));
        }
        GgufHeader {
            version: 3,
            alignment: 32,
            metadata,
            tensors: tensors
                .iter()
                .map(|name| TensorInfo {
                    name: name.to_string(),
                    dims: vec![4],
                    anet_type: TensorType::F32,
                    offset: 0,
                    bytes: 16,
                })
                .collect(),
            data_offset: 64,
            data_size: 16 * tensors.len() as u64,
            files: Vec::new(),
        }
    }

    fn three_parts() -> Vec<GgufHeader> {
        vec![
            part(0, 3, &["a", "b"]),
            part(1, 3, &["c", "d"]),
            part(2, 3, &["e", "f"]),
        ]
    }

    #[test]
    fn the_parts_in_order_merge_into_one_model() {
        let merged = merge_split_parts(three_parts()).unwrap();
        let names = merged
            .tensors
            .iter()
            .map(|tensor| tensor.name.as_str())
            .collect::<Vec<_>>();
        assert_eq!(names, vec!["a", "b", "c", "d", "e", "f"]);
        assert_eq!(merged.data_size, 96);
    }

    #[test]
    fn a_one_file_model_is_its_own_list() {
        let mut whole = part(0, 1, &["a"]);
        whole.metadata.clear();
        assert_eq!(merge_split_parts(vec![whole.clone()]).unwrap(), whole);
        assert_eq!(
            merge_split_parts(vec![whole.clone(), whole]).unwrap_err(),
            SplitError::NotSplit { given: 2 }
        );
        assert_eq!(
            merge_split_parts(Vec::new()).unwrap_err(),
            SplitError::NoFiles
        );
    }

    #[test]
    fn every_wrong_list_is_refused_naming_why() {
        let mut parts = three_parts();
        parts.swap(1, 2);
        assert_eq!(
            merge_split_parts(parts).unwrap_err(),
            SplitError::OutOfOrder {
                position: 2,
                found: 3
            }
        );

        let mut parts = three_parts();
        parts.pop();
        assert_eq!(
            merge_split_parts(parts).unwrap_err(),
            SplitError::PartCount {
                expected: 3,
                given: 2
            }
        );

        let mut parts = three_parts();
        parts.swap(0, 1);
        assert_eq!(
            merge_split_parts(parts).unwrap_err(),
            SplitError::NotTheFirstPart { part: 2 }
        );

        let mut parts = three_parts();
        parts[2] = part(2, 4, &["e", "f"]);
        assert_eq!(
            merge_split_parts(parts).unwrap_err(),
            SplitError::OtherSplitSet {
                position: 3,
                expected: 3,
                found: 4
            }
        );

        let mut parts = three_parts();
        parts[1].metadata.remove(SPLIT_NO_KEY);
        assert_eq!(
            merge_split_parts(parts).unwrap_err(),
            SplitError::NotAPart { position: 2 }
        );

        let mut parts = three_parts();
        parts[2] = part(2, 3, &["e", "a"]);
        assert_eq!(
            merge_split_parts(parts).unwrap_err(),
            SplitError::DuplicateTensor("a".to_string())
        );

        let mut parts = three_parts();
        parts[2] = part(2, 3, &["e"]);
        assert_eq!(
            merge_split_parts(parts).unwrap_err(),
            SplitError::TensorCount {
                expected: 6,
                found: 5
            }
        );

        let mut parts = three_parts();
        parts[0].metadata.remove(SPLIT_TENSORS_COUNT_KEY);
        assert_eq!(
            merge_split_parts(parts).unwrap_err(),
            SplitError::NoTensorCount
        );

        let mut parts = three_parts();
        parts[0]
            .metadata
            .insert(SPLIT_COUNT_KEY.to_string(), MetadataValue::U32(3));
        assert!(matches!(
            merge_split_parts(parts).unwrap_err(),
            SplitError::WrongKeyType {
                key: SPLIT_COUNT_KEY,
                ..
            }
        ));
    }

    #[test]
    fn split_part_names_are_read_and_others_are_not() {
        let name = split_part_name("Qwen3-30B-Q4_K_M-00002-of-00003.gguf").unwrap();
        assert_eq!(
            name,
            SplitPartName {
                prefix: "Qwen3-30B-Q4_K_M",
                part: 2,
                count: 3
            }
        );
        assert_eq!(name.sibling(1), "Qwen3-30B-Q4_K_M-00001-of-00003.gguf");
        for other in [
            "model.gguf",
            "model-00001-of-00001.gguf",
            "model-00000-of-00003.gguf",
            "model-00004-of-00003.gguf",
            "model-1-of-3.gguf",
            "-00001-of-00003.gguf",
            "model-00001-of-00003.bin",
        ] {
            assert_eq!(split_part_name(other), None, "{other}");
        }
    }
}
