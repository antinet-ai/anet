//! A question and its answer as they cross to the process that measures and
//! back (specs/0191, MSR-8): one question on its input, one answer on its
//! output, and nothing else.

use std::io::{self, Read, Write};

use anet_gguf::HeaderFile;
use serde::{Deserialize, Serialize};

use super::{
    measure, ContextPair, MeasureError, MeasuredModel, Measurement, Question, WeightsPlace,
};

/// The largest description of a question, headers not counted.
const MOST_DESCRIPTION_BYTES: u32 = 1 << 20;
/// The largest headers of one question together. The largest that was seen
/// is 20 MB, nearly all of it the vocabulary.
pub const MOST_HEADER_BYTES: u64 = 256 << 20;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Description {
    model: ModelDescription,
    drafter: Option<ModelDescription>,
    contexts: Vec<ContextPair>,
    threads: u32,
}

/// A model whose headers follow the description in this order.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelDescription {
    place: WeightsPlace,
    files: Vec<FileDescription>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FileDescription {
    pub(super) header_bytes: u64,
    file_bytes: u64,
}

impl FileDescription {
    pub(super) fn of(file: &HeaderFile) -> Self {
        Self {
            header_bytes: file.bytes().len() as u64,
            file_bytes: file.file_bytes(),
        }
    }

    /// Reads the header this describes, which is the next on `input`.
    pub(super) fn read_header(&self, input: &mut impl Read) -> io::Result<HeaderFile> {
        let mut bytes = Vec::new();
        input.take(self.header_bytes).read_to_end(&mut bytes)?;
        if bytes.len() as u64 != self.header_bytes {
            return Err(invalid("a header is shorter than it was said to be"));
        }
        Ok(HeaderFile::new(bytes, self.file_bytes))
    }
}

impl ModelDescription {
    fn of(model: &MeasuredModel) -> Self {
        Self {
            place: model.place,
            files: model.files.iter().map(FileDescription::of).collect(),
        }
    }

    fn read_headers(&self, input: &mut impl Read) -> io::Result<MeasuredModel> {
        let files = self
            .files
            .iter()
            .map(|file| file.read_header(input))
            .collect::<io::Result<Vec<_>>>()?;
        Ok(MeasuredModel {
            files,
            place: self.place,
        })
    }
}

fn invalid(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

/// What [`write_question`] would write of the headers.
pub fn header_bytes(question: &Question) -> u64 {
    std::iter::once(&question.model)
        .chain(&question.drafter)
        .flat_map(|model| &model.files)
        .map(|file| file.bytes().len() as u64)
        .sum()
}

pub fn write_question(output: &mut impl Write, question: &Question) -> io::Result<()> {
    if header_bytes(question) > MOST_HEADER_BYTES {
        return Err(invalid("the headers are larger than any model's"));
    }
    let description = serde_json::to_vec(&Description {
        model: ModelDescription::of(&question.model),
        drafter: question.drafter.as_ref().map(ModelDescription::of),
        contexts: question.contexts.clone(),
        threads: question.threads,
    })?;
    let length = u32::try_from(description.len())
        .ok()
        .filter(|length| *length <= MOST_DESCRIPTION_BYTES)
        .ok_or_else(|| invalid("the question is too long"))?;
    output.write_all(&length.to_le_bytes())?;
    output.write_all(&description)?;
    for model in std::iter::once(&question.model).chain(&question.drafter) {
        for file in &model.files {
            output.write_all(file.bytes())?;
        }
    }
    output.flush()
}

pub fn read_question(input: &mut impl Read) -> io::Result<Question> {
    let mut length = [0; 4];
    input.read_exact(&mut length)?;
    let length = u32::from_le_bytes(length);
    if length > MOST_DESCRIPTION_BYTES {
        return Err(invalid("the question is too long"));
    }
    let mut description = vec![0; length as usize];
    input.read_exact(&mut description)?;
    let description: Description = serde_json::from_slice(&description)?;
    let headers = std::iter::once(&description.model)
        .chain(&description.drafter)
        .flat_map(|model| &model.files)
        .try_fold(0u64, |total, file| total.checked_add(file.header_bytes));
    if headers.is_none_or(|total| total > MOST_HEADER_BYTES) {
        return Err(invalid("the headers are larger than any model's"));
    }
    Ok(Question {
        model: description.model.read_headers(input)?,
        drafter: description
            .drafter
            .as_ref()
            .map(|drafter| drafter.read_headers(input))
            .transpose()?,
        contexts: description.contexts,
        threads: description.threads,
    })
}

/// Measures `question` here and writes the answer.
pub fn write_answer(output: &mut impl Write, question: &Question) -> io::Result<()> {
    let answer = measure(question);
    serde_json::to_writer(&mut *output, &answer)?;
    output.flush()
}

pub fn read_answer(answer: &[u8]) -> Result<Measurement, MeasureError> {
    serde_json::from_slice::<Result<Measurement, MeasureError>>(answer)
        .map_err(|error| MeasureError::Ended(error.to_string()))?
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::*;
    use crate::llm::FlashAttention;
    use crate::memory::ContextLayout;
    use crate::small_models::headers;

    fn question(contexts: Vec<ContextPair>) -> Question {
        let header = headers().dense;
        let model = MeasuredModel {
            files: header.files,
            place: WeightsPlace::Cpu { repack: true },
        };
        Question {
            drafter: Some(model.clone()),
            model,
            contexts,
            threads: 2,
        }
    }

    fn chat() -> ContextPair {
        ContextPair::alone(ContextLayout::chat(
            1_024,
            NonZeroU32::MIN,
            FlashAttention::On,
        ))
    }

    #[test]
    fn a_question_and_its_answer_cross_unchanged() {
        let asked = question(vec![chat()]);
        let mut sent = Vec::new();
        write_question(&mut sent, &asked).unwrap();
        assert_eq!(read_question(&mut sent.as_slice()).unwrap(), asked);
        let mut answered = Vec::new();
        write_answer(&mut answered, &read_question(&mut sent.as_slice()).unwrap()).unwrap();
        assert_eq!(read_answer(&answered), measure(&asked));
        assert!(read_answer(&answered).is_ok());
    }

    #[test]
    fn a_refusal_crosses_as_one() {
        let mut sent = Vec::new();
        write_question(&mut sent, &question(Vec::new())).unwrap();
        let mut answered = Vec::new();
        write_answer(&mut answered, &read_question(&mut sent.as_slice()).unwrap()).unwrap();
        assert_eq!(read_answer(&answered), Err(MeasureError::NoContext));
    }

    #[test]
    fn a_question_cut_short_or_too_large_is_refused() {
        let mut sent = Vec::new();
        write_question(&mut sent, &question(vec![chat()])).unwrap();
        assert!(read_question(&mut &sent[..sent.len() - 1]).is_err());
        assert!(read_question(&mut &sent[..3]).is_err());
        assert!(read_question(&mut u32::MAX.to_le_bytes().as_slice()).is_err());
    }
}
