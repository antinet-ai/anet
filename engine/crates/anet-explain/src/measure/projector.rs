//! A projector set up by the runtime from the start of its file beside its
//! model's, with no weights of either (specs/0203, PRJ-1). The runtime
//! checks the settings, the tensors and the graphs as it does at a load,
//! and says what the projector would take.

use std::io::{self, Read, Write};

use anet_gguf::HeaderFile;
use anet_lm::model::params::LmModelParams;
use anet_lm::model::{LmModel, ModelHeader};
use anet_lm::mtmd::MtmdContextParams;
use anet_lm::mtmd_header::set_up_from_header;
use serde::{Deserialize, Serialize};

use super::wire::{FileDescription, MOST_HEADER_BYTES};
use crate::llm::LM_BACKEND;

/// The largest description of a question, headers not counted.
const MOST_DESCRIPTION_BYTES: u32 = 1 << 20;

/// A projector and the model it is to open beside, each by the start of its
/// files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectorQuestion {
    /// One per split part in order. None asks of the projector by itself:
    /// the runtime then does not judge whether its width, its position
    /// code and the tokens it looks up are a model's, so a service always
    /// names the model.
    pub model: Vec<HeaderFile>,
    pub projector: HeaderFile,
    /// The threads the projector would compute with.
    pub threads: u32,
}

/// What the runtime says a projector takes on the processor once it is
/// loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectorMemory {
    /// The buffer of its weights.
    pub weights: u64,
    /// The largest of the graphs its warm-up plans.
    pub compute: u64,
    pub output: u64,
}

impl ProjectorMemory {
    pub fn total(&self) -> u64 {
        self.weights
            .saturating_add(self.compute)
            .saturating_add(self.output)
    }
}

/// Why the runtime set no projector up.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub enum ProjectorRefusal {
    /// In the runtime's own words.
    #[error("the runtime refused the projector: {0}")]
    Projector(String),
    /// The model's own measurement says why.
    #[error("the runtime could not set the projector's model up from its header")]
    Model,
}

/// How the engine opens a projector: on the processor, with the runtime's
/// own settings for everything else. A set-up from a header and a load use
/// the same, so that the one tells what the other will do.
pub fn projector_parameters(threads: i32) -> MtmdContextParams {
    MtmdContextParams {
        use_gpu: false,
        print_timings: false,
        n_threads: threads,
        ..MtmdContextParams::default()
    }
}

/// Sets the projector up in this process. A header the runtime does not
/// survive ends it, so a service asks a process of its own (PRJ-2).
pub fn set_up_projector(question: &ProjectorQuestion) -> Result<ProjectorMemory, ProjectorRefusal> {
    let model = if question.model.is_empty() {
        None
    } else {
        Some(model_without_weights(&question.model)?)
    };
    let threads = i32::try_from(question.threads).unwrap_or(i32::MAX);
    let header = ModelHeader {
        bytes: question.projector.bytes(),
        file_bytes: question.projector.file_bytes(),
    };
    set_up_from_header(header, model.as_ref(), &projector_parameters(threads))
        .map(|memory| ProjectorMemory {
            weights: memory.weights_bytes,
            compute: memory.compute_bytes,
            output: memory.output_bytes,
        })
        .map_err(|refused| ProjectorRefusal::Projector(one_line(&refused.0)))
}

/// The model on the processor, whatever device its weights will lie on: the
/// projector reads its width, its vocabulary and its settings, and none of
/// its buffers.
fn model_without_weights(files: &[HeaderFile]) -> Result<LmModel, ProjectorRefusal> {
    let headers: Vec<ModelHeader<'_>> = files
        .iter()
        .map(|file| ModelHeader {
            bytes: file.bytes(),
            file_bytes: file.file_bytes(),
        })
        .collect();
    let parameters = LmModelParams::default()
        .with_no_alloc(true)
        .with_devices(&[])
        .map_err(|_| ProjectorRefusal::Model)?
        .with_n_gpu_layers(0);
    LmModel::load_from_headers(&LM_BACKEND, &headers, &parameters)
        .map_err(|_| ProjectorRefusal::Model)
}

/// The runtime's reason without the function that gave it and on one line.
fn one_line(reason: &str) -> String {
    let said = reason
        .split_once(": ")
        .filter(|(function, _)| !function.contains(' '))
        .map_or(reason, |(_, said)| said);
    said.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Description {
    model: Vec<FileDescription>,
    projector: FileDescription,
    threads: u32,
}

fn invalid(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

/// What [`write_projector_question`] would write of the headers.
pub fn header_bytes(question: &ProjectorQuestion) -> u64 {
    question
        .model
        .iter()
        .chain(std::iter::once(&question.projector))
        .map(|file| file.bytes().len() as u64)
        .sum()
}

/// A question as it crosses to the process that measures: its description,
/// then the model's headers in order, then the projector's.
pub fn write_projector_question(
    output: &mut impl Write,
    question: &ProjectorQuestion,
) -> io::Result<()> {
    if header_bytes(question) > MOST_HEADER_BYTES {
        return Err(invalid("the headers are larger than any model's"));
    }
    let description = serde_json::to_vec(&Description {
        model: question.model.iter().map(FileDescription::of).collect(),
        projector: FileDescription::of(&question.projector),
        threads: question.threads,
    })?;
    let length = u32::try_from(description.len())
        .ok()
        .filter(|length| *length <= MOST_DESCRIPTION_BYTES)
        .ok_or_else(|| invalid("the question is too long"))?;
    output.write_all(&length.to_le_bytes())?;
    output.write_all(&description)?;
    for file in question
        .model
        .iter()
        .chain(std::iter::once(&question.projector))
    {
        output.write_all(file.bytes())?;
    }
    output.flush()
}

pub fn read_projector_question(input: &mut impl Read) -> io::Result<ProjectorQuestion> {
    let mut length = [0; 4];
    input.read_exact(&mut length)?;
    let length = u32::from_le_bytes(length);
    if length > MOST_DESCRIPTION_BYTES {
        return Err(invalid("the question is too long"));
    }
    let mut description = vec![0; length as usize];
    input.read_exact(&mut description)?;
    let description: Description = serde_json::from_slice(&description)?;
    let headers = description
        .model
        .iter()
        .chain(std::iter::once(&description.projector))
        .try_fold(0u64, |total, file| total.checked_add(file.header_bytes));
    if headers.is_none_or(|total| total > MOST_HEADER_BYTES) {
        return Err(invalid("the headers are larger than any model's"));
    }
    let model = description
        .model
        .iter()
        .map(|file| file.read_header(input))
        .collect::<io::Result<Vec<_>>>()?;
    Ok(ProjectorQuestion {
        model,
        projector: description.projector.read_header(input)?,
        threads: description.threads,
    })
}

/// Sets the projector of `question` up here and writes the answer.
pub fn write_projector_answer(
    output: &mut impl Write,
    question: &ProjectorQuestion,
) -> io::Result<()> {
    serde_json::to_writer(&mut *output, &set_up_projector(question))?;
    output.flush()
}

/// The answer of a process, or why its output is none.
pub fn read_projector_answer(
    answer: &[u8],
) -> Result<Result<ProjectorMemory, ProjectorRefusal>, String> {
    serde_json::from_slice(answer).map_err(|error| error.to_string())
}

#[cfg(test)]
#[path = "projector_tests.rs"]
mod tests;
