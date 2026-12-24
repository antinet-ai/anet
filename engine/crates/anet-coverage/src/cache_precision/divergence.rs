//! How far a cache with other cells moves the scores of a text (specs/0173,
//! Measurement A): the same tokens are read into the full-precision context
//! and into the other one side by side, and their distributions compared.

use super::texts::{TextFile, shuffled};
use crate::CoverageError;
use crate::speed::site_error;
use anet_explain::llm::Model;
use anet_explain::shared_steps::{KvCacheType, LogitsWanted, SharedStepContext, StepEntry};
use serde::{Deserialize, Serialize};

const STEP_TOKENS: usize = 512;
/// The positions of each step whose scores are compared: its last ones.
const COMPARED_TOKENS: usize = 128;
const SMALL_MICRO_BATCH: u32 = 256;
const MICRO_BATCH: u32 = 512;
const TEXTS_OF_EACH_KIND: usize = 1;
const DEPTH_EDGES: [u32; 5] = [0, 2_048, 8_192, 32_768, 131_072];

/// What a full-precision context is compared with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Compared {
    /// Full precision in smaller micro-batches, which changes only the
    /// order of the sums: the noise floor.
    FullInSmallSteps,
    EightBit,
    /// KVC-17: recorded for a later spec, offered nowhere.
    FourBit,
}

impl Compared {
    fn all(with_four_bits: bool) -> &'static [Self] {
        if with_four_bits {
            &[Self::FullInSmallSteps, Self::EightBit, Self::FourBit]
        } else {
            &[Self::FullInSmallSteps, Self::EightBit]
        }
    }

    fn cells(self) -> KvCacheType {
        match self {
            Self::FullInSmallSteps => KvCacheType::F16,
            Self::EightBit => KvCacheType::Q8_0,
            Self::FourBit => KvCacheType::Q4_0,
        }
    }

    fn micro_batch(self) -> u32 {
        match self {
            Self::FullInSmallSteps => SMALL_MICRO_BATCH,
            Self::EightBit | Self::FourBit => MICRO_BATCH,
        }
    }
}

/// The figures of one stretch of depth.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct DepthFigure {
    pub(super) from_tokens: u32,
    pub(super) to_tokens: u32,
    pub(super) positions: u64,
    /// Of the full-precision distribution from the other one, in nats.
    pub(super) mean_divergence: f64,
    pub(super) same_first_token: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct TextFigure {
    pub(super) kind: String,
    pub(super) number: usize,
    pub(super) depths: Vec<DepthFigure>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct DivergenceFigure {
    pub(super) compared: Compared,
    /// As the runtime made the compared context: on a GPU both sizes can
    /// give the same scores to the last bit, which would otherwise look like
    /// a size that never reached the runtime. Records of before 2026-12-24
    /// do not have it.
    #[serde(default)]
    pub(super) micro_batch_tokens: Option<u32>,
    pub(super) overall: DepthFigure,
    pub(super) depths: Vec<DepthFigure>,
    pub(super) texts: Vec<TextFigure>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    positions: u64,
    divergence: f64,
    same_first: u64,
}

impl Sums {
    fn add(&mut self, other: Self) {
        self.positions += other.positions;
        self.divergence += other.divergence;
        self.same_first += other.same_first;
    }

    fn figure(self, from_tokens: u32, to_tokens: u32) -> DepthFigure {
        let positions = self.positions as f64;
        DepthFigure {
            from_tokens,
            to_tokens,
            positions: self.positions,
            mean_divergence: self.divergence / positions,
            same_first_token: self.same_first as f64 / positions,
        }
    }
}

type SumsByDepth = [Sums; DEPTH_EDGES.len() - 1];

fn figures(sums: &SumsByDepth) -> Vec<DepthFigure> {
    sums.iter()
        .zip(DEPTH_EDGES.windows(2))
        .filter(|(sums, _)| sums.positions > 0)
        .map(|(sums, edges)| sums.figure(edges[0], edges[1]))
        .collect()
}

/// The divergence of one position in nats, and whether both distributions
/// put the same token first.
fn compare_position(full: &[f32], other: &[f32]) -> Result<(f64, bool), String> {
    if full.len() != other.len() || full.iter().chain(other).any(|score| !score.is_finite()) {
        return Err("the scores of a position are not finite numbers of one length".to_string());
    }
    let first = |scores: &[f32]| {
        scores
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1).then(right.0.cmp(&left.0)))
            .map(|(token, _)| token)
    };
    let log_total = |scores: &[f32]| {
        let highest = f64::from(scores.iter().copied().fold(f32::MIN, f32::max));
        let total: f64 = scores
            .iter()
            .map(|score| (f64::from(*score) - highest).exp())
            .sum();
        highest + total.ln()
    };
    let (full_total, other_total) = (log_total(full), log_total(other));
    let divergence = full
        .iter()
        .zip(other)
        .map(|(full, other)| {
            let full_log = f64::from(*full) - full_total;
            let other_log = f64::from(*other) - other_total;
            full_log.exp() * (full_log - other_log)
        })
        .sum();
    Ok((divergence, first(full) == first(other)))
}

/// `count` texts of `depth` tokens each, made of whole files one after the
/// other; no file is in two of them.
fn token_texts(
    reader: &SharedStepContext<'_>,
    files: &[TextFile],
    count: usize,
    depth: usize,
) -> Result<Vec<Vec<i32>>, CoverageError> {
    let mut files = shuffled(files, 0x0173).into_iter();
    let mut texts = Vec::with_capacity(count);
    for _ in 0..count {
        let mut text = String::new();
        let mut tokens = Vec::new();
        while tokens.len() < depth {
            let file = files.next().ok_or_else(|| {
                CoverageError::Usage(format!("the texts hold less than {count} × {depth} tokens"))
            })?;
            text.push_str(&format!("\n\n{}\n\n{}", file.name, file.text));
            tokens = reader
                .tokens_of_text(&text)
                .map_err(|error| site_error("read a text", error))?;
        }
        tokens.truncate(depth);
        texts.push(tokens);
    }
    Ok(texts)
}

fn compare_text(
    model: &Model,
    tokens: &[i32],
    compared: Compared,
) -> Result<(SumsByDepth, u32), CoverageError> {
    let failed = |error: String| site_error("compare the scores", error);
    let cells = u32::try_from(tokens.len()).map_err(|error| failed(error.to_string()))?;
    let context = |cells_type, micro_batch| {
        SharedStepContext::for_comparison(model, cells, cells_type, micro_batch)
            .map_err(|error| failed(error.to_string()))
    };
    let mut full = context(KvCacheType::F16, MICRO_BATCH)?;
    let mut other = context(compared.cells(), compared.micro_batch())?;
    let mut sums = SumsByDepth::default();
    let mut position = 0u32;
    for step in tokens.chunks(STEP_TOKENS) {
        let (unread, compared_tokens) = step.split_at(step.len().saturating_sub(COMPARED_TOKENS));
        let first_compared = position + unread.len() as u32;
        let entries: Vec<StepEntry<'_>> = [
            (position, unread, LogitsWanted::None),
            (
                first_compared,
                compared_tokens,
                LogitsWanted::AfterEveryToken,
            ),
        ]
        .into_iter()
        .filter(|(_, tokens, _)| !tokens.is_empty())
        .map(|(first_position, tokens, logits)| StepEntry {
            sequence: 0,
            first_position,
            tokens,
            logits,
        })
        .collect();
        let run = |context: &mut SharedStepContext<'_>| {
            context
                .run_step(&entries)
                .map(|rows| rows.into_iter().flatten().collect::<Vec<_>>())
                .map_err(|error| failed(error.to_string()))
        };
        let (full_rows, other_rows) = (run(&mut full)?, run(&mut other)?);
        for (offset, (full_row, other_row)) in full_rows.iter().zip(&other_rows).enumerate() {
            let (divergence, same_first) =
                compare_position(full.logits(*full_row), other.logits(*other_row))
                    .map_err(failed)?;
            let depth = first_compared + offset as u32;
            let stretch = DEPTH_EDGES
                .windows(2)
                .position(|edges| (edges[0]..edges[1]).contains(&depth))
                .ok_or_else(|| failed(format!("no stretch of depth holds {depth}")))?;
            sums[stretch].add(Sums {
                positions: 1,
                divergence,
                same_first: u64::from(same_first),
            });
        }
        position += step.len() as u32;
    }
    Ok((sums, other.micro_batch_tokens()))
}

/// Compares every kind of cache with full precision over the same texts,
/// `depth` tokens deep.
pub(super) fn measure(
    model: &Model,
    texts: &super::texts::Texts,
    depth: u32,
    with_four_bits: bool,
) -> Result<Vec<DivergenceFigure>, CoverageError> {
    let reader = super::text_reader(model)?;
    let mut read = Vec::new();
    for (kind, files) in [("prose", &texts.prose), ("code", &texts.code)] {
        let of_kind = token_texts(&reader, files, TEXTS_OF_EACH_KIND, depth as usize)?;
        read.extend(
            of_kind
                .into_iter()
                .enumerate()
                .map(|(number, tokens)| (kind, number, tokens)),
        );
    }
    drop(reader);
    let mut measured = Vec::new();
    for compared in Compared::all(with_four_bits).iter().copied() {
        let mut together = SumsByDepth::default();
        let mut text_figures = Vec::new();
        let mut micro_batch_tokens = None;
        for (kind, number, tokens) in &read {
            let (sums, micro_batch) = compare_text(model, tokens, compared)?;
            micro_batch_tokens = Some(micro_batch);
            for (total, sums) in together.iter_mut().zip(sums) {
                total.add(sums);
            }
            eprintln!("anet-coverage: {compared:?} on {kind} {number} is done");
            text_figures.push(TextFigure {
                kind: (*kind).to_string(),
                number: *number,
                depths: figures(&sums),
            });
        }
        let mut overall = Sums::default();
        for sums in together {
            overall.add(sums);
        }
        measured.push(DivergenceFigure {
            compared,
            micro_batch_tokens,
            overall: overall.figure(0, depth),
            depths: figures(&together),
            texts: text_figures,
        });
    }
    Ok(measured)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_divergence_of_a_position_is_the_textbook_one() {
        let logs = |probabilities: [f64; 3]| probabilities.map(|p| p.ln() as f32);
        let full = logs([0.5, 0.25, 0.25]);
        assert!(compare_position(&full, &full).unwrap().0.abs() < 1e-12);
        let (divergence, same_first) = compare_position(&full, &logs([0.25, 0.5, 0.25])).unwrap();
        let expected = 0.5 * 2f64.ln() - 0.25 * 2f64.ln();
        assert!((divergence - expected).abs() < 1e-6, "{divergence}");
        assert!(!same_first);
        // A constant added to every score changes nothing.
        let raised = full.map(|score| score + 7.0);
        let (divergence, same_first) = compare_position(&full, &raised).unwrap();
        assert!(divergence.abs() < 1e-6 && same_first);
        assert!(compare_position(&full, &[0.0, f32::NAN, 0.0]).is_err());
    }
}
