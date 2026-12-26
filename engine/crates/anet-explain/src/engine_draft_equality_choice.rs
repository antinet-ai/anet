//! How the equality test chooses a token from its scores, and how close two
//! choices were.

use std::io::{Read, Seek, SeekFrom, Write};

use anet_lm::token::LmToken;

#[derive(Debug, Clone, Copy)]
pub(super) enum Choosing {
    MostLikely,
    /// By a draw that depends on nothing but the seed and the position, over
    /// the whole vocabulary: a cut of the unlikely tokens would let one that
    /// lies at the cut move all others.
    Drawn {
        temperature: f64,
        seed: u64,
    },
}

/// The number between 0 and 1 drawn for `position` (splitmix64).
fn draw(seed: u64, position: usize) -> f64 {
    let step = (seed << 32) + position as u64 + 1;
    let mut mixed = step.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((mixed ^ (mixed >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

fn most_likely(scores: &[f32]) -> usize {
    let mut best = 0;
    for (index, score) in scores.iter().enumerate() {
        if *score > scores[best] {
            best = index;
        }
    }
    best
}

/// The probability of all tokens up to each one, in the vocabulary's order.
pub(super) fn cumulative(scores: &[f32], temperature: f64) -> Vec<f64> {
    let highest = f64::from(scores[most_likely(scores)]);
    let mut sum = 0.0;
    let mut sums: Vec<f64> = scores
        .iter()
        .map(|score| {
            sum += ((f64::from(*score) - highest) / temperature).exp();
            sum
        })
        .collect();
    for value in &mut sums {
        *value /= sum;
    }
    sums
}

pub(super) fn largest_difference(one: &[f32], other: &[f32]) -> f32 {
    assert_eq!(one.len(), other.len());
    let is_number = |score: &f32| !score.is_nan();
    assert!(
        one.iter().chain(other).all(is_number),
        "a score is no number"
    );
    one.iter()
        .zip(other)
        .map(|(one, other)| (one - other).abs())
        .fold(0.0, f32::max)
}

/// The largest difference of the scores at each position, between two
/// readings of the same text.
#[derive(Default)]
pub(super) struct Differences(pub(super) Vec<f32>);

impl Differences {
    pub(super) fn largest(&self) -> f32 {
        self.0.iter().copied().fold(0.0, f32::max)
    }

    /// The difference that `share` of the positions do not exceed.
    pub(super) fn percentile(&self, share: f64) -> f32 {
        let mut sorted = self.0.clone();
        sorted.sort_by(f32::total_cmp);
        let index = (share * sorted.len() as f64) as usize;
        sorted.get(index).copied().unwrap_or_else(|| self.largest())
    }
}

impl std::fmt::Display for Differences {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let largest = self.largest();
        let position = self.0.iter().position(|one| *one == largest).unwrap_or(0);
        let [median, ninetieth, ninety_ninth] =
            [0.5, 0.9, 0.99].map(|share| self.percentile(share));
        write!(formatter, "{largest:.5} at {position}, median {median:.5}, 90% within {ninetieth:.5}, 99% within \
             {ninety_ninth:.5}")
    }
}

impl Choosing {
    pub(super) fn choose(self, scores: &[f32], position: usize) -> LmToken {
        let index = match self {
            Self::MostLikely => most_likely(scores),
            Self::Drawn { temperature, seed } => {
                let drawn = draw(seed, position);
                let sums = cumulative(scores, temperature);
                sums.partition_point(|sum| *sum <= drawn)
                    .min(scores.len() - 1)
            }
        };
        LmToken(i32::try_from(index).expect("a token"))
    }

    /// How far the undrafted choice was from becoming `drafted`.
    pub(super) fn distance(
        self,
        undrafted_scores: &[f32],
        position: usize,
        undrafted: LmToken,
        drafted: LmToken,
    ) -> f64 {
        let [chosen, other] = [undrafted, drafted].map(|token| token.0 as usize);
        match self {
            Self::MostLikely => {
                f64::from(undrafted_scores[chosen]) - f64::from(undrafted_scores[other])
            }
            Self::Drawn { temperature, seed } => {
                let drawn = draw(seed, position);
                let sums = cumulative(undrafted_scores, temperature);
                if other > chosen {
                    sums[chosen] - drawn
                } else {
                    let below = if chosen == 0 { 0.0 } else { sums[chosen - 1] };
                    drawn - below
                }
            }
        }
    }

    /// The largest difference in cumulative probability; nothing is drawn
    /// for the most likely token.
    pub(super) fn probability_difference(self, one: &[f32], other: &[f32]) -> f64 {
        let Self::Drawn { temperature, .. } = self else {
            return 0.0;
        };
        cumulative(one, temperature)
            .iter()
            .zip(cumulative(other, temperature))
            .map(|(one, other)| (one - other).abs())
            .fold(0.0, f64::max)
    }
}

/// Writes `tokens` over the context length a GGUF file names.
pub(super) fn name_another_trained_length(path: &std::path::Path, tokens: u32) {
    const KEY_END: &[u8] = b".context_length";
    const UNSIGNED_32_BIT: [u8; 4] = 4u32.to_le_bytes();
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .expect("the drafter's copy is opened");
    let mut start = Vec::new();
    std::io::Read::by_ref(&mut file)
        .take(1 << 20)
        .read_to_end(&mut start)
        .expect("the header is read");
    let key = start
        .windows(KEY_END.len())
        .position(|bytes| bytes == KEY_END)
        .expect("the header names the length");
    let value = key + KEY_END.len() + UNSIGNED_32_BIT.len();
    assert_eq!(start[key + KEY_END.len()..value], UNSIGNED_32_BIT);
    file.seek(SeekFrom::Start(value as u64))
        .and_then(|_| file.write_all(&tokens.to_le_bytes()))
        .expect("the length is written");
}

#[test]
fn a_draw_falls_into_the_token_whose_share_holds_it() {
    let choosing = Choosing::Drawn {
        temperature: 1.0,
        seed: 7,
    };
    let scores = [0.0f32, 1.0, 2.0];
    let sums = cumulative(&scores, 1.0);
    assert!((sums[2] - 1.0).abs() < 1e-12);
    let mut seen = [0usize; 3];
    for position in 0..2_000 {
        let chosen = choosing.choose(&scores, position);
        seen[chosen.0 as usize] += 1;
        let to_the_next = choosing.distance(&scores, position, chosen, LmToken(chosen.0 + 1));
        assert!((0.0..1.0).contains(&to_the_next));
    }
    // 9%, 24% and 67% of the draws.
    assert!(
        seen[0] > 100 && seen[1] > 350 && seen[2] > 1_200,
        "{seen:?}"
    );
}
