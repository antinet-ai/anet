//! The choice that takes the place of a refused token (specs/0170, TCL-19).

use anet_lm::token::data::LmTokenData;

use super::*;

const REFUSED: LmToken = LmToken(0);
const LIKELIEST: LmToken = LmToken(1);

/// The likeliest token has four chances in ten and is less typical than each
/// of the six others with one in ten.
fn candidates() -> LmTokenDataArray {
    let scores = [10.0, 4f32.ln(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let data = (0..)
        .zip(scores)
        .map(|(token, score)| LmTokenData::new(LmToken(token), score, 0.0))
        .collect();
    LmTokenDataArray::new(data, false)
}

#[test]
fn typical_sampling_still_chooses_after_a_refusal() {
    for seed in 0..8 {
        let chain = LmSampler::chain_simple([LmSampler::typical(0.05, 1), LmSampler::dist(seed)]);
        let chosen =
            apply_to_allowed(&chain, &mut candidates(), |token| token != REFUSED).expect("a token");
        assert!(chosen != REFUSED && chosen != LIKELIEST, "{chosen:?}");
    }
}

/// The runtime ends the process when typical sampling is given no token.
#[test]
fn a_choice_among_no_tokens_is_an_error() {
    let chain = LmSampler::chain_simple([LmSampler::typical(0.05, 1), LmSampler::dist(1)]);
    let nothing = apply_to_allowed(&chain, &mut candidates(), |_| false);
    assert!(matches!(
        nothing,
        Err(TokenSelectionError::ChainSelectedNothing)
    ));
}
