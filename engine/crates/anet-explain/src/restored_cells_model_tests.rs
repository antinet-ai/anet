//! What a model with sliding-window layers holds after a state was saved
//! and restored (specs/0176, RDO-1), on the model named by
//! `ANET_TEST_SLIDING_WINDOW_MODEL`.

use crate::restored_cells_tests::{assert_the_saved_cells_come_back, assert_the_scores_come_back};
use crate::test_utils;

/// The context of these tests has two sequences, so the window layers have
/// cells for two windows of 512 and a micro-batch of 512, 1,536 in all.
/// The first text and what is read after it fit them, the second does not.
const FITTING_TEXT: u32 = 640;
const LONGER_TEXT: u32 = 2000;

#[test]
fn a_state_of_the_sliding_window_model_comes_back() {
    let model = test_utils::load_test_sliding_window_model();
    for end in [FITTING_TEXT, LONGER_TEXT] {
        assert_the_saved_cells_come_back(&model, end);
        assert_the_scores_come_back(&model, end, end == FITTING_TEXT, f32::INFINITY);
    }
}
