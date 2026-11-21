#![no_main]

use anet_trees::{Precision, TreeModel};
use libfuzzer_sys::fuzz_target;

// A tree model file is brought on site from outside, so the reader and the model check must
// survive arbitrary bytes, and a model they accept must predict without reading or writing out
// of bounds or looping (specs/0081, TRE-4 and TRE-8). Each accepted model predicts two rows: one
// of zeros and one of missing values, which take the default branch at every split.
fuzz_target!(|data: &[u8]| {
    let Ok(model) = TreeModel::load(data) else {
        return;
    };
    let shape = model.shape();
    let features = shape.num_feature as usize;
    match shape.precision {
        Precision::F32 => {
            let mut input = vec![0.0f32; features * 2];
            input[features..].fill(f32::NAN);
            let _ = model.predict_f32(&input, 2);
        }
        Precision::F64 => {
            let mut input = vec![0.0f64; features * 2];
            input[features..].fill(f64::NAN);
            let _ = model.predict_f64(&input, 2);
        }
    }
});
