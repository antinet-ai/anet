//! specs/0081 TRE-12: a binary-weight convolution runs on x86 CPUs and is refused at load on
//! arm64, naming the missing kernel, instead of failing at its first inference. The model is
//! written by tools/anet-convert-decide/make_family_models.py.

use super::{Site, big_budget, shared_runtime, spec, test_thread_count};
use crate::errors::{LoadDecisionModelError, WorkerSetupError};
use crate::{DecisionModel, Device};
use anet_trust::ModelRole;
use std::path::PathBuf;

#[test]
fn a_binary_convolution_loads_on_x86_and_is_refused_by_name_on_arm64() {
    let bytes = std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/binary-convolution.onnx"),
    )
    .expect("the binary convolution model is in the test data");
    let site = Site::new();
    let digest = site.import(
        &spec(ModelRole::new("binary-features").unwrap(), 1, "model.onnx"),
        |source| std::fs::write(source.join("model.onnx"), &bytes).unwrap(),
    );
    let result = DecisionModel::load(
        &site.access.product,
        &shared_runtime().runtime,
        site.verified(digest),
        test_thread_count(),
        256 << 20,
        &[],
        Device::Cpu,
        &big_budget(),
    );
    if cfg!(target_arch = "aarch64") {
        let error = result.expect_err("arm64 has no binary convolution kernel");
        assert!(
            matches!(
                error,
                LoadDecisionModelError::Worker(WorkerSetupError::BinaryConvolutionUnsupported)
            ),
            "{error}"
        );
    } else {
        let model = result.expect("x86 runs the binary convolution");
        assert_eq!(model.outputs()[0].shape, vec![1, 16, 16, 16]);
    }
}
