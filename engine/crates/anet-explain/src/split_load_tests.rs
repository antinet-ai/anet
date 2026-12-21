//! specs/0154, SPL-1: a split model loads from the list of its parts, in
//! order, as the one-file model does, and a wrong list is refused.

use super::LM_BACKEND;
use crate::test_utils::{test_model_path, test_split_model_parts};
use anet_lm::model::params::LmModelParams;
use anet_lm::model::LmModel;
use anet_lm::LmModelLoadError;
use std::ffi::CString;
use std::path::{Path, PathBuf};

fn cpu_params() -> LmModelParams {
    LmModelParams::default()
        .with_devices(&[])
        .expect("Failed to select the CPU device")
        .with_n_gpu_layers(0)
}

/// Opens every path as a C stream, loads the list, and closes them.
fn load_from_streams(paths: &[PathBuf]) -> Result<LmModel, LmModelLoadError> {
    let streams = paths
        .iter()
        .map(|path| {
            let c_path = CString::new(path.to_str().expect("The part's path is not UTF-8"))
                .expect("The part's path holds a NUL byte");
            let stream = unsafe { libc::fopen(c_path.as_ptr(), c"rb".as_ptr()) };
            assert!(!stream.is_null(), "Failed to open {}", path.display());
            stream
        })
        .collect::<Vec<_>>();
    let pointers = streams
        .iter()
        .map(|stream| stream.cast())
        .collect::<Vec<_>>();
    let loaded = unsafe { LmModel::load_from_file_ptrs(&LM_BACKEND, &pointers, &cpu_params()) };
    for stream in streams {
        assert_eq!(unsafe { libc::fclose(stream) }, 0, "Failed to close a part");
    }
    loaded
}

fn assert_same_model(split: &LmModel, whole: &LmModel) {
    assert_eq!(split.n_params(), whole.n_params());
    assert_eq!(split.size(), whole.size());
    assert_eq!(split.n_vocab(), whole.n_vocab());
    assert_eq!(split.n_ctx_train(), whole.n_ctx_train());
}

#[test]
fn a_split_model_loads_from_its_parts_as_the_whole_model_does() {
    let whole = LmModel::load_from_file(&LM_BACKEND, test_model_path(), &cpu_params())
        .expect("Failed to load the whole test model");
    let parts = test_split_model_parts();

    let from_streams = load_from_streams(&parts).expect("Failed to load the parts as streams");
    assert_same_model(&from_streams, &whole);

    let paths = parts.iter().map(PathBuf::as_path).collect::<Vec<&Path>>();
    let from_paths = LmModel::load_from_splits(&LM_BACKEND, &paths, &cpu_params())
        .expect("Failed to load the parts by their paths");
    assert_same_model(&from_paths, &whole);
}

#[test]
fn a_wrong_list_of_parts_is_refused() {
    let parts = test_split_model_parts();
    let out_of_order = vec![parts[0].clone(), parts[2].clone(), parts[1].clone()];
    let missing_one = parts[..2].to_vec();
    let one_too_many = vec![
        parts[0].clone(),
        parts[1].clone(),
        parts[2].clone(),
        parts[2].clone(),
    ];
    let second_first = vec![parts[1].clone(), parts[0].clone(), parts[2].clone()];
    let first_alone = vec![parts[0].clone()];
    for list in [
        out_of_order,
        missing_one,
        one_too_many,
        second_first,
        first_alone,
    ] {
        let names = list
            .iter()
            .map(|path| path.file_name().expect("A part has no name"))
            .collect::<Vec<_>>();
        assert_eq!(
            load_from_streams(&list).err(),
            Some(LmModelLoadError::NullResult),
            "{names:?} was not refused"
        );
    }
    assert_eq!(
        unsafe { LmModel::load_from_file_ptrs(&LM_BACKEND, &[], &cpu_params()) }.err(),
        Some(LmModelLoadError::NoFiles)
    );
}

#[test]
fn a_whole_model_given_twice_is_refused() {
    let whole = PathBuf::from(test_model_path());
    assert_eq!(
        load_from_streams(&[whole.clone(), whole]).err(),
        Some(LmModelLoadError::NullResult)
    );
}
