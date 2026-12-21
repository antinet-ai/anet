//! Tree-ensemble models on the CPU (specs/0081): a model file in the tree library's binary format
//! is read from memory, checked so a prediction can only touch the model, its input and its
//! output, and then predicts with the library's default method (sums over trees, post-processing
//! applied).

use std::ffi::{CStr, c_char};
use std::ptr::NonNull;

/// The tree library's version, which is also the only model file version this build reads.
pub const LIBRARY_VERSION: &str = env!("ANET_TREES_LIBRARY_VERSION");

const ERROR_CAPACITY: usize = 1024;

mod ffi {
    use std::ffi::c_char;

    #[repr(C)]
    pub struct EngineModel {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct EngineShape {
        pub num_feature: i32,
        pub num_target: i32,
        pub max_num_class: i32,
        pub uses_f64: u8,
        pub num_tree: u64,
    }

    unsafe extern "C" {
        pub fn anet_trees_engine_load(
            bytes: *const u8,
            size: usize,
            model: *mut *mut EngineModel,
            error: *mut c_char,
            error_capacity: usize,
        ) -> i32;
        pub fn anet_trees_engine_shape(model: *const EngineModel, shape: *mut EngineShape);
        pub fn anet_trees_engine_predict_f32(
            model: *const EngineModel,
            input: *const f32,
            rows: u64,
            output: *mut f32,
            error: *mut c_char,
            error_capacity: usize,
        ) -> i32;
        pub fn anet_trees_engine_predict_f64(
            model: *const EngineModel,
            input: *const f64,
            rows: u64,
            output: *mut f64,
            error: *mut c_char,
            error_capacity: usize,
        ) -> i32;
        pub fn anet_trees_engine_predict_raw_f32(
            model: *const EngineModel,
            input: *const f32,
            rows: u64,
            output: *mut f32,
            error: *mut c_char,
            error_capacity: usize,
        ) -> i32;
        pub fn anet_trees_engine_predict_raw_f64(
            model: *const EngineModel,
            input: *const f64,
            rows: u64,
            output: *mut f64,
            error: *mut c_char,
            error_capacity: usize,
        ) -> i32;
        pub fn anet_trees_engine_micro_file(
            model: *const EngineModel,
            buffer: *mut u8,
            capacity: usize,
            size: *mut usize,
            error: *mut c_char,
            error_capacity: usize,
        ) -> i32;
        pub fn anet_trees_engine_free(model: *mut EngineModel);
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum TreesError {
    #[error("the tree model was refused: {0}")]
    Refused(String),
    #[error("the tree model's prediction failed: {0}")]
    Prediction(String),
    #[error("the input holds {actual} values, which is not {rows} rows of {num_feature} features")]
    InputLength {
        actual: usize,
        rows: u64,
        num_feature: u32,
    },
    #[error("{rows} rows of {outputs_per_row} outputs each are more than this machine can address")]
    OutputTooLarge { rows: u64, outputs_per_row: u64 },
    #[error("this model computes in {model}, and the input is {input}")]
    ElementType { model: Precision, input: Precision },
    #[error("the micro tree file could not be written: {0}")]
    MicroFile(String),
}

/// The floating-point type a model's thresholds, leaves, inputs and outputs share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F32,
    F64,
}

impl Precision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }
}

impl std::fmt::Display for Precision {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What a checked model takes and answers: `features` of `[rows, num_feature]` and `scores` of
/// `[rows, num_target, max_num_class]`, both in `precision` (TRE-5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeShape {
    pub num_feature: u32,
    pub num_target: u32,
    pub max_num_class: u32,
    pub precision: Precision,
    pub num_tree: u64,
}

/// A loaded and checked tree-ensemble model.
pub struct TreeModel {
    handle: NonNull<ffi::EngineModel>,
    shape: TreeShape,
}

// The library never changes a model after it is loaded and checked, and every prediction runs
// on one thread with its own output buffer (nthread is fixed at 1 in engine_api.cc), so the model
// can be shared between threads.
unsafe impl Send for TreeModel {}
unsafe impl Sync for TreeModel {}

impl TreeModel {
    /// Reads the model file in `bytes`, refusing a short, oversized, wrongly versioned or
    /// inconsistent one with the library's message (TRE-4).
    pub fn load(bytes: &[u8]) -> Result<Self, TreesError> {
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let mut handle: *mut ffi::EngineModel = std::ptr::null_mut();
        // SAFETY: `bytes` is valid for its length, `handle` and `error` are writable, and the
        // library writes a terminated message of at most ERROR_CAPACITY bytes.
        let status = unsafe {
            ffi::anet_trees_engine_load(
                bytes.as_ptr(),
                bytes.len(),
                &mut handle,
                error.as_mut_ptr(),
                ERROR_CAPACITY,
            )
        };
        if status != 0 {
            return Err(TreesError::Refused(message(&error)));
        }
        let handle = NonNull::new(handle)
            .ok_or_else(|| TreesError::Refused("the tree library returned no model".to_string()))?;
        let mut raw = ffi::EngineShape::default();
        // SAFETY: `handle` was just returned by a successful load and `raw` is writable.
        unsafe { ffi::anet_trees_engine_shape(handle.as_ptr(), &mut raw) };
        let shape = (|| -> Result<TreeShape, TreesError> {
            Ok(TreeShape {
                num_feature: positive("num_feature", raw.num_feature)?,
                num_target: positive("num_target", raw.num_target)?,
                max_num_class: positive("max_num_class", raw.max_num_class)?,
                precision: if raw.uses_f64 == 1 {
                    Precision::F64
                } else {
                    Precision::F32
                },
                num_tree: raw.num_tree,
            })
        })();
        match shape {
            Ok(shape) => Ok(Self { handle, shape }),
            Err(err) => {
                // SAFETY: `handle` came from a successful load and is not owned by a TreeModel.
                unsafe { ffi::anet_trees_engine_free(handle.as_ptr()) };
                Err(err)
            }
        }
    }

    pub fn shape(&self) -> TreeShape {
        self.shape
    }

    /// Predicts `rows` rows of a model whose precision is f32.
    pub fn predict_f32(&self, input: &[f32], rows: u64) -> Result<Vec<f32>, TreesError> {
        self.predict_with(
            Precision::F32,
            ffi::anet_trees_engine_predict_f32,
            input,
            rows,
        )
    }

    /// Predicts `rows` rows of a model whose precision is f64.
    pub fn predict_f64(&self, input: &[f64], rows: u64) -> Result<Vec<f64>, TreesError> {
        self.predict_with(
            Precision::F64,
            ffi::anet_trees_engine_predict_f64,
            input,
            rows,
        )
    }

    /// The f32 rows before the post-processor: tree sums after averaging and base scores.
    pub fn predict_raw_f32(&self, input: &[f32], rows: u64) -> Result<Vec<f32>, TreesError> {
        self.predict_with(
            Precision::F32,
            ffi::anet_trees_engine_predict_raw_f32,
            input,
            rows,
        )
    }

    /// The f64 rows before the post-processor.
    pub fn predict_raw_f64(&self, input: &[f64], rows: u64) -> Result<Vec<f64>, TreesError> {
        self.predict_with(
            Precision::F64,
            ffi::anet_trees_engine_predict_raw_f64,
            input,
            rows,
        )
    }

    fn predict_with<T: Copy + Default>(
        &self,
        precision: Precision,
        predict: unsafe extern "C" fn(
            *const ffi::EngineModel,
            *const T,
            u64,
            *mut T,
            *mut c_char,
            usize,
        ) -> i32,
        input: &[T],
        rows: u64,
    ) -> Result<Vec<T>, TreesError> {
        self.expect_precision(precision)?;
        let outputs = self.output_len(input.len(), rows)?;
        let mut output = vec![T::default(); outputs];
        let mut error = [0 as c_char; ERROR_CAPACITY];
        // SAFETY: the input holds rows * num_feature values and the output rows * num_target *
        // max_num_class (checked by output_len), which is exactly what the library reads and
        // writes; T matches the model's precision (expect_precision); the model handle is live
        // for &self.
        let status = unsafe {
            predict(
                self.handle.as_ptr(),
                input.as_ptr(),
                rows,
                output.as_mut_ptr(),
                error.as_mut_ptr(),
                ERROR_CAPACITY,
            )
        };
        if status != 0 {
            return Err(TreesError::Prediction(message(&error)));
        }
        Ok(output)
    }

    /// The model as the micro tree file a microcontroller loads (specs/0112, ES3-16), written on
    /// the build machine.
    pub fn micro_file(&self) -> Result<Vec<u8>, TreesError> {
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let mut size = 0usize;
        // SAFETY: a null buffer asks only for the size; `size` and `error` are writable and the
        // model handle is live for &self.
        let status = unsafe {
            ffi::anet_trees_engine_micro_file(
                self.handle.as_ptr(),
                std::ptr::null_mut(),
                0,
                &mut size,
                error.as_mut_ptr(),
                ERROR_CAPACITY,
            )
        };
        if status != 0 {
            return Err(TreesError::MicroFile(message(&error)));
        }
        let mut file = vec![0u8; size];
        let mut written = 0usize;
        // SAFETY: `file` holds the `size` bytes the library just reported, which it checks against
        // `capacity` before writing.
        let status = unsafe {
            ffi::anet_trees_engine_micro_file(
                self.handle.as_ptr(),
                file.as_mut_ptr(),
                file.len(),
                &mut written,
                error.as_mut_ptr(),
                ERROR_CAPACITY,
            )
        };
        if status != 0 {
            return Err(TreesError::MicroFile(message(&error)));
        }
        if written != file.len() {
            return Err(TreesError::MicroFile(format!(
                "the library wrote {written} bytes after asking for {}",
                file.len()
            )));
        }
        Ok(file)
    }

    fn expect_precision(&self, input: Precision) -> Result<(), TreesError> {
        if self.shape.precision == input {
            Ok(())
        } else {
            Err(TreesError::ElementType {
                model: self.shape.precision,
                input,
            })
        }
    }

    fn output_len(&self, input_len: usize, rows: u64) -> Result<usize, TreesError> {
        let expected = rows.checked_mul(u64::from(self.shape.num_feature));
        if expected.and_then(|count| usize::try_from(count).ok()) != Some(input_len) {
            return Err(TreesError::InputLength {
                actual: input_len,
                rows,
                num_feature: self.shape.num_feature,
            });
        }
        let outputs_per_row =
            u64::from(self.shape.num_target) * u64::from(self.shape.max_num_class);
        rows.checked_mul(outputs_per_row)
            .and_then(|outputs| usize::try_from(outputs).ok())
            .ok_or(TreesError::OutputTooLarge {
                rows,
                outputs_per_row,
            })
    }
}

impl Drop for TreeModel {
    fn drop(&mut self) {
        // SAFETY: the handle came from a successful load and is freed exactly once.
        unsafe { ffi::anet_trees_engine_free(self.handle.as_ptr()) };
    }
}

impl std::fmt::Debug for TreeModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TreeModel")
            .field("shape", &self.shape)
            .finish()
    }
}

fn positive(name: &str, value: i32) -> Result<u32, TreesError> {
    match u32::try_from(value) {
        Ok(n) if n > 0 => Ok(n),
        _ => Err(TreesError::Refused(format!(
            "the tree library reported non-positive {name}: {value}"
        ))),
    }
}

fn message(buffer: &[c_char]) -> String {
    // SAFETY: the library always terminates the message within the buffer it was given, and the
    // buffer is zero-filled before the call, so a terminator exists.
    let text = unsafe { CStr::from_ptr(buffer.as_ptr()) };
    text.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod micro_fixtures_tests;
