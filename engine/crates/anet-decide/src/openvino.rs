//! The OpenVINO C API calls the engine makes, through `openvino-sys` with
//! run-time linking. The safe `openvino` crate is not used: its
//! `Core::set_property` passes fixed arguments to the variadic
//! `ov_core_set_property`, which the Apple arm64 calling convention places
//! on the stack and the callee then reads as garbage (a segmentation fault
//! in `strlen`, seen 2026-11-03). Everything here goes through the
//! non-variadic `_props` entry points, and every handle frees itself.

use openvino_sys as sys;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::ptr;

pub use sys::ov_element_type_e as ElementType;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{call} failed with status {status:?}: {message}")]
pub struct ApiError {
    pub call: &'static str,
    pub status: sys::ov_status_e,
    pub message: String,
}

fn check(call: &'static str, status: sys::ov_status_e) -> Result<(), ApiError> {
    if status == sys::ov_status_e::OK {
        return Ok(());
    }
    let message = unsafe {
        let last = sys::ov_get_last_err_msg();
        if last.is_null() {
            String::new()
        } else {
            let message = CStr::from_ptr(last).to_string_lossy().into_owned();
            sys::ov_free(last);
            message
        }
    };
    Err(ApiError {
        call,
        status,
        message,
    })
}

fn c_string(call: &'static str, value: &str) -> Result<CString, ApiError> {
    CString::new(value).map_err(|_| ApiError {
        call,
        status: sys::ov_status_e::INVALID_C_PARAM,
        message: format!("{value:?} holds a NUL byte"),
    })
}

/// Takes ownership of a string the C API allocated and frees it.
unsafe fn owned_string(call: &'static str, pointer: *mut c_char) -> Result<String, ApiError> {
    if pointer.is_null() {
        return Err(ApiError {
            call,
            status: sys::ov_status_e::UNEXPECTED,
            message: "OpenVINO returned no string".to_string(),
        });
    }
    let value = unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned();
    unsafe { sys::ov_free(pointer) };
    Ok(value)
}

/// The build of the loaded library, such as `2026.4.1-22982-07f9c262b05`.
pub fn version() -> Result<String, ApiError> {
    let mut version = sys::ov_version_t {
        buildNumber: ptr::null(),
        description: ptr::null(),
    };
    check("ov_get_openvino_version", unsafe {
        sys::ov_get_openvino_version(&mut version)
    })?;
    let build = if version.buildNumber.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(version.buildNumber) }
            .to_string_lossy()
            .into_owned()
    };
    unsafe { sys::ov_version_free(&mut version) };
    Ok(build)
}

pub struct Core {
    pointer: *mut sys::ov_core_t,
}

impl Core {
    /// A core whose plugins are exactly those the registry file names.
    pub fn with_registry(registry: &Path) -> Result<Self, ApiError> {
        let call = "ov_core_create_with_config";
        let registry = registry.to_str().ok_or_else(|| ApiError {
            call,
            status: sys::ov_status_e::INVALID_C_PARAM,
            message: format!("the registry path {} is not UTF-8", registry.display()),
        })?;
        let registry = c_string(call, registry)?;
        let mut pointer = ptr::null_mut();
        check(call, unsafe {
            sys::ov_core_create_with_config(registry.as_ptr(), &mut pointer)
        })?;
        Ok(Self { pointer })
    }

    /// Reads a model from `bytes`, which the frontends identify by content
    /// (IR first, then ONNX). An IR model shares `weights` with the tensor,
    /// so the tensor must outlive the model and everything compiled from
    /// it; a single-file model is read with no tensor (specs/0024, FMT-1).
    pub fn read_model_from_memory(
        &self,
        bytes: &[u8],
        weights: Option<&Tensor>,
    ) -> Result<Model, ApiError> {
        let mut pointer = ptr::null_mut();
        let weights_pointer = weights.map_or(ptr::null(), |tensor| tensor.pointer.cast_const());
        check("ov_core_read_model_from_memory_buffer", unsafe {
            sys::ov_core_read_model_from_memory_buffer(
                self.pointer,
                bytes.as_ptr().cast::<c_char>(),
                bytes.len(),
                weights_pointer,
                &mut pointer,
            )
        })?;
        Ok(Model { pointer })
    }

    /// The devices the registered plugins find right now, by OpenVINO's
    /// names (`CPU`, `GPU`, `NPU`, and numbered ones such as `GPU.1`).
    pub fn available_devices(&self) -> Result<Vec<String>, ApiError> {
        let call = "ov_core_get_available_devices";
        let mut list = sys::ov_available_devices_t {
            devices: ptr::null_mut(),
            size: 0,
        };
        check(call, unsafe {
            sys::ov_core_get_available_devices(self.pointer, &mut list)
        })?;
        let mut names = Vec::with_capacity(list.size);
        if !list.devices.is_null() {
            for index in 0..list.size {
                let name = unsafe { *list.devices.add(index) };
                if !name.is_null() {
                    names.push(
                        unsafe { CStr::from_ptr(name) }
                            .to_string_lossy()
                            .into_owned(),
                    );
                }
            }
        }
        unsafe { sys::ov_available_devices_free(&mut list) };
        Ok(names)
    }

    pub fn compile(
        &self,
        model: &Model,
        device: &str,
        properties: &[(&str, &str)],
    ) -> Result<CompiledModel, ApiError> {
        let call = "ov_core_compile_model_props";
        let device = c_string(call, device)?;
        let strings = properties
            .iter()
            .map(|(key, value)| Ok((c_string(call, key)?, c_string(call, value)?)))
            .collect::<Result<Vec<_>, ApiError>>()?;
        let entries: Vec<sys::ov_property_t> = strings
            .iter()
            .map(|(key, value)| sys::ov_property_t {
                key: key.as_ptr(),
                value: value.as_ptr().cast::<c_void>(),
            })
            .collect();
        let mut pointer = ptr::null_mut();
        check(call, unsafe {
            sys::ov_core_compile_model_props(
                self.pointer,
                model.pointer,
                device.as_ptr(),
                entries.len(),
                entries.as_ptr(),
                &mut pointer,
            )
        })?;
        Ok(CompiledModel { pointer })
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        unsafe { sys::ov_core_free(self.pointer) };
    }
}

pub struct Model {
    pointer: *mut sys::ov_model_t,
}

impl Model {
    /// Fixes the shape of the input `name` before the model is compiled
    /// (specs/0024, FMT-7). OpenVINO refuses a name that is not an input.
    pub fn reshape_input(&self, name: &str, shape: &[usize]) -> Result<(), ApiError> {
        let call = "ov_model_reshape_input_by_name";
        let name = c_string(call, name)?;
        let dims = shape
            .iter()
            .map(|dimension| {
                i64::try_from(*dimension).map_err(|_| ApiError {
                    call,
                    status: sys::ov_status_e::INVALID_C_PARAM,
                    message: format!("the dimension {dimension} does not fit the C API"),
                })
            })
            .collect::<Result<Vec<i64>, ApiError>>()?;
        let rank = i64::try_from(dims.len()).map_err(|_| ApiError {
            call,
            status: sys::ov_status_e::INVALID_C_PARAM,
            message: format!("a rank of {} does not fit the C API", dims.len()),
        })?;
        let mut partial_shape = sys::ov_partial_shape_t {
            rank: sys::ov_dimension_t { min: 0, max: 0 },
            dims: ptr::null_mut(),
        };
        check("ov_partial_shape_create_static", unsafe {
            sys::ov_partial_shape_create_static(rank, dims.as_ptr(), &mut partial_shape)
        })?;
        let reshaped = check(call, unsafe {
            sys::ov_model_reshape_input_by_name(self.pointer, name.as_ptr(), partial_shape)
        });
        unsafe { sys::ov_partial_shape_free(&mut partial_shape) };
        reshaped
    }

    /// Whether any port or operation of the model still has a dynamic
    /// dimension.
    pub fn is_dynamic(&self) -> bool {
        unsafe { sys::ov_model_is_dynamic(self.pointer) }
    }

    pub fn input_count(&self) -> Result<usize, ApiError> {
        let mut size = 0;
        check("ov_model_inputs_size", unsafe {
            sys::ov_model_inputs_size(self.pointer, &mut size)
        })?;
        Ok(size)
    }

    pub fn input(&self, index: usize) -> Result<Port, ApiError> {
        let mut pointer = ptr::null_mut();
        check("ov_model_const_input_by_index", unsafe {
            sys::ov_model_const_input_by_index(self.pointer, index, &mut pointer)
        })?;
        Ok(Port { pointer })
    }

    pub fn output_count(&self) -> Result<usize, ApiError> {
        let mut size = 0;
        check("ov_model_outputs_size", unsafe {
            sys::ov_model_outputs_size(self.pointer, &mut size)
        })?;
        Ok(size)
    }

    pub fn output(&self, index: usize) -> Result<Port, ApiError> {
        let mut pointer = ptr::null_mut();
        check("ov_model_const_output_by_index", unsafe {
            sys::ov_model_const_output_by_index(self.pointer, index, &mut pointer)
        })?;
        Ok(Port { pointer })
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { sys::ov_model_free(self.pointer) };
    }
}

pub struct CompiledModel {
    pointer: *mut sys::ov_compiled_model_t,
}

impl CompiledModel {
    pub fn input_count(&self) -> Result<usize, ApiError> {
        let mut size = 0;
        check("ov_compiled_model_inputs_size", unsafe {
            sys::ov_compiled_model_inputs_size(self.pointer, &mut size)
        })?;
        Ok(size)
    }

    pub fn input(&self, index: usize) -> Result<Port, ApiError> {
        let mut pointer = ptr::null_mut();
        check("ov_compiled_model_input_by_index", unsafe {
            sys::ov_compiled_model_input_by_index(self.pointer, index, &mut pointer)
        })?;
        Ok(Port { pointer })
    }

    pub fn output_count(&self) -> Result<usize, ApiError> {
        let mut size = 0;
        check("ov_compiled_model_outputs_size", unsafe {
            sys::ov_compiled_model_outputs_size(self.pointer, &mut size)
        })?;
        Ok(size)
    }

    pub fn output(&self, index: usize) -> Result<Port, ApiError> {
        let mut pointer = ptr::null_mut();
        check("ov_compiled_model_output_by_index", unsafe {
            sys::ov_compiled_model_output_by_index(self.pointer, index, &mut pointer)
        })?;
        Ok(Port { pointer })
    }

    pub fn property(&self, key: &str) -> Result<String, ApiError> {
        let call = "ov_compiled_model_get_property";
        let key = c_string(call, key)?;
        let mut value = ptr::null_mut();
        check(call, unsafe {
            sys::ov_compiled_model_get_property(self.pointer, key.as_ptr(), &mut value)
        })?;
        unsafe { owned_string(call, value) }
    }

    pub fn create_infer_request(&self) -> Result<InferRequest, ApiError> {
        let mut pointer = ptr::null_mut();
        check("ov_compiled_model_create_infer_request", unsafe {
            sys::ov_compiled_model_create_infer_request(self.pointer, &mut pointer)
        })?;
        Ok(InferRequest { pointer })
    }
}

impl Drop for CompiledModel {
    fn drop(&mut self) {
        unsafe { sys::ov_compiled_model_free(self.pointer) };
    }
}

pub struct Port {
    pointer: *mut sys::ov_output_const_port_t,
}

impl Port {
    pub fn name(&self) -> Result<String, ApiError> {
        let call = "ov_port_get_any_name";
        let mut name = ptr::null_mut();
        check(call, unsafe {
            sys::ov_port_get_any_name(self.pointer, &mut name)
        })?;
        unsafe { owned_string(call, name) }
    }

    pub fn element_type(&self) -> Result<ElementType, ApiError> {
        let mut element_type = ElementType::DYNAMIC;
        check("ov_port_get_element_type", unsafe {
            sys::ov_port_get_element_type(self.pointer, &mut element_type)
        })?;
        Ok(element_type)
    }

    /// Whether the port's rank or any of its dimensions is dynamic.
    pub fn is_dynamic(&self) -> Result<bool, ApiError> {
        let mut partial_shape = sys::ov_partial_shape_t {
            rank: sys::ov_dimension_t { min: 0, max: 0 },
            dims: ptr::null_mut(),
        };
        check("ov_port_get_partial_shape", unsafe {
            sys::ov_port_get_partial_shape(self.pointer, &mut partial_shape)
        })?;
        let dynamic = unsafe { sys::ov_partial_shape_is_dynamic(partial_shape) };
        unsafe { sys::ov_partial_shape_free(&mut partial_shape) };
        Ok(dynamic)
    }

    /// The dimensions of a static port; OpenVINO refuses the call on a
    /// dynamic one.
    pub fn shape(&self) -> Result<Vec<i64>, ApiError> {
        let mut shape = sys::ov_shape_t {
            rank: 0,
            dims: ptr::null_mut(),
        };
        check("ov_const_port_get_shape", unsafe {
            sys::ov_const_port_get_shape(self.pointer, &mut shape)
        })?;
        let dimensions = if shape.dims.is_null() || shape.rank <= 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(shape.dims, shape.rank as usize) }.to_vec()
        };
        check("ov_shape_free", unsafe { sys::ov_shape_free(&mut shape) })?;
        Ok(dimensions)
    }
}

impl Drop for Port {
    fn drop(&mut self) {
        unsafe { sys::ov_output_const_port_free(self.pointer) };
    }
}

pub struct InferRequest {
    pointer: *mut sys::ov_infer_request_t,
}

impl InferRequest {
    /// The request's own tensor for a port; writing to it feeds the request.
    pub fn tensor(&self, name: &str) -> Result<Tensor, ApiError> {
        let call = "ov_infer_request_get_tensor";
        let name = c_string(call, name)?;
        let mut pointer = ptr::null_mut();
        check(call, unsafe {
            sys::ov_infer_request_get_tensor(self.pointer, name.as_ptr(), &mut pointer)
        })?;
        Ok(Tensor { pointer })
    }

    pub fn infer(&mut self) -> Result<(), ApiError> {
        check("ov_infer_request_infer", unsafe {
            sys::ov_infer_request_infer(self.pointer)
        })
    }
}

impl Drop for InferRequest {
    fn drop(&mut self) {
        unsafe { sys::ov_infer_request_free(self.pointer) };
    }
}

pub struct Tensor {
    pointer: *mut sys::ov_tensor_t,
}

impl Tensor {
    /// A one-dimensional byte tensor holding a copy of `bytes`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ApiError> {
        let length = i64::try_from(bytes.len()).map_err(|_| ApiError {
            call: "ov_shape_create",
            status: sys::ov_status_e::OUT_OF_BOUNDS,
            message: format!("{} bytes do not fit a tensor dimension", bytes.len()),
        })?;
        let mut shape = sys::ov_shape_t {
            rank: 0,
            dims: ptr::null_mut(),
        };
        check("ov_shape_create", unsafe {
            sys::ov_shape_create(1, &length, &mut shape)
        })?;
        let mut pointer = ptr::null_mut();
        let created = unsafe { sys::ov_tensor_create(ElementType::U8, shape, &mut pointer) };
        let freed = unsafe { sys::ov_shape_free(&mut shape) };
        check("ov_tensor_create", created)?;
        let mut tensor = Self { pointer };
        check("ov_shape_free", freed)?;
        tensor.data_mut()?.copy_from_slice(bytes);
        Ok(tensor)
    }

    fn data_pointer(&self) -> Result<(*mut u8, usize), ApiError> {
        let mut data = ptr::null_mut();
        check("ov_tensor_data", unsafe {
            sys::ov_tensor_data(self.pointer, &mut data)
        })?;
        let mut byte_size = 0;
        check("ov_tensor_get_byte_size", unsafe {
            sys::ov_tensor_get_byte_size(self.pointer, &mut byte_size)
        })?;
        if data.is_null() && byte_size != 0 {
            return Err(ApiError {
                call: "ov_tensor_data",
                status: sys::ov_status_e::NOT_ALLOCATED,
                message: "the tensor has no data".to_string(),
            });
        }
        Ok((data.cast::<u8>(), byte_size))
    }

    pub fn data(&self) -> Result<&[u8], ApiError> {
        let (data, byte_size) = self.data_pointer()?;
        if byte_size == 0 {
            return Ok(&[]);
        }
        Ok(unsafe { std::slice::from_raw_parts(data, byte_size) })
    }

    pub fn data_mut(&mut self) -> Result<&mut [u8], ApiError> {
        let (data, byte_size) = self.data_pointer()?;
        if byte_size == 0 {
            return Ok(&mut []);
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(data, byte_size) })
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        unsafe { sys::ov_tensor_free(self.pointer) };
    }
}
