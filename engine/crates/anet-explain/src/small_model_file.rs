//! A GGUF file of unquantized tensors, as the tests write their small models
//! (specs/0173).

use std::path::Path;

pub enum Value {
    Text(String),
    Unsigned(u32),
    Float(f32),
    Texts(Vec<String>),
    Integers(Vec<i32>),
    Floats(Vec<f32>),
    Booleans(Vec<bool>),
}

pub struct Tensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub values: Vec<f32>,
}

pub fn write(path: &Path, values: &[(String, Value)], tensors: &[Tensor]) {
    std::fs::write(path, bytes(values, tensors)).expect("the small model is written");
}

pub fn bytes(values: &[(String, Value)], tensors: &[Tensor]) -> Vec<u8> {
    const ALIGNMENT: usize = 32;
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for (key, value) in values {
        write_text(&mut out, key);
        write_value(&mut out, value);
    }
    let mut offset = 0usize;
    for tensor in tensors {
        write_text(&mut out, &tensor.name);
        out.extend_from_slice(&(tensor.shape.len() as u32).to_le_bytes());
        for length in &tensor.shape {
            out.extend_from_slice(&length.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(offset as u64).to_le_bytes());
        offset += (tensor.values.len() * 4).next_multiple_of(ALIGNMENT);
    }
    for tensor in tensors {
        out.resize(out.len().next_multiple_of(ALIGNMENT), 0);
        for value in &tensor.values {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    out.resize(out.len().next_multiple_of(ALIGNMENT), 0);
    out
}

fn write_text(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

fn write_value(out: &mut Vec<u8>, value: &Value) {
    const UNSIGNED: u32 = 4;
    const INTEGER: u32 = 5;
    const FLOAT: u32 = 6;
    const BOOLEAN: u32 = 7;
    const TEXT: u32 = 8;
    const LIST: u32 = 9;
    let mut start_list = |item: u32, length: usize| {
        out.extend_from_slice(&LIST.to_le_bytes());
        out.extend_from_slice(&item.to_le_bytes());
        out.extend_from_slice(&(length as u64).to_le_bytes());
    };
    match value {
        Value::Text(text) => {
            out.extend_from_slice(&TEXT.to_le_bytes());
            write_text(out, text);
        }
        Value::Unsigned(number) => {
            out.extend_from_slice(&UNSIGNED.to_le_bytes());
            out.extend_from_slice(&number.to_le_bytes());
        }
        Value::Float(number) => {
            out.extend_from_slice(&FLOAT.to_le_bytes());
            out.extend_from_slice(&number.to_le_bytes());
        }
        Value::Texts(texts) => {
            start_list(TEXT, texts.len());
            for text in texts {
                write_text(out, text);
            }
        }
        Value::Integers(numbers) => {
            start_list(INTEGER, numbers.len());
            for number in numbers {
                out.extend_from_slice(&number.to_le_bytes());
            }
        }
        Value::Floats(numbers) => {
            start_list(FLOAT, numbers.len());
            for number in numbers {
                out.extend_from_slice(&number.to_le_bytes());
            }
        }
        Value::Booleans(flags) => {
            start_list(BOOLEAN, flags.len());
            out.extend(flags.iter().map(|flag| u8::from(*flag)));
        }
    }
}
