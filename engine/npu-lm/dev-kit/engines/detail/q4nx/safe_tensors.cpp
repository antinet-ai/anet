// =============================================================================
// File        : safe_tensors.cpp
// Created     : 2025-03-28
// Description : This is a source file for the SafeTensors class.
//               It is used to load weights from a safe-tensors file.
// =============================================================================

#include "tensor_utils/safe_tensors.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {
// The safetensors format's own header limit (100 MB); a larger header is refused before it is read.
constexpr uint64_t kMaxSafetensorsHeaderBytes = 100'000'000ULL;
}

/*
Safetensor data format:

|8 Bytes, N, size of the header|N Bytes, json header|binary data|
Json header format:
{
    "TENSOR_NAME_1": {
        "shape": [1, 1, 1, 1], (List integers)
        "dtype": "float16", (String)
        "data_offsets": [BEGIN, END]
    },
    "TENSOR_NAME_2": {
        ...
    },
    ...
    "__metadata__": {
        ...
    }
}

*/

SafeTensors::SafeTensors(const std::string& model_path){
    this->model_path = model_path;
    // std::cout << "Using model: " << model_path << std::endl;
    this->_open_file();
    this->_load_tensors();
}

void SafeTensors::_open_file(){
    if (!this->file.is_open()){
        this->file.open(this->model_path, std::ios::binary);
        if (!this->file.is_open()){
            throw std::runtime_error("Failed to open file: " + this->model_path);
        }
    }
}

SafeTensors::~SafeTensors(){
    if (this->file.is_open()){
        this->file.close();
    }
}

void SafeTensors::switch_model(std::string new_model_path){
    this->file.close();
    this->model_path = new_model_path;
    this->tensors_data.clear();
    this->_open_file();
    this->_load_tensors();
}

void SafeTensors::_load_tensors(){
    this->_open_file();

    this->file.seekg(0, std::ios::end);
    if (!this->file){
        throw std::runtime_error("Failed to seek to end of file: " + this->model_path);
    }
    const std::streamoff end_pos = this->file.tellg();
    if (end_pos < static_cast<std::streamoff>(sizeof(uint64_t))){
        throw std::runtime_error("File too small to contain SafeTensors header: " + this->model_path);
    }
    const uint64_t file_size = static_cast<uint64_t>(end_pos);
    this->file.seekg(0, std::ios::beg);
    if (!this->file){
        throw std::runtime_error("Failed to seek to start of file: " + this->model_path);
    }

    uint64_t header_size = 0;
    if (!this->file.read(reinterpret_cast<char*>(&header_size), sizeof(header_size))){
        throw std::runtime_error("Failed to read SafeTensors header size: " + this->model_path);
    }
    if (header_size == 0 || header_size > kMaxSafetensorsHeaderBytes){
        throw std::runtime_error("Invalid SafeTensors header size: " + std::to_string(header_size));
    }
    const uint64_t data_offset = sizeof(header_size) + header_size;
    if (data_offset > file_size){
        throw std::runtime_error("SafeTensors header exceeds file size: " + this->model_path);
    }
    const uint64_t max_data_size = file_size - data_offset;

    std::string json_str(static_cast<size_t>(header_size), '\0');
    if (!this->file.read(&json_str[0], static_cast<std::streamsize>(header_size))){
        throw std::runtime_error("Failed to read SafeTensors JSON header: " + this->model_path);
    }
    if (json_str[0] != '{'){
        throw std::runtime_error("SafeTensors JSON header must begin with '{': " + this->model_path);
    }
    nlohmann::json json_data = nlohmann::json::parse(json_str);

    // read __metadata__
    JSON_GET(this->metadata, json_data, "__metadata__", nlohmann::json(), nlohmann::json);
    
    // read each entry
    // __metadata__ is skipped explicitly: it is free form, and some writers put a
    // "dtype" key in it, which would otherwise make it look like a tensor entry.
    for (auto& [key, value] : json_data.items()){
        if (key != "__metadata__" && value.contains("dtype") && value.contains("shape")){
            tensor_metadata tensor_meta;
            std::vector<size_t> shape = value["shape"];
            std::vector<size_t> offsets = value["data_offsets"];
            if (offsets.size() != 2 || offsets[0] > offsets[1] || offsets[1] > max_data_size){
                throw std::runtime_error("Invalid tensor data_offsets for: " + key);
            }
            tensor_meta.name = key;
            tensor_meta.shape = shape;
            tensor_meta.dtype = std::string(value["dtype"]);
            tensor_meta.offsets = offsets;
            tensor_meta.size = 1;
            for (size_t i = 0; i < shape.size(); i++){
                if (shape[i] == 0){
                    shape[i] = 1;
                    tensor_meta.shape[i] = 1; // 0 dim is not valid, set to 1
                }
                if (tensor_meta.size > std::numeric_limits<size_t>::max() / shape[i]){
                    throw std::runtime_error("Tensor element count overflow for: " + key);
                }
                tensor_meta.size *= shape[i];
            }
            size_t data_size = this->_get_data_size(tensor_meta);
            if (tensor_meta.size > std::numeric_limits<size_t>::max() / data_size){
                throw std::runtime_error("Tensor byte size overflow for: " + key);
            }
            tensor_meta.byte_size = data_size * tensor_meta.size;
            if (tensor_meta.dtype == "Q4NX"){
                if (tensor_meta.byte_size > std::numeric_limits<size_t>::max() / 5){
                    throw std::runtime_error("Q4NX tensor byte size overflow for: " + key);
                }
                tensor_meta.byte_size = tensor_meta.byte_size * 5 / 8;
            }
            if (tensor_meta.byte_size > offsets[1] - offsets[0]){
                throw std::runtime_error("Tensor byte size exceeds data_offsets range for: " + key);
            }
            for (size_t i = 0; i < offsets.size(); i++){
                tensor_meta.offsets[i] += static_cast<size_t>(data_offset);
            }
            this->tensors_data.push_back(tensor_meta);
            LOG_VERBOSE_IF_ELSE(1, tensor_meta.shape.size() == 2,
            "Loaded tensor: " << tensor_meta.name << " with shape: " << tensor_meta.shape[0] << "x" << tensor_meta.shape[1] << " and dtype: " << tensor_meta.dtype << ", offset: " << tensor_meta.offsets[0] << " and byte_size: " << tensor_meta.byte_size,
            "Loaded tensor: " << tensor_meta.name << " with shape: " << tensor_meta.shape[0] << "x1" << " and dtype: " << tensor_meta.dtype << ", offset: " << tensor_meta.offsets[0] << " and byte_size: " << tensor_meta.byte_size);
        }
    }
    LOG_VERBOSE(1, "Loaded " << this->tensors_data.size() << " tensors");
}

size_t SafeTensors::_get_data_size(tensor_metadata tensor_meta){
    const std::vector<std::pair<std::string, size_t>> data_size = {
        std::make_pair("BF16", 2),
        std::make_pair("FP16", 2),
        std::make_pair("F32", 4),
        std::make_pair("U8", 1),
        std::make_pair("I8", 1),
        std::make_pair("I16", 2),
        std::make_pair("I32", 4),
        std::make_pair("I64", 8),
        std::make_pair("Q4NX", 1) // special extention for q4nx
    };

    std::string dtype = tensor_meta.dtype;
    for (size_t i = 0; i < data_size.size(); i++){
        if (data_size[i].first == dtype){
            return data_size[i].second;
        }
    }
    throw std::runtime_error("Unknown dtype: " + dtype);
}

std::string SafeTensors::load_weights(bytes& weight_buffer, std::string weights_name){
    this->_open_file();
    // std::cout << "Loading weights: " << weights_name << std::endl;

    for (size_t i = 0; i < this->tensors_data.size(); i++){
        if (this->tensors_data[i].name == weights_name){
            if (weight_buffer.size() == 0){
                weight_buffer.resize(this->tensors_data[i].byte_size);
            }
            else if (this->tensors_data[i].byte_size != weight_buffer.size()){
                throw std::runtime_error(weights_name + " size mismatch: " + std::to_string(this->tensors_data[i].byte_size) + " != " + std::to_string(weight_buffer.size()));
            }
            this->file.seekg(static_cast<std::streamoff>(this->tensors_data[i].offsets[0]));
            if (!this->file){
                throw std::runtime_error("Failed to seek to tensor data: " + weights_name);
            }
            if (!this->file.read(reinterpret_cast<char*>(weight_buffer.data()), static_cast<std::streamsize>(this->tensors_data[i].byte_size))){
                throw std::runtime_error("Failed to read tensor data: " + weights_name);
            }
            return this->tensors_data[i].dtype;
        }
    }
    throw std::runtime_error("Weight not found: " + weights_name);
}

std::string SafeTensors::load_weights(bytes& weight_buffer, std::string weights_name, size_t byte_offset){
    this->_open_file();
    // std::cout << "Loading weights: " << weights_name << " at offset: " << byte_offset << std::endl;

    for (size_t i = 0; i < this->tensors_data.size(); i++){
        if (this->tensors_data[i].name == weights_name){
            if (weight_buffer.size() == 0){
                throw std::runtime_error(weights_name + " buffer size is 0");
            }
            if (byte_offset > weight_buffer.size() || this->tensors_data[i].byte_size > weight_buffer.size() - byte_offset){
                throw std::runtime_error(weights_name + " buffer size insufficient: " + std::to_string(weight_buffer.size()) + " < " + std::to_string(byte_offset) + " + " + std::to_string(this->tensors_data[i].byte_size));
            }
            this->file.seekg(static_cast<std::streamoff>(this->tensors_data[i].offsets[0]));
            if (!this->file){
                throw std::runtime_error("Failed to seek to tensor data: " + weights_name);
            }
            if (!this->file.read(reinterpret_cast<char*>(weight_buffer.data() + byte_offset), static_cast<std::streamsize>(this->tensors_data[i].byte_size))){
                throw std::runtime_error("Failed to read tensor data: " + weights_name);
            }
            return this->tensors_data[i].dtype;
        }
    }
    throw std::runtime_error("Weight not found: " + weights_name);
}

void SafeTensors::write_safetensors(std::string output_path){
    // to be implemented
}

nlohmann::json SafeTensors::get_metadata(){
    return this->metadata;
}

bool SafeTensors::has_tensor(std::string tensor_name){
    for (size_t i = 0; i < this->tensors_data.size(); i++){
        if (this->tensors_data[i].name == tensor_name){
            return true;
        }
    }
    return false;
}

tensor_metadata SafeTensors::get_tensor_metadata(std::string tensor_name){
    for (size_t i = 0; i < this->tensors_data.size(); i++){
        if (this->tensors_data[i].name == tensor_name){
            return this->tensors_data[i];
        }
    }
    throw std::runtime_error("Tensor not found: " + tensor_name);
}
