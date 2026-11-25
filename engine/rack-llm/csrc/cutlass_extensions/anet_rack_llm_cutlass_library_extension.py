# SPDX-License-Identifier: Apache-2.0

import enum

from cutlass_library import (
    DataType,
    DataTypeNames,
    DataTypeSize,
    DataTypeTag,
    KernelScheduleTag,
    KernelScheduleType,
    enum_auto,
)

#
#   Extend cutlass library with custom types, and missing values
#


class ANET_RACK_LLMDataType(enum.Enum):
    u4b8 = enum_auto()
    u8b128 = enum_auto()


class MixedInputKernelScheduleType(enum.Enum):
    TmaWarpSpecialized = enum_auto()
    TmaWarpSpecializedPingpong = enum_auto()
    TmaWarpSpecializedCooperative = enum_auto()


ANET_RACK_LLMDataTypeNames: dict[ANET_RACK_LLMDataType | DataType, str] = {
    **DataTypeNames,  # type: ignore
    **{
        ANET_RACK_LLMDataType.u4b8: "u4b8",
        ANET_RACK_LLMDataType.u8b128: "u8b128",
    },
}

ANET_RACK_LLMDataTypeTag: dict[ANET_RACK_LLMDataType | DataType, str] = {
    **DataTypeTag,  # type: ignore
    **{
        ANET_RACK_LLMDataType.u4b8: "cutlass::anet_rack_llm_uint4b8_t",
        ANET_RACK_LLMDataType.u8b128: "cutlass::anet_rack_llm_uint8b128_t",
    },
}

ANET_RACK_LLMDataTypeSize: dict[ANET_RACK_LLMDataType | DataType, int] = {
    **DataTypeSize,  # type: ignore
    **{
        ANET_RACK_LLMDataType.u4b8: 4,
        ANET_RACK_LLMDataType.u8b128: 8,
    },
}

ANET_RACK_LLMDataTypeANET_RACK_LLMScalarTypeTag: dict[ANET_RACK_LLMDataType | DataType, str] = {
    ANET_RACK_LLMDataType.u4b8: "anet_rack_llm::kU4B8",
    ANET_RACK_LLMDataType.u8b128: "anet_rack_llm::kU8B128",
    DataType.u4: "anet_rack_llm::kU4",
    DataType.u8: "anet_rack_llm::kU8",
    DataType.s4: "anet_rack_llm::kS4",
    DataType.s8: "anet_rack_llm::kS8",
    DataType.f16: "anet_rack_llm::kFloat16",
    DataType.bf16: "anet_rack_llm::kBfloat16",
}

ANET_RACK_LLMDataTypeTorchDataTypeTag: dict[ANET_RACK_LLMDataType | DataType, str] = {
    DataType.u8: "torch::headeronly::ScalarType::Byte",
    DataType.s8: "torch::headeronly::ScalarType::Char",
    DataType.e4m3: "torch::headeronly::ScalarType::Float8_e4m3fn",
    DataType.s32: "torch::headeronly::ScalarType::Int",
    DataType.f16: "torch::headeronly::ScalarType::Half",
    DataType.bf16: "torch::headeronly::ScalarType::BFloat16",
    DataType.f32: "torch::headeronly::ScalarType::Float",
}

ANET_RACK_LLMKernelScheduleTag: dict[MixedInputKernelScheduleType | KernelScheduleType, str] = {
    **KernelScheduleTag,  # type: ignore
    **{
        MixedInputKernelScheduleType.TmaWarpSpecialized: "cutlass::gemm::KernelTmaWarpSpecialized",  # noqa: E501
        MixedInputKernelScheduleType.TmaWarpSpecializedPingpong: "cutlass::gemm::KernelTmaWarpSpecializedPingpong",  # noqa: E501
        MixedInputKernelScheduleType.TmaWarpSpecializedCooperative: "cutlass::gemm::KernelTmaWarpSpecializedCooperative",  # noqa: E501
    },
}
