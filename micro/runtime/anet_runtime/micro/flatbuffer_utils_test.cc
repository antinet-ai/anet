#include "anet_runtime/micro/flatbuffer_utils.h"

#include <string>

#include "flatbuffers/flexbuffers.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

TEST(FlatbufferUtilsTest, TestFlexbufferWrapper) {
  struct TestParam {
    std::string name;
    std::string type;
    std::string value;
  };

  TestParam params[] = {
      {"xyz", "Int", "613"},
      {"Neuron", "Double", "13.22"},
      {"angle", "Int", "300"},
      {"llama", "Bool", "false"},
      {"Curl", "Float", "0.232"},
      {"aardvark", "Bool", "true"},
      {"ghost", "Double", "0.0000000001"},
      {"123stigma", "Bool", "true"},
  };
  // Index of elements sorted alphabetically by name
  int params_sorted[] = {7, 4, 1, 5, 2, 6, 3, 0};

  const int param_num = sizeof(params) / sizeof(params[0]);

  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    for (int i = 0; i < param_num; i++) {
      const std::string& param_value = params[i].value;
      if (params[i].type == "Int") {
        fbb.Int(params[i].name.c_str(), std::stoi(param_value));
      } else if (params[i].type == "Bool") {
        fbb.Bool(params[i].name.c_str(), param_value == "true");
      } else if (params[i].type == "Double") {
        fbb.Double(params[i].name.c_str(), std::stod(param_value));
      } else if (params[i].type == "Float") {
        fbb.Float(params[i].name.c_str(), std::stof(param_value));
      }
    }
  });
  fbb.Finish();
  const std::vector<uint8_t> buffer = fbb.GetBuffer();
  anet_runtime::FlexbufferWrapper wrapper(buffer.data(), buffer.size());
  for (int i = 0; i < param_num; i++) {
    std::string& param_value = params[params_sorted[i]].value;
    if (params[params_sorted[i]].type == "Int") {
      EXPECT_EQ(wrapper.ElementAsInt32(i), std::stoi(param_value));
    } else if (params[params_sorted[i]].type == "Bool") {
      EXPECT_EQ(wrapper.ElementAsBool(i), (param_value == "true"));
    } else if (params[params_sorted[i]].type == "Double") {
      EXPECT_EQ(wrapper.ElementAsDouble(i), std::stod(param_value));
    } else if (params[params_sorted[i]].type == "Float") {
      EXPECT_EQ(wrapper.ElementAsFloat(i), std::stof(param_value));
    }
  }
}

TEST(FlatbufferUtilsTest, TestGetBuiltinCode) {
  flatbuffers::DefaultAllocator allocator;
  {
    flatbuffers::FlatBufferBuilder builder(256, &allocator);
    auto offset = anet_runtime::CreateOperatorCode(
        builder, /*deprecated_builtin_code=*/0, /*custom_code=*/0,
        /*version=*/1, anet_runtime::BuiltinOperator_CONV_2D);
    builder.Finish(offset);
    const anet_runtime::OperatorCode* op_code =
        flatbuffers::GetRoot<anet_runtime::OperatorCode>(builder.GetBufferPointer());
    EXPECT_EQ(anet_runtime::micro::GetBuiltinCode(op_code),
              anet_runtime::BuiltinOperator_CONV_2D);
  }

  {
    flatbuffers::FlatBufferBuilder builder(256, &allocator);
    auto offset = anet_runtime::CreateOperatorCode(
        builder, static_cast<int8_t>(anet_runtime::BuiltinOperator_FULLY_CONNECTED),
        /*custom_code=*/0, /*version=*/1, anet_runtime::BuiltinOperator_ADD);
    builder.Finish(offset);
    const anet_runtime::OperatorCode* op_code =
        flatbuffers::GetRoot<anet_runtime::OperatorCode>(builder.GetBufferPointer());
    EXPECT_EQ(anet_runtime::micro::GetBuiltinCode(op_code),
              anet_runtime::BuiltinOperator_FULLY_CONNECTED);
  }

  {
    flatbuffers::FlatBufferBuilder builder(256, &allocator);
    auto offset = anet_runtime::CreateOperatorCode(
        builder,
        static_cast<int8_t>(
            anet_runtime::BuiltinOperator_PLACEHOLDER_FOR_GREATER_OP_CODES),
        /*custom_code=*/0, /*version=*/1, anet_runtime::BuiltinOperator_BROADCAST_TO);
    builder.Finish(offset);
    const anet_runtime::OperatorCode* op_code =
        flatbuffers::GetRoot<anet_runtime::OperatorCode>(builder.GetBufferPointer());
    EXPECT_EQ(anet_runtime::micro::GetBuiltinCode(op_code),
              anet_runtime::BuiltinOperator_BROADCAST_TO);
  }
}

ANET_RUNTIME_MICRO_TESTS_MAIN
