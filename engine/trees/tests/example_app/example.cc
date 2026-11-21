/*!
 * Copyright (c) 2023 by Contributors
 * \file example.cc
 * \brief Test using AnetTrees as a C++ library
 */
#include <iostream>
#include <memory>
#include <vector>

#include <anet_trees/c_api.h>
#include <anet_trees/enum/operator.h>
#include <anet_trees/enum/task_type.h>
#include <anet_trees/enum/typeinfo.h>
#include <anet_trees/model_builder.h>
#include <anet_trees/tree.h>

int main(void) {
  std::cout << "ANET_TREES_VERSION = " << ANET_TREES_VERSION << std::endl;
  auto builder = anet_trees::model_builder::GetModelBuilder(anet_trees::TypeInfo::kFloat32,
      anet_trees::TypeInfo::kFloat32,
      anet_trees::model_builder::Metadata{2, anet_trees::TaskType::kRegressor, false, 1, {1}, {1, 1}},
      anet_trees::model_builder::TreeAnnotation{1, {0}, {0}},
      anet_trees::model_builder::PostProcessorFunc{"identity"}, std::vector<double>{0.0});
  builder->StartTree();
  builder->StartNode(0);
  builder->NumericalTest(0, 0.0, true, anet_trees::Operator::kLT, 1, 2);
  builder->EndNode();
  builder->StartNode(1);
  builder->LeafScalar(-1.0);
  builder->EndNode();
  builder->StartNode(2);
  builder->LeafScalar(1.0);
  builder->EndNode();
  builder->EndTree();

  auto model = builder->CommitModel();
  std::cout << model->GetNumTree() << std::endl;
  return 0;
}
