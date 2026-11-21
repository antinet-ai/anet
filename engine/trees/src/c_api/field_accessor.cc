/*!
 * Copyright (c) 2023 by Contributors
 * \file field_accessor.cc
 * \brief C API for accessing fields in AnetTrees model
 */

#include <anet_trees/c_api.h>
#include <anet_trees/c_api_error.h>
#include <anet_trees/tree.h>

int AnetTreesGetHeaderField(
    AnetTreesModelHandle model, char const* name, AnetTreesPyBufferFrame* out_frame) {
  API_BEGIN();
  auto* model_ = static_cast<anet_trees::Model*>(model);
  *out_frame = model_->GetHeaderField(name);
  API_END();
}

int AnetTreesGetTreeField(AnetTreesModelHandle model, uint64_t tree_id, char const* name,
    AnetTreesPyBufferFrame* out_frame) {
  API_BEGIN();
  auto* model_ = static_cast<anet_trees::Model*>(model);
  *out_frame = model_->GetTreeField(tree_id, name);
  API_END();
}

int AnetTreesSetHeaderField(
    AnetTreesModelHandle model, char const* name, AnetTreesPyBufferFrame frame) {
  API_BEGIN();
  auto* model_ = static_cast<anet_trees::Model*>(model);
  model_->SetHeaderField(name, frame);
  API_END();
}

int AnetTreesSetTreeField(
    AnetTreesModelHandle model, uint64_t tree_id, char const* name, AnetTreesPyBufferFrame frame) {
  API_BEGIN();
  auto* model_ = static_cast<anet_trees::Model*>(model);
  model_->SetTreeField(tree_id, name, frame);
  API_END();
}
