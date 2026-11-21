/*!
 * Copyright (c) 2021-2023 by Contributors
 * \file postprocessor.h
 * \brief Functions to post-process prediction results
 */

#ifndef SRC_Predictor_POSTPROCESSOR_H_
#define SRC_Predictor_POSTPROCESSOR_H_

#include <cstdint>
#include <string>

namespace anet_trees {

class Model;

namespace predictor {

template <typename InputT>
using PostProcessorFunc = void (*)(anet_trees::Model const&, std::int32_t, InputT*);

template <typename InputT>
PostProcessorFunc<InputT> GetPostProcessorFunc(std::string const& name);

extern template PostProcessorFunc<float> GetPostProcessorFunc(std::string const& name);
extern template PostProcessorFunc<double> GetPostProcessorFunc(std::string const& name);

}  // namespace predictor
}  // namespace anet_trees

#endif  // SRC_Predictor_POSTPROCESSOR_H_
