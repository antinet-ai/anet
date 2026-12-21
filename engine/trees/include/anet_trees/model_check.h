/*!
 * \file model_check.h
 * \brief Checks a deserialized model before its first prediction (specs/0081 TRE-4).
 */
#ifndef ANET_TREES_MODEL_CHECK_H_
#define ANET_TREES_MODEL_CHECK_H_

#include <cstddef>
#include <cstdint>

namespace anet_trees {

class Model;

/*! \brief The most features, targets or classes per target a model may declare. */
constexpr std::int32_t kMaxModelDimension = 1 << 20;
/*! \brief The most trees a model may hold. */
constexpr std::size_t kMaxTreeCount = std::size_t{1} << 20;
/*! \brief The deepest a tree may be, so traversal ends and stays cheap. */
constexpr std::int32_t kMaxTreeDepth = 512;

/*!
 * \brief Throws Error naming the tree, the node and the failed check when the model could read
 *        out of bounds, loop, or write outside its output during prediction.
 */
void CheckModelForPrediction(Model const& model);

}  // namespace anet_trees

#endif  // ANET_TREES_MODEL_CHECK_H_
