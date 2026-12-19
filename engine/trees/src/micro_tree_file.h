/*!
 * \file micro_tree_file.h
 * \brief Writes a model as the micro tree file a microcontroller reads (specs/0112, ES3-16). The
 *        layout is the one micro/include/anet_micro_trees.h describes.
 */
#ifndef ANET_TREES_MICRO_TREE_FILE_H_
#define ANET_TREES_MICRO_TREE_FILE_H_

#include <cstdint>
#include <vector>

#include <anet_trees/tree.h>

namespace anet_trees {

/*! \brief The file's bytes; throws when the model has a feature the file cannot carry. */
std::vector<std::uint8_t> WriteMicroTreeFile(Model const& model);

}  // namespace anet_trees

#endif  // ANET_TREES_MICRO_TREE_FILE_H_
