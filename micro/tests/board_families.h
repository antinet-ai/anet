#ifndef ANET_MICRO_TESTS_BOARD_FAMILIES_H
#define ANET_MICRO_TESTS_BOARD_FAMILIES_H

#include <cstddef>
#include <cstdint>

// The signed models a board-families image carries, generated at configure time from the list
// micro/scripts/run-stm32f401-suite writes (specs/0132, F4-5).
enum class BoardFamilyKind { kNetwork, kTrees };

struct BoardFamilyModel {
  const char* name;
  BoardFamilyKind kind;
  const uint8_t* model;
  size_t model_size;
  const uint8_t* signature;
  // A network's input tensors in order, or a tree ensemble's rows one after another.
  const uint8_t* input;
  size_t input_size;
};

extern const BoardFamilyModel kBoardFamilyModels[];
extern const size_t kBoardFamilyModelCount;
extern const uint8_t anet_board_family_device_key[];

#endif
