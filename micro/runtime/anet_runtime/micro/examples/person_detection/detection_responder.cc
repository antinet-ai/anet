#include "anet_runtime/micro/examples/person_detection/detection_responder.h"

#include "anet_runtime/micro/micro_log.h"

// This dummy implementation writes person and no person scores to the error
// console. Real applications will want to take some custom action instead, and
// should implement their own versions of this function.
void RespondToDetection(int8_t person_score, int8_t no_person_score) {
  MicroPrintf("person score:%d no person score %d", person_score,
              no_person_score);
}
