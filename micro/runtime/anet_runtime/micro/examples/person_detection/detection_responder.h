// Provides an interface to take an action based on the output from the person
// detection model.

#ifndef ANET_RUNTIME_MICRO_EXAMPLES_PERSON_DETECTION_DETECTION_RESPONDER_H_
#define ANET_RUNTIME_MICRO_EXAMPLES_PERSON_DETECTION_DETECTION_RESPONDER_H_

#include "anet_runtime/micro/micro_common.h"

// Called every time the results of a person detection run are available. The
// `person_score` has the numerical confidence that the captured image contains
// a person, and `no_person_score` has the numerical confidence that the image
// does not contain a person. Typically if person_score > no person score, the
// image is considered to contain a person.  This threshold may be adjusted for
// particular applications.
void RespondToDetection(int8_t person_score, int8_t no_person_score);

#endif  // ANET_RUNTIME_MICRO_EXAMPLES_PERSON_DETECTION_DETECTION_RESPONDER_H_
