#include "anet_runtime/micro/examples/person_detection/image_provider.h"

#include "anet_runtime/micro/examples/person_detection/model_settings.h"

AnetRuntimeStatus GetImage(int image_width, int image_height, int channels,
                      int8_t* image_data) {
  for (int i = 0; i < image_width * image_height * channels; ++i) {
    image_data[i] = 0;
  }
  return kAnetRuntimeOk;
}
