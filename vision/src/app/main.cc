// main — main implementation.

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "app/application.h"

int main(int argc, char* argv[]) {
    const char* development_switch = std::getenv("ANET_VISION_DEVELOPMENT");
    if (development_switch == nullptr || std::strcmp(development_switch, "1") != 0) {
        std::fprintf(stderr,
                     "anet-vision: this is a development build that must not run at a site: it has no anet-access "
                     "login, no model signature check and listens on every interface until specs/0031 is "
                     "implemented. Set ANET_VISION_DEVELOPMENT=1 to run it on a development machine.\n");
        return EXIT_FAILURE;
    }

    anet::vision::app::Application app("AnetVision");

    return app.run("..");
}
