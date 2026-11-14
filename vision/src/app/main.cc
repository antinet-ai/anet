// main — main implementation.

#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "app/application.h"

int main(int /*argc*/, char* /*argv*/[]) {
    const char* development_switch = std::getenv("ANET_VISION_DEVELOPMENT");
    if (development_switch == nullptr || std::strcmp(development_switch, "1") != 0) {
        std::fprintf(stderr,
                     "anet-vision: this is a development build that must not run at a site: models load without a "
                     "signature check, camera passwords are stored as imported and outbound connections are on by "
                     "default until specs/0032 and specs/0033 are implemented, and specs/0033 withdraws this switch. "
                     "Set ANET_VISION_DEVELOPMENT=1 to run it on a development machine.\n");
        return EXIT_FAILURE;
    }

    struct stat channel_status {};
    if (fstat(STDIN_FILENO, &channel_status) != 0 || !S_ISSOCK(channel_status.st_mode)) {
        std::fprintf(stderr,
                     "anet-vision: standard input is not the service channel: anet-vision runs only as a worker "
                     "that anet serve --vision starts, and opens no port of its own.\n");
        return EXIT_FAILURE;
    }

    anet::vision::app::Application app("AnetVision");

    return app.run(STDIN_FILENO);
}
