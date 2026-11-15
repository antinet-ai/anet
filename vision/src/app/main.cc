// main — main implementation.

#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>

#include "app/application.h"

int main(int /*argc*/, char* /*argv*/[]) {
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
