// A vendor's program built against the installed release (specs/0060,
// RLC-4): `run.sh` compiles it with the headers and the library from
// /opt/anet/current, and runs it as an account in the group anet. It logs
// the person named by its arguments in and prints the service's status.
#include "antinet.hpp"

#include <iostream>

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "usage: client <person> <password>" << std::endl;
        return 2;
    }
    try {
        auto client = antinet::Client::connect();
        client.login(argv[1], argv[2]);
        std::cout << client.status() << std::endl;
        return 0;
    } catch (const antinet::Error &error) {
        std::cerr << "anet: " << error.what() << " (status " << error.status() << ")" << std::endl;
        return 1;
    }
}
