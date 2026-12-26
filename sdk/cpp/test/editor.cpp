// The address for editors over the C++ wrapper, as the owner of a personal
// site (specs/0179, SDR-5): opened on a port with a key, its key replaced,
// closed.
#include "../include/anet_client.hpp"
#include "check.hpp"

namespace {

using test::check;
using test::contains;

void the_owner_opens_the_address_replaces_its_key_and_closes_it() {
    const unsigned port = static_cast<unsigned>(std::stoul(test::setting("ANET_TEST_EDITOR_PORT")));
    auto owner = anet::Client::connect();
    const std::string opened = owner.open_editor_address(port);
    check(test::number_field(opened, "port") == port, "the port asked for");
    check(test::text_field(opened, "base_url") == "http://127.0.0.1:" + std::to_string(port), "the address");
    const std::string key = test::text_field(opened, "key");
    check(key.size() == 64, "a key");
    const std::string kept = owner.open_editor_address();
    check(test::number_field(kept, "port") == port, "the port is kept");
    check(!contains(kept, "\"key\""), "the key is shown once");
    const std::string replaced = test::text_field(owner.open_editor_address(0, true), "key");
    check(replaced.size() == 64 && replaced != key, "a new key");
    check(owner.close_editor_address(), "the address was open");
    check(!owner.close_editor_address(), "the address was closed already");
}

}  // namespace

int main() {
    return test::run({
        {"the owner opens the address, replaces its key and closes it",
         the_owner_opens_the_address_replaces_its_key_and_closes_it},
    });
}
