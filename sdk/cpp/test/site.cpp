// Setting a company site up over the C++ wrapper (specs/0179, SDR-1 to
// SDR-10): a folder and a program are connected, a model gets limits of its
// own, and people and programs are added and removed. Each test leaves the
// site as it found it, since the other SDKs' suites run on the same one.
#include "../include/antinet.hpp"
#include "check.hpp"

#include <cstdlib>

namespace {

using test::check;
using test::contains;

const std::string weak_password = "pw-7391";
const std::string password = "nine quiet lanterns at dusk";
const std::string limits = R"({"context_tokens":2048,"max_response_tokens":256,"max_messages":32,"max_tools":4})";

antinet::Client person(const char *name_setting, const char *password_setting = "ANET_TEST_PASSWORD") {
    auto client = antinet::Client::connect();
    client.login(test::setting(name_setting), test::setting(password_setting));
    return client;
}

antinet::Client security_admin() { return person("ANET_TEST_SECURITY_ADMIN", "ANET_TEST_SECURITY_ADMIN_PASSWORD"); }

bool lists(const std::string &listed, const std::string &name) { return contains(listed, "\"name\":\"" + name + "\""); }

// The refusal of `attempt`, which must not succeed.
template <typename Attempt> antinet::Error refusal(Attempt &&attempt) {
    try {
        attempt();
    } catch (const antinet::Error &error) {
        return error;
    }
    throw std::runtime_error("the service answered what it should refuse");
}

// The library writes an object's fields in its own order, so each is read by name.
bool holds_the_limits(const std::string &answer) {
    return test::number_field(answer, "context_tokens") == 2048 && test::number_field(answer, "max_response_tokens") == 256 &&
           test::number_field(answer, "max_messages") == 32 && test::number_field(answer, "max_tools") == 4;
}

void names_and_text_are_written_as_paths_and_json_take_them() {
    check(antinet::path_segment("a/b c?") == "a%2Fb%20c%3F", "a name is one escaped segment");
    check(antinet::path_segment("cpp-notes_1.txt~") == "cpp-notes_1.txt~", "plain names stay as they are");
    check(antinet::json_text("a \"b\" \\ c\n") == "\"a \\\"b\\\" \\\\ c\\u000a\"", "text is written as a JSON string");
}

void a_folder_is_connected_listed_and_removed() {
    const std::string folder = test::setting("ANET_TEST_FOLDER");
    auto admin = person("ANET_TEST_CONFIGURE_ADMIN");
    const std::string made = admin.connect_path("cpp-notes", folder, R"("everyone")");
    check(test::text_field(made, "name") == "cpp-notes", "the connection's name");
    check(test::text_field(made, "kind") == "folder", "a folder");
    check(test::text_field(made, "path") == folder, "its path");
    check(test::text_field(made, "users") == "everyone", "for everyone");
    check(test::text_field(admin.connect_path("cpp-notes", folder), "users") == "everyone", "its users are kept");
    check(lists(admin.connections(), "cpp-notes"), "the connection is listed");
    check(contains(admin.remove_connection("cpp-notes"), "\"removed\":true"), "the connection is removed");
    check(!lists(admin.connections(), "cpp-notes"), "the connection is gone");
    check(refusal([&] { admin.remove_connection("cpp-notes"); }).status() == 404, "a second removal finds nothing");
}

void a_program_is_connected_shown_and_approved() {
    const char *program = std::getenv("ANET_TEST_PROGRAM");
    if (program == nullptr || *program == '\0') {
        std::cout << "# skipped: the keeper's test program does not run on this system" << std::endl;
        return;
    }
    const std::string command =
        "[" + antinet::json_text(program) + "," + antinet::json_text(test::setting("ANET_TEST_PROGRAM_FOLDER")) + "]";
    const std::string users = "[" + antinet::json_text(test::setting("ANET_TEST_OPERATOR")) + "]";
    auto admin = person("ANET_TEST_CONFIGURE_ADMIN");
    const std::string made = admin.connect_program("cpp-letters", command, "", users);
    check(test::text_field(made, "kind") == "program", "a program");
    check(contains(made, "\"users\":" + users), "for the operator alone");
    const std::string shown = admin.connected_program("cpp-letters");
    const std::string fingerprint = test::text_field(shown, "fingerprint");
    check(fingerprint.size() == 64, "a fingerprint");
    check(!contains(shown, "\"tools\":[]"), "the program's tools are shown");
    const std::string approved = admin.approve_connection("cpp-letters", fingerprint);
    check(test::text_field(approved, "name") == "cpp-letters", "the approved connection");
    check(!contains(approved, "\"problem\""), "nothing stands in its way");
    check(contains(admin.remove_connection("cpp-letters"), "\"removed\":true"), "the program is removed");
}

void a_model_gets_limits_of_its_own_and_gives_them_back() {
    const std::string model = test::setting("ANET_TEST_MODEL");
    auto admin = person("ANET_TEST_CONFIGURE_ADMIN");
    const std::string judged = admin.judge_model_context(model, 2048);
    check(test::text_field(judged, "model") == model, "the judged model");
    check(test::number_field(judged, "context_tokens") == 2048, "the judged context");
    check(test::number_field(judged, "estimated_bytes") > 0, "an estimate");
    check(test::number_field(judged, "budget_bytes") > 0, "the site's memory");
    const std::string changed = admin.set_model_limits(model, limits);
    check(holds_the_limits(changed), "the model's own limits");
    check(contains(changed, "\"earlier\":null"), "it had none before");
    const std::string reset = admin.reset_model_limits(model);
    check(contains(reset, "\"limits\":null"), "the site's limits again");
    check(holds_the_limits(reset), "the limits it had");
    check(test::text_field(admin.unload_idle_model(model), "model") == model, "the unloaded model");
}

void people_and_programs_are_added_and_removed() {
    auto admin = security_admin();
    admin.add_person("cpp-sam", password, R"(["operator"])");
    check(contains(admin.people(), R"("name":"cpp-sam","roles":["operator"])"), "the person with the role");
    {
        auto sam = antinet::Client::connect();
        sam.login("cpp-sam", password);
        check(contains(sam.models(), "\"id\""), "the person sees the models");
    }
    admin.set_person_roles("cpp-sam", R"(["engineer"])");
    check(contains(admin.people(), R"("name":"cpp-sam","roles":["engineer"])"), "the changed role");
    admin.remove_person("cpp-sam");
    check(!lists(admin.people(), "cpp-sam"), "the person is gone");

    admin.add_program("cpp-planner", test::setting("ANET_TEST_ACCOUNT"));
    check(lists(admin.programs(), "cpp-planner"), "the program is listed");
    admin.remove_program("cpp-planner");
    check(!lists(admin.programs(), "cpp-planner"), "the program is gone");
}

void a_refusal_is_the_services_and_holds_no_password() {
    {
        auto operator_client = person("ANET_TEST_OPERATOR");
        const antinet::Error refused =
            refusal([&] { operator_client.add_person("cpp-sam", password, R"(["operator"])"); });
        check(refused.status() == 403 && refused.code() == "refused", "an operator adds nobody");
        check(!contains(refused.what(), password), "the refusal holds no password");
    }
    auto admin = security_admin();
    const antinet::Error weak = refusal([&] { admin.add_person("cpp-sam", weak_password, R"(["operator"])"); });
    check(weak.status() == 400, "a short password is refused");
    check(!contains(weak.what(), weak_password), "the refusal holds no password");
    check(!lists(admin.people(), "cpp-sam"), "nobody was added");
}

}  // namespace

int main() {
    return test::run({
        {"names and text are written as paths and JSON take them", names_and_text_are_written_as_paths_and_json_take_them},
        {"a folder is connected, listed and removed", a_folder_is_connected_listed_and_removed},
        {"a program is connected, shown and approved", a_program_is_connected_shown_and_approved},
        {"a model gets limits of its own and gives them back", a_model_gets_limits_of_its_own_and_gives_them_back},
        {"people and programs are added and removed", people_and_programs_are_added_and_removed},
        {"a refusal is the service's and holds no password", a_refusal_is_the_services_and_holds_no_password},
    });
}
