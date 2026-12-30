// The decision loop over the C++ wrapper (specs/0059, CPP-2, CPP-4): the
// program decides, a person acts, an observer reads the records.
#include "../include/antinet.hpp"
#include "check.hpp"

namespace {

using test::check;
using test::contains;

antinet::Client person(const char *name_setting) {
    auto client = antinet::Client::connect();
    client.login(test::setting(name_setting), test::setting("ANET_TEST_PASSWORD"));
    return client;
}

void a_case_goes_to_a_person_who_acts_and_the_records_hold_it() {
    const std::string task = test::setting("ANET_TEST_TASK");
    auto program = antinet::Client::connect();
    check(contains(program.tasks(), "\"name\":\"" + task + "\""), "the task is listed");
    check(contains(program.request("POST", "/v1/tasks/" + task + "/load"), "\"loaded\":true"), "the task loads");

    const std::string decision = program.decide(task, test::setting("ANET_TEST_CALM_CASE"));
    const std::string id = test::text_field(decision, "id");
    check(id.size() == 64, "a decision id");
    check(contains(decision, "\"to_person\":true"), "the calm case goes to a person");
    check(test::text_field(decision, "label") == "not-real", "the label");
    check(test::number_field(decision, "confidence") < test::number_field(decision, "threshold"), "below the threshold");

    const std::string explanation = program.explanation(task, id);
    check(test::text_field(explanation, "outcome") == "written", "the explanation is written: " + explanation);
    check(!test::text_field(explanation, "text").empty(), "the explanation has text");

    try {
        program.act(task, id, antinet::Action::Confirm);
        check(false, "the program acted");
    } catch (const antinet::Error &error) {
        check(error.status() == 403, "programs never act");
    }
    try {
        program.act(task, id, antinet::Action::Reassign);
        check(false, "a reassignment without an assignee was sent");
    } catch (const antinet::Error &error) {
        check(error.status() == 0 && contains(error.what(), "assignee"), "the missing assignee is named");
    }

    person("ANET_TEST_OPERATOR").act(task, id, antinet::Action::Reassign, "night shift", "check the seal");

    const std::string records = person("ANET_TEST_OBSERVER").request("GET", "/v1/records");
    check(contains(records, "\"id\":\"" + id + "\""), "the records hold the decision");
    check(contains(records, "\"decision\":\"" + id + "\""), "the records hold the action");
    check(contains(records, "\"assignee\":\"night shift\""), "the records hold the assignee");
}

}  // namespace

int main() {
    return test::run({{"a case goes to a person who acts and the records hold it",
                       a_case_goes_to_a_person_who_acts_and_the_records_hold_it}});
}
