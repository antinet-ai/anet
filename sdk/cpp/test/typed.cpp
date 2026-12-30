// Typed decisions over the C++ wrapper (specs/0059, CPP-2): three questions
// answered, one answer acted on by an Operator.
#include "../include/antinet.hpp"
#include "check.hpp"

namespace {

using test::check;
using test::contains;

void three_questions_are_answered_and_one_answer_is_acted_on() {
    const std::string model = test::setting("ANET_TEST_TYPED_MODEL_NAME");
    auto program = antinet::Client::connect();
    check(contains(program.typed_models(), "\"name\":\"" + model + "\""), "the model is listed");
    program.request("POST", "/v1/typed/models/" + model + "/load");

    const std::string decided = program.decide_typed(
        model, R"("Third time this year you've double-charged me. I want my money back today.")",
        R"({"intent":{"type":"choice","criteria":{"refund":"Wants money back","invoice":"Needs an invoice","other":"Anything else"},"instructions":"What does the customer want?"},)"
        R"("urgent":{"type":"noul","instructions":"Is this urgent?"},)"
        R"("frustration":{"type":"score","criteria":["calm","annoyed","angry"],"instructions":"How frustrated is the customer?"}})");
    check(test::text_field(decided, "model") == model, "the model named");
    check(contains(decided, "\"state_truncated\":false"), "the state was read whole");
    check(test::number_field(decided, "input_tokens") > 0, "tokens counted");
    check(contains(decided, "\"type\":\"choice\",\"value\":\""), "the choice is a label");
    check(contains(decided, "\"type\":\"noul\",\"value\":"), "the yes-or-no is a number");
    check(contains(decided, "\"type\":\"score\",\"value\":"), "the score is a number");

    const auto intent = decided.find("\"question\":\"intent\"");
    check(intent != std::string::npos, "the intent answer");
    const std::string intent_id = test::text_field(decided.substr(intent), "decision_id");

    try {
        program.act_typed(model, intent_id, antinet::Action::Confirm);
        check(false, "the program acted");
    } catch (const antinet::Error &error) {
        check(error.status() == 403, "programs never act");
    }
    auto operator_client = antinet::Client::connect();
    operator_client.login(test::setting("ANET_TEST_OPERATOR"), test::setting("ANET_TEST_PASSWORD"));
    operator_client.act_typed(model, intent_id, antinet::Action::Confirm);

    program.request("POST", "/v1/typed/models/" + model + "/unload");
}

}  // namespace

int main() {
    return test::run({{"three questions are answered and one answer is acted on",
                       three_questions_are_answered_and_one_answer_is_acted_on}});
}
