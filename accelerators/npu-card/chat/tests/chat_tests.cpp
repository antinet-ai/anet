// Tests of the card's chat library that need no card (specs/0093 CCI-5): the continuation rule,
// and the tool-call parser on the chat template a compiled language model carries.
//
// Usage: anet-card-chat-tests <compiled language model>

#include "generation_context/generation_context.hpp"
#include "tool_parsers/tool_call_parser.hpp"

#include <anet_accel/buffer.hpp>
#include <anet_accel/hef.hpp>

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <unordered_set>
#include <vector>

namespace
{

int failures = 0;

void check(bool condition, const std::string &what)
{
    std::printf("%s %s\n", condition ? "ok  " : "FAIL", what.c_str());
    if (!condition) {
        ++failures;
    }
}

std::string message(const std::string &role, const std::string &content)
{
    return nlohmann::json{{"role", role}, {"content", content}}.dump();
}

void the_continuation_rule()
{
    using anet_card_chat::GenerationContext;
    const std::vector<std::string> history = {message("user", "Name one pump."), message("assistant", "A gear pump.")};
    std::vector<std::string> grown = history;
    grown.push_back(message("user", "Another?"));

    const auto continued = GenerationContext::continuation_messages(history, grown, false);
    check(continued.has_value() && continued->size() == 1 && (*continued)[0] == grown.back(),
        "a request that only adds messages continues with the new ones");
    check(!GenerationContext::continuation_messages(history, grown, true).has_value(),
        "a request with tools starts fresh");
    check(!GenerationContext::continuation_messages(history, history, false).has_value(),
        "the same messages again start fresh");
    std::vector<std::string> changed = grown;
    changed[0] = message("user", "Name one valve.");
    check(!GenerationContext::continuation_messages(history, changed, false).has_value(),
        "a changed earlier message starts fresh");
    check(!GenerationContext::continuation_messages({}, {}, false).has_value(), "nothing to send starts fresh");
    const auto first = GenerationContext::continuation_messages({}, grown, false);
    check(first.has_value() && first->size() == grown.size(), "a first request after an empty history continues whole");
}

std::string chat_template_of(const char *model_path)
{
    std::ifstream file(model_path, std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (bytes.empty()) {
        std::fprintf(stderr, "the model %s could not be read\n", model_path);
        std::exit(2);
    }
    const std::unordered_set<std::string> configuration = {"hailo-config.json"};
    auto parsed = anet_accel_rt::Hef::parse_hef_for_transfer(anet_accel_rt::MemoryView(bytes.data(), bytes.size()),
        configuration);
    if (!parsed) {
        std::fprintf(stderr, "the model %s does not parse\n", model_path);
        std::exit(2);
    }
    const auto &buffer = parsed.value().local_resources_buffers.at("hailo-config.json");
    const auto config = nlohmann::json::parse(std::string(reinterpret_cast<const char *>(buffer->data()), buffer->size()));
    return config.at("chat_template").get<std::string>();
}

void the_tool_call_parser(const char *model_path)
{
    using anet_card_chat::ToolCallParser;
    const auto chat_template = chat_template_of(model_path);
    check(!chat_template.empty(), "the model carries a chat template");
    const auto supports_tools = ToolCallParser::does_template_support_tools(chat_template);
    check(supports_tools.has_value() && *supports_tools, "the template is probed as taking tools");

    const ToolCallParser parser(chat_template);
    const auto plain = parser.parse("The feed pump runs at 40 bar.");
    check(plain.tool_calls.empty() && plain.content == "The feed pump runs at 40 bar.", "plain text is content");

    const auto call = parser.parse(R"({"name": "pump_status", "parameters": {"pump": 3}})");
    check(call.tool_calls.size() == 1 && call.tool_calls[0].name == "pump_status" &&
            call.tool_calls[0].arguments == nlohmann::json{{"pump", 3}},
        "a tool call in the template's form is parsed with its arguments");
    const auto broken = parser.parse(R"({"name": "pump_status", "parameters": {"pump": )");
    check(broken.tool_calls.empty(), "a cut tool call is not a tool call");
}

} // namespace

int main(int argc, char **argv)
{
    if (argc != 2) {
        std::fprintf(stderr, "usage: anet-card-chat-tests <compiled language model>\n");
        return 2;
    }
    the_continuation_rule();
    the_tool_call_parser(argv[1]);
    std::printf("%d failed\n", failures);
    return failures == 0 ? 0 : 1;
}
