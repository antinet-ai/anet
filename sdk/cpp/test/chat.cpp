// Chat over the C interface and the C++ wrapper (specs/0059, CPP-1 to CPP-5),
// as the bound program and as a logged-in person.
#include "../include/antinet.hpp"
#include "check.hpp"

#include <chrono>
#include <cstring>
#include <thread>

namespace {

using test::check;
using test::contains;

std::string chat_request(int max_tokens, const std::string &extra = "") {
    return R"({"model":")" + test::setting("ANET_TEST_MODEL_NAME") +
           R"(","messages":[{"role":"user","content":"Describe a boiler feed pump in one sentence."}],"max_tokens":)" +
           std::to_string(max_tokens) + R"(,"temperature":0,"chat_template_kwargs":{"enable_thinking":false})" + extra +
           "}";
}

void the_program_chats_streams_and_calls_a_tool() {
    auto client = antinet::Client::connect();
    const std::string answered = client.chat(chat_request(12));
    check(!test::text_field(answered, "content").empty(), "a completion with text");
    check(test::number_field(answered, "completion_tokens") <= 12, "the completion within its bound");

    std::string streamed;
    std::string finish;
    client.chat_stream(chat_request(12), [&](const std::string &chunk) {
        if (contains(chunk, "\"content\":\"")) {
            streamed += test::text_field(chunk, "content");
        }
        if (contains(chunk, "\"finish_reason\":\"")) {
            finish = test::text_field(chunk, "finish_reason");
        }
    });
    check(!streamed.empty(), "a stream with text");
    check(finish == "stop" || finish == "length", "a stream that ends with a finish reason, not " + finish);

    const std::string tool =
        R"(,"tools":[{"type":"function","function":{"name":"get_weather","description":"The current weather in a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"required")";
    const std::string called = client.chat(chat_request(64, tool));
    check(test::text_field(called, "name") == "get_weather", "a call of get_weather");
    check(contains(test::text_field(called, "arguments"), "city"), "the city among the arguments");
}

void a_persons_session_outlives_an_idle_connection() {
    auto client = antinet::Client::connect();
    client.login(test::setting("ANET_TEST_PERSON"), test::setting("ANET_TEST_PASSWORD"));
    check(test::number_field(client.status(), "threads") >= 1, "the status as the person");
    std::this_thread::sleep_for(std::chrono::seconds(6));
    check(test::number_field(client.status(), "threads") >= 1, "the status 6 s later");
    check(contains(client.chat(chat_request(4)), "\"choices\""), "a chat as the person");
    client.logout();
    check(contains(client.models(), "\"data\""), "the models as the program again");
}

void refusals_are_errors_with_the_service_code() {
    auto client = antinet::Client::connect();
    try {
        client.login(test::setting("ANET_TEST_PERSON"), "not the password");
        check(false, "a wrong password was accepted");
    } catch (const antinet::Error &error) {
        check(error.status() == 401, "a wrong password is 401, not " + std::to_string(error.status()));
    }
    try {
        client.request("POST", "/v1/tasks/no-such-task/load");
        check(false, "an unknown task loaded");
    } catch (const antinet::Error &error) {
        check(error.status() == 404 || error.status() == 503, "an unknown task is 404 or 503");
        check(!error.code().empty(), "an unknown task has the service's code");
    }
    try {
        client.chat(chat_request(4, R"(,"stream":true)"));
        check(false, "a field the client does not read was sent");
    } catch (const antinet::Error &error) {
        check(error.status() == 0 && contains(error.what(), "stream"), "an unread field is refused naming it");
    }
}

void the_c_interface_refuses_null_and_a_missing_socket() {
    AntinetError *error = nullptr;
    AntinetClient *client = antinet_connect(nullptr, &error);
    check(client != nullptr && error == nullptr, "a connection to the service");
    check(!antinet_login(client, nullptr, "password", &error), "a null name refused");
    check(std::strstr(antinet_error_message(error), "name is null") != nullptr, "the refusal names the argument");
    antinet_error_free(error);
    check(!antinet_login(nullptr, "name", "password", &error), "a null client refused");
    antinet_error_free(error);
    antinet_free(client);

    error = nullptr;
    check(antinet_connect("/nowhere/anet.sock", &error) == nullptr, "a missing socket refused");
    check(antinet_error_status(error) == 0, "no status when nothing answered");
    check(std::strstr(antinet_error_message(error), "/nowhere/anet.sock") != nullptr, "the refusal names the socket");
    antinet_error_free(error);
}

void an_exception_in_the_stream_callback_reaches_the_caller() {
    auto client = antinet::Client::connect();
    try {
        client.chat_stream(chat_request(8), [](const std::string &) { throw std::domain_error("stop here"); });
        check(false, "the exception was lost");
    } catch (const std::domain_error &error) {
        check(std::string(error.what()) == "stop here", "the callback's own exception");
    }
    check(contains(client.chat(chat_request(4)), "\"choices\""), "the connection still answers after the stream");
}

void two_threads_share_one_client() {
    auto client = antinet::Client::connect();
    std::string first;
    std::string second;
    std::thread one([&] { first = client.chat(chat_request(4)); });
    std::thread two([&] { second = client.chat(chat_request(4)); });
    one.join();
    two.join();
    check(contains(first, "\"choices\"") && contains(second, "\"choices\""), "both threads answered");
}

}  // namespace

int main() {
    return test::run({
        {"the program chats, streams and calls a tool", the_program_chats_streams_and_calls_a_tool},
        {"a person's session outlives an idle connection", a_persons_session_outlives_an_idle_connection},
        {"refusals are errors with the service code", refusals_are_errors_with_the_service_code},
        {"the C interface refuses null and a missing socket", the_c_interface_refuses_null_and_a_missing_socket},
        {"an exception in the stream callback reaches the caller", an_exception_in_the_stream_callback_reaches_the_caller},
        {"two threads share one client", two_threads_share_one_client},
    });
}
