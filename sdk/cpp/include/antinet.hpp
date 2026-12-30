// The local anet service from C++17 (specs/0059, CPP-4): RAII and
// exceptions over the C interface in antinet.h. Requests and answers are
// JSON text, already checked by the library; parse them with your own JSON
// library.
//
//   auto client = antinet::Client::connect();
//   std::string reply = client.chat(R"({"model": "qwen3", "messages": [{"role": "user", "content": "Hello"}]})");
#ifndef ANTINET_HPP
#define ANTINET_HPP

#include "antinet.h"

#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace antinet {

// A refusal of the service, or a failure to reach it.
class Error : public std::runtime_error {
public:
    Error(int status, std::string code, const std::string &message)
        : std::runtime_error(message), status_(status), code_(std::move(code)) {}

    // The HTTP status of a refusal; 0 when no answer came.
    int status() const noexcept { return status_; }
    // The service's code for a refusal; empty when it gave none.
    const std::string &code() const noexcept { return code_; }

private:
    int status_;
    std::string code_;
};

enum class Action { Confirm, Dismiss, Reassign };

namespace detail {

inline const char *action_name(Action action) {
    switch (action) {
    case Action::Confirm:
        return "confirm";
    case Action::Dismiss:
        return "dismiss";
    case Action::Reassign:
        return "reassign";
    }
    throw std::invalid_argument("unknown action");
}

// Turns the C error into an exception, freeing it.
[[noreturn]] inline void raise(AntinetError *error) {
    if (error == nullptr) {
        throw Error(0, "", "the antinet library reported a failure without an error");
    }
    std::unique_ptr<AntinetError, void (*)(AntinetError *)> owned(error, antinet_error_free);
    const char *code = antinet_error_code(owned.get());
    throw Error(antinet_error_status(owned.get()), code ? code : "", antinet_error_message(owned.get()));
}

// `take` and `check` read `error` by reference: their callers pass the C
// call and `error` as two arguments, whose evaluation order C++ leaves open,
// and MSVC reads a by-value `error` before the call has written it.

// Takes ownership of a returned string, or raises the error.
inline std::string take(char *text, AntinetError *&error) {
    if (text == nullptr) {
        raise(error);
    }
    std::string copy(text);
    antinet_string_free(text);
    return copy;
}

inline void check(bool succeeded, AntinetError *&error) {
    if (!succeeded) {
        raise(error);
    }
}

inline const char *nullable(const std::string &text) { return text.empty() ? nullptr : text.c_str(); }

}  // namespace detail

// A name as one segment of a path: every byte but letters, digits and
// `-._~` is percent-encoded, so `a/b c?` stays one name (specs/0179, SDR-8).
inline std::string path_segment(const std::string &name) {
    static const char hex[] = "0123456789ABCDEF";
    std::string escaped;
    for (const char character : name) {
        const auto byte = static_cast<unsigned char>(character);
        const bool plain = (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') || (byte >= '0' && byte <= '9') ||
                           byte == '-' || byte == '.' || byte == '_' || byte == '~';
        if (plain) {
            escaped += character;
        } else {
            escaped += '%';
            escaped += hex[byte >> 4];
            escaped += hex[byte & 0x0F];
        }
    }
    return escaped;
}

// UTF-8 text as a JSON string with its quotes, for a request written by hand.
inline std::string json_text(const std::string &text) {
    static const char hex[] = "0123456789abcdef";
    std::string written = "\"";
    for (const char character : text) {
        const auto byte = static_cast<unsigned char>(character);
        if (character == '"' || character == '\\') {
            written += '\\';
            written += character;
        } else if (byte < 0x20) {
            written += "\\u00";
            written += hex[byte >> 4];
            written += hex[byte & 0x0F];
        } else {
            written += character;
        }
    }
    written += '"';
    return written;
}

// One connection to the local service. Without login, the service knows the
// caller by its operating-system account; after it, every request is the
// person's. Movable, not copyable; the connection closes with the object.
class Client {
public:
    // Connects to `socket`, else ANET_SOCKET, else this account's personal
    // site, else the platform's default.
    static Client connect(const std::string &socket = "") {
        AntinetError *error = nullptr;
        AntinetClient *client = antinet_connect(detail::nullable(socket), &error);
        if (client == nullptr) {
            detail::raise(error);
        }
        return Client(client);
    }

    void login(const std::string &name, const std::string &password) {
        AntinetError *error = nullptr;
        detail::check(antinet_login(handle(), name.c_str(), password.c_str(), &error), error);
    }

    void logout() {
        AntinetError *error = nullptr;
        detail::check(antinet_logout(handle(), &error), error);
    }

    // Any route; an empty body sends none. The answer is JSON.
    std::string request(const std::string &method, const std::string &path, const std::string &body_json = "") {
        AntinetError *error = nullptr;
        return detail::take(
            antinet_request(handle(), method.c_str(), path.c_str(), detail::nullable(body_json), &error), error);
    }

    std::string chat(const std::string &request_json) {
        AntinetError *error = nullptr;
        return detail::take(antinet_chat(handle(), request_json.c_str(), &error), error);
    }

    // Calls `on_chunk(const std::string &chunk_json)` for each chunk. An
    // exception from `on_chunk` is held, the rest of the stream is read so
    // the connection stays usable, and the exception is rethrown after.
    template <typename OnChunk>
    void chat_stream(const std::string &request_json, OnChunk &&on_chunk) {
        struct Context {
            OnChunk *callback;
            std::exception_ptr thrown;
        } context{&on_chunk, nullptr};
        auto trampoline = [](const char *chunk_json, void *raw) noexcept {
            auto *held = static_cast<Context *>(raw);
            if (held->thrown) {
                return;
            }
            try {
                (*held->callback)(std::string(chunk_json));
            } catch (...) {
                held->thrown = std::current_exception();
            }
        };
        AntinetError *error = nullptr;
        bool succeeded = antinet_chat_stream(handle(), request_json.c_str(), trampoline, &context, &error);
        if (context.thrown) {
            if (error != nullptr) {
                antinet_error_free(error);
            }
            std::rethrow_exception(context.thrown);
        }
        detail::check(succeeded, error);
    }

    // `texts_json` is an array of strings; the answer is an array of vectors.
    std::string embeddings(const std::string &model, const std::string &texts_json) {
        AntinetError *error = nullptr;
        return detail::take(antinet_embeddings(handle(), model.c_str(), texts_json.c_str(), &error), error);
    }

    // A rerank request as JSON, with `query` and `documents` and the optional
    // fields of antinet.h; the answer is the results, best first.
    std::string rerank(const std::string &request_json) {
        AntinetError *error = nullptr;
        return detail::take(antinet_rerank(handle(), request_json.c_str(), &error), error);
    }

    std::string models() { return request("GET", "/v1/models"); }
    std::string status() { return request("GET", "/v1/status"); }
    std::string tasks() { return request("GET", "/v1/tasks"); }
    std::string typed_models() { return request("GET", "/v1/typed/models"); }

    // The routes that set a site up (specs/0179). Names, paths, passwords and
    // fingerprints are plain text; lists and objects are JSON text.

    // Unloads the model unless it is answering a request, which the service
    // refuses with 409 `model_answering`.
    std::string unload_idle_model(const std::string &name) {
        return request("POST", "/v1/models/unload", "{\"model\":" + json_text(name) + ",\"only_when_idle\":true}");
    }
    // Removes every stored version of the model.
    std::string remove_model(const std::string &name) { return request("DELETE", "/v1/models/" + path_segment(name)); }
    // What the model would take of the site's memory with this context:
    // `estimated_bytes` beside `budget_bytes`. Changes nothing.
    std::string judge_model_context(const std::string &name, unsigned context_tokens) {
        return request("GET", limits_path(name) + "/" + std::to_string(context_tokens));
    }
    // `limits_json` holds `context_tokens`, `max_response_tokens`,
    // `max_messages` and `max_tools`; the answer holds the `earlier` limits.
    std::string set_model_limits(const std::string &name, const std::string &limits_json) {
        return request("PUT", limits_path(name), limits_json);
    }
    std::string reset_model_limits(const std::string &name) { return request("DELETE", limits_path(name)); }

    std::string connections() { return request("GET", "/v1/connections"); }
    // Connects a folder or database file by its whole path on the service's
    // machine. `users_json` is `"everyone"` or an array of names; empty
    // leaves a new connection to the caller alone and an earlier one as it is.
    std::string connect_path(const std::string &name, const std::string &path, const std::string &users_json = "") {
        return request("PUT", connection_path(name), "{\"path\":" + json_text(path) + users_field(users_json) + "}");
    }
    // Connects a program: `command_json` is an array of its command with
    // whole paths, `reads_json` an array of folders it may read. It answers
    // nothing until it is approved.
    std::string connect_program(const std::string &name, const std::string &command_json,
                                const std::string &reads_json = "", const std::string &users_json = "") {
        const std::string reads = reads_json.empty() ? "" : ",\"reads\":" + reads_json;
        return request("PUT", connection_path(name),
                       "{\"command\":" + command_json + reads + users_field(users_json) + "}");
    }
    // Starts a connected program and answers what it is now: its
    // `fingerprint`, its `tools` and the `changes` since its approval.
    std::string connected_program(const std::string &name) { return request("GET", connection_path(name) + "/program"); }
    std::string approve_connection(const std::string &name, const std::string &fingerprint) {
        return request("POST", connection_path(name) + "/approve", "{\"fingerprint\":" + json_text(fingerprint) + "}");
    }
    std::string remove_connection(const std::string &name) { return request("DELETE", connection_path(name)); }

    // The people and programs of a company site.
    std::string people() { return request("GET", "/v1/people"); }
    // `roles_json` is an array of `operator`, `engineer`, `admin` or the
    // standard role names.
    void add_person(const std::string &name, const std::string &password, const std::string &roles_json) {
        request("POST", "/v1/people",
                "{\"name\":" + json_text(name) + ",\"password\":" + json_text(password) + ",\"roles\":" + roles_json + "}");
    }
    void set_person_roles(const std::string &name, const std::string &roles_json) {
        request("PUT", "/v1/people/" + path_segment(name) + "/roles", "{\"roles\":" + roles_json + "}");
    }
    void remove_person(const std::string &name) { request("DELETE", "/v1/people/" + path_segment(name)); }
    std::string programs() { return request("GET", "/v1/programs"); }
    // Whatever runs as `account_json`, `{"os":"unix","uid":1000}` or
    // `{"os":"windows","sid":"S-1-..."}`, signs in as the program.
    void add_program(const std::string &name, const std::string &account_json) {
        request("POST", "/v1/programs", "{\"name\":" + json_text(name) + ",\"account\":" + account_json + "}");
    }
    void remove_program(const std::string &name) { request("DELETE", "/v1/programs/" + path_segment(name)); }

    // Opens the address for editors on a personal site's machine, moves it
    // to `port` (0 leaves the port to the service) or replaces its key; the
    // answer holds the `key` when one was made.
    std::string open_editor_address(unsigned port = 0, bool new_key = false) {
        const std::string wanted_port = port == 0 ? "" : ",\"port\":" + std::to_string(port);
        return request("PUT", "/v1/editor",
                       std::string("{\"new_key\":") + (new_key ? "true" : "false") + wanted_port + "}");
    }
    // Closes the address and forgets its key. Answers whether it was open.
    bool close_editor_address() {
        return request("DELETE", "/v1/editor").find("\"closed\":true") != std::string::npos;
    }

    std::string decide(const std::string &task, const std::string &case_json) {
        AntinetError *error = nullptr;
        return detail::take(antinet_decide(handle(), task.c_str(), case_json.c_str(), &error), error);
    }

    // Waits until the explanation is written or has failed.
    std::string explanation(const std::string &task, const std::string &decision_id) {
        AntinetError *error = nullptr;
        return detail::take(antinet_explanation(handle(), task.c_str(), decision_id.c_str(), &error), error);
    }

    // `assignee` is required for Reassign and must be empty otherwise.
    void act(const std::string &task, const std::string &decision_id, Action action, const std::string &assignee = "",
             const std::string &comment = "") {
        AntinetError *error = nullptr;
        detail::check(antinet_act(handle(), task.c_str(), decision_id.c_str(), detail::action_name(action),
                                      detail::nullable(assignee), detail::nullable(comment), &error),
                      error);
    }

    std::string decide_typed(const std::string &model, const std::string &state_json,
                             const std::string &questions_json) {
        AntinetError *error = nullptr;
        return detail::take(antinet_decide_typed(handle(), model.c_str(), state_json.c_str(),
                                                     questions_json.c_str(), &error),
                            error);
    }

    void act_typed(const std::string &model, const std::string &decision_id, Action action,
                   const std::string &assignee = "", const std::string &comment = "") {
        AntinetError *error = nullptr;
        detail::check(antinet_act_typed(handle(), model.c_str(), decision_id.c_str(), detail::action_name(action),
                                            detail::nullable(assignee), detail::nullable(comment), &error),
                      error);
    }

private:
    static std::string limits_path(const std::string &name) { return "/v1/models/" + path_segment(name) + "/limits"; }
    static std::string connection_path(const std::string &name) { return "/v1/connections/" + path_segment(name); }
    static std::string users_field(const std::string &users_json) {
        return users_json.empty() ? "" : ",\"users\":" + users_json;
    }

    explicit Client(AntinetClient *client) : client_(client, antinet_free) {}

    AntinetClient *handle() const {
        if (!client_) {
            throw std::logic_error("this antinet::Client was moved from");
        }
        return client_.get();
    }

    std::unique_ptr<AntinetClient, void (*)(AntinetClient *)> client_;
};

}  // namespace antinet

#endif
