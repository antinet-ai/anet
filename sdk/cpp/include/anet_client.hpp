// The local anet service from C++17 (specs/0059, CPP-4): RAII and
// exceptions over the C interface in anet_client.h. Requests and answers are
// JSON text, already checked by the library; parse them with your own JSON
// library.
//
//   auto client = anet::Client::connect();
//   std::string reply = client.chat(R"({"model": "qwen3", "messages": [{"role": "user", "content": "Hello"}]})");
#ifndef ANET_CLIENT_HPP
#define ANET_CLIENT_HPP

#include "anet_client.h"

#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace anet {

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
[[noreturn]] inline void raise(AnetError *error) {
    if (error == nullptr) {
        throw Error(0, "", "the anet library reported a failure without an error");
    }
    std::unique_ptr<AnetError, void (*)(AnetError *)> owned(error, anet_error_free);
    const char *code = anet_error_code(owned.get());
    throw Error(anet_error_status(owned.get()), code ? code : "", anet_error_message(owned.get()));
}

// `take` and `check` read `error` by reference: their callers pass the C
// call and `error` as two arguments, whose evaluation order C++ leaves open,
// and MSVC reads a by-value `error` before the call has written it.

// Takes ownership of a returned string, or raises the error.
inline std::string take(char *text, AnetError *&error) {
    if (text == nullptr) {
        raise(error);
    }
    std::string copy(text);
    anet_string_free(text);
    return copy;
}

inline void check(bool succeeded, AnetError *&error) {
    if (!succeeded) {
        raise(error);
    }
}

inline const char *nullable(const std::string &text) { return text.empty() ? nullptr : text.c_str(); }

}  // namespace detail

// One connection to the local service. Without login, the service knows the
// caller by its operating-system account; after it, every request is the
// person's. Movable, not copyable; the connection closes with the object.
class Client {
public:
    // Connects to `socket`, else ANET_SOCKET, else this account's personal
    // site, else the platform's default.
    static Client connect(const std::string &socket = "") {
        AnetError *error = nullptr;
        AnetClient *client = anet_client_connect(detail::nullable(socket), &error);
        if (client == nullptr) {
            detail::raise(error);
        }
        return Client(client);
    }

    void login(const std::string &name, const std::string &password) {
        AnetError *error = nullptr;
        detail::check(anet_client_login(handle(), name.c_str(), password.c_str(), &error), error);
    }

    void logout() {
        AnetError *error = nullptr;
        detail::check(anet_client_logout(handle(), &error), error);
    }

    // Any route; an empty body sends none. The answer is JSON.
    std::string request(const std::string &method, const std::string &path, const std::string &body_json = "") {
        AnetError *error = nullptr;
        return detail::take(
            anet_client_request(handle(), method.c_str(), path.c_str(), detail::nullable(body_json), &error), error);
    }

    std::string chat(const std::string &request_json) {
        AnetError *error = nullptr;
        return detail::take(anet_client_chat(handle(), request_json.c_str(), &error), error);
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
        AnetError *error = nullptr;
        bool succeeded = anet_client_chat_stream(handle(), request_json.c_str(), trampoline, &context, &error);
        if (context.thrown) {
            if (error != nullptr) {
                anet_error_free(error);
            }
            std::rethrow_exception(context.thrown);
        }
        detail::check(succeeded, error);
    }

    // `texts_json` is an array of strings; the answer is an array of vectors.
    std::string embeddings(const std::string &model, const std::string &texts_json) {
        AnetError *error = nullptr;
        return detail::take(anet_client_embeddings(handle(), model.c_str(), texts_json.c_str(), &error), error);
    }

    // A rerank request as JSON, with `query` and `documents` and the optional
    // fields of anet_client.h; the answer is the results, best first.
    std::string rerank(const std::string &request_json) {
        AnetError *error = nullptr;
        return detail::take(anet_client_rerank(handle(), request_json.c_str(), &error), error);
    }

    std::string models() { return request("GET", "/v1/models"); }
    std::string status() { return request("GET", "/v1/status"); }
    std::string tasks() { return request("GET", "/v1/tasks"); }
    std::string typed_models() { return request("GET", "/v1/typed/models"); }

    std::string decide(const std::string &task, const std::string &case_json) {
        AnetError *error = nullptr;
        return detail::take(anet_client_decide(handle(), task.c_str(), case_json.c_str(), &error), error);
    }

    // Waits until the explanation is written or has failed.
    std::string explanation(const std::string &task, const std::string &decision_id) {
        AnetError *error = nullptr;
        return detail::take(anet_client_explanation(handle(), task.c_str(), decision_id.c_str(), &error), error);
    }

    // `assignee` is required for Reassign and must be empty otherwise.
    void act(const std::string &task, const std::string &decision_id, Action action, const std::string &assignee = "",
             const std::string &comment = "") {
        AnetError *error = nullptr;
        detail::check(anet_client_act(handle(), task.c_str(), decision_id.c_str(), detail::action_name(action),
                                      detail::nullable(assignee), detail::nullable(comment), &error),
                      error);
    }

    std::string decide_typed(const std::string &model, const std::string &state_json,
                             const std::string &questions_json) {
        AnetError *error = nullptr;
        return detail::take(anet_client_decide_typed(handle(), model.c_str(), state_json.c_str(),
                                                     questions_json.c_str(), &error),
                            error);
    }

    void act_typed(const std::string &model, const std::string &decision_id, Action action,
                   const std::string &assignee = "", const std::string &comment = "") {
        AnetError *error = nullptr;
        detail::check(anet_client_act_typed(handle(), model.c_str(), decision_id.c_str(), detail::action_name(action),
                                            detail::nullable(assignee), detail::nullable(comment), &error),
                      error);
    }

private:
    explicit Client(AnetClient *client) : client_(client, anet_client_free) {}

    AnetClient *handle() const {
        if (!client_) {
            throw std::logic_error("this anet::Client was moved from");
        }
        return client_.get();
    }

    std::unique_ptr<AnetClient, void (*)(AnetClient *)> client_;
};

}  // namespace anet

#endif
