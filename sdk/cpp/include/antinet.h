/*
 * The C interface of the local anet service's client (specs/0059), built
 * from the `antinet-c` crate as the shared library `antinet`.
 *
 * Contract for every function:
 * - It reports failure through its return value (false or NULL). When
 *   `error` is not NULL it receives an AntinetError on failure, freed with
 *   antinet_error_free, and NULL on success.
 * - Text arguments are NUL-terminated UTF-8 and are only read during the
 *   call. Arguments documented as nullable may be NULL; any other NULL is
 *   refused with an error.
 * - Requests and answers are JSON text. A returned string belongs to the
 *   caller and is freed with antinet_string_free.
 * - A client may be used from any thread; calls on one client take turns on
 *   its one connection. Open more clients for parallel calls.
 * - Freeing a client closes its connection, which ends a logged-in
 *   person's session.
 */
#ifndef ANTINET_H
#define ANTINET_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AntinetClient AntinetClient;
typedef struct AntinetError AntinetError;

/* Called once per streamed chunk, on the calling thread, with the chunk's
 * JSON, which is valid only during the call. It must not unwind (throw). */
typedef void (*AntinetChunkCallback)(const char *chunk_json, void *context);

/* Connects to `socket` (nullable), else ANET_SOCKET, else this account's
 * personal site, else the platform's default socket or pipe. */
AntinetClient *antinet_connect(const char *socket, AntinetError **error);
void antinet_free(AntinetClient *client);

bool antinet_login(AntinetClient *client, const char *name, const char *password, AntinetError **error);
bool antinet_logout(AntinetClient *client, AntinetError **error);

/* Any route; `body_json` is nullable. The answer is JSON, `null` when empty. */
char *antinet_request(AntinetClient *client, const char *method, const char *path, const char *body_json,
                          AntinetError **error);

/* A chat-completions request as JSON; a field the service does not read is
 * refused. The answer is the completion. */
char *antinet_chat(AntinetClient *client, const char *request_json, AntinetError **error);
bool antinet_chat_stream(AntinetClient *client, const char *request_json, AntinetChunkCallback on_chunk,
                             void *context, AntinetError **error);

/* `texts_json` is an array of strings; the answer is an array of vectors in
 * the same order. */
char *antinet_embeddings(AntinetClient *client, const char *model, const char *texts_json, AntinetError **error);

/* A rerank request as JSON: `query` and `documents` (an array of strings),
 * and optionally `model` (needed only when the site holds several
 * rerankers), `top_n`, `return_documents` (default false),
 * `max_tokens_per_doc` and `truncate` (default true, which cuts a long
 * document from its end and marks its result `truncated`; false refuses it).
 * A field the service does not read is refused. The answer is the model, the
 * results best first, each with `index`, `relevance_score` from 0 to 1,
 * `truncated` and, when returned, `document.text`, and the usage. */
char *antinet_rerank(AntinetClient *client, const char *request_json, AntinetError **error);

/* The decision loop. `action` is "confirm", "dismiss" or "reassign";
 * `assignee` is required for "reassign" and must be NULL otherwise;
 * `comment` is nullable. */
char *antinet_decide(AntinetClient *client, const char *task, const char *case_json, AntinetError **error);
char *antinet_explanation(AntinetClient *client, const char *task, const char *decision_id, AntinetError **error);
bool antinet_act(AntinetClient *client, const char *task, const char *decision_id, const char *action,
                     const char *assignee, const char *comment, AntinetError **error);

/* Typed decisions. `questions_json` is an object of named questions, each
 * of type "choice", "score" or "noul"; `state_json` is any JSON value. */
char *antinet_decide_typed(AntinetClient *client, const char *model, const char *state_json,
                               const char *questions_json, AntinetError **error);
bool antinet_act_typed(AntinetClient *client, const char *model, const char *decision_id, const char *action,
                           const char *assignee, const char *comment, AntinetError **error);

/* The HTTP status of a refusal; 0 when no answer came. */
int antinet_error_status(const AntinetError *error);
/* The service's code for a refusal, or NULL. Valid until the error is freed. */
const char *antinet_error_code(const AntinetError *error);
/* What failed, in words. Valid until the error is freed. */
const char *antinet_error_message(const AntinetError *error);
void antinet_error_free(AntinetError *error);

void antinet_string_free(char *text);

#ifdef __cplusplus
}
#endif

#endif
