/*
 * The C interface of the local anet service's client (specs/0059), built
 * from the `anet-client-c` crate as the shared library `anet_client`.
 *
 * Contract for every function:
 * - It reports failure through its return value (false or NULL). When
 *   `error` is not NULL it receives an AnetError on failure, freed with
 *   anet_error_free, and NULL on success.
 * - Text arguments are NUL-terminated UTF-8 and are only read during the
 *   call. Arguments documented as nullable may be NULL; any other NULL is
 *   refused with an error.
 * - Requests and answers are JSON text. A returned string belongs to the
 *   caller and is freed with anet_string_free.
 * - A client may be used from any thread; calls on one client take turns on
 *   its one connection. Open more clients for parallel calls.
 * - Freeing a client closes its connection, which ends a logged-in
 *   person's session.
 */
#ifndef ANET_CLIENT_H
#define ANET_CLIENT_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AnetClient AnetClient;
typedef struct AnetError AnetError;

/* Called once per streamed chunk, on the calling thread, with the chunk's
 * JSON, which is valid only during the call. It must not unwind (throw). */
typedef void (*AnetChunkCallback)(const char *chunk_json, void *context);

/* Connects to `socket` (nullable), else ANET_SOCKET, else this account's
 * personal site, else the platform's default socket or pipe. */
AnetClient *anet_client_connect(const char *socket, AnetError **error);
void anet_client_free(AnetClient *client);

bool anet_client_login(AnetClient *client, const char *name, const char *password, AnetError **error);
bool anet_client_logout(AnetClient *client, AnetError **error);

/* Any route; `body_json` is nullable. The answer is JSON, `null` when empty. */
char *anet_client_request(AnetClient *client, const char *method, const char *path, const char *body_json,
                          AnetError **error);

/* A chat-completions request as JSON; a field the service does not read is
 * refused. The answer is the completion. */
char *anet_client_chat(AnetClient *client, const char *request_json, AnetError **error);
bool anet_client_chat_stream(AnetClient *client, const char *request_json, AnetChunkCallback on_chunk,
                             void *context, AnetError **error);

/* `texts_json` is an array of strings; the answer is an array of vectors in
 * the same order. */
char *anet_client_embeddings(AnetClient *client, const char *model, const char *texts_json, AnetError **error);

/* A rerank request as JSON: `query` and `documents` (an array of strings),
 * and optionally `model` (needed only when the site holds several
 * rerankers), `top_n`, `return_documents` (default false),
 * `max_tokens_per_doc` and `truncate` (default true, which cuts a long
 * document from its end and marks its result `truncated`; false refuses it).
 * A field the service does not read is refused. The answer is the model, the
 * results best first, each with `index`, `relevance_score` from 0 to 1,
 * `truncated` and, when returned, `document.text`, and the usage. */
char *anet_client_rerank(AnetClient *client, const char *request_json, AnetError **error);

/* The decision loop. `action` is "confirm", "dismiss" or "reassign";
 * `assignee` is required for "reassign" and must be NULL otherwise;
 * `comment` is nullable. */
char *anet_client_decide(AnetClient *client, const char *task, const char *case_json, AnetError **error);
char *anet_client_explanation(AnetClient *client, const char *task, const char *decision_id, AnetError **error);
bool anet_client_act(AnetClient *client, const char *task, const char *decision_id, const char *action,
                     const char *assignee, const char *comment, AnetError **error);

/* Typed decisions. `questions_json` is an object of named questions, each
 * of type "choice", "score" or "noul"; `state_json` is any JSON value. */
char *anet_client_decide_typed(AnetClient *client, const char *model, const char *state_json,
                               const char *questions_json, AnetError **error);
bool anet_client_act_typed(AnetClient *client, const char *model, const char *decision_id, const char *action,
                           const char *assignee, const char *comment, AnetError **error);

/* The HTTP status of a refusal; 0 when no answer came. */
int anet_error_status(const AnetError *error);
/* The service's code for a refusal, or NULL. Valid until the error is freed. */
const char *anet_error_code(const AnetError *error);
/* What failed, in words. Valid until the error is freed. */
const char *anet_error_message(const AnetError *error);
void anet_error_free(AnetError *error);

void anet_string_free(char *text);

#ifdef __cplusplus
}
#endif

#endif
