/* The C interface the card worker calls (specs/0088, Design): the card runtime's C++ inference
 * API, which loads a compiled model from a buffer, behind five calls. Every call that can fail
 * returns one of the codes below and writes a NUL-terminated message into `message`. Strings the
 * bridge hands out are freed with anet_card_free_string. */
#ifndef ANET_NPU_CARD_BRIDGE_H
#define ANET_NPU_CARD_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum anet_card_code {
    ANET_CARD_OK = 0,
    ANET_CARD_NOT_A_COMPILED_MODEL = 1,
    ANET_CARD_NO_CARD = 2,
    ANET_CARD_WRONG_ARCHITECTURE = 3,
    ANET_CARD_RUNTIME_ERROR = 4,
    ANET_CARD_INVALID_INPUT = 5,
};

typedef struct anet_card_model anet_card_model;

/* The architecture of each card present, as a JSON array of strings. */
int anet_card_scan(char **cards_json, char *message, size_t message_size);

/* Parses a compiled model without a card: a JSON object with `compiled_for` (architectures),
 * `inputs` and `outputs` (each stream's `name`, `shape`, `elements` and `native` type). */
int anet_card_describe(const void *bytes, size_t size, char **description_json, char *message,
                       size_t message_size);

/* Configures the model on the first card; `card_json` receives that card's architecture as a
 * JSON string. The runtime copies the bytes. */
int anet_card_open(const void *bytes, size_t size, anet_card_model **model, char **card_json,
                   char *message, size_t message_size);

/* One frame: float32 buffers named by stream, with their sizes in bytes. Every stream of the
 * model must be given once, each buffer holding exactly one frame of the configured model. */
int anet_card_run(anet_card_model *model, const char *const *input_names,
                  const float *const *inputs, const size_t *input_bytes, size_t input_count,
                  const char *const *output_names, float *const *outputs,
                  const size_t *output_bytes, size_t output_count, char *message,
                  size_t message_size);

void anet_card_close(anet_card_model *model);

/* Language models (specs/0092), built against runtime line 5 only. */
typedef struct anet_card_language_model anet_card_language_model;

enum anet_card_generation_end {
    ANET_CARD_END_MAX_TOKENS = 1,
    ANET_CARD_END_LOGICAL = 2,
    ANET_CARD_END_ABORTED = 3,
};

typedef struct {
    uint32_t max_tokens;
    /* 0 means greedy decoding; above 0, sampling at that temperature. */
    float temperature;
    float top_p;
    int has_top_p;
    uint32_t top_k;
    int has_top_k;
    uint32_t seed;
    int has_seed;
} anet_card_generation_settings;

/* Receives one generated token's text; a nonzero return stops the generation. */
typedef int (*anet_card_piece_fn)(void *context, const char *text, size_t length);

/* Receives, once per answer, the tokens the prompt added to the card's context and the tokens kept
 * from the conversation before it; a nonzero return stops the generation. */
typedef int (*anet_card_prompted_fn)(void *context, uint32_t prompt_tokens, uint32_t cached_tokens);

/* Reads a compiled language model from memory without a card: a JSON object with `resources` (the
 * embedded resources found among the tokenizer and the configuration), `chunks` and `bytes`. */
int anet_card_lm_describe(const void *bytes, size_t size, char **description_json, char *message,
                          size_t message_size);

/* Loads the model on the card through the chat library, sent from this memory, which must stay
 * valid for as long as the model lives. */
int anet_card_lm_open(const void *bytes, size_t size, anet_card_language_model **model,
                      char *message, size_t message_size);

/* One answer to `message_count` chat messages, each a JSON object in the chat template's shape,
 * with `tool_count` tool definitions (JSON objects) for the template. With `fresh` nonzero the
 * card's context is cleared and the template settings (a JSON object) set first; otherwise the
 * chat library continues the conversation when the messages extend it. On success
 * `tool_calls_json` is a JSON array of the calls the library parsed, each with `name` and
 * `arguments` (a JSON text), to be freed with anet_card_free_string. */
int anet_card_lm_generate(anet_card_language_model *model, const char *const *messages,
                          size_t message_count, const char *const *tools, size_t tool_count,
                          const char *template_settings_json, int fresh,
                          const anet_card_generation_settings *settings, anet_card_piece_fn on_piece,
                          anet_card_prompted_fn on_prompted, void *context, int *end,
                          uint32_t *pieces, char **tool_calls_json, char *message,
                          size_t message_size);

void anet_card_lm_close(anet_card_language_model *model);

/* A vision-language model on the card (specs/0096), and the frame each image must be given in:
 * `width` by `height` pixels of three 8-bit channels, packed row by row. */
typedef struct anet_card_vision_model anet_card_vision_model;

typedef struct {
    uint32_t width;
    uint32_t height;
} anet_card_frame;

/* Loads the vision-language model on the card, sent from this memory, which must stay valid for as
 * long as the model lives. A model whose frame is not three 8-bit channels is refused as invalid
 * input. */
int anet_card_vlm_open(const void *bytes, size_t size, anet_card_vision_model **model,
                       anet_card_frame *frame, char *message, size_t message_size);

/* One answer, on a cleared context, to `message_count` chat messages (JSON objects whose content
 * lists text and image parts) with one frame of the model's size per image part, in order. */
int anet_card_vlm_generate(anet_card_vision_model *model, const char *const *messages,
                           size_t message_count, const void *const *frames, size_t frame_count,
                           const anet_card_generation_settings *settings,
                           anet_card_piece_fn on_piece, anet_card_prompted_fn on_prompted,
                           void *context, int *end, uint32_t *pieces, char *message,
                           size_t message_size);

void anet_card_vlm_close(anet_card_vision_model *model);

/* A speech-to-text model on the card (specs/0097). */
typedef struct anet_card_speech_model anet_card_speech_model;

/* Loads the speech model on the card, sent from this memory, which must stay valid for as long as
 * the model lives. */
int anet_card_stt_open(const void *bytes, size_t size, anet_card_speech_model **model,
                       char *message, size_t message_size);

/* The segments of one clip of `sample_count` samples (float32, mono, 16 kHz) as a JSON array of
 * objects with `start_seconds`, `end_seconds` and `text`, to be freed with anet_card_free_string.
 * With `translate` nonzero the text is in English; `language` may be NULL to detect it. */
int anet_card_stt_transcribe(anet_card_speech_model *model, const float *samples,
                             size_t sample_count, int translate, const char *language,
                             char **segments_json, char *message, size_t message_size);

void anet_card_stt_close(anet_card_speech_model *model);

void anet_card_free_string(char *string);

#ifdef __cplusplus
}
#endif

#endif
