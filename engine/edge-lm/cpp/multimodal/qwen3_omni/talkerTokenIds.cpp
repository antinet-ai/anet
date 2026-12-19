#include "multimodal/qwen3_omni/talkerTokenIds.h"

#include "common/checkMacros.h"

#include <string>

namespace anet_edge_lm
{
namespace rt
{
namespace qwen3_omni
{

namespace
{

std::string escaped(std::string const& text)
{
    std::string shown;
    for (char const c : text)
    {
        shown += c == '\n' ? std::string("\\n") : std::string(1, c);
    }
    return shown;
}

//! encode() drops the rest of a pre-tokenized piece at the first sub-word the vocabulary lacks, so a lone id is the
//! answer only when that token spells the whole string.
int32_t singleToken(tokenizer::Tokenizer const& tokenizer, std::string const& text)
{
    auto const ids = tokenizer.encode(text);
    EDGE_LM_CHECK(ids.size() == 1 && tokenizer.idToPiece(ids.front(), /*skipSpecialTokens=*/false) == text,
        "the talker's tokenizer does not encode '" + escaped(text) + "' as one token");
    return ids.front();
}

} // namespace

TalkerTokenIds resolveTalkerTokenIds(tokenizer::Tokenizer const& tokenizer, bool withChatTemplate, bool withMediaPads)
{
    TalkerTokenIds ids;
    ids.ttsPad = singleToken(tokenizer, "<tts_pad>");
    ids.ttsBos = singleToken(tokenizer, "<tts_text_bos>");
    ids.ttsEos = singleToken(tokenizer, "<tts_text_eod>");
    if (withChatTemplate)
    {
        ids.imStart = singleToken(tokenizer, "<|im_start|>");
        ids.imEnd = singleToken(tokenizer, "<|im_end|>");
        ids.systemRole = singleToken(tokenizer, "system");
        ids.userRole = singleToken(tokenizer, "user");
        ids.assistantRole = singleToken(tokenizer, "assistant");
        ids.thinkOpen = singleToken(tokenizer, "<think>");
        ids.thinkClose = singleToken(tokenizer, "</think>");
        ids.newline = singleToken(tokenizer, "\n");
        ids.doubleNewline = singleToken(tokenizer, "\n\n");
    }
    if (withMediaPads)
    {
        ids.audioPad = singleToken(tokenizer, "<|audio_pad|>");
        ids.imagePad = singleToken(tokenizer, "<|image_pad|>");
        ids.videoPad = singleToken(tokenizer, "<|video_pad|>");
    }
    return ids;
}

} // namespace qwen3_omni
} // namespace rt
} // namespace anet_edge_lm
