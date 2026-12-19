/**
 * @file anet_accel_tokenizer.hpp
 * @brief AnetAccel Tokenizer component
 **/

#ifndef _ANET_ACCEL_ANET_ACCEL_GENERATIVE_TOKENIZER_HPP_
#define _ANET_ACCEL_ANET_ACCEL_GENERATIVE_TOKENIZER_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/buffer.hpp"
#include "anet_accel/expected.hpp"

#include "tokenizers_c.h"
#include <vector>

namespace anet_accel_rt
{
namespace generative
{

class AnetAccelTokenizer
{
public:
    static Expected<std::unique_ptr<AnetAccelTokenizer>> create(const MemoryView tokenizer_json);

    AnetAccelTokenizer(AnetAccelTokenizer &&) = default;
    AnetAccelTokenizer(const AnetAccelTokenizer &) = delete;
    AnetAccelTokenizer &operator=(AnetAccelTokenizer &&) = delete;
    AnetAccelTokenizer &operator=(const AnetAccelTokenizer &) = delete;
    virtual ~AnetAccelTokenizer();

    Expected<std::vector<int>> text_to_tokens(const std::string &text, bool add_special_tokens = false);
    // When forcing printable strings, the tokenizer will buffer tokens that decodes into replacement-char () for future decoding
    Expected<std::string> tokens_to_text(const std::vector<int> &tokens, bool force_printable = false, bool skip_special_tokens = false);

    void clear_buffered_tokens();

    AnetAccelTokenizer(TokenizerHandle tokenizer_handle);
private:
    Expected<std::string> decode_internal(const std::vector<int> &tokens, bool skip_special_tokens = false);

    TokenizerHandle m_tokenizer_handle;
    std::vector<int> m_buffered_tokens;
};

} /* namespace generative */
} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_ANET_ACCEL_GENERATIVE_TOKENIZER_HPP_ */
