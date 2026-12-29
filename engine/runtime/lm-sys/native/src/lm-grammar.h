#pragma once

#include "lm.h"

#include <map>
#include <memory>
#include <regex>
#include <string>
#include <vector>

struct lm_vocab;

// grammar element type
enum lm_gretype {
    // end of rule definition
    LM_GRETYPE_END            = 0,

    // start of alternate definition for rule
    LM_GRETYPE_ALT            = 1,

    // non-terminal element: reference to rule
    LM_GRETYPE_RULE_REF       = 2,

    // terminal element: character (code point)
    LM_GRETYPE_CHAR           = 3,

    // inverse char(s) ([^a], [^a-b] [^abc])
    LM_GRETYPE_CHAR_NOT       = 4,

    // modifies a preceding LM_GRETYPE_CHAR or LM_GRETYPE_CHAR_ALT to
    // be an inclusive range ([a-z])
    LM_GRETYPE_CHAR_RNG_UPPER = 5,

    // modifies a preceding LM_GRETYPE_CHAR or
    // LM_GRETYPE_CHAR_RNG_UPPER to add an alternate char to match ([ab], [a-zA])
    LM_GRETYPE_CHAR_ALT       = 6,

    // any character (.)
    LM_GRETYPE_CHAR_ANY       = 7,

    // terminal element: token (<[token-id]>, <[token-id,token-id-token-id]>)
    LM_GRETYPE_TOKEN          = 8,

    // inverse token (!<[token-id]>, !<[token-id,token-id-token-id]>)
    LM_GRETYPE_TOKEN_NOT      = 9,

    // modifies a preceding LM_GRETYPE_TOKEN, LM_GRETYPE_TOKEN_NOT, or LM_GRETYPE_TOKEN_ALT to be an inclusive range (<[1-5]>)
    LM_GRETYPE_TOKEN_RNG_UPPER = 10,

    // modifies a preceding LM_GRETYPE_TOKEN, LM_GRETYPE_TOKEN_NOT, or LM_GRETYPE_TOKEN_RNG_UPPER to add an alternate token to match (<[1,5]>, <[1-5,9]>)
    LM_GRETYPE_TOKEN_ALT       = 11,
};

typedef struct lm_grammar_element {
    enum lm_gretype type;
    uint32_t           value; // Unicode code point, rule ID, or token ID
} lm_grammar_element;

struct lm_partial_utf8 {
    uint32_t value;    // bit value so far (unshifted)
    int      n_remain; // num bytes remaining; -1 indicates invalid sequence
};

struct lm_grammar_candidate {
    size_t               index;
    const uint32_t     * code_points;
    lm_partial_utf8   partial_utf8;
    lm_token          id;
    bool                 opaque;
};

using lm_grammar_rule  = std::vector<      lm_grammar_element>;
using lm_grammar_stack = std::vector<const lm_grammar_element *>;

using lm_grammar_rules      = std::vector<lm_grammar_rule>;
using lm_grammar_stacks     = std::vector<lm_grammar_stack>;
using lm_grammar_candidates = std::vector<lm_grammar_candidate>;

// TODO: remove, needed for tests atm
const lm_grammar_rules  & lm_grammar_get_rules (const struct lm_grammar * grammar);
      lm_grammar_stacks & lm_grammar_get_stacks(      struct lm_grammar * grammar);

// takes a set of possible pushdown stacks on a grammar, which are required to
// be positioned at a character range (see `lm_grammar_advance_stack`), and
// produces the N possible stacks if the given char is accepted at those
// positions
void lm_grammar_accept(struct lm_grammar * grammar, uint32_t chr);

std::vector<lm_grammar_candidate> lm_grammar_reject_candidates_for_stack(
        const lm_grammar_rules      & rules,
        const lm_grammar_stack      & stack,
        const lm_grammar_candidates & candidates);

std::pair<std::vector<uint32_t>, lm_partial_utf8> lm_grammar_decode_utf8(
        const std::string  & src,
        lm_partial_utf8   partial_start);

struct lm_grammar_parser {
    const lm_vocab * vocab;
    std::map<std::string, uint32_t> symbol_ids;

    lm_grammar_rules rules;

    lm_grammar_parser(const struct lm_vocab * vocab = nullptr) : vocab(vocab) {}

    lm_grammar_stack c_rules() const;

    uint32_t get_symbol_id(const char * src, size_t len);
    uint32_t generate_symbol_id(const std::string & base_name);

    void add_rule(uint32_t rule_id, const lm_grammar_rule & rule);

    const char * parse_alternates(
            const char        * src,
            const std::string & rule_name,
            uint32_t            rule_id,
            bool                is_nested,
            uint32_t            depth = 0);

    const char * parse_sequence(
            const char         * src,
            const std::string  & rule_name,
            lm_grammar_rule & rule,
            bool               is_nested,
            uint32_t           depth = 0);

    const char * parse_rule(const char * src);

    bool parse(const char * src);
    void print(FILE * file);
};

struct lm_grammar_trigger_pattern {
    std::string pattern;
    std::regex  regex;

    size_t find(const std::string & input) const;
};

struct lm_grammar {
    // maintain a list of lm_tokens and their positions in the trigger_buffer
    using token_pos = std::pair<lm_token, std::pair<size_t, size_t>>;

    // note: allow null vocab for testing (not great)
    const lm_vocab * vocab;

    const std::shared_ptr<const lm_grammar_rules> rules;
    lm_grammar_stacks stacks;

    // buffer for partially generated UTF-8 sequence from accepted tokens
    lm_partial_utf8 partial_utf8;

    // lazy grammars wait for trigger words or tokens before constraining the sampling.
    // we still have trigger_tokens for non-lazy grammars to force printing of special trigger tokens.
    // (useful e.g. for tool_choice=required)
    bool                     lazy             = false;
    bool                     awaiting_trigger = false; // Initialized to true for lazy grammars only
    std::string              trigger_buffer;           // Output buffered by lazy grammar. Will be cleared once trigger is found.
    std::vector<token_pos>   trigger_buffer_positions; // Tokens buffered by lazy grammar. Used to replay when a trigger is found.
    std::vector<lm_token> trigger_tokens;           // Tokens that trigger a lazy grammar, or tokens to force printing of (even if special).
    std::vector<lm_grammar_trigger_pattern>
                             trigger_patterns;         // Regular expressions that trigger a lazy grammar. Must be a full match of the entire generated
                                                       // string, and the grammar will be given the string from the first match group onwards.

    // token ids named by token rules, as sorted inclusive ranges. char rules never match these tokens.
    std::vector<std::pair<uint32_t, uint32_t>> opaque_tokens;

    bool trigger_buffer_trimmed = false; // the start of the answer is no longer in trigger_buffer
};

//
// internal API
//

// note: needed for tests (not great)
struct lm_grammar * lm_grammar_init_impl(
        const struct lm_vocab * vocab,
        const lm_grammar_element ** rules,
        size_t n_rules,
        size_t start_rule_index);

struct lm_grammar * lm_grammar_init_impl(
        const struct lm_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root,
                              bool lazy,
                     const char ** trigger_patterns,
                            size_t num_trigger_patterns,
               const lm_token * trigger_tokens,
                            size_t num_trigger_tokens);

void lm_grammar_free_impl(struct lm_grammar * grammar);

struct lm_grammar * lm_grammar_clone_impl(const struct lm_grammar & grammar);

// TODO: move the API below as member functions of lm_grammar
void lm_grammar_apply_impl(
        const struct lm_grammar & grammar,
            lm_token_data_array * cur_p);

void lm_grammar_accept_impl(
              struct lm_grammar & grammar,
                       lm_token   token);

void lm_grammar_accept_str(
              struct lm_grammar & grammar,
                 const std::string & piece);

void lm_grammar_accept_token(
              struct lm_grammar & grammar,
                       lm_token   token,
                 const std::string & piece);

// true if a token rule names the token, char rules do not match it
bool lm_grammar_is_opaque(const lm_grammar & grammar, lm_token token);
