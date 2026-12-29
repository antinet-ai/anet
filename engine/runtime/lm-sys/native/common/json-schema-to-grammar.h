#pragma once

#include "json-schema.h"
#include "json.h"

#include <functional>
#include <string>

std::string json_schema_to_grammar(const common_json & schema, bool force_gbnf = false);
std::string json_schema_to_grammar(const common_chat_schema_document & schema);

struct common_grammar_builder {
    std::function<std::string(const std::string &, const std::string &)>    add_rule;
    std::function<std::string(const std::string &, const common_chat_schema &)> add_schema;
};

struct common_grammar_options {
    bool dotall = false;
};

// What may follow "\u" in a JSON string: one character, or both halves of a character that takes
// two. A half on its own is no text, and a JSON reader refuses it.
inline constexpr char GBNF_JSON_UNICODE_ESCAPE[] =
    R"(( [0-9a-cA-CeEfF] [0-9a-fA-F]{3} | [dD] [0-7] [0-9a-fA-F]{2} | )"
    R"([dD] [89abAB] [0-9a-fA-F]{2} "\\u" [dD] [c-fC-F] [0-9a-fA-F]{2} ))";

// The integer part of a JSON number. A longer one does not fit into 64 bits, and a JSON reader
// would round it.
inline constexpr char GBNF_JSON_INTEGER[] =
    R"(( "-"? ( "0" | [1-9] [0-9]{0,17} | [1-8] [0-9]{18} ) | "9" [0-9]{18} | )"
    R"("1" [0-7] [0-9]{18} | "18" [0-3] [0-9]{17} | "184" [0-3] [0-9]{16} ))";

// The exponent of a JSON number. The largest number above times 1e279 is still a finite double; a
// JSON reader refuses one that is not.
inline constexpr char GBNF_JSON_EXPONENT[] =
    R"([eE] ( "-" [0-9]{1,3} | "+"? ( [0-9]{1,2} | "1" [0-9]{2} | "2" [0-7] [0-9] ) ))";

std::string gbnf_format_literal(const std::string & literal);
std::string gbnf_format_rule_name(const std::string & name);

std::string build_grammar(const std::function<void(const common_grammar_builder &)> & cb, const common_grammar_options & options = {});
