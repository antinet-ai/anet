#pragma once

#include <nlohmann/json_fwd.hpp>

#include <functional>
#include <memory>
#include <string>

std::string json_schema_to_grammar(const nlohmann::ordered_json & schema,
                                   bool force_gbnf = false);

class common_schema_converter;

// Probes a JSON schema to extract information about its structure and type constraints.
class common_schema_info {
    std::unique_ptr<common_schema_converter> impl_;

  public:
    common_schema_info();
    ~common_schema_info();

    common_schema_info(const common_schema_info &) = delete;
    common_schema_info & operator=(const common_schema_info &) = delete;
    common_schema_info(common_schema_info &&) noexcept;
    common_schema_info & operator=(common_schema_info &&) noexcept;

    void resolve_refs(nlohmann::ordered_json & schema);
    bool resolves_to_string(const nlohmann::ordered_json & schema);
};

struct common_grammar_builder {
    std::function<std::string(const std::string &, const std::string &)> add_rule;
    std::function<std::string(const std::string &, const nlohmann::ordered_json &)> add_schema;
    std::function<void(nlohmann::ordered_json &)> resolve_refs;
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

std::string build_grammar(const std::function<void(const common_grammar_builder &)> & cb, const common_grammar_options & options = {});
