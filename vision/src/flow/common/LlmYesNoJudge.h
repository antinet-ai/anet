// LLM "yes/no" judgment shared by Qwen3VLWorker and the TaskAlarm alarm review. The prompt suffix and the
// parser live together so the answer the prompt asks for is the answer the parser accepts.

#pragma once

#include <cctype>
#include <string>

namespace anet::vision {

enum class LlmJudgeYesNo { Unknown, Yes, No };

inline constexpr const char* kJudgeYesNoInstruction = " Answer only yes or no, on one line, with nothing else.";

inline void StripTrailingJudgePunct(std::string& s) {
    static const std::string kSuffix[] = {
        ".",
        "!",
    };
    for (;;) {
        if (s.empty()) {
            break;
        }
        bool cut = false;
        for (const auto& suf : kSuffix) {
            if (s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0) {
                s.resize(s.size() - suf.size());
                cut = true;
                break;
            }
        }
        if (!cut) {
            break;
        }
    }
}

inline std::string NormalizeJudgeLine(const std::string& line) {
    std::string s;
    s.reserve(line.size());
    for (char ch : line) {
        if (!std::isspace(static_cast<unsigned char>(ch)) && ch != '`')
            s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    StripTrailingJudgePunct(s);
    return s;
}

/// Single line, case-insensitive: "yes" -> true; "no" or anything unrecognized -> false
inline bool ParseYesNoTrue(const std::string& line) {
    return NormalizeJudgeLine(line) == "yes";
}

/// Strip markdown ``` and parse "yes"/"no" from the first line, case-insensitively
inline LlmJudgeYesNo ParseJudgeYesNo(const std::string& text) {
    std::string toParse = text;
    size_t fenceStart   = text.find("```");
    if (fenceStart != std::string::npos) {
        size_t lineEnd      = text.find('\n', fenceStart);
        size_t contentStart = (lineEnd != std::string::npos) ? lineEnd + 1 : fenceStart + 3;
        size_t fenceEnd     = text.rfind("```");
        if (fenceEnd != std::string::npos && fenceEnd > contentStart) {
            toParse = text.substr(contentStart, fenceEnd - contentStart);
            while (!toParse.empty() && (toParse.front() == ' ' || toParse.front() == '\t' ||
                                        toParse.front() == '\r' || toParse.front() == '\n'))
                toParse.erase(0, 1);
            while (!toParse.empty() && (toParse.back() == ' ' || toParse.back() == '\t' ||
                                        toParse.back() == '\r' || toParse.back() == '\n'))
                toParse.pop_back();
        }
    }

    std::string firstLine = toParse;
    size_t nl             = firstLine.find('\n');
    if (nl != std::string::npos) {
        firstLine = firstLine.substr(0, nl);
    }

    std::string normalized = NormalizeJudgeLine(firstLine);
    if (normalized == "yes") {
        return LlmJudgeYesNo::Yes;
    }
    if (normalized == "no") {
        return LlmJudgeYesNo::No;
    }
    return LlmJudgeYesNo::Unknown;
}

}  // namespace anet::vision
