#include "catch_amalgamated.hpp"
/*
 * test_llm_yes_no_judge.cc - LlmYesNoJudge unit tests
 *
 * Tests for StripTrailingJudgePunct, ParseYesNoTrue, ParseJudgeYesNo.
 */
#include "flow/common/LlmYesNoJudge.h"

using namespace anet::vision;

// ── StripTrailingJudgePunct ──

TEST_CASE("StripTrailingJudgePunct: Basic punctuation stripping", "[LlmYesNoJudge]") {
    SECTION("Strip ASCII period") {
        std::string s = "yes.";
        StripTrailingJudgePunct(s);
        REQUIRE(s == "yes");
    }
    SECTION("Strip ASCII exclamation") {
        std::string s = "yes!";
        StripTrailingJudgePunct(s);
        REQUIRE(s == "yes");
    }
    SECTION("Multiple trailing punctuation stripped") {
        std::string s = "yes..!";
        StripTrailingJudgePunct(s);
        REQUIRE(s == "yes");
    }
    SECTION("No punctuation — unchanged") {
        std::string s = "yes";
        StripTrailingJudgePunct(s);
        REQUIRE(s == "yes");
    }
    SECTION("Empty string") {
        std::string s = "";
        StripTrailingJudgePunct(s);
        REQUIRE(s.empty());
    }
}

// ── ParseYesNoTrue ──

TEST_CASE("ParseYesNoTrue: Basic yes/no", "[LlmYesNoJudge]") {
    SECTION("Simple yes returns true") {
        REQUIRE(ParseYesNoTrue("yes") == true);
    }
    SECTION("Simple no returns false") {
        REQUIRE(ParseYesNoTrue("no") == false);
    }
    SECTION("Empty string returns false") {
        REQUIRE(ParseYesNoTrue("") == false);
    }
}

TEST_CASE("ParseYesNoTrue: Case-insensitive", "[LlmYesNoJudge]") {
    SECTION("Yes returns true") {
        REQUIRE(ParseYesNoTrue("Yes") == true);
    }
    SECTION("YES returns true") {
        REQUIRE(ParseYesNoTrue("YES") == true);
    }
    SECTION("No returns false") {
        REQUIRE(ParseYesNoTrue("No") == false);
    }
}

TEST_CASE("ParseYesNoTrue: Words that only contain yes are not a yes answer", "[LlmYesNoJudge]") {
    SECTION("yesterday returns false") {
        REQUIRE(ParseYesNoTrue("yesterday") == false);
    }
    SECTION("yes or no (question) returns false") {
        REQUIRE(ParseYesNoTrue("yes or no") == false);
    }
    SECTION("Hedged answer returns false") {
        REQUIRE(ParseYesNoTrue("yes, but there is also a no") == false);
    }
}

TEST_CASE("ParseYesNoTrue: Whitespace and backticks stripped", "[LlmYesNoJudge]") {
    SECTION("Leading/trailing whitespace") {
        REQUIRE(ParseYesNoTrue("  yes  ") == true);
    }
    SECTION("Backticks stripped") {
        REQUIRE(ParseYesNoTrue("`yes`") == true);
    }
}

TEST_CASE("ParseYesNoTrue: With punctuation", "[LlmYesNoJudge]") {
    SECTION("Yes. returns true") {
        REQUIRE(ParseYesNoTrue("Yes.") == true);
    }
    SECTION("yes! returns true") {
        REQUIRE(ParseYesNoTrue("yes!") == true);
    }
    SECTION("No. returns false") {
        REQUIRE(ParseYesNoTrue("No.") == false);
    }
}

// ── ParseJudgeYesNo ──

TEST_CASE("ParseJudgeYesNo: Plain text", "[LlmYesNoJudge]") {
    SECTION("yes -> Yes") {
        REQUIRE(ParseJudgeYesNo("yes") == LlmJudgeYesNo::Yes);
    }
    SECTION("no -> No") {
        REQUIRE(ParseJudgeYesNo("no") == LlmJudgeYesNo::No);
    }
    SECTION("Capitalized with period") {
        REQUIRE(ParseJudgeYesNo("Yes.") == LlmJudgeYesNo::Yes);
        REQUIRE(ParseJudgeYesNo("No.") == LlmJudgeYesNo::No);
    }
    SECTION("Unrelated text -> Unknown") {
        REQUIRE(ParseJudgeYesNo("hello world") == LlmJudgeYesNo::Unknown);
    }
    SECTION("Empty -> Unknown") {
        REQUIRE(ParseJudgeYesNo("") == LlmJudgeYesNo::Unknown);
    }
}

TEST_CASE("ParseJudgeYesNo: Markdown fenced code block", "[LlmYesNoJudge]") {
    SECTION("yes inside code block -> Yes") {
        std::string text = "```\nyes\n```";
        REQUIRE(ParseJudgeYesNo(text) == LlmJudgeYesNo::Yes);
    }
    SECTION("no inside code block -> No") {
        std::string text = "```\nno\n```";
        REQUIRE(ParseJudgeYesNo(text) == LlmJudgeYesNo::No);
    }
    SECTION("Code block with language tag") {
        std::string text = "```text\nyes\n```";
        REQUIRE(ParseJudgeYesNo(text) == LlmJudgeYesNo::Yes);
    }
}

TEST_CASE("ParseJudgeYesNo: Multiline — only first line matters", "[LlmYesNoJudge]") {
    SECTION("First line yes, second line no -> Yes") {
        REQUIRE(ParseJudgeYesNo("yes\nno") == LlmJudgeYesNo::Yes);
    }
    SECTION("First line no, second line yes -> No") {
        REQUIRE(ParseJudgeYesNo("no\nyes") == LlmJudgeYesNo::No);
    }
}

TEST_CASE("ParseJudgeYesNo: Descriptive text is Unknown", "[LlmYesNoJudge]") {
    SECTION("A description that mentions yes is not a yes answer") {
        REQUIRE(ParseJudgeYesNo("The camera faces a bright indoor space; yes, it looks like an office.") ==
                LlmJudgeYesNo::Unknown);
    }
    SECTION("A sentence that mentions no is not a no answer") {
        REQUIRE(ParseJudgeYesNo("Determine whether there is no target in the image") == LlmJudgeYesNo::Unknown);
    }
}
