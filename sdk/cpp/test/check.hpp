// What the C++ tests share (specs/0059, RC-1): the settings the service's
// Rust suites hand them, a check that names what failed, and readers for the
// compact JSON the library writes, so the tests need no JSON library.
#ifndef ANET_CPP_TEST_CHECK_HPP
#define ANET_CPP_TEST_CHECK_HPP

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace test {

inline std::string setting(const char *name) {
    const char *value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        throw std::runtime_error(std::string(name) + " is not set; these tests are run by the service's Rust suites");
    }
    return value;
}

inline void check(bool holds, const std::string &what) {
    if (!holds) {
        throw std::runtime_error("check failed: " + what);
    }
}

// The text of the first `"key":"..."` in compact JSON, with `\"` and `\\`
// read back; other escapes stay as written, which these tests never compare.
inline std::string text_field(const std::string &json, const std::string &key) {
    const std::string marker = "\"" + key + "\":\"";
    const auto start = json.find(marker);
    check(start != std::string::npos, "no text field " + key + " in " + json);
    std::string text;
    for (std::size_t at = start + marker.size(); at < json.size(); ++at) {
        if (json[at] == '"') {
            return text;
        }
        if (json[at] == '\\' && at + 1 < json.size() && (json[at + 1] == '"' || json[at + 1] == '\\')) {
            ++at;
        }
        text += json[at];
    }
    throw std::runtime_error("an unterminated text field " + key);
}

// The number of the first `"key":<number>` in compact JSON.
inline double number_field(const std::string &json, const std::string &key) {
    const std::string marker = "\"" + key + "\":";
    const auto start = json.find(marker);
    check(start != std::string::npos, "no number field " + key + " in " + json);
    return std::stod(json.substr(start + marker.size()));
}

inline bool contains(const std::string &json, const std::string &part) { return json.find(part) != std::string::npos; }

// The vectors of a JSON array of arrays of numbers.
inline std::vector<std::vector<double>> vectors(const std::string &json) {
    std::vector<std::vector<double>> read;
    std::size_t at = json.find('[') + 1;
    while (true) {
        at = json.find_first_of("[]", at);
        if (at == std::string::npos || json[at] == ']') {
            return read;
        }
        const auto end = json.find(']', at);
        std::vector<double> vector;
        std::size_t cursor = at + 1;
        while (cursor < end) {
            std::size_t used = 0;
            vector.push_back(std::stod(json.substr(cursor, end - cursor), &used));
            cursor += used + 1;
        }
        read.push_back(vector);
        at = end + 1;
    }
}

inline double cosine(const std::vector<double> &left, const std::vector<double> &right) {
    check(left.size() == right.size(), "vectors of one length");
    double dot = 0, left_squares = 0, right_squares = 0;
    for (std::size_t index = 0; index < left.size(); ++index) {
        dot += left[index] * right[index];
        left_squares += left[index] * left[index];
        right_squares += right[index] * right[index];
    }
    return dot / (std::sqrt(left_squares) * std::sqrt(right_squares));
}

// Runs each named test, prints its outcome, and returns the exit status.
inline int run(const std::vector<std::pair<std::string, std::function<void()>>> &tests) {
    int failed = 0;
    for (const auto &[name, body] : tests) {
        try {
            body();
            std::cout << "ok - " << name << std::endl;
        } catch (const std::exception &error) {
            ++failed;
            std::cout << "not ok - " << name << ": " << error.what() << std::endl;
        }
    }
    std::cout << "# pass " << tests.size() - failed << ", fail " << failed << std::endl;
    return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace test

#endif
