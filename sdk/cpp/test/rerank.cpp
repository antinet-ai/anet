// Reranking over the C++ wrapper (specs/0149, RRK-15, RRK-19): the scores
// agree with the route read as plain JSON and rank the related document
// first, and the site's one reranker answers when no model is named.
#include "../include/antinet.hpp"
#include "check.hpp"

#include <utility>

namespace {

using test::check;

const std::string query = R"("boiler feed pump")";
const std::string documents = R"(["night shift rota","the pump that feeds the boiler","lube oil filter change"])";

// Each result's index and score, in the order the answer lists them.
std::vector<std::pair<int, double>> scores(const std::string &json) {
    std::vector<std::pair<int, double>> read;
    std::size_t at = 0;
    while ((at = json.find("\"index\":", at)) != std::string::npos) {
        const auto result = json.substr(at);
        read.emplace_back(static_cast<int>(test::number_field(result, "index")),
                          test::number_field(result, "relevance_score"));
        ++at;
    }
    return read;
}

void the_scores_match_the_route_and_rank_the_related_document_first() {
    const std::string model = test::setting("ANET_TEST_RERANK_MODEL_NAME");
    const std::string request =
        R"({"model":")" + model + R"(","query":)" + query + R"(,"documents":)" + documents + "}";
    auto client = antinet::Client::connect();
    const std::string reranked = client.rerank(request);
    const auto through_sdk = scores(reranked);
    check(through_sdk.size() == 3, "one result per document");
    check(through_sdk[0].first == 1, "the related document first");
    for (std::size_t place = 0; place < through_sdk.size(); ++place) {
        const double score = through_sdk[place].second;
        check(score >= 0.0 && score <= 1.0, "a score between 0 and 1");
        check(place == 0 || through_sdk[place - 1].second >= score, "best first");
    }
    check(!test::contains(reranked, "\"document\""), "no text unless asked");
    check(test::number_field(reranked, "prompt_tokens") > 0, "the tokens read are counted");

    const auto through_route = scores(client.request("POST", "/v1/rerank", request));
    check(through_route.size() == 3, "three results through the route");
    for (std::size_t place = 0; place < 3; ++place) {
        check(through_sdk[place].first == through_route[place].first, "the same order both ways");
        check(std::abs(through_sdk[place].second - through_route[place].second) < 1e-6, "the same score both ways");
    }
}

void the_one_reranker_answers_without_a_model_and_returns_the_text_asked_for() {
    const std::string model = test::setting("ANET_TEST_RERANK_MODEL_NAME");
    auto client = antinet::Client::connect();
    const std::string reranked = client.rerank(R"({"query":)" + query + R"(,"documents":)" + documents +
                                               R"(,"top_n":1,"return_documents":true})");
    check(test::text_field(reranked, "model") == model, "the site's one reranker named in the answer");
    check(scores(reranked).size() == 1, "top_n keeps the best result only");
    check(test::text_field(reranked, "text") == "the pump that feeds the boiler", "the best document's text");
}

void a_field_the_service_does_not_read_is_refused_before_sending() {
    auto client = antinet::Client::connect();
    try {
        client.rerank(R"({"query":"seal","documents":["a"],"top_k":1})");
    } catch (const antinet::Error &error) {
        check(error.status() == 0, "refused by the library, not the service");
        check(std::string(error.what()).find("top_k") != std::string::npos, "the unknown field named");
        return;
    }
    throw std::runtime_error("an unknown field was accepted");
}

}  // namespace

int main() {
    return test::run({
        {"the scores match the route and rank the related document first",
         the_scores_match_the_route_and_rank_the_related_document_first},
        {"the one reranker answers without a model and returns the text asked for",
         the_one_reranker_answers_without_a_model_and_returns_the_text_asked_for},
        {"a field the service does not read is refused before sending",
         a_field_the_service_does_not_read_is_refused_before_sending},
    });
}
