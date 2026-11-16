// Embeddings over the C++ wrapper (specs/0059, CPP-2): the vectors agree
// with the route read as plain JSON and mean something.
#include "../include/anet_client.hpp"
#include "check.hpp"

namespace {

using test::check;
using test::cosine;

void the_vectors_match_the_route_and_mean_something() {
    const std::string model = test::setting("ANET_TEST_EMBEDDING_MODEL_NAME");
    const std::string texts = R"(["boiler feed pump","the pump that feeds the boiler","night shift rota"])";
    auto client = anet::Client::connect();
    const auto vectors = test::vectors(client.embeddings(model, texts));
    check(vectors.size() == 3, "one vector per text");

    const std::string direct = client.request(
        "POST", "/v1/embeddings", R"({"model":")" + model + R"(","input":)" + texts + R"(,"encoding_format":"float"})");
    std::vector<std::vector<double>> through_route;
    std::size_t at = 0;
    while ((at = direct.find("\"embedding\":", at)) != std::string::npos) {
        const auto start = direct.find('[', at);
        const auto end = direct.find(']', start);
        through_route.push_back(test::vectors("[" + direct.substr(start, end - start + 1) + "]").at(0));
        at = end;
    }
    check(through_route.size() == 3, "three vectors through the route");
    for (std::size_t index = 0; index < 3; ++index) {
        check(cosine(vectors[index], through_route[index]) > 0.9999, "the same vector both ways");
    }
    check(cosine(vectors[0], vectors[1]) > cosine(vectors[0], vectors[2]), "related texts closer");
}

}  // namespace

int main() {
    return test::run({{"the vectors match the route and mean something", the_vectors_match_the_route_and_mean_something}});
}
