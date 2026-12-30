namespace Antinet.Tests;

/// <summary>
/// Reranking against the service (specs/0149, RRK-15, RRK-19): the related
/// document ranks first with scores from 0 to 1, and the site's one reranker
/// answers when no model is named.
/// </summary>
[Trait("Category", "rerank")]
public sealed class RerankTests
{
    private static readonly string[] Documents = ["night shift rota", "the pump that feeds the boiler", "lube oil filter change"];

    [Fact]
    public async Task TheRelatedDocumentRanksFirst()
    {
        var cancellation = TestContext.Current.CancellationToken;
        var model = Settings.Get("ANET_TEST_RERANK_MODEL_NAME");
        await using var client = AntinetClient.Connect();

        var reranked = await client.RerankAsync(new RerankRequest("boiler feed pump", Documents) { Model = model }, cancellation);
        Assert.Equal(model, reranked.Model);
        Assert.Equal(Documents.Length, reranked.Results.Count);
        Assert.Equal(1, reranked.Results[0].Index);
        Assert.All(reranked.Results, result =>
        {
            Assert.InRange(result.RelevanceScore, 0.0, 1.0);
            Assert.Null(result.Document);
        });
        Assert.True(reranked.Results.Zip(reranked.Results.Skip(1)).All(pair => pair.First.RelevanceScore >= pair.Second.RelevanceScore));
        Assert.True(reranked.Usage.PromptTokens > 0);
    }

    [Fact]
    public async Task TheOneRerankerAnswersWithoutAModelAndReturnsTheTextAskedFor()
    {
        var cancellation = TestContext.Current.CancellationToken;
        var model = Settings.Get("ANET_TEST_RERANK_MODEL_NAME");
        await using var client = AntinetClient.Connect();

        var reranked = await client.RerankAsync(new RerankRequest("boiler feed pump", Documents) { TopN = 1, ReturnDocuments = true }, cancellation);
        Assert.Equal(model, reranked.Model);
        var best = Assert.Single(reranked.Results);
        Assert.Equal("the pump that feeds the boiler", best.Document);
    }
}
