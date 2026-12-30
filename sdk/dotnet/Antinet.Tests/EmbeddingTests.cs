using Microsoft.Extensions.AI;

namespace Antinet.Tests;

/// <summary>
/// Embeddings through Microsoft.Extensions.AI and the OpenAI client
/// (specs/0057, CS-4, CS-15): both send text and get the same vectors.
/// </summary>
[Trait("Category", "embeddings")]
public sealed class EmbeddingTests
{
    private static readonly string[] Texts = ["boiler feed pump", "the pump that feeds the boiler", "night shift rota"];

    [Fact]
    public async Task TheGeneratorMatchesTheRouteAndMeansSomething()
    {
        var cancellation = TestContext.Current.CancellationToken;
        var model = Settings.Get("ANET_TEST_EMBEDDING_MODEL_NAME");
        await using var client = AntinetClient.Connect();

        var direct = await client.OpenAI().GetEmbeddingClient(model).GenerateEmbeddingsAsync(Texts, cancellationToken: cancellation);
        var throughRoute = direct.Value.Select(embedding => embedding.ToFloats().ToArray()).ToArray();

        var generated = await client.EmbeddingGenerator(model).GenerateAsync(Texts, cancellationToken: cancellation);
        Assert.Equal(Texts.Length, generated.Count);
        for (var index = 0; index < Texts.Length; index++)
        {
            Assert.True(Settings.Cosine(generated[index].Vector.Span, throughRoute[index]) > 0.9999);
        }
        var first = generated[0].Vector.Span;
        Assert.True(Settings.Cosine(first, generated[1].Vector.Span) > Settings.Cosine(first, generated[2].Vector.Span));
    }
}
