using System.Text.Json;
using System.Text.Json.Nodes;

namespace Antinet.Tests;

/// <summary>Typed decisions through the SDK (specs/0057, CS-6, CS-7, CS-9).</summary>
[Trait("Category", "typed")]
public sealed class TypedTests
{
    private const string State = "Third time this year you've double-charged me. I want my money back today.";

    private static readonly string[] Intents = ["refund", "invoice", "other"];

    [Fact]
    public async Task ThreeQuestionsAreAnsweredAndOneAnswerIsActedOn()
    {
        var cancellation = TestContext.Current.CancellationToken;
        var model = Settings.Get("ANET_TEST_TYPED_MODEL_NAME");
        await using var program = AntinetClient.Connect();
        Assert.Contains(await program.TypedModelsAsync(cancellation), listed => listed.GetProperty("name").GetString() == model);
        await program.LoadTypedAsync(model, cancellation);

        var decided = await program.DecideTypedAsync(
            model,
            JsonValue.Create(State),
            new Dictionary<string, JsonObject>
            {
                ["intent"] = Question.Choice(
                    new Dictionary<string, string>
                    {
                        ["refund"] = "Wants money back",
                        ["invoice"] = "Needs an invoice",
                        ["other"] = "Anything else",
                    },
                    "What does the customer want?"),
                ["urgent"] = Question.YesOrNo("Is this urgent?"),
                ["frustration"] = Question.Score(["calm", "annoyed", "angry"], "How frustrated is the customer?"),
            },
            cancellation);
        Assert.Equal(model, decided.Model);
        Assert.False(decided.StateTruncated);
        Assert.True(decided.InputTokens > 0);

        var intent = decided.Answers["intent"];
        Assert.Equal(QuestionType.Choice, intent.Type);
        Assert.Contains(intent.Label, Intents);
        Assert.Null(intent.Number);
        Assert.InRange(intent.Confidence!.Value, 0, 1);
        Assert.Equal(["invoice", "other", "refund"], intent.Probabilities!.Keys.Order());

        var urgent = decided.Answers["urgent"];
        Assert.Equal(QuestionType.Noul, urgent.Type);
        Assert.InRange(urgent.Number!.Value, 0, 1);
        Assert.Null(urgent.Label);
        Assert.Null(urgent.Confidence);

        var frustration = decided.Answers["frustration"];
        Assert.Equal(QuestionType.Score, frustration.Type);
        Assert.NotNull(frustration.Number);
        // A score's probabilities are keyed by level, lowest first; its legend names the levels.
        Assert.Equal(["0", "1", "2"], frustration.Probabilities!.Keys.Order());
        Assert.Equal(3, frustration.Legend!.Value.EnumerateObject().Count());
        Assert.Equal(3, decided.Answers.Values.Select(answer => answer.DecisionId).Distinct().Count());

        var refused = await Assert.ThrowsAsync<AntinetException>(() => program.ActTypedAsync(model, intent.DecisionId, DecisionAction.Confirm, cancellationToken: cancellation));
        Assert.Equal(403, refused.Status);

        await using (var operatorClient = AntinetClient.Connect())
        {
            await operatorClient.LoginAsync(Settings.Get("ANET_TEST_OPERATOR"), Settings.Get("ANET_TEST_PASSWORD"), cancellation);
            await operatorClient.ActTypedAsync(model, intent.DecisionId, DecisionAction.Confirm, cancellationToken: cancellation);
        }

        Assert.Equal(JsonValueKind.Object, (await program.UnloadTypedAsync(model, cancellation)).ValueKind);
    }
}
