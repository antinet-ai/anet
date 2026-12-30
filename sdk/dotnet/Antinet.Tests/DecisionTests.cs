using System.Text.Json;
using System.Text.Json.Nodes;

namespace Antinet.Tests;

/// <summary>
/// The decision loop through the SDK (specs/0057, CS-2, CS-5, CS-7, CS-9):
/// the program decides, a person acts, an observer reads the records.
/// </summary>
[Trait("Category", "decisions")]
public sealed class DecisionTests
{
    private static CancellationToken Cancellation => TestContext.Current.CancellationToken;

    private static async Task<AntinetClient> PersonAsync(string nameSetting)
    {
        var client = AntinetClient.Connect();
        await client.LoginAsync(Settings.Get(nameSetting), Settings.Get("ANET_TEST_PASSWORD"), Cancellation);
        return client;
    }

    [Fact]
    public async Task ACaseGoesToAPersonWhoActsAndTheRecordsHoldIt()
    {
        var task = Settings.Get("ANET_TEST_TASK");
        var calmCase = JsonNode.Parse(Settings.Get("ANET_TEST_CALM_CASE"))!.AsObject();

        Decision decision;
        await using (var program = AntinetClient.Connect())
        {
            Assert.Contains(await program.TasksAsync(Cancellation), listed => listed.GetProperty("name").GetString() == task);
            Assert.True((await program.LoadTaskAsync(task, Cancellation)).GetProperty("loaded").GetBoolean());

            decision = await program.DecideAsync(task, calmCase, Cancellation);
            Assert.Equal(task, decision.Task);
            Assert.True(decision.ToPerson);
            Assert.True(decision.Confidence < decision.Threshold);
            Assert.Equal("not-real", decision.Label);
            Assert.Equal(64, decision.Id.Length);
            Assert.Equal(64, decision.ModelDigest.Length);
            Assert.Equal(1, decision.ModelVersion);

            var explanation = await program.ExplanationAsync(task, decision.Id, Cancellation);
            Assert.True(explanation.Written, explanation.Error);
            Assert.Equal(decision.Id, explanation.Id);
            Assert.False(string.IsNullOrWhiteSpace(explanation.Text));

            var refused = await Assert.ThrowsAsync<AntinetException>(() => program.ActAsync(task, decision.Id, DecisionAction.Confirm, cancellationToken: Cancellation));
            Assert.Equal(403, refused.Status);
        }

        await using (var operatorClient = await PersonAsync("ANET_TEST_OPERATOR"))
        {
            await operatorClient.ActAsync(task, decision.Id, DecisionAction.Reassign, "night shift", "check the seal", Cancellation);
        }

        JsonElement records;
        await using (var observer = await PersonAsync("ANET_TEST_OBSERVER"))
        {
            records = (await observer.RecordsAsync(cancellationToken: Cancellation)).GetProperty("records");
        }
        var all = records.EnumerateArray().ToList();
        var decided = all.Single(record => record.TryGetProperty("id", out var id) && id.GetString() == decision.Id);
        var acted = all.Single(record =>
            record.TryGetProperty("decision", out var id) && id.GetString() == decision.Id && record.TryGetProperty("action", out _));
        Assert.True(decided.GetProperty("sent_to_person").GetBoolean());
        Assert.Equal("reassign", acted.GetProperty("action").GetString());
        Assert.Equal("night shift", acted.GetProperty("assignee").GetString());
    }
}
