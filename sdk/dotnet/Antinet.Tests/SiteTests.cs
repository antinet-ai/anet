using System.Text.Json;
using System.Text.Json.Nodes;

namespace Antinet.Tests;

/// <summary>
/// Setting a company site up through the SDK (specs/0179, SDR-1 to SDR-9): a
/// folder and a program are connected, a model gets limits of its own, and
/// people and programs are added and removed. Each test leaves the site as
/// it found it, since the other SDKs' suites run on the same one.
/// </summary>
[Trait("Category", "site")]
public sealed class SiteTests
{
    private const string WeakPassword = "pw-7391";
    private const string Password = "nine quiet lanterns at dusk";

    private static CancellationToken Cancellation => TestContext.Current.CancellationToken;

    private static async Task<AntinetClient> PersonAsync(string nameSetting, string passwordSetting = "ANET_TEST_PASSWORD")
    {
        var client = AntinetClient.Connect();
        await client.LoginAsync(Settings.Get(nameSetting), Settings.Get(passwordSetting), Cancellation);
        return client;
    }

    private static Task<AntinetClient> SecurityAdminAsync() => PersonAsync("ANET_TEST_SECURITY_ADMIN", "ANET_TEST_SECURITY_ADMIN_PASSWORD");

    private static IEnumerable<string?> Names(IReadOnlyList<JsonElement> listed) =>
        listed.Select(entry => entry.GetProperty("name").GetString());

    private static string Text(JsonElement answer, string field) => answer.GetProperty(field).GetString()!;

    [Fact]
    public async Task AFolderIsConnectedListedAndRemoved()
    {
        var folder = Settings.Get("ANET_TEST_FOLDER");
        await using var admin = await PersonAsync("ANET_TEST_CONFIGURE_ADMIN");
        var made = await admin.ConnectPathAsync("dotnet-notes", folder, ConnectionUsers.Everyone, Cancellation);
        Assert.Equal(("dotnet-notes", "folder", "everyone", folder), (Text(made, "name"), Text(made, "kind"), Text(made, "users"), Text(made, "path")));
        Assert.Equal("everyone", Text(await admin.ConnectPathAsync("dotnet-notes", folder, cancellationToken: Cancellation), "users"));
        Assert.Contains("dotnet-notes", Names(await admin.ConnectionsAsync(Cancellation)));
        var removed = await admin.RemoveConnectionAsync("dotnet-notes", Cancellation);
        Assert.Equal("dotnet-notes", Text(removed, "name"));
        Assert.True(removed.GetProperty("removed").GetBoolean());
        Assert.DoesNotContain("dotnet-notes", Names(await admin.ConnectionsAsync(Cancellation)));
        var missing = await Assert.ThrowsAsync<AntinetException>(() => admin.RemoveConnectionAsync("dotnet-notes", Cancellation));
        Assert.Equal(404, missing.Status);
    }

    [Fact]
    public async Task AProgramIsConnectedShownAndApproved()
    {
        var program = Environment.GetEnvironmentVariable("ANET_TEST_PROGRAM");
        Assert.SkipWhen(string.IsNullOrEmpty(program), "the keeper's test program does not run on this system");
        var operatorName = Settings.Get("ANET_TEST_OPERATOR");
        await using var admin = await PersonAsync("ANET_TEST_CONFIGURE_ADMIN");
        var made = await admin.ConnectProgramAsync(
            "dotnet-letters", [program!, Settings.Get("ANET_TEST_PROGRAM_FOLDER")], users: ConnectionUsers.Named(operatorName), cancellationToken: Cancellation);
        Assert.Equal("program", Text(made, "kind"));
        Assert.Equal(operatorName, Assert.Single(made.GetProperty("users").EnumerateArray()).GetString());
        var shown = await admin.ConnectedProgramAsync("dotnet-letters", Cancellation);
        var fingerprint = Text(shown, "fingerprint");
        Assert.Equal(64, fingerprint.Length);
        Assert.NotEqual(0, shown.GetProperty("tools").GetArrayLength());
        var approved = await admin.ApproveConnectionAsync("dotnet-letters", fingerprint, Cancellation);
        Assert.Equal("dotnet-letters", Text(approved, "name"));
        Assert.False(approved.TryGetProperty("problem", out _));
        Assert.True((await admin.RemoveConnectionAsync("dotnet-letters", Cancellation)).GetProperty("removed").GetBoolean());
    }

    [Fact]
    public async Task AModelGetsLimitsOfItsOwnAndGivesThemBack()
    {
        const string limits = """{"context_tokens":2048,"max_response_tokens":256,"max_messages":32,"max_tools":4}""";
        var model = Settings.Get("ANET_TEST_MODEL");
        await using var admin = await PersonAsync("ANET_TEST_CONFIGURE_ADMIN");
        var judged = await admin.JudgeModelContextAsync(model, 2048, Cancellation);
        Assert.Equal((model, 2048), (Text(judged, "model"), judged.GetProperty("context_tokens").GetInt32()));
        Assert.True(judged.GetProperty("estimated_bytes").GetInt64() > 0 && judged.GetProperty("budget_bytes").GetInt64() > 0);
        var changed = await admin.SetModelLimitsAsync(model, new ModelLimits(2048, 256, 32, 4), Cancellation);
        Assert.Equal(limits, changed.GetProperty("limits").GetRawText());
        Assert.Equal(JsonValueKind.Null, changed.GetProperty("earlier").ValueKind);
        var reset = await admin.ResetModelLimitsAsync(model, Cancellation);
        Assert.Equal(JsonValueKind.Null, reset.GetProperty("limits").ValueKind);
        Assert.Equal(limits, reset.GetProperty("earlier").GetRawText());
        Assert.Equal(model, Text(await admin.UnloadIdleModelAsync(model, Cancellation), "model"));
    }

    [Fact]
    public async Task PeopleAndProgramsAreAddedAndRemoved()
    {
        var account = JsonNode.Parse(Settings.Get("ANET_TEST_ACCOUNT"))!.AsObject();
        await using var admin = await SecurityAdminAsync();
        async Task<string?[]> RolesAsync()
        {
            var people = await admin.PeopleAsync(Cancellation);
            var sam = Assert.Single(people, listed => listed.GetProperty("name").GetString() == "dotnet-sam");
            return [.. sam.GetProperty("roles").EnumerateArray().Select(role => role.GetString())];
        }

        await admin.AddPersonAsync("dotnet-sam", Password, ["operator"], Cancellation);
        Assert.Equal(["operator"], await RolesAsync());
        await using (var sam = AntinetClient.Connect())
        {
            await sam.LoginAsync("dotnet-sam", Password, Cancellation);
            Assert.NotEmpty(await sam.ModelsAsync(Cancellation));
        }
        await admin.SetPersonRolesAsync("dotnet-sam", ["engineer"], Cancellation);
        Assert.Equal(["engineer"], await RolesAsync());
        await admin.RemovePersonAsync("dotnet-sam", Cancellation);
        Assert.DoesNotContain("dotnet-sam", Names(await admin.PeopleAsync(Cancellation)));

        await admin.AddProgramAsync("dotnet-planner", account, Cancellation);
        Assert.Contains("dotnet-planner", Names(await admin.ProgramsAsync(Cancellation)));
        await admin.RemoveProgramAsync("dotnet-planner", Cancellation);
        Assert.DoesNotContain("dotnet-planner", Names(await admin.ProgramsAsync(Cancellation)));
    }

    [Fact]
    public async Task ARefusalIsTheServicesAndHoldsNoPassword()
    {
        await using (var operatorClient = await PersonAsync("ANET_TEST_OPERATOR"))
        {
            var refused = await Assert.ThrowsAsync<AntinetException>(() => operatorClient.AddPersonAsync("dotnet-sam", Password, ["operator"], Cancellation));
            Assert.Equal((403, "refused"), (refused.Status, refused.Code));
            Assert.DoesNotContain(Password, refused.ToString());
        }
        await using var admin = await SecurityAdminAsync();
        var weak = await Assert.ThrowsAsync<AntinetException>(() => admin.AddPersonAsync("dotnet-sam", WeakPassword, ["operator"], Cancellation));
        Assert.Equal(400, weak.Status);
        Assert.DoesNotContain(WeakPassword, weak.ToString());
        Assert.DoesNotContain("dotnet-sam", Names(await admin.PeopleAsync(Cancellation)));
    }
}

/// <summary>
/// The address for editors through the SDK, as the owner of a personal site
/// (specs/0179, SDR-5): opened on a port with a key, its key replaced, closed.
/// </summary>
[Trait("Category", "editor")]
public sealed class EditorAddressTests
{
    private static CancellationToken Cancellation => TestContext.Current.CancellationToken;

    [Fact]
    public async Task TheOwnerOpensTheAddressReplacesItsKeyAndClosesIt()
    {
        var port = int.Parse(Settings.Get("ANET_TEST_EDITOR_PORT"), System.Globalization.CultureInfo.InvariantCulture);
        await using var owner = AntinetClient.Connect();
        var opened = await owner.OpenEditorAddressAsync(port, cancellationToken: Cancellation);
        Assert.Equal((port, $"http://127.0.0.1:{port}"), (opened.GetProperty("port").GetInt32(), opened.GetProperty("base_url").GetString()));
        var key = opened.GetProperty("key").GetString()!;
        Assert.Equal(64, key.Length);
        var kept = await owner.OpenEditorAddressAsync(cancellationToken: Cancellation);
        Assert.Equal(port, kept.GetProperty("port").GetInt32());
        Assert.False(kept.TryGetProperty("key", out _));
        var replaced = (await owner.OpenEditorAddressAsync(newKey: true, cancellationToken: Cancellation)).GetProperty("key").GetString()!;
        Assert.Equal(64, replaced.Length);
        Assert.NotEqual(key, replaced);
        Assert.True(await owner.CloseEditorAddressAsync(Cancellation));
        Assert.False(await owner.CloseEditorAddressAsync(Cancellation));
    }
}
