using System.Text.Json;
using System.Text.Json.Nodes;

namespace Antinet.Tests;

/// <summary>
/// The routes that set a site up, without a service (specs/0179, SDR-1 to
/// SDR-9): what each sends, how an empty answer is read, and that a refusal
/// carries the service's words and none of the request's.
/// </summary>
[Trait("Category", "unit")]
public sealed class SiteRouteTests
{
    private static void Sends<T>(Call<T> call, HttpMethod method, string path, string? body)
    {
        Assert.Equal((method, path), (call.Method, call.Path));
        Assert.Equal(body, call.Body?.ToJsonString());
    }

    [Fact]
    public void EachModelRouteSendsWhatTheServiceReads()
    {
        Sends(Routes.RemoveModel("qwen3"), HttpMethod.Delete, "v1/models/qwen3", null);
        Sends(Routes.UnloadIdleModel("qwen3"), HttpMethod.Post, "v1/models/unload", """{"model":"qwen3","only_when_idle":true}""");
        Sends(Routes.JudgeModelContext("qwen3", 8192), HttpMethod.Get, "v1/models/qwen3/limits/8192", null);
        Sends(Routes.SetModelLimits("qwen3", new ModelLimits(8192, 1024, 64, 8)), HttpMethod.Put, "v1/models/qwen3/limits",
            """{"context_tokens":8192,"max_response_tokens":1024,"max_messages":64,"max_tools":8}""");
        Sends(Routes.ResetModelLimits("qwen3"), HttpMethod.Delete, "v1/models/qwen3/limits", null);
        Assert.Throws<ArgumentOutOfRangeException>(() => Routes.JudgeModelContext("qwen3", -1));
    }

    [Fact]
    public void EachConnectionRouteSendsWhatTheServiceReads()
    {
        Sends(Routes.Connections(), HttpMethod.Get, "v1/connections", null);
        Sends(Routes.ConnectPath("notes", "/home/sam/notes", null), HttpMethod.Put, "v1/connections/notes", """{"path":"/home/sam/notes"}""");
        Sends(Routes.ConnectPath("notes", "/home/sam/notes", ConnectionUsers.Everyone), HttpMethod.Put, "v1/connections/notes",
            """{"path":"/home/sam/notes","users":"everyone"}""");
        Sends(Routes.ConnectProgram("calendar", ["/usr/bin/calendar", "--serve"], null, ConnectionUsers.Named("sam")), HttpMethod.Put, "v1/connections/calendar",
            """{"command":["/usr/bin/calendar","--serve"],"users":["sam"]}""");
        Sends(Routes.ConnectProgram("calendar", ["/usr/bin/calendar"], ["/home/sam/diary"], null), HttpMethod.Put, "v1/connections/calendar",
            """{"command":["/usr/bin/calendar"],"reads":["/home/sam/diary"]}""");
        Sends(Routes.ConnectedProgram("calendar"), HttpMethod.Get, "v1/connections/calendar/program", null);
        Sends(Routes.ApproveConnection("calendar", "ab12"), HttpMethod.Post, "v1/connections/calendar/approve", """{"fingerprint":"ab12"}""");
        Sends(Routes.RemoveConnection("notes"), HttpMethod.Delete, "v1/connections/notes", null);
    }

    [Fact]
    public void EachAccountAndEditorRouteSendsWhatTheServiceReads()
    {
        Sends(Routes.People(), HttpMethod.Get, "v1/people", null);
        Sends(Routes.AddPerson("sam", "a long password", ["operator"]), HttpMethod.Post, "v1/people",
            """{"name":"sam","password":"a long password","roles":["operator"]}""");
        Sends(Routes.SetPersonRoles("sam", ["engineer"]), HttpMethod.Put, "v1/people/sam/roles", """{"roles":["engineer"]}""");
        Sends(Routes.RemovePerson("sam"), HttpMethod.Delete, "v1/people/sam", null);
        Sends(Routes.Programs(), HttpMethod.Get, "v1/programs", null);
        Sends(Routes.AddProgram("planner", new JsonObject { ["os"] = "unix", ["uid"] = 1000 }), HttpMethod.Post, "v1/programs",
            """{"name":"planner","account":{"os":"unix","uid":1000}}""");
        Sends(Routes.RemoveProgram("planner"), HttpMethod.Delete, "v1/programs/planner", null);
        Sends(Routes.OpenEditorAddress(null, false), HttpMethod.Put, "v1/editor", """{"new_key":false}""");
        Sends(Routes.OpenEditorAddress(4100, true), HttpMethod.Put, "v1/editor", """{"new_key":true,"port":4100}""");
        Sends(Routes.CloseEditorAddress(), HttpMethod.Delete, "v1/editor", null);
    }

    [Fact]
    public void ANameInAPathIsOneEscapedSegment()
    {
        const string escaped = "a%2Fb%20c%3F";
        Assert.Equal($"v1/connections/{escaped}", Routes.RemoveConnection("a/b c?").Path);
        Assert.Equal($"v1/connections/{escaped}/program", Routes.ConnectedProgram("a/b c?").Path);
        Assert.Equal($"v1/people/{escaped}/roles", Routes.SetPersonRoles("a/b c?", []).Path);
        Assert.Equal($"v1/programs/{escaped}", Routes.RemoveProgram("a/b c?").Path);
        Assert.Equal($"v1/models/{escaped}/limits", Routes.ResetModelLimits("a/b c?").Path);
    }

    [Fact]
    public void AnswersAreReadAsTheServiceWroteThem()
    {
        static JsonElement Json(string text) => JsonDocument.Parse(text).RootElement.Clone();
        Assert.True(Routes.AddPerson("sam", "a long password", []).Read(null));
        Assert.True(Routes.RemovePerson("sam").Read(null));
        Assert.Throws<FormatException>(() => Routes.RemoveConnection("notes").Read(null));
        var people = Routes.People().Read(Json("""{"object":"list","data":[{"name":"sam"}]}"""));
        Assert.Equal("sam", Assert.Single(people).GetProperty("name").GetString());
        Assert.True(Routes.RemoveConnection("notes").Read(Json("""{"name":"notes","removed":true}""")).GetProperty("removed").GetBoolean());
        Assert.True(Routes.CloseEditorAddress().Read(Json("""{"closed":true}""")));
        Assert.False(Routes.CloseEditorAddress().Read(Json("""{"closed":false}""")));
    }

    [Fact]
    public void ARefusalCarriesTheServicesWordsAndNothingOfTheRequest()
    {
        var refused = AntinetException.FromBody(403, "Forbidden", """{"error": {"message": "sam may not manage accounts", "type": "forbidden", "code": 403}}""");
        Assert.Equal((403, "forbidden", "sam may not manage accounts"), (refused.Status, refused.Code, refused.Message));
        var shown = refused.ToString();
        Assert.DoesNotContain("a long password", shown);
        Assert.DoesNotContain("roles", shown);
    }
}
